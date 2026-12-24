"""Alexey Almazov Fractal Theory (Model 1.9) Causal Setup Engine.

Implements the exact core structural rules extracted from the user's PDF book
(`АЛМАЗОВ - ФРАКТАЛЬНАЯ ТЕОРИЯ`, Chapters 6, 7 & 9), strictly CAUSAL (zero lookahead):

1. Origin Wave: Clear initial impulse leg from swing base -> swing peak.
   Hard invalidation rule: pullback retracing beyond `fib_inval_pct` (default 23.6%
   from base, i.e., breaking below base + 0.236 * origin_range) cancels the setup.
2. Trident Transition (alpha -> beta): Forms right after Origin.
   - `beta` MUST stay above Origin base (BUY) / below Origin base (SELL).
   - `alpha -> beta` slope angle measures trend power:
     steep favorable slope = impulsive cycle; flat/adverse = horizontal chop (skip!).
3. Impulse Breakout Entry: Enters when price breaks out of Trident peak (BUY)
   or Trident trough (SELL) aiming for Fibonacci extension target:
   `161.8%` / `176.4%` of Origin wave (default from book Chapter 7).
4. Book Confirmation Context (Ch. 6 & 9):
   - Multi-scale higher-timeframe trend alignment (H1 & H4 EMA slopes).
   - Hurst exponent approximation (trending > 0.5 vs random choppy < 0.5).
   - Bollinger Bands squeeze/expansion ratio.
   - MACD histogram & Spark exhaustion divergence check.

All pivot confirmations strictly lag by `pivot_k` bars so bar `i` ONLY knows
pivots confirmed at or before `i`.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

# Base rule genome starting straight from Almazov's book
DEFAULT_RULE_GENOME: dict[str, Any] = {
    "name": "نموذج ألمازوف 1.9 الأساسي",
    "pivot_k": 3,
    "min_origin_atr": 1.6,
    "fib_inval_level": 0.236,  # Price must hold >= base + 0.236 * origin (BUY)
    "min_ab_slope": 0.0,       # (beta - alpha) / origin_range minimum (0 = flat allowed, >0 = rising alpha->beta)
    "tp_fib_ext": 1.618,       # 1.618 or 1.764 or 2.0 from book
    "sl_mode": "beta",         # 'beta' (tight under Trident beta) or 'origin_mid'
    "min_rr": 1.45,            # Minimum structural reward-to-risk
    "max_hold_bars": 72,
    "require_htf_align": False,
    "avoid_spark_div": True,
    "min_hurst": 0.46,         # 0.46 = permissive base, >0.52 = strict trending
    "bb_squeeze_max": 4.0,     # Filter extreme blown-out volatility spikes
    "session_filter": "london_ny",
    "direction_filter": "both",
    "quality_min_score": 0.0,  # Learned LightGBM quality gate (0 = rule-only base)
}

ALMAZOV_FEATURE_NAMES: list[str] = [
    "origin_atr",
    "trident_depth_frac",
    "ab_slope_norm",
    "dist_to_tp_atr",
    "rr_ratio",
    "hurst_approx",
    "bb_width_atr",
    "bb_pos",
    "macd_hist_atr",
    "spark_div_flag",
    "htf_h1_align",
    "htf_h4_align",
    "hour_sin",
    "hour_cos",
    "is_overlap",
    "spread_to_sl_pct",
    "vol_rel_20",
    "atr_ratio",
]


def _ema(arr: np.ndarray, period: int) -> np.ndarray:
    n = len(arr)
    out = np.empty(n, dtype=np.float64)
    if n == 0:
        return out
    k = 2.0 / (period + 1.0)
    out[0] = arr[0]
    for i in range(1, n):
        out[i] = arr[i] * k + out[i - 1] * (1.0 - k)
    return out


def _atr14(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray) -> np.ndarray:
    n = len(closes)
    tr = np.empty(n, dtype=np.float64)
    if n == 0:
        return tr
    tr[0] = max(highs[0] - lows[0], 1e-6)
    tr[1:] = np.maximum(
        highs[1:] - lows[1:],
        np.maximum(np.abs(highs[1:] - closes[:-1]), np.abs(lows[1:] - closes[:-1])),
    )
    atr = np.empty(n, dtype=np.float64)
    atr[0] = tr[0]
    alpha = 1.0 / 14.0
    for i in range(1, n):
        atr[i] = atr[i - 1] * (1.0 - alpha) + tr[i] * alpha
    return np.maximum(atr, 1e-5)


def _rolling_mean_std(arr: np.ndarray, win: int) -> tuple[np.ndarray, np.ndarray]:
    s = pd.Series(arr)
    mean = s.rolling(win, min_periods=1).mean().to_numpy(dtype=np.float64)
    std = s.rolling(win, min_periods=1).std(ddof=0).fillna(0.0).to_numpy(dtype=np.float64)
    return mean, std


def compute_indicators(df: pd.DataFrame, tf_min: int = 5) -> dict[str, np.ndarray]:
    """Compute vectorized causal indicators required by Almazov Model 1.9."""
    opens = df["open"].to_numpy(dtype=np.float64)
    highs = df["high"].to_numpy(dtype=np.float64)
    lows = df["low"].to_numpy(dtype=np.float64)
    closes = df["close"].to_numpy(dtype=np.float64)
    vols = df["tick_vol"].to_numpy(dtype=np.float64) if "tick_vol" in df.columns else np.ones(len(df))
    hours = df["hour"].to_numpy(dtype=np.int32) if "hour" in df.columns else np.zeros(len(df), dtype=np.int32)
    spreads = df["spread_pts"].to_numpy(dtype=np.float64) if "spread_pts" in df.columns else np.full(len(df), 20.0)
    ts_sec = df["ts_sec"].to_numpy(dtype=np.int64) if "ts_sec" in df.columns else np.arange(len(df), dtype=np.int64) * 300

    atr = _atr14(highs, lows, closes)
    atr_slow = pd.Series(atr).rolling(120, min_periods=1).mean().to_numpy(dtype=np.float64)
    atr_ratio = np.where(atr_slow > 1e-6, atr / atr_slow, 1.0)

    # Multi-scale EMAs (H1 and H4 equivalents on current TF)
    h1_p = max(12, int(round((60.0 / max(1, tf_min)) * 20)))
    h4_p = max(48, int(round((240.0 / max(1, tf_min)) * 20)))
    ema_h1 = _ema(closes, h1_p)
    ema_h4 = _ema(closes, h4_p)
    h1_slope = np.zeros(len(closes), dtype=np.float64)
    h4_slope = np.zeros(len(closes), dtype=np.float64)
    lag1 = max(3, int(round(60.0 / max(1, tf_min))))
    lag4 = max(12, int(round(240.0 / max(1, tf_min))))
    if len(closes) > lag1:
        h1_slope[lag1:] = (ema_h1[lag1:] - ema_h1[:-lag1]) / atr[lag1:]
    if len(closes) > lag4:
        h4_slope[lag4:] = (ema_h4[lag4:] - ema_h4[:-lag4]) / atr[lag4:]

    # Bollinger Bands (20, 2.0) — energy / squeeze context (Ch. 9)
    bb_mid, bb_std = _rolling_mean_std(closes, 20)
    bb_width_atr = np.where(atr > 1e-6, (4.0 * bb_std) / atr, 2.0)
    bb_pos = np.where(bb_std > 1e-6, (closes - bb_mid) / (2.0 * bb_std), 0.0)

    # MACD (12, 26, 9) for Spark exhaustion divergence (Ch. 9)
    macd_line = _ema(closes, 12) - _ema(closes, 26)
    macd_sig = _ema(macd_line, 9)
    macd_hist = macd_line - macd_sig
    macd_hist_atr = np.where(atr > 1e-6, macd_hist / atr, 0.0)

    # Fast variance-ratio Hurst proxy over 60 bars:
    # H ≈ 0.5 + 0.5 * log2(Var(4-bar return) / (4 * Var(1-bar return))) clamped to [0.2, 0.85]
    r1 = np.zeros(len(closes), dtype=np.float64)
    r4 = np.zeros(len(closes), dtype=np.float64)
    if len(closes) > 1:
        r1[1:] = closes[1:] - closes[:-1]
    if len(closes) > 4:
        r4[4:] = closes[4:] - closes[:-4]
    _, std1 = _rolling_mean_std(r1, 60)
    _, std4 = _rolling_mean_std(r4, 60)
    vr = np.where(std1 > 1e-6, (std4 * std4) / (4.0 * std1 * std1), 1.0)
    vr = np.clip(vr, 0.35, 3.0)
    hurst = np.clip(0.5 + 0.32 * np.log2(vr), 0.25, 0.85)

    vol_ma = pd.Series(vols).rolling(20, min_periods=1).mean().to_numpy(dtype=np.float64)
    vol_rel = np.where(vol_ma > 1e-6, vols / vol_ma, 1.0)

    return {
        "opens": opens,
        "highs": highs,
        "lows": lows,
        "closes": closes,
        "vols": vols,
        "hours": hours,
        "spreads": spreads,
        "ts_sec": ts_sec,
        "atr": atr,
        "atr_ratio": atr_ratio,
        "ema_h1": ema_h1,
        "ema_h4": ema_h4,
        "h1_slope": h1_slope,
        "h4_slope": h4_slope,
        "bb_width_atr": bb_width_atr,
        "bb_pos": bb_pos,
        "macd_hist_atr": macd_hist_atr,
        "hurst": hurst,
        "vol_rel": vol_rel,
    }


def _session_mask(hours: np.ndarray, session_filter: str) -> np.ndarray:
    if session_filter == "all":
        return np.ones(len(hours), dtype=bool)
    if session_filter == "london_ny":
        return (hours >= 7) & (hours < 21)
    if session_filter == "london_core":
        return (hours >= 8) & (hours < 17)
    if session_filter == "london_late_overlap":
        return (hours >= 10) & (hours < 16)
    return (hours >= 12) & (hours < 16)


def _find_causal_pivots(highs: np.ndarray, lows: np.ndarray, k: int = 3) -> list[tuple[int, int, str, float]]:
    """Return strictly causal swing pivots: (confirmed_at_idx, pivot_idx, 'H'|'L', price).

    A pivot at index `p` is ONLY emitted once bar `p + k` closes! Zero lookahead.
    Alternating clean zig-zag (keeps more extreme pivot if two consecutive same-side appear).
    """
    n = len(highs)
    k = max(2, min(6, int(k)))
    raw: list[tuple[int, int, str, float]] = []
    if n < 2 * k + 5:
        return raw

    for p in range(k, n - k):
        hp = highs[p]
        lp = lows[p]
        is_h = True
        is_l = True
        for j in range(1, k + 1):
            if highs[p - j] >= hp or highs[p + j] > hp:
                is_h = False
            if lows[p - j] <= lp or lows[p + j] < lp:
                is_l = False
            if not is_h and not is_l:
                break
        if is_h and not is_l:
            raw.append((p + k, p, "H", float(hp)))
        elif is_l and not is_h:
            raw.append((p + k, p, "L", float(lp)))

    # Keep clean alternating swings (strictly causal ordering)
    clean: list[tuple[int, int, str, float]] = []
    for item in raw:
        if not clean:
            clean.append(item)
            continue
        if clean[-1][2] == item[2]:
            if item[2] == "H" and item[3] > clean[-1][3]:
                clean[-1] = item
            elif item[2] == "L" and item[3] < clean[-1][3]:
                clean[-1] = item
        else:
            clean.append(item)
    return clean


def scan_almazov_setups(
    ind: dict[str, np.ndarray],
    genome: dict[str, Any],
    point_size: float = 0.01,
    fallback_spread_pts: float = 20.0,
    max_spread_pts: float = 60.0,
    max_spread_to_sl_pct: float = 12.0,
    include_last_pending: bool = False,
    start_bar: int = 0,
) -> list[dict[str, Any]]:
    """Scan causal Almazov Model 1.9 setups across OHLC arrays.

    Pattern geometry (BUY):
      P0 (L) = Origin Base
      P1 (H) = Origin Peak   (range = P1 - P0 >= min_origin_atr * ATR)
      P2 (L) = Alpha         (holds >= P0 + fib_inval_level * range)
      P3 (H) = Trident Peak  (breakout trigger level)
      P4 (L) = Beta          (holds > P0 and slope = (P4 - P2)/range >= min_ab_slope)
      Trigger bar `i`: close crosses above P3 while still below TP!

    Pattern geometry (SELL) is the exact mirror image.
    """
    highs = ind["highs"]
    lows = ind["lows"]
    closes = ind["closes"]
    hours = ind["hours"]
    ts_sec = ind["ts_sec"]
    atr = ind["atr"]
    atr_ratio = ind["atr_ratio"]
    h1_slope = ind["h1_slope"]
    h4_slope = ind["h4_slope"]
    bb_width_atr = ind["bb_width_atr"]
    bb_pos = ind["bb_pos"]
    macd_hist_atr = ind["macd_hist_atr"]
    hurst = ind["hurst"]
    vol_rel = ind["vol_rel"]
    raw_sp = ind["spreads"]
    eff_sp = np.where(raw_sp > 0, raw_sp, float(fallback_spread_pts))

    n = len(closes)
    k = int(genome.get("pivot_k", 3))
    min_origin_atr = float(genome.get("min_origin_atr", 1.6))
    fib_inval = float(genome.get("fib_inval_level", 0.236))
    min_ab_slope = float(genome.get("min_ab_slope", 0.0))
    tp_fib = float(genome.get("tp_fib_ext", 1.618))
    sl_mode = str(genome.get("sl_mode", "beta"))
    min_rr = float(genome.get("min_rr", 1.45))
    require_htf = bool(genome.get("require_htf_align", False))
    avoid_spark = bool(genome.get("avoid_spark_div", True))
    min_hurst = float(genome.get("min_hurst", 0.46))
    bb_squeeze_max = float(genome.get("bb_squeeze_max", 4.0))
    sess_filter = str(genome.get("session_filter", "london_ny"))
    dir_filter = str(genome.get("direction_filter", "both"))

    sess_ok = _session_mask(hours, sess_filter)
    pivots = _find_causal_pivots(highs, lows, k=k)
    if len(pivots) < 5:
        return []

    allow_buy = dir_filter != "sell_only"
    allow_sell = dir_filter != "buy_only"

    setups: list[dict[str, Any]] = []
    # Map each confirmed pivot arrival to a quick rolling 5-pivot structure check
    last_trigger_bar = -10
    p_len = len(pivots)

    for pi in range(4, p_len):
        p0, p1, p2, p3, p4 = pivots[pi - 4], pivots[pi - 3], pivots[pi - 2], pivots[pi - 1], pivots[pi]
        confirm_bar = p4[0]
        if confirm_bar < start_bar or confirm_bar >= n - 1:
            continue

        # BUY: L -> H -> L -> H -> L
        side = None
        if allow_buy and p0[2] == "L" and p1[2] == "H" and p2[2] == "L" and p3[2] == "H" and p4[2] == "L":
            base, peak, alpha, tri_hi, beta = p0[3], p1[3], p2[3], p3[3], p4[3]
            orig_rng = peak - base
            cur_atr = max(float(atr[confirm_bar]), 1e-5)
            if orig_rng >= min_origin_atr * cur_atr:
                inval_lvl = base + fib_inval * orig_rng
                ab_slope = (beta - alpha) / orig_rng
                # Book rule: Alpha holds above 23.6% invalidation, Beta holds above base & favorable slope
                if alpha >= inval_lvl and beta > base and ab_slope >= min_ab_slope and tri_hi > alpha:
                    side = "BUY"
        elif allow_sell and p0[2] == "H" and p1[2] == "L" and p2[2] == "H" and p3[2] == "L" and p4[2] == "H":
            base, peak, alpha, tri_hi, beta = p0[3], p1[3], p2[3], p3[3], p4[3]
            orig_rng = base - peak
            cur_atr = max(float(atr[confirm_bar]), 1e-5)
            if orig_rng >= min_origin_atr * cur_atr:
                inval_lvl = base - fib_inval * orig_rng
                ab_slope = (alpha - beta) / orig_rng
                if alpha <= inval_lvl and beta < base and ab_slope >= min_ab_slope and tri_hi < alpha:
                    side = "SELL"

        if side is None:
            continue

        # Search forward up to 30 bars for the Impulse breakout across Trident Peak (tri_hi)
        search_end = min(n - 1, confirm_bar + 30)
        if pi + 1 < p_len:
            search_end = min(search_end, pivots[pi + 1][0] + 5)

        next_inval_broken = False
        trigger_idx = -1
        for i in range(confirm_bar, search_end):
            if side == "BUY":
                if lows[i] <= base:
                    next_inval_broken = True
                    break
                if closes[i] > tri_hi and closes[i - 1] <= tri_hi:
                    trigger_idx = i
                    break
            else:
                if highs[i] >= base:
                    next_inval_broken = True
                    break
                if closes[i] < tri_hi and closes[i - 1] >= tri_hi:
                    trigger_idx = i
                    break

        if next_inval_broken:
            continue

        # If pending (forming pattern near right edge) requested for live visualization
        if trigger_idx < 0:
            if include_last_pending and (n - 1 - confirm_bar) <= 22:
                cur_atr = max(float(atr[-1]), 1e-5)
                if side == "BUY":
                    tp = base + tp_fib * orig_rng
                    tp176 = base + 1.764 * orig_rng
                    sl = beta - 0.15 * cur_atr if sl_mode == "beta" else (base + 0.382 * orig_rng)
                else:
                    tp = base - tp_fib * orig_rng
                    tp176 = base - 1.764 * orig_rng
                    sl = beta + 0.15 * cur_atr if sl_mode == "beta" else (base - 0.382 * orig_rng)
                setups.append(
                    {
                        "state": "PENDING",
                        "side": side,
                        "barIdx": n - 1,
                        "tsSec": int(ts_sec[-1]),
                        "entryPrice": round(float(tri_hi), 2),
                        "slPrice": round(float(sl), 2),
                        "tpPrice": round(float(tp), 2),
                        "tp176Price": round(float(tp176), 2),
                        "invalPrice": round(float(inval_lvl), 2),
                        "abSlope": round(float(ab_slope), 3),
                        "originAtr": round(float(orig_rng / cur_atr), 2),
                        "points": {
                            "originBase": {"idx": int(p0[1]), "ts": int(ts_sec[p0[1]]), "price": round(float(base), 2)},
                            "originPeak": {"idx": int(p1[1]), "ts": int(ts_sec[p1[1]]), "price": round(float(peak), 2)},
                            "alpha": {"idx": int(p2[1]), "ts": int(ts_sec[p2[1]]), "price": round(float(alpha), 2)},
                            "tridentPeak": {"idx": int(p3[1]), "ts": int(ts_sec[p3[1]]), "price": round(float(tri_hi), 2)},
                            "beta": {"idx": int(p4[1]), "ts": int(ts_sec[p4[1]]), "price": round(float(beta), 2)},
                        },
                    }
                )
            continue

        if trigger_idx - last_trigger_bar < 4:
            continue
        if not sess_ok[trigger_idx]:
            continue

        cur_atr = max(float(atr[trigger_idx]), 1e-5)
        entry_ref = float(closes[trigger_idx])
        if side == "BUY":
            tp = base + tp_fib * orig_rng
            tp176 = base + 1.764 * orig_rng
            sl = beta - 0.15 * cur_atr if sl_mode == "beta" else (base + 0.35 * orig_rng)
            sl_dist = entry_ref - sl
            tp_dist = tp - entry_ref
            # Book Spark exhaustion divergence check: higher price peak vs lower MACD histogram
            spark_div = 1.0 if (tri_hi >= peak * 0.9995 and macd_hist_atr[p3[1]] < macd_hist_atr[p1[1]]) else 0.0
            htf_h1_ok = 1.0 if h1_slope[trigger_idx] >= 0 else 0.0
            htf_h4_ok = 1.0 if h4_slope[trigger_idx] >= 0 else 0.0
            trident_depth = (peak - alpha) / orig_rng
        else:
            tp = base - tp_fib * orig_rng
            tp176 = base - 1.764 * orig_rng
            sl = beta + 0.15 * cur_atr if sl_mode == "beta" else (base - 0.35 * orig_rng)
            sl_dist = sl - entry_ref
            tp_dist = entry_ref - tp
            spark_div = 1.0 if (tri_hi <= peak * 1.0005 and macd_hist_atr[p3[1]] > macd_hist_atr[p1[1]]) else 0.0
            htf_h1_ok = 1.0 if h1_slope[trigger_idx] <= 0 else 0.0
            htf_h4_ok = 1.0 if h4_slope[trigger_idx] <= 0 else 0.0
            trident_depth = (alpha - peak) / orig_rng

        # Minimum reasonable SL guard (at least 0.6 ATR to prevent spread destruction)
        if sl_dist < 0.6 * cur_atr:
            sl_dist = 0.6 * cur_atr
            sl = entry_ref - sl_dist if side == "BUY" else entry_ref + sl_dist
        # Cap excessive SL at 3.5 ATR
        if sl_dist > 3.5 * cur_atr or tp_dist <= 0:
            continue

        rr = tp_dist / max(sl_dist, 1e-6)
        if rr < min_rr:
            continue

        sp_pts = float(eff_sp[trigger_idx])
        sp_to_sl = (sp_pts * point_size / max(sl_dist, 1e-6)) * 100.0
        if max_spread_pts > 0 and sp_pts > max_spread_pts:
            continue
        if max_spread_to_sl_pct > 0 and sp_to_sl > max_spread_to_sl_pct:
            continue

        # Book context filters
        h_val = float(hurst[trigger_idx])
        bb_w = float(bb_width_atr[trigger_idx])
        if h_val < min_hurst:
            continue
        if bb_w > bb_squeeze_max:
            continue
        if require_htf and (htf_h1_ok < 0.5 or htf_h4_ok < 0.5):
            continue
        if avoid_spark and spark_div > 0.5:
            continue

        hr = float(hours[trigger_idx])
        ang = 2.0 * math.pi * hr / 24.0
        feat_vec = [
            round(float(orig_rng / cur_atr), 4),
            round(float(trident_depth), 4),
            round(float(ab_slope), 4),
            round(float(tp_dist / cur_atr), 4),
            round(float(rr), 4),
            round(h_val, 4),
            round(bb_w, 4),
            round(float(bb_pos[trigger_idx]), 4),
            round(float(macd_hist_atr[trigger_idx]), 4),
            float(spark_div),
            float(htf_h1_ok),
            float(htf_h4_ok),
            round(math.sin(ang), 4),
            round(math.cos(ang), 4),
            1.0 if 12 <= hr < 16 else 0.0,
            round(float(sp_to_sl), 4),
            round(float(vol_rel[trigger_idx]), 4),
            round(float(atr_ratio[trigger_idx]), 4),
        ]

        last_trigger_bar = trigger_idx
        setups.append(
            {
                "state": "TRIGGERED",
                "side": side,
                "barIdx": int(trigger_idx),
                "tsSec": int(ts_sec[trigger_idx]),
                "entryPrice": round(entry_ref, 2),
                "slPrice": round(float(sl), 2),
                "tpPrice": round(float(tp), 2),
                "tp176Price": round(float(tp176), 2),
                "slDist": float(sl_dist),
                "tpDist": float(tp_dist),
                "rr": round(float(rr), 2),
                "atr": float(cur_atr),
                "spreadPts": int(sp_pts),
                "spreadToSlPct": round(float(sp_to_sl), 2),
                "invalPrice": round(float(inval_lvl), 2),
                "abSlope": round(float(ab_slope), 3),
                "originAtr": round(float(orig_rng / cur_atr), 2),
                "hurst": round(h_val, 3),
                "sparkDiv": bool(spark_div > 0.5),
                "htfAligned": bool(htf_h1_ok > 0.5 and htf_h4_ok > 0.5),
                "features": feat_vec,
                "points": {
                    "originBase": {"idx": int(p0[1]), "ts": int(ts_sec[p0[1]]), "price": round(float(base), 2)},
                    "originPeak": {"idx": int(p1[1]), "ts": int(ts_sec[p1[1]]), "price": round(float(peak), 2)},
                    "alpha": {"idx": int(p2[1]), "ts": int(ts_sec[p2[1]]), "price": round(float(alpha), 2)},
                    "tridentPeak": {"idx": int(p3[1]), "ts": int(ts_sec[p3[1]]), "price": round(float(tri_hi), 2)},
                    "beta": {"idx": int(p4[1]), "ts": int(ts_sec[p4[1]]), "price": round(float(beta), 2)},
                },
            }
        )

    return setups


def simulate_setup_outcome(
    setup: dict[str, Any],
    ind: dict[str, np.ndarray],
    point_size: float = 0.01,
    slip_pts: float = 4.0,
    max_hold: int = 72,
    lock_trigger_r: float = 0.0,
    lock_offset_r: float = 0.15,
    trail_activate_r: float = 0.0,
    trail_atr_mult: float = 0.0,
) -> dict[str, Any]:
    """Simulate a single Almazov trade with real spread, slippage, profit-lock & adaptive trailing."""
    highs = ind["highs"]
    lows = ind["lows"]
    closes = ind["closes"]
    opens = ind["opens"]
    atr = ind["atr"]
    n = len(closes)

    idx = int(setup["barIdx"])
    if idx + 1 >= n:
        return {"valid": False, "netR": 0.0, "mfeR": 0.0, "maeR": 0.0, "exitIdx": idx, "outcome": "OPEN"}

    side = setup["side"]
    entry_raw = float(opens[idx + 1])
    sp_cost = float(setup["spreadPts"]) * point_size
    slip_cost = float(slip_pts) * point_size
    sl_dist = max(float(setup["slDist"]), 1e-5)
    tp_dist = max(float(setup["tpDist"]), 1e-5)

    if side == "BUY":
        entry = entry_raw + sp_cost + slip_cost
        sl = entry - sl_dist
        tp = entry + tp_dist
    else:
        entry = entry_raw - slip_cost
        sl = entry + sl_dist
        tp = entry - tp_dist

    mfe_r = 0.0
    mae_r = 0.0
    locked = False
    trailing = False
    cur_sl = sl
    end_i = min(n - 1, idx + 1 + max_hold)
    outcome = "TIME"
    exit_px = float(closes[end_i])
    exit_idx = end_i

    for j in range(idx + 1, end_i + 1):
        bar_atr = max(float(atr[j]), 1e-5)
        if side == "BUY":
            # Worst-case conservative: check SL first before TP inside same bar
            if lows[j] <= cur_sl:
                exit_px = cur_sl - slip_cost
                outcome = "TRAIL" if trailing else ("LOCK" if locked else "SL")
                exit_idx = j
                break
            if highs[j] >= tp:
                exit_px = tp
                outcome = "TP"
                exit_idx = j
                mfe_r = max(mfe_r, (tp - entry) / sl_dist)
                break
            fav_r = (highs[j] - entry) / sl_dist
            adv_r = (lows[j] - entry) / sl_dist
            mfe_r = max(mfe_r, fav_r)
            mae_r = min(mae_r, adv_r)
            # Profit-Lock (moves SL to breakeven + buffer)
            if lock_trigger_r > 0 and not locked and fav_r >= lock_trigger_r:
                cur_sl = max(cur_sl, entry + lock_offset_r * sl_dist)
                locked = True
            # Adaptive Trailing Stop
            if trail_activate_r > 0 and trail_atr_mult > 0 and fav_r >= trail_activate_r:
                trail_cand = highs[j] - trail_atr_mult * bar_atr
                if trail_cand > cur_sl:
                    cur_sl = trail_cand
                    trailing = True
        else:
            if highs[j] + sp_cost >= cur_sl:
                exit_px = cur_sl + slip_cost
                outcome = "TRAIL" if trailing else ("LOCK" if locked else "SL")
                exit_idx = j
                break
            if lows[j] + sp_cost <= tp:
                exit_px = tp
                outcome = "TP"
                exit_idx = j
                mfe_r = max(mfe_r, (entry - tp) / sl_dist)
                break
            fav_r = (entry - (lows[j] + sp_cost)) / sl_dist
            adv_r = (entry - (highs[j] + sp_cost)) / sl_dist
            mfe_r = max(mfe_r, fav_r)
            mae_r = min(mae_r, adv_r)
            if lock_trigger_r > 0 and not locked and fav_r >= lock_trigger_r:
                cur_sl = min(cur_sl, entry - lock_offset_r * sl_dist)
                locked = True
            if trail_activate_r > 0 and trail_atr_mult > 0 and fav_r >= trail_activate_r:
                trail_cand = (lows[j] + sp_cost) + trail_atr_mult * bar_atr
                if trail_cand < cur_sl:
                    cur_sl = trail_cand
                    trailing = True

    net_r = ((exit_px - entry) / sl_dist) if side == "BUY" else ((entry - exit_px) / sl_dist)
    return {
        "valid": True,
        "netR": round(float(net_r), 4),
        "mfeR": round(float(mfe_r), 4),
        "maeR": round(float(mae_r), 4),
        "exitIdx": int(exit_idx),
        "outcome": outcome,
    }


def build_base_rules_library() -> list[dict[str, Any]]:
    """Return the starting Almazov book rules library with schematic metadata."""
    return [
        {
            "id": "almazov-origin-236",
            "source": "book",
            "title": "الموجة التأسيسية وإلغاء 23.6%",
            "category": "البنية الأساسية",
            "description": "بداية كل دورة سعرية بموجة تأسيسية واضحة (Origin). أي تصحيح يعود لكسر قاعدة الموجة أو مستوى 23.6% فيبوناتشي يلغي الإشارة فوراً.",
            "diagramType": "origin_236",
            "status": "active",
            "statsText": "قاعدة كتاب ألمازوف (الفصل 7)",
            "params": {"min_origin_atr": 1.6, "fib_inval_level": 0.236},
        },
        {
            "id": "almazov-trident-ab",
            "source": "book",
            "title": "الترايدنت وزاوية ميل ألفا/بيتا",
            "category": "فلترة القوة",
            "description": "الموجة الانتقالية Trident تحدد قوة الاتجاه: كلما ارتفعت بيتا عن ألفا بزاوية حادة كانت موجة الاندفاع أقوى. الميل الأفقي يعني سوقاً عرضياً يُتجنب.",
            "diagramType": "trident_slope",
            "status": "active",
            "statsText": "قاعدة كتاب ألمازوف (الفصل 7)",
            "params": {"min_ab_slope": 0.05},
        },
        {
            "id": "almazov-impulse-1618",
            "source": "book",
            "title": "دخول موجة الاندفاع وهدف 161.8%",
            "category": "الدخول والهدف",
            "description": "الدخول يكون فقط عند اختراق قمة الترايدنت (في الشراء) أو كسر قاعها (في البيع)، بهدف امتداد 161.8% إلى 176.4% فيبوناتشي من حجم الموجة التأسيسية.",
            "diagramType": "impulse_1618",
            "status": "active",
            "statsText": "قاعدة كتاب ألمازوف (الفصول 5 و7)",
            "params": {"tp_fib_ext": 1.618, "sl_mode": "beta"},
        },
        {
            "id": "almazov-spark-div",
            "source": "book",
            "title": "درع الشرارة (Spark) ودايفرجنس الماكد",
            "category": "تجنّب الفخاخ",
            "description": "في الموجة الأخيرة للدورة (Spark) يظهر غالباً دايفرجنس على الماكد ينذر بنهاية الاندفاع — نمنع الدخول المعاكس ونشدّد الوقف المتحرك عند ظهوره.",
            "diagramType": "spark_div",
            "status": "active",
            "statsText": "قاعدة كتاب ألمازوف (الفصل 9)",
            "params": {"avoid_spark_div": True},
        },
        {
            "id": "almazov-hurst-mtf",
            "source": "book",
            "title": "تعدد المقاييس ومؤشر هيرست",
            "category": "نظام السوق",
            "description": "قراءة اتجاه الفريم الأكبر (H1/H4) مع مقياس هيرست لتمييز السوق الاتجاهي عن التذبذب العشوائي قبل قبول أي صفقة.",
            "diagramType": "hurst_mtf",
            "status": "active",
            "statsText": "قاعدة كتاب ألمازوف (الفصلان 6 و7)",
            "params": {"min_hurst": 0.46},
        },
    ]

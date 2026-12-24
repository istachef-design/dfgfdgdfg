"""Strictly causal 28-feature Multi-Timeframe (MTF) engine mirrored from the XAUUSD AI studio.

Zero look-ahead leakage: every feature at index i uses strictly bars [0..i].
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

WARMUP_BARS = 380

FEATURE_NAMES: list[str] = [
    "hour_sin",
    "hour_cos",
    "is_london",
    "is_overlap",
    "atr_ratio",
    "dist_ema20",
    "dist_ema50",
    "ema_spread",
    "ema20_slope",
    "efficiency_20",
    "rsi_14",
    "mom_3",
    "mom_12",
    "pos_range_20",
    "body_ratio",
    "sweep_reject",
    "mtf_h1_dist",
    "mtf_h1_slope",
    "mtf_h4_dist",
    "mtf_align",
    "dist_prev_day_high",
    "dist_prev_day_low",
    "pos_in_prev_day",
    "asian_sweep",
    "vol_rel_20",
    "atr_slope_12",
    "pos_in_range60",
    "spread_to_atr",
]


def get_mtf_periods(timeframe_minutes: int) -> tuple[int, int, int]:
    tf = max(1, int(timeframe_minutes))
    p_h1 = max(20, round((20 * 60) / tf))
    p_h4 = max(40, round((20 * 240) / tf))
    h1_lag = max(3, round(60 / tf))
    return p_h1, p_h4, h1_lag


def _ema(arr: np.ndarray, period: int) -> np.ndarray:
    alpha = 2.0 / (period + 1.0)
    out = np.empty_like(arr, dtype=np.float64)
    out[0] = arr[0]
    one_minus = 1.0 - alpha
    for i in range(1, len(arr)):
        out[i] = arr[i] * alpha + out[i - 1] * one_minus
    return out


def build_feature_matrix(
    df: pd.DataFrame,
    timeframe_minutes: int = 5,
    point_size: float = 0.01,
    fallback_spread_pts: int = 20,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute (X[n, 28], atr14[n]) strictly causally."""
    n = len(df)
    if n < 65:
        raise ValueError("Need at least 65 bars to compute causal features.")

    opens = df["open"].to_numpy(dtype=np.float64)
    highs = df["high"].to_numpy(dtype=np.float64)
    lows = df["low"].to_numpy(dtype=np.float64)
    closes = df["close"].to_numpy(dtype=np.float64)
    vols = np.maximum(0.0, df["tick_vol"].to_numpy(dtype=np.float64))
    spreads = df["spread_pts"].to_numpy(dtype=np.float64)
    hours = df["hour"].to_numpy(dtype=np.int32)
    dates = df["date_str"].to_numpy()

    eff_spreads = np.where(spreads > 0, spreads, float(fallback_spread_pts))

    prev_close = np.empty(n, dtype=np.float64)
    prev_close[0] = opens[0]
    prev_close[1:] = closes[:-1]

    tr = np.maximum(
        highs - lows,
        np.maximum(np.abs(highs - prev_close), np.abs(lows - prev_close)),
    )

    atr14 = np.empty(n, dtype=np.float64)
    atr100 = np.empty(n, dtype=np.float64)
    atr14[0] = max(tr[0], 1e-6)
    atr100[0] = atr14[0]

    avg_gain = np.zeros(n, dtype=np.float64)
    avg_loss = np.zeros(n, dtype=np.float64)
    deltas = closes - prev_close
    gains = np.where(deltas > 0, deltas, 0.0)
    losses = np.where(deltas < 0, -deltas, 0.0)

    for i in range(1, n):
        atr14[i] = (atr14[i - 1] * 13.0 + tr[i]) / 14.0
        atr100[i] = (atr100[i - 1] * 99.0 + tr[i]) / 100.0
        avg_gain[i] = (avg_gain[i - 1] * 13.0 + gains[i]) / 14.0
        avg_loss[i] = (avg_loss[i - 1] * 13.0 + losses[i]) / 14.0

    eps = np.maximum(atr14, 1e-6)
    p_h1, p_h4, h1_lag = get_mtf_periods(timeframe_minutes)

    ema20 = _ema(closes, 20)
    ema50 = _ema(closes, 50)
    ema_h1 = _ema(closes, p_h1)
    ema_h4 = _ema(closes, p_h4)

    # Strictly causal previous day high/low & intraday Asian range (00:00..06:59)
    prev_day_high = np.empty(n, dtype=np.float64)
    prev_day_low = np.empty(n, dtype=np.float64)
    asian_sweep = np.zeros(n, dtype=np.float64)

    cur_day = dates[0]
    cd_high = highs[0]
    cd_low = lows[0]
    pd_high = highs[0]
    pd_low = lows[0]
    asia_high = -1e18
    asia_low = 1e18
    has_asia = False

    for i in range(n):
        d = dates[i]
        h = int(hours[i])
        if d != cur_day:
            pd_high = cd_high
            pd_low = cd_low
            cur_day = d
            cd_high = highs[i]
            cd_low = lows[i]
            asia_high = -1e18
            asia_low = 1e18
            has_asia = False
        else:
            if highs[i] > cd_high:
                cd_high = highs[i]
            if lows[i] < cd_low:
                cd_low = lows[i]

        prev_day_high[i] = pd_high
        prev_day_low[i] = pd_low

        if 0 <= h < 7:
            if highs[i] > asia_high:
                asia_high = highs[i]
            if lows[i] < asia_low:
                asia_low = lows[i]
            has_asia = True
        elif h >= 7 and has_asia and asia_high > asia_low:
            if lows[i] < asia_low and closes[i] > asia_low:
                asian_sweep[i] = 1.0
            elif highs[i] > asia_high and closes[i] < asia_high:
                asian_sweep[i] = -1.0
            elif closes[i] > asia_high:
                asian_sweep[i] = min(0.8, max(0.1, (closes[i] - asia_high) / (eps[i] * 4.0)))
            elif closes[i] < asia_low:
                asian_sweep[i] = -min(0.8, max(0.1, (asia_low - closes[i]) / (eps[i] * 4.0)))

    # Rolling windows strictly excluding current bar where specified
    s_high = pd.Series(highs)
    s_low = pd.Series(lows)
    s_close = pd.Series(closes)
    s_vol = pd.Series(vols)

    prev_high_20 = s_high.shift(1).rolling(20, min_periods=1).max().to_numpy()
    prev_low_20 = s_low.shift(1).rolling(20, min_periods=1).min().to_numpy()
    prev_high_60 = s_high.shift(1).rolling(60, min_periods=1).max().to_numpy()
    prev_low_60 = s_low.shift(1).rolling(60, min_periods=1).min().to_numpy()
    avg_vol_20 = np.maximum(s_vol.rolling(20, min_periods=1).mean().to_numpy(), 1.0)

    abs_diff = pd.Series(np.abs(closes - prev_close))
    sum_abs_20 = np.maximum(abs_diff.rolling(20, min_periods=1).sum().to_numpy(), 1e-6)
    close_shift_20 = s_close.shift(20).to_numpy(dtype=np.float64, copy=True)
    # The first 20 rows have no 20-bar history; seed from the first observed close.
    # Back-filling here would copy a future close into earlier feature rows.
    close_shift_20[:20] = closes[0]
    er_20 = np.clip(np.abs(closes - close_shift_20) / sum_abs_20, 0.0, 1.0)

    rs = np.where(avg_loss <= 1e-9, 100.0, avg_gain / np.maximum(avg_loss, 1e-12))
    rsi = np.where(avg_loss <= 1e-9, 100.0, 100.0 - 100.0 / (1.0 + rs))

    bar_range = np.maximum(highs - lows, 1e-6)
    upper_wick = highs - np.maximum(opens, closes)
    lower_wick = np.minimum(opens, closes) - lows
    sweep_reject = np.clip(((lower_wick - upper_wick) / bar_range) * 0.5, -0.5, 0.5)
    sweep_reject = np.where((lows < prev_low_20) & (closes > prev_low_20), 1.0, sweep_reject)
    sweep_reject = np.where((highs > prev_high_20) & (closes < prev_high_20), -1.0, sweep_reject)

    angles = (2.0 * math.pi * hours.astype(np.float64)) / 24.0
    ema20_lag5 = np.roll(ema20, 5)
    ema20_lag5[:5] = ema20[0]
    ema_h1_lag = np.roll(ema_h1, h1_lag)
    ema_h1_lag[:h1_lag] = ema_h1[0]
    close_lag3 = np.roll(closes, 3)
    close_lag3[:3] = closes[0]
    close_lag12 = np.roll(closes, 12)
    close_lag12[:12] = closes[0]
    atr_lag12 = np.maximum(np.roll(atr14, 12), 1e-6)
    atr_lag12[:12] = eps[0]

    span_20 = np.maximum(prev_high_20 - prev_low_20, eps * 0.2)
    span_60 = np.maximum(prev_high_60 - prev_low_60, eps * 0.5)
    pd_span = np.maximum(prev_day_high - prev_day_low, eps)

    X = np.empty((n, len(FEATURE_NAMES)), dtype=np.float32)
    X[:, 0] = np.sin(angles)
    X[:, 1] = np.cos(angles)
    X[:, 2] = ((hours >= 7) & (hours < 16)).astype(np.float32)
    X[:, 3] = ((hours >= 12) & (hours < 16)).astype(np.float32)
    X[:, 4] = np.clip(atr14 / np.maximum(atr100, 1e-6), 0.25, 4.0)
    X[:, 5] = np.clip((closes - ema20) / eps, -6.0, 6.0)
    X[:, 6] = np.clip((closes - ema50) / eps, -8.0, 8.0)
    X[:, 7] = np.clip((ema20 - ema50) / eps, -6.0, 6.0)
    X[:, 8] = np.clip((ema20 - ema20_lag5) / eps, -5.0, 5.0)
    X[:, 9] = er_20
    X[:, 10] = np.clip((rsi - 50.0) / 50.0, -1.0, 1.0)
    X[:, 11] = np.clip((closes - close_lag3) / eps, -5.0, 5.0)
    X[:, 12] = np.clip((closes - close_lag12) / eps, -8.0, 8.0)
    X[:, 13] = np.clip((closes - prev_low_20) / span_20 - 0.5, -1.5, 1.5)
    X[:, 14] = np.clip((closes - opens) / bar_range, -1.0, 1.0)
    X[:, 15] = sweep_reject
    X[:, 16] = np.clip((closes - ema_h1) / eps, -12.0, 12.0)
    X[:, 17] = np.clip((ema_h1 - ema_h1_lag) / eps, -6.0, 6.0)
    X[:, 18] = np.clip((closes - ema_h4) / eps, -20.0, 20.0)
    X[:, 19] = np.tanh((ema_h1 - ema_h4) / (eps * 3.0))
    X[:, 20] = np.clip((closes - prev_day_high) / eps, -20.0, 20.0)
    X[:, 21] = np.clip((closes - prev_day_low) / eps, -20.0, 20.0)
    X[:, 22] = np.clip((closes - prev_day_low) / pd_span - 0.5, -1.5, 2.0)
    X[:, 23] = asian_sweep
    X[:, 24] = np.clip(vols / avg_vol_20, 0.1, 4.0)
    X[:, 25] = np.clip((atr14 - atr_lag12) / atr_lag12, -0.8, 1.5)
    X[:, 26] = np.clip((closes - prev_low_60) / span_60 - 0.5, -1.5, 1.5)
    X[:, 27] = np.clip((eff_spreads * point_size) / eps, 0.0, 1.5)

    np.nan_to_num(X, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    return X, atr14

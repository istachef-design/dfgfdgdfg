"""Self-Evolving Alexey Almazov (Model 1.9) Strategy Trainer v5.0.

Key Principles:
- NO blind random-candle thresholds ("Top 1%" removed completely!).
- Starts from the authentic Almazov Fractal Theory book rules:
  Origin -> 23.6% invalidation -> Trident alpha/beta slope -> Impulse breakout -> 161.8% TP
  + Hurst regime + Bollinger squeeze + MACD Spark divergence + H1/H4 multi-scale alignment.
- Evolves rule variants chronologically (Train -> Independent Validation -> Unseen OOS Test
  + 3-fold Walk-Forward), keeping ONLY changes that genuinely improve out-of-sample risk-adjusted return.
- Trains a compact LightGBM Quality Judge STRICTLY on confirmed Almazov setups (optional veto!).
- Learns intelligent Profit-Lock & Adaptive Trailing Stop parameters from real MFE/MAE excursions.
- Generates plain-Arabic evolution explanations & schematic diffs (`changes`) for every new version.
"""

from __future__ import annotations

import copy
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from brain.almazov import (
    ALMAZOV_FEATURE_NAMES,
    DEFAULT_RULE_GENOME,
    compute_indicators,
    scan_almazov_setups,
    simulate_setup_outcome,
)
from brain.risk import learn_profit_lock_and_trail

ProgressCallback = Callable[[int, str, str], None]

PARAM_LABELS_AR: dict[str, str] = {
    "pivot_k": "حساسية القمم والقيعان الفركتالية",
    "min_origin_atr": "الحد الأدنى لقوة الموجة التأسيسية (ATR)",
    "fib_inval_level": "مستوى إلغاء فيبوناتشي للموجة التأسيسية",
    "min_ab_slope": "زاوية ميل الترايدنت الدنيا (ألفا ← بيتا)",
    "tp_fib_ext": "هدف امتداد فيبوناتشي",
    "sl_mode": "مكان وقف الخسارة البنيوي",
    "min_rr": "الحد الأدنى لنسبة العائد للمخاطرة",
    "require_htf_align": "اشتراط توافق الفريم الأكبر (H1/H4)",
    "avoid_spark_div": "تفعيل درع دايفرجنس الماكد (Spark)",
    "min_hurst": "الحد الأدنى لمؤشر هيرست (قوة الاتجاه)",
    "session_filter": "نطاق ساعات التداول",
    "direction_filter": "الاتجاهات المسموحة",
    "quality_min_score": "درجة جودة النموذج الفلترية (LightGBM)",
}

SESS_AR = {
    "london_ny": "لندن + نيويورك (07–21)",
    "london_core": "قلب الجلسة (08–17)",
    "london_late_overlap": "التداخل القوي (10–16)",
    "overlap_only": "ذروة التداخل فقط (12–16)",
    "all": "كل الساعات",
}
DIR_AR = {"both": "شراء وبيع", "buy_only": "شراء فقط", "sell_only": "بيع فقط"}
SL_AR = {"beta": "خلف النقطة بيتا", "origin_mid": "منتصف الموجة التأسيسية"}


def _fmt_val(k: str, v: Any) -> str:
    if k == "session_filter":
        return SESS_AR.get(str(v), str(v))
    if k == "direction_filter":
        return DIR_AR.get(str(v), str(v))
    if k == "sl_mode":
        return SL_AR.get(str(v), str(v))
    if isinstance(v, bool):
        return "مفعّل" if v else "غير مفعّل"
    if isinstance(v, float):
        return f"{v:.3f}".rstrip("0").rstrip(".")
    return str(v)


def _compute_metrics(outcomes: list[dict[str, Any]]) -> dict[str, Any]:
    valid = [o for o in outcomes if o.get("valid")]
    if not valid:
        return {
            "trades": 0,
            "wins": 0,
            "losses": 0,
            "winRatePct": 0.0,
            "netR": 0.0,
            "profitFactor": 0.0,
            "maxDrawdownR": 0.0,
            "avgWinR": 0.0,
            "avgLossR": 0.0,
        }
    rs = np.array([float(o["netR"]) for o in valid], dtype=np.float64)
    wins = rs[rs > 0]
    losses = rs[rs <= 0]
    gw = float(wins.sum()) if len(wins) else 0.0
    gl = float(abs(losses.sum())) if len(losses) else 0.0
    pf = (gw / gl) if gl > 1e-6 else (9.99 if gw > 0 else 0.0)
    eq = np.cumsum(rs)
    peak = np.maximum.accumulate(np.insert(eq, 0, 0.0))[1:]
    dd = float(np.max(peak - eq)) if len(eq) else 0.0
    return {
        "trades": int(len(rs)),
        "wins": int(len(wins)),
        "losses": int(len(losses)),
        "winRatePct": round(float(len(wins) / len(rs) * 100.0), 2),
        "netR": round(float(rs.sum()), 2),
        "profitFactor": round(min(9.99, pf), 2),
        "maxDrawdownR": round(dd, 2),
        "avgWinR": round(float(wins.mean()), 2) if len(wins) else 0.0,
        "avgLossR": round(float(losses.mean()), 2) if len(losses) else 0.0,
    }


def _score_metrics(m: dict[str, Any], min_trades: int = 20) -> float:
    """Balanced robustness score rewarding positive R, PF, and low drawdown with enough trades."""
    tr = int(m.get("trades", 0))
    if tr < min_trades:
        return -999.0 + tr
    net_r = float(m.get("netR", 0.0))
    pf = min(3.0, float(m.get("profitFactor", 0.0)))
    dd = max(1.0, float(m.get("maxDrawdownR", 1.0)))
    return net_r + (pf - 1.0) * 18.0 - dd * 0.35


def _validate_training_frame(df: pd.DataFrame) -> None:
    """Fail closed on malformed or non-chronological OHLC data before any model fitting."""
    required = {"ts_sec", "date_str", "open", "high", "low", "close"}
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(f"بيانات التدريب تفتقد الحقول الأساسية: {', '.join(missing)}")

    ts = pd.to_numeric(df["ts_sec"], errors="coerce").to_numpy(dtype=np.float64)
    if not np.isfinite(ts).all() or np.any(np.diff(ts) <= 0):
        raise ValueError("ترتيب بيانات التدريب غير صالح: يجب أن تكون الطوابع الزمنية فريدة ومتزايدة.")

    prices = df[["open", "high", "low", "close"]].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    if not np.isfinite(prices).all() or np.any(prices <= 0):
        raise ValueError("بيانات OHLC تحتوي على أسعار غير صالحة أو غير منتهية.")
    opn, high, low, close = prices.T
    if np.any(high < np.maximum.reduce([opn, low, close])) or np.any(low > np.minimum.reduce([opn, high, close])):
        raise ValueError("بيانات OHLC غير متسقة: تحقق من أن High أعلى سعر وLow أدنى سعر لكل شمعة.")


def _generate_candidate_genomes(base: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    """Generate clean, meaningful Almazov rule mutations to test against the baseline."""
    cands: list[tuple[str, dict[str, Any]]] = [("القاعدة الأساسية كما هي", copy.deepcopy(base))]
    tweaks: list[tuple[str, dict[str, Any]]] = [
        ("تشديد زاوية ميل ألفا/بيتا (+0.12)", {"min_ab_slope": 0.12}),
        ("زاوية ميل قوية جداً (+0.22)", {"min_ab_slope": 0.22}),
        ("اشتراط توافق الفريم الأكبر H1/H4", {"require_htf_align": True}),
        ("فلتر هيرست الاتجاهي (≥ 0.51)", {"min_hurst": 0.51}),
        ("حصر قلب الجلسة (08–17)", {"session_filter": "london_core"}),
        ("حصر التداخل القوي (10–16)", {"session_filter": "london_late_overlap"}),
        ("هدف فيبوناتشي 176.4%", {"tp_fib_ext": 1.764}),
        ("توسيع الموجة التأسيسية (≥ 2.2 ATR)", {"min_origin_atr": 2.2}),
        ("تصفية الشراء فقط مع اتجاه الذهب", {"direction_filter": "buy_only"}),
        ("هيكل فركتالي أعمق (pivot k=4)", {"pivot_k": 4}),
        ("دمج ميل +0.12 + توافق H1/H4", {"min_ab_slope": 0.12, "require_htf_align": True}),
        ("دمج ميل +0.10 + التداخل 10–16 + هيرست 0.50", {"min_ab_slope": 0.10, "session_filter": "london_late_overlap", "min_hurst": 0.50}),
        ("دمج توافق H1/H4 + 176.4% + درع Spark", {"require_htf_align": True, "tp_fib_ext": 1.764, "avoid_spark_div": True}),
        ("دمج قلب الجلسة + توافق H1/H4 + ميل +0.08", {"session_filter": "london_core", "require_htf_align": True, "min_ab_slope": 0.08}),
        ("دمج شراء فقط + توافق H1/H4 + ميل +0.10", {"direction_filter": "buy_only", "require_htf_align": True, "min_ab_slope": 0.10}),
        ("دمج وقف أضيق + pivot k=4 + 161.8%", {"pivot_k": 4, "sl_mode": "beta", "min_ab_slope": 0.08, "min_rr": 1.6}),
    ]
    for label, patch in tweaks:
        g = copy.deepcopy(base)
        g.update(patch)
        cands.append((label, g))
    return cands


def _describe_diff(old_g: dict[str, Any], new_g: dict[str, Any]) -> list[dict[str, Any]]:
    changes: list[dict[str, Any]] = []
    for k, label in PARAM_LABELS_AR.items():
        if old_g.get(k) != new_g.get(k):
            changes.append(
                {
                    "key": k,
                    "labelAr": label,
                    "before": _fmt_val(k, old_g.get(k)),
                    "after": _fmt_val(k, new_g.get(k)),
                }
            )
    return changes


def _fit_setup_quality_model(
    setups: list[dict[str, Any]],
    outcomes: list[dict[str, Any]],
    val_mask: np.ndarray,
    train_mask: np.ndarray,
) -> tuple[lgb.LGBMClassifier | None, list[dict[str, Any]]]:
    """Train a compact LightGBM quality judge strictly on confirmed Almazov setups."""
    if int(train_mask.sum()) < 60:
        return None, []

    X = np.array([s["features"] for s in setups], dtype=np.float32)
    y = np.array([1 if float(o["netR"]) > 0 else 0 for o in outcomes], dtype=np.int32)
    X_tr, y_tr = X[train_mask], y[train_mask]
    if len(np.unique(y_tr)) < 2:
        return None, []

    clf = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=120,
        max_depth=3,
        num_leaves=6,
        learning_rate=0.04,
        min_child_samples=max(12, min(40, int(len(X_tr) * 0.08))),
        reg_lambda=18.0,
        subsample=0.85,
        colsample_bytree=0.85,
        random_state=42,
        n_jobs=1,
        verbose=-1,
    )
    if int(val_mask.sum()) >= 20 and len(np.unique(y[val_mask])) >= 2:
        clf.fit(
            X_tr, y_tr,
            eval_set=[(X[val_mask], y[val_mask])],
            callbacks=[lgb.early_stopping(stopping_rounds=20, verbose=False)],
        )
    else:
        clf.fit(X_tr, y_tr)

    imps = clf.booster_.feature_importance(importance_type="gain")
    feat_list = sorted(
        [{"name": ALMAZOV_FEATURE_NAMES[i], "total": round(float(imps[i]), 3)} for i in range(len(ALMAZOV_FEATURE_NAMES))],
        key=lambda x: x["total"],
        reverse=True,
    )[:10]
    return clf, feat_list


def _market_regime_at(ind: dict[str, np.ndarray], idx: int) -> str:
    """Classify a bar using only indicator values available at that bar."""
    atr_ratio = float(ind["atr_ratio"][idx])
    hurst = float(ind["hurst"][idx])
    h1 = float(ind["h1_slope"][idx])
    h4 = float(ind["h4_slope"][idx])
    if atr_ratio >= 1.85:
        return "high_volatility"
    if hurst <= 0.46 and abs(h1) < 0.12 and abs(h4) < 0.12:
        return "range"
    if h1 > 0.04 and h4 > 0.015 and hurst >= 0.50:
        return "trend_up"
    if h1 < -0.04 and h4 < -0.015 and hurst >= 0.50:
        return "trend_down"
    return "mixed"


def train_evolving_almazov(
    bars: list[dict[str, Any]],
    cfg: dict[str, Any],
    models_root: Path,
    base_genome: dict[str, Any] | None = None,
    current_champion_summary: dict[str, Any] | None = None,
    on_progress: ProgressCallback | None = None,
) -> tuple[str, Path, dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Run one complete self-evolving Almazov training cycle.

    Returns:
        version_id, artifact_dir, summary, delta, evolution_record
    """
    def _emit(pct: int, title: str, detail: str = "") -> None:
        if on_progress is not None:
            try:
                on_progress(pct, title, detail)
            except Exception:
                pass

    if len(bars) < 2500:
        raise ValueError(f"عدد الشموع غير كافٍ ({len(bars):,}). مطلوب 2,500 شمعة على الأقل.")

    df = pd.DataFrame(bars)
    _validate_training_frame(df)
    n = len(df)
    tf_min = 5  # Training protocol is fixed to the live XAUUSD M5 execution timeframe.
    point_size = 0.01 if float(df["close"].median()) > 50 else 0.0001
    fallback_sp = float(cfg.get("fallback_spread_pts", 20))
    max_sp = float(cfg.get("max_spread_pts", 60))
    max_sp_sl = float(cfg.get("max_spread_to_sl_pct", 12.0))
    slip_pts = float(cfg.get("slippage_pts", 4))

    _emit(8, "قراءة الشموع وبناء مؤشرات ألمازوف", f"تحليل {n:,} شمعة ({df['date_str'].iloc[0]} ← {df['date_str'].iloc[-1]}).")
    ind = compute_indicators(df, tf_min=tf_min)

    parent_genome = copy.deepcopy(base_genome or DEFAULT_RULE_GENOME)
    parent_id = current_champion_summary.get("versionId") if current_champion_summary else "almazov-book-base"

    # Chronological 3-way split: 55% Train | 20% Validation | 25% Unseen OOS Test
    train_end = int(n * 0.55)
    val_end = int(n * 0.75)

    _emit(20, "استكشاف تطويرات قواعد ألمازوف", "اختبار 17 تركيبة مطوّرة على بيانات التدريب والتحقق المستقل...")
    candidates = _generate_candidate_genomes(parent_genome)

    # Cache scans by pivot_k so evolution finishes fast even on 500K bars!
    scored: list[dict[str, Any]] = []
    base_val_metrics = None

    for ci, (label, cand_g) in enumerate(candidates):
        max_h = int(cand_g.get("max_hold_bars", 72))
        setups = scan_almazov_setups(
            ind, cand_g, point_size=point_size,
            fallback_spread_pts=fallback_sp, max_spread_pts=max_sp, max_spread_to_sl_pct=max_sp_sl,
        )
        # Keep only setups inside Train+Val when choosing genome (NEVER peek at OOS Test!)
        # Purge each split boundary by the maximum holding horizon so a trade outcome
        # cannot consume candles from the next partition.
        tv_setups = [s for s in setups if s["barIdx"] < val_end - max_h]
        tv_out = [simulate_setup_outcome(s, ind, point_size=point_size, slip_pts=slip_pts, max_hold=max_h) for s in tv_setups]
        val_out = [o for s, o in zip(tv_setups, tv_out) if train_end <= s["barIdx"] < val_end - max_h]
        tr_out = [o for s, o in zip(tv_setups, tv_out) if s["barIdx"] < train_end - max_h]
        val_m = _compute_metrics(val_out)
        tr_m = _compute_metrics(tr_out)
        if ci == 0:
            base_val_metrics = val_m
        # Combined robustness score (weights unseen validation heavier than training!)
        sc = _score_metrics(val_m, min_trades=12) * 0.70 + _score_metrics(tr_m, min_trades=25) * 0.30
        scored.append({"label": label, "genome": cand_g, "valMetrics": val_m, "trMetrics": tr_m, "score": sc})

    scored.sort(key=lambda x: x["score"], reverse=True)
    winner = scored[0]
    best_genome = copy.deepcopy(winner["genome"])
    best_label = winner["label"]
    max_hold = int(best_genome.get("max_hold_bars", 72))

    _emit(
        48,
        f"أفضل قاعدة مطوّرة: {best_label}",
        f"تحقق مستقل: {winner['valMetrics']['trades']} صفقة | صافي {winner['valMetrics']['netR']:+.2f}R | PF {winner['valMetrics']['profitFactor']}.",
    )

    # Full scan of winning genome
    all_setups = scan_almazov_setups(
        ind, best_genome, point_size=point_size,
        fallback_spread_pts=fallback_sp, max_spread_pts=max_sp, max_spread_to_sl_pct=max_sp_sl,
    )
    raw_outcomes = [simulate_setup_outcome(s, ind, point_size=point_size, slip_pts=slip_pts, max_hold=max_hold) for s in all_setups]

    # Learn smart Profit-Lock & Adaptive Trailing Stop strictly on Train+Val excursions
    tv_outcomes = [o for s, o in zip(all_setups, raw_outcomes) if s["barIdx"] < val_end - max_hold]
    trail_plan = learn_profit_lock_and_trail(tv_outcomes)

    _emit(
        60,
        "تعلّم حجز الأرباح والوقف المتحرك الذكي",
        f"حجز الربح عند +{trail_plan['lockTriggerR']}R | تفعيل التتبع عند +{trail_plan['trailActivateR']}R ({trail_plan['trailAtrMult']} ATR).",
    )

    # Re-simulate with learned Profit-Lock & Trailing Stop
    managed_outcomes = [
        simulate_setup_outcome(
            s, ind, point_size=point_size, slip_pts=slip_pts, max_hold=max_hold,
            lock_trigger_r=trail_plan["lockTriggerR"],
            lock_offset_r=trail_plan["lockOffsetR"],
            trail_activate_r=trail_plan["trailActivateR"],
            trail_atr_mult=trail_plan["trailAtrMult"],
        )
        for s in all_setups
    ]

    # Train compact LightGBM Quality Judge strictly on confirmed Almazov setups (Train + Val!)
    idx_bars = np.array([s["barIdx"] for s in all_setups], dtype=np.int64)
    tr_mask = idx_bars < train_end - max_hold
    val_mask = (idx_bars >= train_end) & (idx_bars < val_end - max_hold)
    # Discard right-edge setups whose full holding horizon is not observable yet.
    oos_mask = (idx_bars >= val_end) & (idx_bars < n - max_hold)

    quality_clf, top_features = _fit_setup_quality_model(all_setups, managed_outcomes, val_mask, tr_mask)
    best_q_min = 0.0
    if quality_clf is not None and int(val_mask.sum()) >= 25:
        X_all = np.array([s["features"] for s in all_setups], dtype=np.float32)
        q_probs = quality_clf.predict_proba(X_all)[:, 1]
        base_v_sc = _score_metrics(_compute_metrics([o for o, m in zip(managed_outcomes, val_mask) if m]), min_trades=10)
        for cand_q in (0.32, 0.38, 0.44):
            q_out = [o for o, m, qp in zip(managed_outcomes, val_mask, q_probs) if m and qp >= cand_q]
            q_sc = _score_metrics(_compute_metrics(q_out), min_trades=10)
            if q_sc > base_v_sc + 2.0:
                base_v_sc = q_sc
                best_q_min = cand_q
    best_genome["quality_min_score"] = best_q_min

    # Final unseen OOS evaluation (never touched during evolution!)
    if quality_clf is not None and best_q_min > 0:
        X_all = np.array([s["features"] for s in all_setups], dtype=np.float32)
        q_probs_all = quality_clf.predict_proba(X_all)[:, 1]
        oos_indices = [i for i, (m, qp) in enumerate(zip(oos_mask, q_probs_all)) if m and qp >= best_q_min]
        train_out = [o for o, m, qp in zip(managed_outcomes, tr_mask, q_probs_all) if m and qp >= best_q_min]
    else:
        q_probs_all = None
        oos_indices = [i for i, m in enumerate(oos_mask) if m]
        train_out = [o for o, m in zip(managed_outcomes, tr_mask) if m]

    oos_out = [managed_outcomes[i] for i in oos_indices]
    train_metrics = _compute_metrics(train_out)
    oos_metrics = _compute_metrics(oos_out)
    regime_oos_metrics: dict[str, Any] = {}
    for regime in ("trend_up", "trend_down", "range", "high_volatility", "mixed"):
        regime_out = [
            managed_outcomes[i] for i in oos_indices
            if _market_regime_at(ind, int(all_setups[i]["barIdx"])) == regime
        ]
        regime_oos_metrics[regime] = _compute_metrics(regime_out)

    # Monthly rate
    span_sec = max(1, int(df["ts_sec"].iloc[-1]) - int(df["ts_sec"].iloc[val_end]))
    test_months = max(0.1, span_sec / (30.4375 * 86400.0))
    oos_metrics["tradesPerMonth"] = round(oos_metrics["trades"] / test_months, 1)
    oos_metrics["netRPerMonth"] = round(oos_metrics["netR"] / test_months, 2)
    oos_days = max(1, int(df.iloc[val_end:]["date_str"].nunique()))
    oos_trade_days = len({
        str(df["date_str"].iloc[int(all_setups[i]["barIdx"])])
        for i in oos_indices
    })
    oos_metrics["oosTradingDays"] = oos_days
    oos_metrics["daysWithTrades"] = oos_trade_days
    oos_metrics["tradeDayCoveragePct"] = round(oos_trade_days / oos_days * 100.0, 1)

    _emit(
        76,
        "تقييم النسخة المطوّرة خارج العينة",
        f"{oos_metrics['trades']} صفقة | صافي {oos_metrics['netR']:+.2f}R | فوز {oos_metrics['winRatePct']}% | PF {oos_metrics['profitFactor']}.",
    )

    # Three disjoint stability folds inside the untouched OOS region only.
    # Purge each fold's tail by max_hold so no simulated trade crosses a fold boundary.
    wf_folds: list[dict[str, Any]] = []
    wf_green = 0
    oos_span = n - val_end
    for f in range(3):
        te_start = val_end + int(oos_span * f / 3)
        te_end = val_end + int(oos_span * (f + 1) / 3) if f < 2 else n
        safe_end = max(te_start, te_end - max_hold)
        f_out = [
            o for idx_s, o in enumerate(managed_outcomes)
            if te_start <= all_setups[idx_s]["barIdx"] < safe_end
            and (q_probs_all is None or best_q_min <= 0 or q_probs_all[idx_s] >= best_q_min)
        ]
        fm = _compute_metrics(f_out)
        if fm["netR"] > 0:
            wf_green += 1
        wf_folds.append(
            {
                "fold": f + 1,
                "range": f"{df['date_str'].iloc[te_start]} -> {df['date_str'].iloc[min(n - 1, te_end - 1)]}",
                "trades": fm["trades"],
                "winRatePct": fm["winRatePct"],
                "netR": fm["netR"],
                "profitFactor": fm["profitFactor"],
            }
        )
        _emit(
            82 + f * 5,
            f"الثبات الزمني — المرحلة {f + 1}: {fm['netR']:+.2f}R",
            f"{fm['trades']} صفقة | فوز {fm['winRatePct']}% | PF {fm['profitFactor']}.",
        )

    # Build evolution diff explanation
    changes = _describe_diff(parent_genome, best_genome)
    if changes:
        summary_ar = (
            f"طوّر الذكاء قاعدة ألمازوف عبر: {best_label} — "
            f"النتيجة خارج العينة: {oos_metrics['netR']:+.2f}R (PF {oos_metrics['profitFactor']}) "
            f"واجتاز {wf_green}/3 مراحل زمنية."
        )
    else:
        summary_ar = (
            f"أثبتت قاعدة ألمازوف الحالية تفوقها دون تعديل — "
            f"النتيجة خارج العينة: {oos_metrics['netR']:+.2f}R (PF {oos_metrics['profitFactor']})."
        )

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    version_id = f"alm-{stamp}"
    artifact_dir = models_root / "challengers" / version_id
    artifact_dir.mkdir(parents=True, exist_ok=True)

    if quality_clf is not None:
        joblib.dump(quality_clf, artifact_dir / "quality_model.joblib")

    summary: dict[str, Any] = {
        "versionId": version_id,
        "engine": "almazov_v5_evolving",
        "trainedAt": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "barsCount": int(n),
        "setupsFound": int(len(all_setups)),
        "pointSize": point_size,
        "dataRange": f"{df['date_str'].iloc[0]} -> {df['date_str'].iloc[-1]}",
        "testRange": f"{df['date_str'].iloc[val_end]} -> {df['date_str'].iloc[-1]}",
        "evaluationProtocol": {
            "selection": "chronological train/validation split with max-hold purge at boundaries",
            "oos": "final 25% holdout, not used for genome or quality-threshold selection",
            "stabilityFolds": "three disjoint chronological slices inside OOS; each fold tail purged by max_hold_bars",
        },
        "genome": best_genome,
        "evolutionLabel": best_label,
        "trailPlan": trail_plan,
        "trainMetrics": train_metrics,
        "oosMetrics": oos_metrics,
        "oosByMarketRegime": regime_oos_metrics,
        "wfFolds": wf_folds,
        "wfGreenFolds": wf_green,
        "wfTotalFolds": len(wf_folds),
        "topFeatures": top_features,
        "hasQualityModel": quality_clf is not None,
    }
    (artifact_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    delta: dict[str, Any] = {}
    if current_champion_summary and current_champion_summary.get("oosMetrics"):
        co = current_champion_summary["oosMetrics"]
        delta = {
            "deltaNetR": round(oos_metrics["netR"] - float(co.get("netR", 0.0)), 2),
            "deltaPF": round(oos_metrics["profitFactor"] - float(co.get("profitFactor", 0.0)), 2),
            "deltaDD": round(oos_metrics["maxDrawdownR"] - float(co.get("maxDrawdownR", 0.0)), 2),
            "deltaWfGreen": wf_green - int(current_champion_summary.get("wfGreenFolds", 0)),
        }

    evo_record: dict[str, Any] = {
        "id": f"evo-{stamp}",
        "versionId": version_id,
        "parentId": parent_id,
        "createdAt": summary["trainedAt"],
        "summaryAr": summary_ar,
        "changes": changes,
        "before": base_val_metrics or {},
        "after": winner["valMetrics"],
        "genome": best_genome,
    }

    _emit(100, f"اكتمل تطوير {version_id}", summary_ar)
    return version_id, artifact_dir, summary, delta, evo_record


def load_model_bundle(artifact_dir: str | Path) -> dict[str, Any] | None:
    d = Path(artifact_dir)
    sum_path = d / "summary.json"
    if not sum_path.exists():
        return None
    try:
        summary = json.loads(sum_path.read_text(encoding="utf-8"))
        q_path = d / "quality_model.joblib"
        q_model = joblib.load(q_path) if q_path.exists() else None
        return {"summary": summary, "quality_model": q_model, "dir": str(d)}
    except Exception:
        return None

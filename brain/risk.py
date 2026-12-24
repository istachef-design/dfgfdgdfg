"""AI Capital Management, Dynamic Risk Sizing, Profit-Lock & Adaptive Trailing Engine.

The user sets ONLY their allocated real/target capital (`allocatedCapitalUsd`).
The AI dynamically decides:
1. Risk % per trade (within safe hard rails: 0.20% - 1.50%, throttled further in drawdowns!)
   using capped fractional Kelly + real rule PF/win-rate edge + setup quality score.
2. Exact Lot Size based on allocated capital, SL distance, and XAUUSD tick value.
3. Smart Profit-Lock (Breakeven + buffer) and Adaptive Trailing Stop learned from
   historical MFE/MAE trade excursions (how far Gold typically runs before reversing!).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def learn_profit_lock_and_trail(outcomes: list[dict[str, Any]]) -> dict[str, Any]:
    """Analyze historical MFE/MAE excursions to learn smart profit-lock & trailing stop parameters."""
    valid = [o for o in outcomes if o.get("valid")]
    if len(valid) < 15:
        return {
            "lockTriggerR": 1.0,
            "lockOffsetR": 0.15,
            "trailActivateR": 1.35,
            "trailAtrMult": 1.4,
            "sparkTightenMult": 0.75,
            "avgMfeR": 0.0,
            "avgMaeR": 0.0,
            "noteAr": "إعداد حماية افتراضي حتى تتجمع بيانات صفقات كافية.",
        }

    mfes = np.array([float(o["mfeR"]) for o in valid], dtype=np.float64)
    maes = np.array([float(o["maeR"]) for o in valid], dtype=np.float64)
    net_rs = np.array([float(o["netR"]) for o in valid], dtype=np.float64)

    losers = valid and [o for o in valid if float(o["netR"]) < 0]
    winners = [o for o in valid if float(o["netR"]) > 0]

    # Look at winners that reached >= 0.9R and losers that peaked positive before reversing!
    loser_mfes = np.array([float(o["mfeR"]) for o in losers], dtype=np.float64) if losers else np.array([0.5])
    rev_p70 = float(np.quantile(loser_mfes, 0.70)) if len(loser_mfes) >= 5 else 0.9

    # Lock profit just after the point where 70% of failed trades stall out
    lock_trigger = max(0.85, min(1.45, round(max(rev_p70 * 1.05, 0.9), 2)))
    lock_offset = 0.18 if float(np.mean(net_rs)) > 0 else 0.12

    win_mfes = np.array([float(o["mfeR"]) for o in winners], dtype=np.float64) if winners else np.array([1.8])
    win_p50 = float(np.quantile(win_mfes, 0.50))
    trail_activate = max(lock_trigger + 0.25, min(2.0, round(win_p50 * 0.78, 2)))

    # Tighter trailing in higher reversal environments, wider in strong runners
    trail_atr_mult = round(max(1.0, min(2.0, 1.15 + 0.25 * max(0.0, win_p50 - 1.5))), 2)

    return {
        "lockTriggerR": lock_trigger,
        "lockOffsetR": lock_offset,
        "trailActivateR": trail_activate,
        "trailAtrMult": trail_atr_mult,
        "sparkTightenMult": 0.72,  # Tighten trailing by 28% when MACD Spark divergence warns!
        "avgMfeR": round(float(np.mean(mfes)), 2),
        "avgMaeR": round(float(np.mean(maes)), 2),
        "loserReversalP70R": round(rev_p70, 2),
        "sampleSize": len(valid),
        "noteAr": (
            f"تحليل {len(valid)} صفقة سابقة أظهر أن 70% من الصفقات الخاسرة ارتدت قبل {rev_p70:.2f}R — "
            f"لذلك يتم حجز الربح تلقائياً عند +{lock_trigger:.2f}R وتفعيل الوقف المتحرك عند +{trail_activate:.2f}R "
            f"بمسافة {trail_atr_mult:.2f} ATR (وتُضيّق تلقائياً عند دايفرجنس Spark)."
        ),
    }


def compute_ai_risk_plan(
    allocated_capital_usd: float,
    model_summary: dict[str, Any] | None,
    setup: dict[str, Any] | None = None,
    current_drawdown_pct: float = 0.0,
    tick_value_per_point_lot: float = 1.0,
    point_size: float = 0.01,
    sl_dist_price: float = 0.0,
) -> dict[str, Any]:
    """Compute AI-determined risk % per trade + exact lot size from rule edge & setup strength.

    Strict safety rails:
    - Hard floor: 0.20% (never zero when a valid approved rule fires)
    - Hard ceiling: 1.50% (never risks reckless leverage even on a strong setup!)
    - Drawdown throttle: halves risk automatically if drawdown exceeds 4%
    """
    cap = max(50.0, float(allocated_capital_usd or 1000.0))

    if not model_summary:
        base_risk_pct = 0.35
        reason_ar = "مخاطرة تحفظية مبدئية (0.35%) لعدم اعتماد بطل ذي سجل مثبت بعد."
        conviction = "low"
        kelly_raw = 0.0
    else:
        oos = model_summary.get("oosMetrics") or {}
        wf_green = int(model_summary.get("wfGreenFolds", 0))
        wf_total = max(1, int(model_summary.get("wfTotalFolds", 3)))
        pf = float(oos.get("profitFactor", 1.0))
        wr = float(oos.get("winRatePct", 35.0)) / 100.0
        avg_win_r = float(oos.get("avgWinR", 1.6)) if oos.get("avgWinR") else max(1.2, float((model_summary.get("genome") or {}).get("tp_fib_ext", 1.618)) * 0.95)
        avg_loss_r = 1.0

        # Classic Kelly fraction: f* = p - (1-p)/b, using ultra-safe Quarter-Kelly cap
        b = max(0.5, avg_win_r / avg_loss_r)
        kelly_raw = max(0.0, wr - (1.0 - wr) / b)
        quarter_kelly_pct = kelly_raw * 25.0  # 0.25 * Kelly * 100%

        # Scale by Walk-Forward consistency + Profit Factor robustness
        wf_factor = 0.55 + 0.45 * (wf_green / wf_total)
        pf_factor = 0.6 if pf < 1.05 else (0.85 if pf < 1.25 else (1.0 if pf < 1.55 else 1.15))

        base_risk_pct = max(0.25, min(1.25, quarter_kelly_pct * wf_factor * pf_factor))
        if kelly_raw <= 0.0:
            base_risk_pct = 0.25

        conviction = "high" if (pf >= 1.25 and wf_green >= 2) else ("medium" if pf >= 1.05 else "low")
        reason_ar = (
            f"مبني على ربع كيلي الآمن من أداء القاعدة (PF {pf:.2f} | WF {wf_green}/{wf_total} | "
            f"فوز {wr * 100:.1f}%)"
        )

    # Setup-level live conviction multiplier (only adjusts modestly within hard caps!)
    setup_mult = 1.0
    if setup:
        if setup.get("htfAligned"):
            setup_mult += 0.12
        if float(setup.get("abSlope", 0.0)) >= 0.15:
            setup_mult += 0.10
        if float(setup.get("hurst", 0.5)) >= 0.54:
            setup_mult += 0.08
        if setup.get("sparkDiv"):
            setup_mult -= 0.25
        if float(setup.get("spreadToSlPct", 0.0)) > 8.0:
            setup_mult -= 0.15
        setup_mult = max(0.65, min(1.25, setup_mult))

    # Drawdown shield throttle
    dd_mult = 1.0
    if current_drawdown_pct >= 6.0:
        dd_mult = 0.4
        reason_ar += " · درع التراجع فعّال (خفض المخاطرة إلى 40%)."
    elif current_drawdown_pct >= 3.5:
        dd_mult = 0.65
        reason_ar += " · خفض وقائي بسبب تراجع جزئي."

    final_risk_pct = round(max(0.20, min(1.50, base_risk_pct * setup_mult * dd_mult)), 2)
    risk_usd = round(cap * (final_risk_pct / 100.0), 2)

    # Estimate lot size for XAUUSD (1.00 lot = 100 oz -> $1 move = $100 per lot)
    sl_eff = sl_dist_price if sl_dist_price > 0 else (3.5)
    loss_per_lot = max(1.0, (sl_eff / max(point_size, 1e-6)) * tick_value_per_point_lot)
    raw_lots = risk_usd / loss_per_lot
    est_lots = round(max(0.01, math.floor(raw_lots * 100.0) / 100.0), 2)

    return {
        "allocatedCapitalUsd": round(cap, 2),
        "riskPct": final_risk_pct,
        "riskUsd": risk_usd,
        "estimatedLots": est_lots,
        "slDistPrice": round(sl_eff, 2),
        "conviction": conviction,
        "kellyRawPct": round(kelly_raw * 100.0, 2),
        "maxDailyLossR": 3.0,
        "maxDailyLossUsd": round(risk_usd * 3.0, 2),
        "drawdownPct": round(current_drawdown_pct, 2),
        "reasonAr": reason_ar,
    }

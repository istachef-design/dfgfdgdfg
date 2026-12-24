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
    """Calculate position risk without ever forcing a broker's minimum lot.

    A missing model, non-positive measured edge, invalid contract inputs, or a
    size below the broker-independent 0.01-lot estimate returns zero lots.
    The EA must still recalculate volume using the broker's actual tick value.
    """
    cap = float(allocated_capital_usd or 0.0)
    dd = float(current_drawdown_pct or 0.0)
    tick_value = float(tick_value_per_point_lot or 0.0)
    point = float(point_size or 0.0)
    sl_eff = float(sl_dist_price or 0.0)

    block_reason = ""
    if not math.isfinite(cap) or cap <= 0:
        block_reason = "رأس المال المخصص غير صالح."
    elif not math.isfinite(dd) or dd < 0:
        block_reason = "قيمة التراجع الحالية غير صالحة."
    elif not math.isfinite(point) or point <= 0 or not math.isfinite(tick_value) or tick_value <= 0:
        block_reason = "بيانات قيمة النقطة أو حجم العقد غير صالحة."
    elif not math.isfinite(sl_eff) or sl_eff <= 0:
        block_reason = "مسافة وقف الخسارة غير صالحة."
    elif not model_summary:
        block_reason = "لا يوجد نموذج بطل معتمد؛ التداول محظور."

    oos = (model_summary or {}).get("oosMetrics") or {}
    pf = float(oos.get("profitFactor", 0.0) or 0.0)
    net_r = float(oos.get("netR", 0.0) or 0.0)
    wr = float(oos.get("winRatePct", 0.0) or 0.0) / 100.0
    avg_win_r = float(oos.get("avgWinR", 0.0) or 0.0)
    wf_green = int((model_summary or {}).get("wfGreenFolds", 0) or 0)
    wf_total = max(1, int((model_summary or {}).get("wfTotalFolds", 3) or 3))

    if not block_reason and (pf <= 1.0 or net_r <= 0 or avg_win_r <= 0 or not 0 < wr < 1):
        block_reason = "لا توجد أفضلية إحصائية موجبة مثبتة خارج العينة."
    if not block_reason and dd >= 10.0:
        block_reason = "تم تفعيل قاطع الحماية بسبب تجاوز حد التراجع 10%."

    risk_pct = 0.0
    conviction = "blocked"
    kelly_raw = 0.0
    reason_ar = block_reason

    if not block_reason:
        b = max(0.01, avg_win_r)
        kelly_raw = max(0.0, wr - (1.0 - wr) / b)
        if kelly_raw <= 0:
            block_reason = "تقدير كيلي لا يثبت أفضلية موجبة؛ تم منع فتح الصفقة."
            reason_ar = block_reason
        else:
            quarter_kelly_pct = kelly_raw * 25.0
            wf_factor = 0.55 + 0.45 * min(1.0, max(0.0, wf_green / wf_total))
            pf_factor = 0.6 if pf < 1.05 else (0.85 if pf < 1.25 else (1.0 if pf < 1.55 else 1.10))
            base_risk_pct = min(1.25, quarter_kelly_pct * wf_factor * pf_factor)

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

            dd_mult = 1.0
            if dd >= 6.0:
                dd_mult = 0.4
                reason_ar = "درع التراجع فعّال؛ تم خفض المخاطرة إلى 40%."
            elif dd >= 3.5:
                dd_mult = 0.65
                reason_ar = "تم خفض المخاطرة وقائياً بسبب التراجع."
            else:
                reason_ar = "تم حساب المخاطرة من ربع كيلي وأداء النموذج خارج العينة."

            risk_pct = round(max(0.20, min(1.25, base_risk_pct * setup_mult * dd_mult)), 2)
            conviction = "high" if pf >= 1.25 and wf_green >= 2 else ("medium" if pf >= 1.05 else "low")

    risk_usd = round(cap * (risk_pct / 100.0), 2) if risk_pct > 0 else 0.0
    loss_per_lot = (sl_eff / point) * tick_value if point > 0 and tick_value > 0 else 0.0
    raw_lots = risk_usd / loss_per_lot if loss_per_lot > 0 else 0.0
    # Round down only. Never force 0.01 if it would exceed the risk budget.
    est_lots = math.floor(raw_lots * 100.0 + 1e-9) / 100.0 if raw_lots >= 0.01 else 0.0
    if est_lots <= 0 and not block_reason:
        block_reason = "حجم العقد الآمن أقل من الحد الأدنى؛ تم منع الصفقة بدلاً من تجاوز المخاطرة."
        reason_ar = block_reason
        risk_pct = 0.0
        risk_usd = 0.0
        conviction = "blocked"

    return {
        "allocatedCapitalUsd": round(cap, 2) if math.isfinite(cap) else 0.0,
        "riskPct": risk_pct,
        "riskUsd": risk_usd,
        "estimatedLots": round(est_lots, 2),
        "slDistPrice": round(sl_eff, 2) if math.isfinite(sl_eff) else 0.0,
        "conviction": conviction,
        "kellyRawPct": round(kelly_raw * 100.0, 2),
        "maxDailyLossR": 3.0,
        "maxDailyLossUsd": round(risk_usd * 3.0, 2),
        "drawdownPct": round(dd, 2) if math.isfinite(dd) else 0.0,
        "reasonAr": reason_ar or block_reason or "تم منع التداول لعدم اكتمال شروط المخاطرة.",
        "tradeAllowed": bool(risk_pct > 0 and est_lots > 0 and not block_reason),
        "blockReasonAr": block_reason,
    }

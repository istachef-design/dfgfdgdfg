"""Regression tests for causal features, chronological data validation and safe sizing."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from brain.features import build_feature_matrix
from brain.risk import compute_ai_risk_plan
from brain.trainer import _market_regime_at, _validate_training_frame


def _bars(n: int = 500) -> pd.DataFrame:
    ts = np.arange(n, dtype=np.int64) * 300 + 1_700_000_000
    close = 2000.0 + np.cumsum(np.sin(np.arange(n) / 11.0) * 0.08 + 0.01)
    return pd.DataFrame({
        "ts_sec": ts,
        "date_str": pd.to_datetime(ts, unit="s", utc=True).strftime("%Y.%m.%d"),
        "time_str": pd.to_datetime(ts, unit="s", utc=True).strftime("%H:%M"),
        "hour": pd.to_datetime(ts, unit="s", utc=True).hour,
        "open": close - 0.03,
        "high": close + 0.12,
        "low": close - 0.12,
        "close": close,
        "tick_vol": np.full(n, 100, dtype=np.int64),
        "spread_pts": np.full(n, 20, dtype=np.int64),
    })


class ModelIntegrityTests(unittest.TestCase):
    def test_training_frame_rejects_non_monotonic_timestamps(self) -> None:
        frame = _bars()
        frame.loc[20, "ts_sec"] = frame.loc[19, "ts_sec"]
        with self.assertRaises(ValueError):
            _validate_training_frame(frame)

    def test_training_frame_rejects_invalid_ohlc(self) -> None:
        frame = _bars()
        frame.loc[30, "high"] = frame.loc[30, "low"] - 1.0
        with self.assertRaises(ValueError):
            _validate_training_frame(frame)

    def test_causal_features_do_not_change_when_future_bars_change(self) -> None:
        original = _bars()
        changed = original.copy()
        changed.loc[300:, ["open", "high", "low", "close"]] += 250.0

        x_original, _ = build_feature_matrix(original)
        x_changed, _ = build_feature_matrix(changed)

        np.testing.assert_allclose(x_original[:300], x_changed[:300], rtol=0.0, atol=1e-6)

    def test_market_regime_classifier_identifies_trend_and_volatility(self) -> None:
        ind = {
            "atr_ratio": np.array([1.0, 2.0]),
            "hurst": np.array([0.62, 0.58]),
            "h1_slope": np.array([0.20, 0.20]),
            "h4_slope": np.array([0.08, 0.08]),
        }
        self.assertEqual(_market_regime_at(ind, 0), "trend_up")
        self.assertEqual(_market_regime_at(ind, 1), "high_volatility")

    def test_risk_plan_blocks_without_a_validated_model(self) -> None:
        plan = compute_ai_risk_plan(
            allocated_capital_usd=1000.0,
            model_summary=None,
            point_size=0.01,
            tick_value_per_point_lot=1.0,
            sl_dist_price=3.0,
        )
        self.assertFalse(plan["tradeAllowed"])
        self.assertEqual(plan["estimatedLots"], 0.0)
        self.assertEqual(plan["riskPct"], 0.0)

    def test_risk_plan_never_forces_minimum_lot(self) -> None:
        model = {
            "oosMetrics": {
                "profitFactor": 1.4,
                "netR": 12.0,
                "winRatePct": 55.0,
                "avgWinR": 1.8,
            },
            "wfGreenFolds": 3,
            "wfTotalFolds": 3,
        }
        plan = compute_ai_risk_plan(
            allocated_capital_usd=50.0,
            model_summary=model,
            point_size=0.01,
            tick_value_per_point_lot=100.0,
            sl_dist_price=20.0,
        )
        self.assertEqual(plan["estimatedLots"], 0.0)
        self.assertFalse(plan["tradeAllowed"])


if __name__ == "__main__":
    unittest.main()

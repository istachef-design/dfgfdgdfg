"""Independent Localhost AI Brain Server v5.0 (http://127.0.0.1:8765).

Major Capabilities:
- Authentic Alexey Almazov (Model 1.9) causal fractal strategy + Self-Evolving Rule Engine
  (NO blind random-candle thresholds!).
- Live Pattern Geometry drawn on real-time candlesticks for BOTH Champion & Shadow Challengers.
- Rules & Patterns Library (book rules + AI-evolved rules with schematic diffs).
- AI Capital Management: user sets allocated capital ONLY; AI computes risk %, lots,
  MFE/MAE learned Profit-Lock & Adaptive Trailing Stop (plus Spark divergence tightening).
- Daily Economic News & Official Gold Holidays shield (5-min before / 5-min after blackout).
- Automatic timestamped backups inside data/backups/ before settings edits, training & promotion.
- Sub-second live tick + OHLC candle streaming (~250ms from MT5 Bridge v5.00).
- Strict Shadow Mode first — zero real/demo execution on any unapproved model!
"""

from __future__ import annotations

import asyncio
import hmac
import json
import os
import re
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse

from brain.almazov import (
    DEFAULT_RULE_GENOME,
    build_base_rules_library,
    compute_indicators,
    scan_almazov_setups,
)
from brain.backups import create_backup, list_backups, restore_backup
from brain.db import BrainDB, utc_now_iso
from brain.news import NewsCalendarManager
from brain.notifier import Notifier
from brain.risk import compute_ai_risk_plan
from brain.trainer import load_model_bundle, train_evolving_almazov

try:
    from dotenv import load_dotenv

    load_dotenv()
except Exception:
    pass

_DEFAULT_HOME = Path(__file__).resolve().parent.parent
APP_HOME = Path(os.getenv("XAUUSD_AI_HOME", str(_DEFAULT_HOME))).resolve()
DATA_DIR = APP_HOME / "data"
DB_PATH = DATA_DIR / "xauusd_ai.db"
MODELS_ROOT = APP_HOME / "models"
LOGS_DIR = APP_HOME / "logs"
CONFIG_PATH = APP_HOME / "config.json"
STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"

for _d in (DATA_DIR, DATA_DIR / "raw_bars", DATA_DIR / "backups", MODELS_ROOT / "champion", MODELS_ROOT / "challengers", LOGS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

DEFAULT_CONFIG: dict[str, Any] = {
    "symbol": "XAUUSD",
    "timeframe": "M5",
    "timeframe_minutes": 5,
    "allocated_capital_usd": 1000.0,
    "max_daily_loss_r": 3.0,
    "slippage_pts": 4,
    "fallback_spread_pts": 20,
    "max_spread_pts": 60,
    "max_spread_to_sl_pct": 12.0,
    "news_blackout_before_min": 5,
    "news_blackout_after_min": 5,
    "session_filter": "london_ny",
    "session_open_hour": 7,
    "session_close_hour": 21,
    "pre_open_alert_minutes": 60,
    "pre_close_alert_minutes": 60,
    "utc_offset_hours": 0,
    "direction_filter": "both",
    "auto_retrain_interval_days": 7,
    "auto_backfill_target_bars": 500000,
    "shadow_min_trades_ready": 20,
    "auto_backup_keep": 10,
    "demo_only_safety": True,
    "real_trading_enabled": False,
    "sound_enabled": True,
    "wake_loop_enabled": True,
    "desktop_notif_enabled": False,
    "magic_number": 20260808,
    "host": "127.0.0.1",
    "port": 8765,
}

_MAX_LIVE_CANDLES = 240
_MAX_OPEN_POSITIONS = 50
_BACKFILL_CHUNK_SIZE = 4000
_VALID_EVENT_TYPES = {
    "trade_open", "trade_close", "shadow_open", "shadow_close", "pre_open", "pre_close",
    "eod", "risk_cap", "bars_sync", "model_challenger", "model_ready", "model_promoted",
    "model_rejected", "news_alert", "backup", "reconnect", "alert", "error", "info",
}
_VALID_SEVERITIES = {"info", "success", "warn", "danger"}


def _load_config() -> dict[str, Any]:
    cfg = dict(DEFAULT_CONFIG)
    if CONFIG_PATH.exists():
        try:
            loaded = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                cfg.update(loaded)
        except Exception:
            pass
    # This deployment is intentionally an XAUUSD M5 system; persisted legacy
    # settings must not silently switch the model or training clock to another TF.
    cfg["symbol"] = "XAUUSD"
    cfg["timeframe"] = "M5"
    cfg["timeframe_minutes"] = 5
    return cfg


def _save_config(cfg: dict[str, Any]) -> None:
    try:
        CONFIG_PATH.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass


def _safe_num(val: Any, fallback: float = 0.0) -> float:
    try:
        n = float(val)
        return n if np.isfinite(n) else fallback
    except Exception:
        return fallback


def _clamp(val: Any, lo: float, hi: float, fallback: float) -> float:
    return max(lo, min(hi, _safe_num(val, fallback)))


def _safe_str(val: Any, max_len: int = 240, fallback: str = "") -> str:
    if not isinstance(val, str):
        return fallback
    return re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", val)[:max_len].strip()


def _parse_bars_json_list(items: list[dict[str, Any]]) -> list[tuple[Any, ...]]:
    out: list[tuple[Any, ...]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        try:
            ts_sec = int(item.get("ts") or item.get("ts_sec") or 0)
            if ts_sec <= 0:
                continue
            dt = datetime.fromtimestamp(ts_sec, tz=timezone.utc)
            o = float(item["o"] if "o" in item else item["open"])
            h = float(item["h"] if "h" in item else item["high"])
            lo = float(item["l"] if "l" in item else item["low"])
            c = float(item["c"] if "c" in item else item["close"])
            if o <= 0 or h <= 0 or lo <= 0 or c <= 0 or h < lo:
                continue
            vol = int(float(item.get("v", item.get("tick_vol", 0))))
            sp = int(float(item.get("s", item.get("spread_pts", 0))))
            out.append(
                (ts_sec, dt.strftime("%Y.%m.%d"), dt.strftime("%H:%M"), int(dt.hour), o, h, lo, c, max(0, vol), max(0, sp))
            )
        except Exception:
            continue
    return out


# === Core Runtime Singletons ===
db = BrainDB(DB_PATH)
notifier = Notifier(LOGS_DIR)
news_mgr = NewsCalendarManager(DATA_DIR / "news_cache.json")
config: dict[str, Any] = _load_config()

_state_lock = threading.RLock()
_train_lock = threading.Lock()
_sse_clients: set[asyncio.Queue[str]] = set()
_event_loop: asyncio.AbstractEventLoop | None = None

_champion_bundle: dict[str, Any] | None = None
_champion_version_id: str | None = None
_shadow_bundles: dict[str, dict[str, Any]] = {}

_telemetry: dict[str, Any] | None = None
_open_positions: list[dict[str, Any]] = []
_live_candles: list[dict[str, Any]] = []
_live_patterns: dict[str, Any] = {"champion": None, "shadow": {}}
_training_status: dict[str, Any] = {
    "isTraining": False,
    "progressPct": 0,
    "progressLabel": "",
    "steps": [],
    "lastError": None,
    "lastTrainedAt": None,
    "lastVersionId": None,
}
_last_shadow_bar_ts: int = 0
_equity_peak: float = 0.0
_market_regime_state: dict[str, Any] = {
    "code": "warming_up", "labelAr": "جارٍ تجميع بيانات السوق",
    "confidence": 0.0, "atrRatio": 1.0, "hurst": 0.5,
    "h1Slope": 0.0, "h4Slope": 0.0, "timeframe": "M5",
}


def _auto_backup(reason: str) -> dict[str, Any] | None:
    try:
        res = create_backup(
            app_home=APP_HOME,
            db_path=DB_PATH,
            config_path=CONFIG_PATH,
            models_root=MODELS_ROOT,
            reason=reason,
            keep=int(config.get("auto_backup_keep", 10)),
        )
        notifier.write_log(f"Auto-backup created: {res['name']} ({res['sizeKb']} KB)")
        _broadcast_sse("backups_updated", list_backups(APP_HOME))
        return res
    except Exception as exc:
        notifier.write_log(f"Auto-backup warning: {exc}")
        return None


def _seed_base_rules() -> None:
    for r in build_base_rules_library():
        db.upsert_rule_card(r)


def _bar_dict_from_db_row(r: dict[str, Any]) -> dict[str, Any]:
    return {
        "ts": int(r["ts_sec"]),
        "o": round(float(r["open"]), 2),
        "h": round(float(r["high"]), 2),
        "l": round(float(r["low"]), 2),
        "c": round(float(r["close"]), 2),
        "v": int(r.get("tick_vol", 0)),
        "s": int(r.get("spread_pts", 0)),
        "label": str(r.get("time_str", ""))[:5],
    }


def _normalize_live_bar(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    try:
        ts = int(raw.get("ts") or 0)
        o, h, lo, c = float(raw.get("o") or 0), float(raw.get("h") or 0), float(raw.get("l") or 0), float(raw.get("c") or 0)
        if ts <= 0 or o <= 0 or h <= 0 or lo <= 0 or c <= 0 or h < lo:
            return None
        dt = datetime.fromtimestamp(ts, tz=timezone.utc)
        return {
            "ts": ts, "o": round(o, 2), "h": round(h, 2), "l": round(lo, 2), "c": round(c, 2),
            "v": max(0, int(float(raw.get("v") or 0))), "s": max(0, int(float(raw.get("s") or 0))),
            "label": dt.strftime("%H:%M"),
        }
    except Exception:
        return None


def _hydrate_live_candles(force: bool = False) -> None:
    global _live_candles
    with _state_lock:
        if _live_candles and not force:
            return
        rows = db.fetch_recent_bars(_MAX_LIVE_CANDLES)
        if rows:
            hydrated = [_bar_dict_from_db_row(r) for r in rows]
            if _live_candles and _live_candles[-1]["ts"] > hydrated[-1]["ts"]:
                hydrated.append(_live_candles[-1])
            _live_candles = hydrated[-_MAX_LIVE_CANDLES:]


def _upsert_live_candle(bar: dict[str, Any]) -> None:
    with _state_lock:
        if not _live_candles:
            _live_candles.append(bar)
            return
        ts = bar["ts"]
        last_ts = _live_candles[-1]["ts"]
        if ts == last_ts:
            _live_candles[-1] = bar
        elif ts > last_ts:
            _live_candles.append(bar)
            if len(_live_candles) > _MAX_LIVE_CANDLES:
                del _live_candles[0]
        else:
            for idx in range(len(_live_candles) - 1, max(-1, len(_live_candles) - 6), -1):
                if _live_candles[idx]["ts"] == ts:
                    _live_candles[idx] = bar
                    break


def _get_backfill_state() -> dict[str, Any]:
    default = {
        "status": "idle",
        "nextStartPos": 1,
        "totalAvailable": 0,
        "targetBars": int(config.get("auto_backfill_target_bars", 500000)),
        "syncedBars": db.get_bars_stats()["count"],
        "completedAt": None,
    }
    st = db.get_kv("backfill_state", default)
    if not isinstance(st, dict):
        return default
    st["syncedBars"] = db.get_bars_stats()["count"]
    st["targetBars"] = int(config.get("auto_backfill_target_bars", 500000))
    return st


def _set_backfill_state(st: dict[str, Any]) -> None:
    db.set_kv("backfill_state", st)


def _schedule_info() -> dict[str, Any]:
    interval_days = max(1, int(config.get("auto_retrain_interval_days", 7)))
    last_ts = float(db.get_kv("last_auto_train_ts", 0.0) or 0.0)
    next_ts = (last_ts + interval_days * 86400.0) if last_ts > 0 else 0.0
    now_ts = time.time()
    due_now = (last_ts <= 0) or (now_ts >= next_ts)
    rem_hours = max(0.0, (next_ts - now_ts) / 3600.0) if next_ts > now_ts else 0.0
    return {
        "intervalDays": interval_days,
        "lastAutoTrainIso": datetime.fromtimestamp(last_ts, tz=timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z") if last_ts > 0 else None,
        "nextDueInHours": round(rem_hours, 1),
        "dueNow": due_now,
        "shadowMinTradesReady": int(config.get("shadow_min_trades_ready", 20)),
    }


def _reload_all_bundles() -> None:
    global _champion_bundle, _champion_version_id, _shadow_bundles
    with _state_lock:
        champ = db.get_champion()
        if champ:
            b = load_model_bundle(champ["artifactDir"])
            _champion_bundle = b
            _champion_version_id = champ["versionId"] if b else None
        else:
            _champion_bundle = None
            _champion_version_id = None

        next_shadow: dict[str, dict[str, Any]] = {}
        for v in db.list_model_versions():
            if v["role"] in ("challenger", "champion"):
                b = load_model_bundle(v["artifactDir"])
                if b:
                    next_shadow[v["versionId"]] = b
        _shadow_bundles = next_shadow
        notifier.write_log(f"Loaded v5 bundles | champion={_champion_version_id or 'NONE'} active={len(_shadow_bundles)}")


def _broadcast_sse(event_name: str, payload: Any) -> None:
    msg = f"event: {event_name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
    loop = _event_loop
    if loop is None or loop.is_closed():
        return

    def _enqueue() -> None:
        stale: list[asyncio.Queue[str]] = []
        for q in list(_sse_clients):
            try:
                if q.full():
                    _ = q.get_nowait()
                q.put_nowait(msg)
            except Exception:
                stale.append(q)
        for q in stale:
            _sse_clients.discard(q)

    try:
        loop.call_soon_threadsafe(_enqueue)
    except Exception:
        pass


def _emit_event(evt_id: str, evt_type: str, severity: str, title: str, message: str, source: str = "brain", ts_iso: str | None = None, send_webhook: bool = False) -> bool:
    et = evt_type if evt_type in _VALID_EVENT_TYPES else "info"
    sv = severity if severity in _VALID_SEVERITIES else "info"
    ts = ts_iso or utc_now_iso()
    inserted = db.add_event(evt_id, et, sv, title, message, ts, source)
    if inserted:
        evt_obj = {"id": evt_id, "type": et, "severity": sv, "title": title, "message": message, "timestampIso": ts, "source": source}
        notifier.append_audit(evt_obj)
        notifier.write_log(f"[{sv.upper()}] {title} — {message}")
        _broadcast_sse("audit_event", evt_obj)
        if send_webhook:
            threading.Thread(target=notifier.send_optional_webhook, args=(f"XAUUSD AI | {title}: {message}",), daemon=True).start()
    return inserted


def _current_dd_pct() -> float:
    global _equity_peak
    if not _telemetry:
        return 0.0
    eq = float(_telemetry.get("equity") or 0.0)
    if eq <= 0:
        return 0.0
    if eq > _equity_peak:
        _equity_peak = eq
    if _equity_peak <= 0:
        return 0.0
    return max(0.0, (_equity_peak - eq) / _equity_peak * 100.0)


def _current_capital_plan(setup: dict[str, Any] | None = None) -> dict[str, Any]:
    champ_sum = _champion_bundle["summary"] if _champion_bundle else None
    sl_dist = float(setup["slDist"]) if (setup and setup.get("slDist")) else (float(_telemetry.get("atr14") or 3.0) * 1.3 if _telemetry else 3.5)
    plan = compute_ai_risk_plan(
        allocated_capital_usd=float(config.get("allocated_capital_usd", 1000.0)),
        model_summary=champ_sum,
        setup=setup,
        current_drawdown_pct=_current_dd_pct(),
        point_size=float(champ_sum.get("pointSize", 0.01)) if champ_sum else 0.01,
        sl_dist_price=sl_dist,
    )
    trail = (champ_sum.get("trailPlan") if champ_sum else None) or {
        "lockTriggerR": 1.0,
        "lockOffsetR": 0.15,
        "trailActivateR": 1.35,
        "trailAtrMult": 1.4,
        "sparkTightenMult": 0.72,
        "noteAr": "يتم تحديث خطة الحجز والتتبع الذكي تلقائياً بعد تدريب أول نموذج ألمازوف.",
    }
    plan["trailPlan"] = trail
    return plan


def _refresh_live_patterns_from_recent() -> None:
    """Detect latest Almazov fractal geometry for both Champion and Shadow Challengers (for live chart drawing)."""
    rows = db.fetch_recent_bars(1200)
    if len(rows) < 60:
        return
    df = pd.DataFrame(rows)
    tf_min = 5
    ind = compute_indicators(df, tf_min=tf_min)
    point_size = 0.01 if float(df["close"].median()) > 50 else 0.0001
    fb_sp = float(config.get("fallback_spread_pts", 20))
    max_sp = float(config.get("max_spread_pts", 60))
    max_sp_sl = float(config.get("max_spread_to_sl_pct", 12.0))

    champ_pat = None
    shadow_pats: dict[str, Any] = {}

    if _champion_bundle:
        g = _champion_bundle["summary"].get("genome") or DEFAULT_RULE_GENOME
        setups = scan_almazov_setups(ind, g, point_size=point_size, fallback_spread_pts=fb_sp, max_spread_pts=max_sp, max_spread_to_sl_pct=max_sp_sl, include_last_pending=True)
        if setups:
            champ_pat = setups[-1]
    else:
        # Even before a Champion is approved, draw the live base Almazov book pattern on the main screen!
        setups = scan_almazov_setups(ind, DEFAULT_RULE_GENOME, point_size=point_size, fallback_spread_pts=fb_sp, max_spread_pts=max_sp, max_spread_to_sl_pct=max_sp_sl, include_last_pending=True)
        if setups:
            champ_pat = setups[-1]

    for vid, bundle in list(_shadow_bundles.items()):
        g = bundle["summary"].get("genome") or DEFAULT_RULE_GENOME
        setups = scan_almazov_setups(ind, g, point_size=point_size, fallback_spread_pts=fb_sp, max_spread_pts=max_sp, max_spread_to_sl_pct=max_sp_sl, include_last_pending=True)
        if setups:
            shadow_pats[vid] = setups[-1]

    with _state_lock:
        _live_patterns["champion"] = champ_pat
        _live_patterns["shadow"] = shadow_pats
    _broadcast_sse("patterns_updated", _live_patterns)


def _evaluate_shadow_readiness(version_id: str, summary: dict[str, Any], champ_id: str | None) -> dict[str, Any]:
    min_trades = max(1, int(config.get("shadow_min_trades_ready", 20)))
    st = db.compute_shadow_stats(version_id)
    champ_st = db.compute_shadow_stats(champ_id) if champ_id else None
    progress_pct = min(100, int(round((st["trades"] / min_trades) * 100))) if min_trades > 0 else 100
    beats_champ = True if not (champ_st and champ_st["trades"] >= 3) else (st["netR"] >= champ_st["netR"])
    wf_ok = int(summary.get("wfGreenFolds", 0)) >= 1 or int(summary.get("wfTotalFolds", 0)) == 0
    is_ready = bool(st["trades"] >= min_trades and st["netR"] > 0 and beats_champ and wf_ok)
    if is_ready:
        label_ar = "جاهز للمراجعة والاعتماد"
    elif st["trades"] < min_trades:
        label_ar = f"قيد الاختبار الافتراضي ({st['trades']}/{min_trades} صفقة)"
    elif st["netR"] <= 0:
        label_ar = "نتائج افتراضية سالبة — يُنصح بالانتظار أو الرفض"
    else:
        label_ar = "لم يتفوق بعد على البطل في السوق الحي"
    return {"isReady": is_ready, "minTrades": min_trades, "progressPct": progress_pct, "beatsChampionLive": beats_champ, "labelAr": label_ar}


def _models_payload() -> dict[str, Any]:
    all_v = db.list_model_versions()
    champ_row = next((v for v in all_v if v["role"] == "champion"), None)
    champ_id = champ_row["versionId"] if champ_row else None
    open_map = {p["version_id"]: p for p in db.list_shadow_positions()}

    def _enrich(v: dict[str, Any]) -> dict[str, Any]:
        vid = v["versionId"]
        return {
            **v,
            "shadowStats": db.compute_shadow_stats(vid),
            "openShadowPos": open_map.get(vid),
            "pattern": _live_patterns["shadow"].get(vid),
            "readiness": _evaluate_shadow_readiness(vid, v["summary"], champ_id) if v["role"] == "challenger" else None,
        }

    challengers = [_enrich(v) for v in all_v if v["role"] == "challenger"]
    return {
        "champion": _enrich(champ_row) if champ_row else None,
        "challengers": challengers,
        "archived": [_enrich(v) for v in all_v if v["role"] == "archived"],
        "rejected": [_enrich(v) for v in all_v if v["role"] == "rejected"],
        "pendingCount": len(challengers),
        "readyCount": sum(1 for c in challengers if c["readiness"] and c["readiness"]["isReady"]),
    }


def _public_settings() -> dict[str, Any]:
    return {
        "allocatedCapitalUsd": float(config.get("allocated_capital_usd", 1000.0)),
        "newsBlackoutBeforeMin": int(config.get("news_blackout_before_min", 5)),
        "newsBlackoutAfterMin": int(config.get("news_blackout_after_min", 5)),
        "sessionOpenHour": int(config.get("session_open_hour", 7)),
        "sessionCloseHour": int(config.get("session_close_hour", 21)),
        "utcOffsetHours": float(config.get("utc_offset_hours", 0)),
        "preOpenAlertMinutes": int(config.get("pre_open_alert_minutes", 60)),
        "preCloseAlertMinutes": int(config.get("pre_close_alert_minutes", 60)),
        "soundEnabled": bool(config.get("sound_enabled", True)),
        "wakeLoopEnabled": bool(config.get("wake_loop_enabled", True)),
        "desktopNotifEnabled": bool(config.get("desktop_notif_enabled", False)),
        "maxDailyLossR": float(config.get("max_daily_loss_r", 3.0)),
        "maxSpreadPts": int(config.get("max_spread_pts", 60)),
        "maxSpreadToSlPct": float(config.get("max_spread_to_sl_pct", 12.0)),
        "autoRetrainIntervalDays": int(config.get("auto_retrain_interval_days", 7)),
        "autoBackfillTargetBars": int(config.get("auto_backfill_target_bars", 500000)),
        "shadowMinTradesReady": int(config.get("shadow_min_trades_ready", 20)),
        "autoBackupKeep": int(config.get("auto_backup_keep", 10)),
    }


def _news_payload() -> dict[str, Any]:
    return news_mgr.get_trade_shield_status(
        before_min=int(config.get("news_blackout_before_min", 5)),
        after_min=int(config.get("news_blackout_after_min", 5)),
    )


def _build_snapshot() -> dict[str, Any]:
    _hydrate_live_candles()
    with _state_lock:
        return {
            "appHome": str(APP_HOME),
            "telemetry": _telemetry,
            "openPositions": _open_positions,
            "closedTrades": db.list_trades(300),
            "shadowTrades": db.list_shadow_trades(limit=200),
            "candles": list(_live_candles),
            "patterns": dict(_live_patterns),
            "marketRegime": dict(_market_regime_state),
            "events": db.list_events(250),
            "settings": _public_settings(),
            "capitalPlan": _current_capital_plan(_live_patterns.get("champion")),
            "news": _news_payload(),
            "rulesLibrary": db.list_rules_library(),
            "evolutionLog": db.list_evolution_log(50),
            "backups": list_backups(APP_HOME),
            "barsStats": db.get_bars_stats(),
            "backfill": _get_backfill_state(),
            "schedule": _schedule_info(),
            "models": _models_payload(),
            "trainingStatus": dict(_training_status),
            "serverTimeIso": utc_now_iso(),
        }


def _verify_bridge_token(request: Request) -> None:
    expected = os.getenv("MT5_BRIDGE_TOKEN", "").strip()
    if not expected:
        return
    provided = request.headers.get("x-bridge-token", "").strip() or request.query_params.get("token", "").strip()
    if not provided or not hmac.compare_digest(provided, expected):
        raise HTTPException(status_code=401, detail="Invalid bridge token")


def _real_execution_gate(account_mode: str) -> tuple[bool, str]:
    """Fail-closed gate: live orders require explicit local config + two environment acknowledgements."""
    mode = str(account_mode or "UNKNOWN").upper()
    if mode == "DEMO":
        return True, "DEMO_ACCOUNT"
    if mode != "REAL":
        return False, "ACCOUNT_MODE_UNKNOWN"
    if bool(config.get("demo_only_safety", True)):
        return False, "REAL_TRADING_DISABLED_DEMO_ONLY"
    if not bool(config.get("real_trading_enabled", False)):
        return False, "REAL_TRADING_NOT_ARMED"
    if os.getenv("MT5_REAL_TRADING_ENABLED", "").strip() != "1":
        return False, "LIVE_ENV_SWITCH_MISSING"
    if os.getenv("MT5_REAL_TRADING_ACK", "").strip() != "I_UNDERSTAND_LIVE_RISK":
        return False, "LIVE_ACKNOWLEDGEMENT_MISSING"
    if not os.getenv("MT5_BRIDGE_TOKEN", "").strip():
        return False, "BRIDGE_TOKEN_REQUIRED_FOR_LIVE"
    last_heartbeat = float((_telemetry or {}).get("lastHeartbeatMs") or 0.0)
    if last_heartbeat <= 0 or (time.time() * 1000.0 - last_heartbeat) > 15_000:
        return False, "STALE_MT5_HEARTBEAT"
    return True, "LIVE_GATES_PASSED"


def _check_shadow_exits_on_quote(bid: float, ask: float, now_iso: str) -> None:
    if bid <= 0 or ask <= 0:
        return
    changed = False
    for pos in db.list_shadow_positions():
        vid = pos["version_id"]
        side = pos["side"]
        sl = float(pos["sl_price"])
        tp = float(pos["tp_price"])
        entry = float(pos["entry_price"])
        sl_dist = max(float(pos["sl_dist"]), 1e-6)
        trail_sl = float(pos.get("trail_sl") or sl)
        locked = bool(pos.get("locked"))
        bundle = _shadow_bundles.get(vid)
        trail_plan = (bundle["summary"].get("trailPlan") if bundle else None) or {}
        lock_trig = float(trail_plan.get("lockTriggerR", 1.0))
        lock_off = float(trail_plan.get("lockOffsetR", 0.15))
        trail_act = float(trail_plan.get("trailActivateR", 1.35))
        trail_mult = float(trail_plan.get("trailAtrMult", 1.4))
        cur_atr = float(_telemetry.get("atr14") or (sl_dist / 1.3)) if _telemetry else (sl_dist / 1.3)

        active_sl = trail_sl if trail_sl > 0 else sl
        outcome = None
        exit_px = 0.0
        net_r = 0.0
        updated_pos = False

        if side == "BUY":
            fav_r = (bid - entry) / sl_dist
            if bid <= active_sl:
                outcome, exit_px, net_r = ("LOCK_TRAIL" if locked else "SL"), bid, (bid - entry) / sl_dist
            elif bid >= tp:
                outcome, exit_px, net_r = "TP", tp, (tp - entry) / sl_dist
            else:
                if not locked and fav_r >= lock_trig:
                    active_sl = max(active_sl, entry + lock_off * sl_dist)
                    locked = True
                    updated_pos = True
                if fav_r >= trail_act:
                    cand = bid - trail_mult * max(cur_atr, 0.5)
                    if cand > active_sl + 0.05:
                        active_sl = cand
                        locked = True
                        updated_pos = True
        else:
            fav_r = (entry - ask) / sl_dist
            if ask >= active_sl:
                outcome, exit_px, net_r = ("LOCK_TRAIL" if locked else "SL"), ask, (entry - ask) / sl_dist
            elif ask <= tp:
                outcome, exit_px, net_r = "TP", tp, (entry - tp) / sl_dist
            else:
                if not locked and fav_r >= lock_trig:
                    active_sl = min(active_sl, entry - lock_off * sl_dist)
                    locked = True
                    updated_pos = True
                if fav_r >= trail_act:
                    cand = ask + trail_mult * max(cur_atr, 0.5)
                    if cand < active_sl - 0.05:
                        active_sl = cand
                        locked = True
                        updated_pos = True

        if outcome:
            _finalize_shadow_trade(pos, exit_px, outcome, net_r, now_iso)
            changed = True
        elif updated_pos:
            pos["trail_sl"] = round(active_sl, 2)
            pos["locked"] = 1 if locked else 0
            db.upsert_shadow_position(pos)
            changed = True

    if changed:
        _broadcast_sse("models_updated", _models_payload())
        _broadcast_sse("shadow_trades", db.list_shadow_trades(limit=200))


def _finalize_shadow_trade(pos: dict[str, Any], exit_price: float, outcome: str, net_r: float, exit_iso: str) -> None:
    vid = pos["version_id"]
    tr = {
        "id": f"sh-{vid}-{pos['entry_ts']}",
        "version_id": vid,
        "side": pos["side"],
        "entry_iso": pos["entry_iso"],
        "exit_iso": exit_iso,
        "entry_price": round(float(pos["entry_price"]), 2),
        "exit_price": round(float(exit_price), 2),
        "outcome": outcome,
        "net_r": round(float(net_r), 3),
        "spread_pts": int(pos["spread_pts"]),
        "bars_held": int(pos.get("bars_held", 0)),
    }
    db.add_shadow_trade(tr)
    db.delete_shadow_position(vid)
    _emit_event(
        evt_id=tr["id"],
        evt_type="shadow_close",
        severity="success" if net_r > 0 else "warn",
        title=f"إغلاق صفقة ألمازوف افتراضية ({vid})",
        message=f"{pos['side']} | {outcome} | النتيجة {net_r:+.2f}R (سعر {exit_price:.2f}).",
        source="brain",
    )
    vrow = db.get_model_version(vid)
    if vrow and vrow["role"] == "challenger":
        rd = _evaluate_shadow_readiness(vid, vrow["summary"], _champion_version_id)
        notified_key = f"ready_notified:{vid}"
        if rd["isReady"] and not db.get_kv(notified_key, False):
            db.set_kv(notified_key, True)
            st = db.compute_shadow_stats(vid)
            _emit_event(
                evt_id=f"ready-{vid}",
                evt_type="model_ready",
                severity="success",
                title="نموذج ألمازوف مطوّر جاهز لاعتمادك!",
                message=f"{vid}: {st['trades']} صفقة افتراضية | صافي {st['netR']:+.2f}R | PF {st['profitFactor']}.",
                source="brain",
                send_webhook=True,
            )


def _classify_market_regime(ind: dict[str, np.ndarray], timeframe: str = "M5") -> dict[str, Any]:
    """Causal market-state label based only on the latest closed-bar indicators."""
    if not len(ind.get("closes", [])):
        return {"code": "warming_up", "labelAr": "بيانات غير كافية", "confidence": 0.0, "timeframe": timeframe}
    i = len(ind["closes"]) - 1
    atr_ratio = float(ind["atr_ratio"][i])
    hurst = float(ind["hurst"][i])
    h1 = float(ind["h1_slope"][i])
    h4 = float(ind["h4_slope"][i])
    if atr_ratio >= 1.85:
        code, label = "high_volatility", "تقلب مرتفع — حذر"
        confidence = min(0.99, 0.60 + (atr_ratio - 1.85) * 0.18)
    elif hurst <= 0.46 and abs(h1) < 0.12 and abs(h4) < 0.12:
        code, label = "range", "سوق عرضي"
        confidence = min(0.95, 0.55 + (0.46 - hurst) * 1.5)
    elif h1 > 0.04 and h4 > 0.015 and hurst >= 0.50:
        code, label = "trend_up", "اتجاه صاعد"
        confidence = min(0.95, 0.55 + min(h1, h4) * 1.2)
    elif h1 < -0.04 and h4 < -0.015 and hurst >= 0.50:
        code, label = "trend_down", "اتجاه هابط"
        confidence = min(0.95, 0.55 + min(abs(h1), abs(h4)) * 1.2)
    else:
        code, label = "mixed", "سوق مختلط / انتقالي"
        confidence = 0.50
    return {
        "code": code, "labelAr": label, "confidence": round(float(confidence), 2),
        "atrRatio": round(atr_ratio, 3), "hurst": round(hurst, 3),
        "h1Slope": round(h1, 3), "h4Slope": round(h4, 3),
        "timeframe": timeframe, "barTs": int(ind["ts_sec"][i]),
    }


def _evaluate_bundle_on_recent(bundle: dict[str, Any], df: pd.DataFrame, ind: dict[str, np.ndarray], point_size: float) -> dict[str, Any] | None:
    summary = bundle["summary"]
    g = summary.get("genome") or DEFAULT_RULE_GENOME
    setups = scan_almazov_setups(
        ind, g,
        point_size=point_size,
        fallback_spread_pts=float(config.get("fallback_spread_pts", 20)),
        max_spread_pts=float(config.get("max_spread_pts", 60)),
        max_spread_to_sl_pct=float(config.get("max_spread_to_sl_pct", 12.0)),
        include_last_pending=False,
        start_bar=max(0, len(df) - 60),
    )
    if not setups:
        return None
    latest = setups[-1]
    # Only trigger on freshly closed bar (last 2 bars)
    if (len(df) - 1 - int(latest["barIdx"])) > 1:
        return None
    # Optional LightGBM quality judge veto
    q_min = float(g.get("quality_min_score", 0.0))
    q_model = bundle.get("quality_model")
    if q_model is not None and q_min > 0:
        prob = float(q_model.predict_proba(np.array([latest["features"]], dtype=np.float32))[0, 1])
        latest["qualityScore"] = round(prob, 4)
        if prob < q_min:
            return None
    else:
        latest["qualityScore"] = 0.0
    return latest


def _process_shadow_models_on_new_bar(df: pd.DataFrame, ind: dict[str, np.ndarray], bar_ts: int, bid: float, ask: float, point_size: float, news_blocked: bool) -> None:
    global _last_shadow_bar_ts
    if bar_ts <= _last_shadow_bar_ts or not _shadow_bundles:
        return
    _last_shadow_bar_ts = bar_ts
    now_iso = utc_now_iso()
    any_update = False

    for vid, bundle in list(_shadow_bundles.items()):
        pos = db.get_shadow_position(vid)
        if pos is not None:
            bars_held = int(pos.get("bars_held", 0)) + 1
            pos["bars_held"] = bars_held
            if bars_held >= int(pos.get("max_hold", 72)):
                entry = float(pos["entry_price"])
                sl_dist = max(float(pos["sl_dist"]), 1e-6)
                close_px = bid if pos["side"] == "BUY" else ask
                net_r = ((close_px - entry) if pos["side"] == "BUY" else (entry - close_px)) / sl_dist
                _finalize_shadow_trade(pos, close_px, "TIME", net_r, now_iso)
            else:
                db.upsert_shadow_position(pos)
            any_update = True
            continue

        if news_blocked:
            continue
        setup = _evaluate_bundle_on_recent(bundle, df, ind, point_size)
        if not setup:
            continue
        side = setup["side"]
        entry_px = ask if side == "BUY" else bid
        sl_dist = float(setup["slDist"])
        tp_dist = float(setup["tpDist"])
        sl_px = entry_px - sl_dist if side == "BUY" else entry_px + sl_dist
        tp_px = entry_px + tp_dist if side == "BUY" else entry_px - tp_dist

        db.upsert_shadow_position(
            {
                "version_id": vid, "side": side, "entry_ts": bar_ts, "entry_iso": now_iso,
                "entry_price": round(entry_px, 2), "sl_price": round(sl_px, 2), "tp_price": round(tp_px, 2),
                "sl_dist": sl_dist, "spread_pts": int(setup["spreadPts"]), "prob": float(setup.get("qualityScore", 0.0)),
                "bars_held": 0, "max_hold": int((bundle["summary"].get("genome") or {}).get("max_hold_bars", 72)),
                "pattern": setup, "trail_sl": round(sl_px, 2), "locked": 0,
            }
        )
        _emit_event(
            evt_id=f"sho-{vid}-{bar_ts}", evt_type="shadow_open", severity="info",
            title=f"نموذج ألمازوف افتراضي ({vid})",
            message=f"{side} @ {entry_px:.2f} | SL {sl_px:.2f} | TP {tp_px:.2f} (هدف 161.8% / بدون مخاطرة).",
            source="brain",
        )
        any_update = True

    if any_update:
        _broadcast_sse("models_updated", _models_payload())
        _broadcast_sse("shadow_trades", db.list_shadow_trades(limit=200))


def _run_training_worker(trigger_label: str) -> None:
    global _training_status
    if not _train_lock.acquire(blocking=False):
        return

    def _on_progress(pct: int, title: str, detail: str = "") -> None:
        step = {"pct": int(pct), "title": str(title), "detail": str(detail), "ts": datetime.now(timezone.utc).strftime("%H:%M:%S")}
        with _state_lock:
            steps = list(_training_status.get("steps") or [])
            steps.append(step)
            _training_status["progressPct"] = int(pct)
            _training_status["progressLabel"] = title + (f" — {detail}" if detail else "")
            _training_status["steps"] = steps[-40:]
            snap = dict(_training_status)
        _broadcast_sse("training_status", snap)

    try:
        # Automatic safety backup before EVERY evolution/training run!
        _auto_backup("before_train")
        with _state_lock:
            _training_status = {
                "isTraining": True, "progressPct": 2,
                "progressLabel": f"بدء دورة التطوير الذاتي ({trigger_label})",
                "steps": [{"pct": 2, "title": f"بدء تطوير إستراتيجية ألمازوف ({trigger_label})", "detail": "تم حفظ نسخة احتياطية تلقائية قبل البدء.", "ts": datetime.now(timezone.utc).strftime("%H:%M:%S")}],
                "lastError": None,
                "lastTrainedAt": _training_status.get("lastTrainedAt"),
                "lastVersionId": _training_status.get("lastVersionId"),
            }
        _broadcast_sse("training_status", dict(_training_status))

        bars = db.fetch_all_bars()
        champ = db.get_champion()
        champ_sum = champ["summary"] if champ else None
        base_g = (champ_sum.get("genome") if champ_sum else None) or DEFAULT_RULE_GENOME

        version_id, artifact_dir, summary, delta, evo_rec = train_evolving_almazov(
            bars=bars, cfg=config, models_root=MODELS_ROOT,
            base_genome=base_g, current_champion_summary=champ_sum, on_progress=_on_progress,
        )

        db.register_model_version(version_id, "challenger", str(artifact_dir), summary, delta)
        db.add_evolution_entry(evo_rec)
        # Save evolved rule card directly into the Rules Library!
        oos = summary["oosMetrics"]
        db.upsert_rule_card(
            {
                "id": f"evolved-{version_id}",
                "source": "evolved",
                "versionId": version_id,
                "title": summary.get("evolutionLabel", f"تطوير {version_id}"),
                "category": "تطوير ذاتي للذكاء",
                "description": evo_rec["summaryAr"],
                "diagramType": "evolved_diff",
                "status": "testing",
                "statsText": f"OOS {oos['netR']:+.2f}R | PF {oos['profitFactor']} | WF {summary['wfGreenFolds']}/{summary['wfTotalFolds']}",
                "params": summary.get("genome") or {},
                "createdAt": summary["trainedAt"],
            }
        )
        db.set_kv("last_auto_train_ts", time.time())
        _reload_all_bundles()
        _refresh_live_patterns_from_recent()

        _emit_event(
            evt_id=f"model-chal-{version_id}", evt_type="model_challenger", severity="warn",
            title="تم تطوير نسخة جديدة من إستراتيجية ألمازوف",
            message=evo_rec["summaryAr"] + " — تعمل الآن افتراضياً في مختبر الظل حتى تعتمدها.",
            source="brain", send_webhook=True,
        )
        with _state_lock:
            _training_status["isTraining"] = False
            _training_status["progressPct"] = 100
            _training_status["progressLabel"] = f"اكتمل تطوير {version_id}"
            _training_status["lastTrainedAt"] = utc_now_iso()
            _training_status["lastVersionId"] = version_id
            done_snap = dict(_training_status)
        _broadcast_sse("training_status", done_snap)
        _broadcast_sse("models_updated", _models_payload())
        _broadcast_sse("evolution_updated", db.list_evolution_log(50))
        _broadcast_sse("library_updated", db.list_rules_library())
        _broadcast_sse("schedule", _schedule_info())
    except Exception as exc:
        err = str(exc)
        notifier.write_log(f"Training error: {err}")
        with _state_lock:
            _training_status["isTraining"] = False
            _training_status["progressPct"] = 0
            _training_status["lastError"] = err
            err_snap = dict(_training_status)
        _emit_event(evt_id=f"train-err-{int(time.time())}", evt_type="error", severity="danger", title="فشل التطوير الذاتي", message=err, source="brain")
        _broadcast_sse("training_status", err_snap)
    finally:
        _train_lock.release()


def _background_scheduler() -> None:
    last_news_refresh = 0.0
    time.sleep(10)
    while True:
        try:
            # Refresh real economic calendar every 2 hours
            if time.time() - last_news_refresh > 7200:
                res = news_mgr.refresh_from_web()
                last_news_refresh = time.time()
                _broadcast_sse("news_updated", _news_payload())
                if res.get("ok"):
                    npay = _news_payload()
                    high_today = [e for e in npay["todayEvents"] if e["impact"] == "High"]
                    if high_today:
                        titles = "، ".join(e["titleAr"] for e in high_today[:3])
                        _emit_event(
                            evt_id=f"news-day-{datetime.now(timezone.utc).strftime('%Y%m%d')}",
                            evt_type="news_alert", severity="warn",
                            title=f"تنبيه أخبار قوية اليوم ({len(high_today)})",
                            message=f"{titles} — سيتوقف التداول تلقائياً {config.get('news_blackout_before_min', 5)} دقائق قبل وبعد كل خبر قوي.",
                            source="brain",
                        )

            # Flexible 7-day catch-up self-evolution
            sched = _schedule_info()
            stats = db.get_bars_stats()
            bf = _get_backfill_state()
            if sched["dueNow"] and stats["count"] >= 2500 and bf.get("status") == "done" and not _train_lock.locked():
                label = "أول تدريب ألمازوف تلقائي" if not db.list_model_versions() else f"تطوير دوري مرن ({sched['intervalDays']} أيام)"
                threading.Thread(target=_run_training_worker, args=(label,), daemon=True).start()
        except Exception:
            pass
        time.sleep(60)


# === FastAPI App ===
app = FastAPI(title="XAUUSD AI Almazov Brain", version="5.0.0")


@app.on_event("startup")
async def on_startup() -> None:
    global _event_loop
    _event_loop = asyncio.get_running_loop()
    _seed_base_rules()
    _reload_all_bundles()
    _hydrate_live_candles(force=True)
    _refresh_live_patterns_from_recent()
    notifier.write_log(f"XAUUSD AI Almazov Brain v5.0 started | home={APP_HOME}")
    threading.Thread(target=_background_scheduler, daemon=True).start()


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(str(STATIC_INDEX))


@app.get("/api/health")
async def health() -> JSONResponse:
    with _state_lock:
        connected = bool(_telemetry and (time.time() * 1000.0 - float(_telemetry.get("lastHeartbeatMs", 0))) < 45000)
    return JSONResponse(
        {
            "ok": True,
            "version": "5.0.0",
            "bridgeConnected": connected,
            "hasChampion": _champion_bundle is not None,
            "championVersion": _champion_version_id,
            "barsCount": db.get_bars_stats()["count"],
            "news": _news_payload()["reasonCode"],
        }
    )


@app.get("/api/live/state")
async def live_state() -> JSONResponse:
    return JSONResponse(_build_snapshot())


@app.get("/api/live/stream")
async def live_stream(request: Request) -> StreamingResponse:
    q: asyncio.Queue[str] = asyncio.Queue(maxsize=64)
    _sse_clients.add(q)

    async def gen():
        try:
            yield f"event: snapshot\ndata: {json.dumps(_build_snapshot(), ensure_ascii=False)}\n\n"
            while True:
                if await request.is_disconnected():
                    break
                try:
                    yield await asyncio.wait_for(q.get(), timeout=20.0)
                except asyncio.TimeoutError:
                    yield ": ping\n\n"
        finally:
            _sse_clients.discard(q)

    return StreamingResponse(gen(), media_type="text/event-stream; charset=utf-8", headers={"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no"})


# === News & Holidays Endpoints ===
@app.get("/api/news")
async def get_news() -> JSONResponse:
    return JSONResponse(_news_payload())


@app.post("/api/news/refresh")
async def refresh_news() -> JSONResponse:
    res = news_mgr.refresh_from_web()
    payload = _news_payload()
    _broadcast_sse("news_updated", payload)
    return JSONResponse({"ok": res.get("ok", False), "news": payload, "result": res})


@app.post("/api/news/upload-csv")
async def upload_news_csv(file: UploadFile = File(...)) -> JSONResponse:
    raw = (await file.read()).decode("utf-8", errors="ignore")
    added = news_mgr.import_manual_csv(raw)
    payload = _news_payload()
    _broadcast_sse("news_updated", payload)
    return JSONResponse({"ok": added > 0, "added": added, "news": payload})


# === Backups Endpoints ===
@app.get("/api/backups")
async def api_list_backups() -> JSONResponse:
    return JSONResponse({"ok": True, "backups": list_backups(APP_HOME)})


@app.post("/api/backups/create")
async def api_create_backup() -> JSONResponse:
    res = _auto_backup("manual")
    if not res:
        raise HTTPException(status_code=500, detail="تعذّر إنشاء النسخة الاحتياطية.")
    _emit_event(evt_id=f"bak-{int(time.time())}", evt_type="backup", severity="success", title="تم حفظ نسخة احتياطية يدوية", message=f"{res['name']} ({res['sizeKb']} KB)", source="brain")
    return JSONResponse({"ok": True, "backup": res, "backups": list_backups(APP_HOME)})


@app.post("/api/backups/restore/{name}")
async def api_restore_backup(name: str) -> JSONResponse:
    global config
    try:
        res = restore_backup(APP_HOME, name, DB_PATH, CONFIG_PATH, MODELS_ROOT)
        config = _load_config()
        _reload_all_bundles()
        _hydrate_live_candles(force=True)
        _broadcast_sse("snapshot", _build_snapshot())
        _emit_event(evt_id=f"rst-{int(time.time())}", evt_type="backup", severity="warn", title="تمت استعادة نسخة احتياطية", message=f"استُعيدت {res['name']} بنجاح.", source="brain")
        return JSONResponse(res)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


# === Capital, Settings & Sync ===
@app.post("/api/live/settings")
async def update_settings(request: Request) -> JSONResponse:
    body = await request.json()
    if not isinstance(body, dict):
        raise HTTPException(status_code=400, detail="Invalid JSON")
    _auto_backup("before_settings")
    if "allocatedCapitalUsd" in body:
        config["allocated_capital_usd"] = float(_clamp(body["allocatedCapitalUsd"], 50.0, 10_000_000.0, 1000.0))
    if "newsBlackoutBeforeMin" in body:
        config["news_blackout_before_min"] = int(_clamp(body["newsBlackoutBeforeMin"], 1, 60, 5))
    if "newsBlackoutAfterMin" in body:
        config["news_blackout_after_min"] = int(_clamp(body["newsBlackoutAfterMin"], 1, 60, 5))
    if "sessionOpenHour" in body:
        config["session_open_hour"] = int(_clamp(body["sessionOpenHour"], 0, 23, 7))
    if "sessionCloseHour" in body:
        config["session_close_hour"] = int(_clamp(body["sessionCloseHour"], 0, 23, 21))
    if "utcOffsetHours" in body:
        config["utc_offset_hours"] = float(_clamp(body["utcOffsetHours"], -12, 14, 0))
    if "preOpenAlertMinutes" in body:
        config["pre_open_alert_minutes"] = int(_clamp(body["preOpenAlertMinutes"], 5, 180, 60))
    if "soundEnabled" in body:
        config["sound_enabled"] = bool(body["soundEnabled"])
    if "wakeLoopEnabled" in body:
        config["wake_loop_enabled"] = bool(body["wakeLoopEnabled"])
    if "desktopNotifEnabled" in body:
        config["desktop_notif_enabled"] = bool(body["desktopNotifEnabled"])
    if "maxDailyLossR" in body:
        config["max_daily_loss_r"] = float(_clamp(body["maxDailyLossR"], 0.5, 20.0, 3.0))
    if "maxSpreadPts" in body:
        config["max_spread_pts"] = int(_clamp(body["maxSpreadPts"], 0, 500, 60))
    if "maxSpreadToSlPct" in body:
        config["max_spread_to_sl_pct"] = float(_clamp(body["maxSpreadToSlPct"], 0.0, 50.0, 12.0))
    if "autoRetrainIntervalDays" in body:
        config["auto_retrain_interval_days"] = int(_clamp(body["autoRetrainIntervalDays"], 1, 90, 7))
    if "shadowMinTradesReady" in body:
        config["shadow_min_trades_ready"] = int(_clamp(body["shadowMinTradesReady"], 5, 200, 20))
    _save_config(config)
    pub = _public_settings()
    _broadcast_sse("settings", pub)
    _broadcast_sse("capital_updated", _current_capital_plan(_live_patterns.get("champion")))
    _broadcast_sse("news_updated", _news_payload())
    _broadcast_sse("schedule", _schedule_info())
    return JSONResponse({"ok": True, "settings": pub, "capitalPlan": _current_capital_plan(_live_patterns.get("champion"))})


@app.post("/api/sync/restart")
async def restart_backfill() -> JSONResponse:
    st = {
        "status": "syncing", "nextStartPos": 1, "totalAvailable": 0,
        "targetBars": int(config.get("auto_backfill_target_bars", 500000)),
        "syncedBars": db.get_bars_stats()["count"], "completedAt": None,
    }
    _set_backfill_state(st)
    _broadcast_sse("backfill", st)
    return JSONResponse({"ok": True, "backfill": st})


# === Models / Evolution / Promotion ===
@app.post("/api/models/train")
async def trigger_train() -> JSONResponse:
    if _train_lock.locked():
        raise HTTPException(status_code=409, detail="هناك دورة تطوير قيد التنفيذ بالفعل.")
    if db.get_bars_stats()["count"] < 2500:
        raise HTTPException(status_code=400, detail="انتظر اكتمال السحب التلقائي للشموع أولاً (2,500 شمعة على الأقل).")
    threading.Thread(target=_run_training_worker, args=("تطوير يدوي",), daemon=True).start()
    return JSONResponse({"ok": True, "started": True})


@app.post("/api/models/approve/{version_id}")
async def approve_model(version_id: str) -> JSONResponse:
    _auto_backup(f"before_promote_{version_id[:12]}")
    prev_champ = _champion_version_id
    if not db.promote_challenger(version_id):
        raise HTTPException(status_code=404, detail="Model not found")
    _reload_all_bundles()
    _refresh_live_patterns_from_recent()
    _emit_event(
        evt_id=f"promote-{version_id}-{int(time.time())}", evt_type="model_promoted", severity="success",
        title="تم اعتماد بطل ألمازوف جديد",
        message=f"أصبح {version_id} البطل النشط الآن" + (f" وأُرشف {prev_champ}." if prev_champ else "."),
        source="brain", send_webhook=True,
    )
    payload = _models_payload()
    _broadcast_sse("models_updated", payload)
    _broadcast_sse("capital_updated", _current_capital_plan(_live_patterns.get("champion")))
    return JSONResponse({"ok": True, "models": payload})


@app.post("/api/models/reject/{version_id}")
async def reject_model(version_id: str) -> JSONResponse:
    if not db.reject_challenger(version_id):
        raise HTTPException(status_code=404, detail="Challenger not found")
    db.delete_shadow_position(version_id)
    _reload_all_bundles()
    payload = _models_payload()
    _broadcast_sse("models_updated", payload)
    return JSONResponse({"ok": True, "models": payload})


# === MT5 Bridge v5.0 Endpoints ===
@app.post("/api/bridge/tick")
async def bridge_tick(request: Request) -> JSONResponse:
    global _telemetry
    _verify_bridge_token(request)
    b = await request.json()
    if not isinstance(b, dict):
        raise HTTPException(status_code=400, detail="Invalid JSON")
    now_ms = time.time() * 1000.0
    now_iso = utc_now_iso()
    bid = _clamp(b.get("bid"), 0.0, 1_000_000.0, 0.0)
    ask = _clamp(b.get("ask"), 0.0, 1_000_000.0, 0.0)
    sp_pts = int(_clamp(b.get("spreadPts"), 0, 50_000, 0))
    broker_iso = _safe_str(b.get("brokerTimeIso"), 40, now_iso)
    prev_bar = _normalize_live_bar(b.get("prevBar"))
    cur_bar = _normalize_live_bar(b.get("bar"))
    if prev_bar:
        _upsert_live_candle(prev_bar)
    if cur_bar:
        _upsert_live_candle(cur_bar)
    if bid > 0 and ask > 0:
        _check_shadow_exits_on_quote(bid, ask, now_iso)
    with _state_lock:
        if _telemetry is None:
            _telemetry = {
                "symbol": _safe_str(b.get("symbol"), 24, "XAUUSD"), "timeframe": _safe_str(b.get("timeframe"), 12, "M5"),
                "accountMode": "DEMO", "brokerTimeIso": broker_iso, "brokerHour": int(_clamp(b.get("brokerHour"), 0, 23, 0)),
                "bid": bid, "ask": ask, "spreadPts": sp_pts, "spreadToSlPct": 0.0, "atr14": 0.0,
                "decision": "SCANNING", "status": "SCANNING", "championVersion": _champion_version_id or "SHADOW_ONLY",
                "balance": 0.0, "equity": 0.0, "dailyTrades": 0, "dailyWins": 0, "dailyLosses": 0,
                "dailyPnlUsd": 0.0, "dailyNetR": 0.0, "eaVersion": "5.00", "lastHeartbeatMs": 0.0, "lastTickMs": now_ms,
            }
        else:
            _telemetry.update({"bid": bid, "ask": ask, "spreadPts": sp_pts, "brokerTimeIso": broker_iso, "lastTickMs": now_ms})
    _broadcast_sse("tick", {"bid": bid, "ask": ask, "spreadPts": sp_pts, "brokerTimeIso": broker_iso, "lastHeartbeatMs": now_ms, "bar": cur_bar, "prevBar": prev_bar})
    return JSONResponse({"ok": True})


@app.post("/api/bridge/heartbeat")
async def bridge_heartbeat(request: Request) -> JSONResponse:
    global _telemetry, _open_positions
    _verify_bridge_token(request)
    b = await request.json()
    if not isinstance(b, dict):
        raise HTTPException(status_code=400, detail="Invalid JSON")
    now_ms = time.time() * 1000.0
    now_iso = utc_now_iso()
    mode_raw = _safe_str(b.get("accountMode"), 10, "UNKNOWN").upper()
    account_mode = mode_raw if mode_raw in ("DEMO", "REAL") else "UNKNOWN"
    avail_bars = int(_clamp(b.get("availableBars", 0), 0, 2_000_000, 0))
    bid = _clamp(b.get("bid"), 0.0, 1_000_000.0, 0.0)
    ask = _clamp(b.get("ask"), 0.0, 1_000_000.0, 0.0)
    _check_shadow_exits_on_quote(bid, ask, now_iso)

    news_st = _news_payload()
    cap_plan = _current_capital_plan(_live_patterns.get("champion"))
    trail_plan = cap_plan["trailPlan"]

    with _state_lock:
        _telemetry = {
            "symbol": _safe_str(b.get("symbol"), 24, "XAUUSD"), "timeframe": _safe_str(b.get("timeframe"), 12, "M5"),
            "accountMode": account_mode, "brokerTimeIso": _safe_str(b.get("brokerTimeIso"), 40, now_iso),
            "brokerHour": int(_clamp(b.get("brokerHour"), 0, 23, 0)),
            "bid": bid, "ask": ask, "spreadPts": int(_clamp(b.get("spreadPts"), 0, 50_000, 0)),
            "spreadToSlPct": _clamp(b.get("spreadToSlPct"), 0.0, 1000.0, 0.0),
            "atr14": _clamp(b.get("atr14"), 0.0, 100_000.0, 0.0),
            "decision": _safe_str(b.get("decision"), 48, "SCANNING"),
            "status": news_st["reasonCode"] if news_st["blocked"] else _safe_str(b.get("status"), 48, "SCANNING"),
            "championVersion": _champion_version_id or "SHADOW_ONLY",
            "balance": _clamp(b.get("balance"), 0.0, 100_000_000.0, 0.0),
            "equity": _clamp(b.get("equity"), 0.0, 100_000_000.0, 0.0),
            "dailyTrades": int(_clamp(b.get("dailyTrades"), 0, 10_000, 0)),
            "dailyWins": int(_clamp(b.get("dailyWins"), 0, 10_000, 0)),
            "dailyLosses": int(_clamp(b.get("dailyLosses"), 0, 10_000, 0)),
            "dailyPnlUsd": _clamp(b.get("dailyPnlUsd"), -10_000_000.0, 10_000_000.0, 0.0),
            "dailyNetR": _clamp(b.get("dailyNetR"), -10_000.0, 10_000.0, 0.0),
            "availableBars": avail_bars, "eaVersion": _safe_str(b.get("eaVersion"), 16, "5.00"),
            "lastHeartbeatMs": now_ms,
        }
        raw_pos = b.get("openPositions")
        if isinstance(raw_pos, list):
            _open_positions = [
                {
                    "ticket": _safe_str(p.get("ticket"), 32, f"p{i}"),
                    "side": "SELL" if _safe_str(p.get("side"), 4, "BUY").upper() == "SELL" else "BUY",
                    "lots": _clamp(p.get("lots"), 0.0, 1000.0, 0.0),
                    "openPrice": _clamp(p.get("openPrice"), 0.0, 1_000_000.0, 0.0),
                    "sl": _clamp(p.get("sl"), 0.0, 1_000_000.0, 0.0),
                    "tp": _clamp(p.get("tp"), 0.0, 1_000_000.0, 0.0),
                    "profitUsd": _clamp(p.get("profitUsd"), -10_000_000.0, 10_000_000.0, 0.0),
                }
                for i, p in enumerate(raw_pos[:_MAX_OPEN_POSITIONS]) if isinstance(p, dict)
            ]

    bf = _get_backfill_state()
    need_bf = False
    target_cap = int(config.get("auto_backfill_target_bars", 500000))
    if bf["status"] != "done":
        if bf["syncedBars"] >= target_cap and bf["syncedBars"] >= 2500:
            bf["status"] = "done"
            bf["completedAt"] = now_iso
            _set_backfill_state(bf)
        else:
            need_bf = True
            bf["status"] = "syncing"
            if avail_bars > 0:
                bf["totalAvailable"] = min(avail_bars, target_cap)
            _set_backfill_state(bf)

    _broadcast_sse("heartbeat", {"telemetry": _telemetry, "openPositions": _open_positions, "backfill": bf, "capitalPlan": cap_plan, "news": news_st})
    return JSONResponse(
        {
            "ok": True,
            "hasChampion": _champion_bundle is not None,
            "championVersion": _champion_version_id or "NONE",
            "allocatedCapitalUsd": cap_plan["allocatedCapitalUsd"],
            "riskPct": cap_plan["riskPct"],
            "suggestedLots": cap_plan["estimatedLots"],
            "dailyLossCapR": float(config.get("max_daily_loss_r", 3.0)),
            "maxSpreadPts": int(config.get("max_spread_pts", 60)),
            "maxSpreadToSlPct": float(config.get("max_spread_to_sl_pct", 12.0)),
            "lockTriggerR": float(trail_plan.get("lockTriggerR", 1.0)),
            "lockOffsetR": float(trail_plan.get("lockOffsetR", 0.15)),
            "trailActivateR": float(trail_plan.get("trailActivateR", 1.35)),
            "trailAtrMult": float(trail_plan.get("trailAtrMult", 1.4)),
            "newsBlocked": bool(news_st["blocked"]),
            "needBackfill": need_bf,
            "backfillStartPos": int(bf.get("nextStartPos", 1)),
            "backfillChunkSize": _BACKFILL_CHUNK_SIZE,
        }
    )


@app.post("/api/bridge/history-chunk")
async def bridge_history_chunk(request: Request) -> JSONResponse:
    _verify_bridge_token(request)
    b = await request.json()
    raw_bars = b.get("bars") or []
    start_pos = int(_clamp(b.get("startPos", 1), 1, 2_000_000, 1))
    total_avail = int(_clamp(b.get("totalAvailable", 0), 0, 2_000_000, 0))
    is_done = bool(b.get("done", False))
    target_cap = int(config.get("auto_backfill_target_bars", 500000))
    upserted = 0
    if isinstance(raw_bars, list) and raw_bars:
        rows = _parse_bars_json_list(raw_bars)
        if rows:
            upserted = db.upsert_bars(rows)
            if len(_live_candles) < 60:
                _hydrate_live_candles(force=True)
                _refresh_live_patterns_from_recent()
                _broadcast_sse("candles_refresh", {"candles": list(_live_candles)})
    stats = db.get_bars_stats()
    next_start = start_pos + max(len(raw_bars), 0)
    finished = is_done or len(raw_bars) == 0 or stats["count"] >= target_cap or next_start >= target_cap
    bf = {"status": "done" if finished else "syncing", "nextStartPos": next_start, "totalAvailable": min(total_avail, target_cap) if total_avail > 0 else target_cap, "targetBars": target_cap, "syncedBars": stats["count"], "completedAt": utc_now_iso() if finished else None}
    _set_backfill_state(bf)
    _broadcast_sse("backfill", bf)
    if finished and stats["count"] >= 2500 and not db.list_model_versions() and not _train_lock.locked():
        threading.Thread(target=_run_training_worker, args=("أول تدريب ألمازوف تلقائي",), daemon=True).start()
    return JSONResponse({"ok": True, "upserted": upserted, "backfill": bf})


@app.post("/api/bridge/signal")
async def bridge_signal(request: Request) -> JSONResponse:
    _verify_bridge_token(request)
    b = await request.json()
    raw_bars = b.get("bars")
    latest_bar_ts = 0
    if isinstance(raw_bars, list) and raw_bars:
        rows = _parse_bars_json_list(raw_bars)
        if rows:
            db.upsert_bars(rows)
            latest_bar_ts = int(rows[-1][0])
    bid = _clamp(b.get("bid", 0.0), 0.0, 1_000_000.0, 0.0)
    ask = _clamp(b.get("ask", 0.0), 0.0, 1_000_000.0, 0.0)
    news_st = _news_payload()
    account_mode = _safe_str(b.get("accountMode") or (_telemetry or {}).get("accountMode"), 10, "UNKNOWN").upper()
    execution_allowed, execution_gate_reason = _real_execution_gate(account_mode)
    recent = db.fetch_recent_bars(1600)
    action = "HOLD"
    reason = "NO_PATTERN"
    sl_dist = 0.0
    tp_dist = 0.0
    atr14 = 0.0
    setup_obj = None
    market_regime = dict(_market_regime_state)
    requested_symbol = _safe_str(b.get("symbol") or (_telemetry or {}).get("symbol"), 24, "XAUUSD").upper()
    requested_timeframe = _safe_str(b.get("timeframe") or (_telemetry or {}).get("timeframe"), 12, "M5").upper()

    if len(recent) >= 60:
        df = pd.DataFrame(recent)
        ind = compute_indicators(df, tf_min=5)
        market_regime = _classify_market_regime(ind, "M5")
        with _state_lock:
            _market_regime_state.update(market_regime)
        _broadcast_sse("market_regime", market_regime)
        atr14 = float(ind["atr"][-1])
        point_size = 0.01 if float(df["close"].median()) > 50 else 0.0001
        if latest_bar_ts <= 0:
            latest_bar_ts = int(recent[-1]["ts_sec"])
        _process_shadow_models_on_new_bar(df, ind, latest_bar_ts, bid, ask, point_size, bool(news_st["blocked"]))
        _refresh_live_patterns_from_recent()

        if news_st["blocked"]:
            reason = news_st["reasonCode"]
        elif _champion_bundle is not None:
            setup_obj = _evaluate_bundle_on_recent(_champion_bundle, df, ind, point_size)
            if setup_obj:
                action = setup_obj["side"]
                sl_dist = float(setup_obj["slDist"])
                tp_dist = float(setup_obj["tpDist"])
                reason = "ALMAZOV_IMPULSE_CONFIRMED"
        else:
            reason = "SHADOW_MODE_NO_CHAMPION"

    cap_plan = _current_capital_plan(setup_obj)
    trail_plan = cap_plan["trailPlan"]

    # Central server-side execution vetoes; the EA must independently enforce its own limits too.
    live_spread = int(_clamp(b.get("spreadPts", (_telemetry or {}).get("spreadPts", 0)), 0, 50_000, 0))
    daily_net_r = float((_telemetry or {}).get("dailyNetR") or 0.0)
    daily_loss_cap_r = float(config.get("max_daily_loss_r", 3.0))
    if action in ("BUY", "SELL") and requested_symbol != "XAUUSD":
        action = "HOLD"
        reason = "SYMBOL_MISMATCH_XAUUSD_REQUIRED"
    if action in ("BUY", "SELL") and requested_timeframe != "M5":
        action = "HOLD"
        reason = "TIMEFRAME_MISMATCH_M5_REQUIRED"
    if action in ("BUY", "SELL") and market_regime.get("code") == "high_volatility":
        action = "HOLD"
        reason = "HIGH_VOLATILITY_REGIME_GUARD"
    if action in ("BUY", "SELL") and not bool(cap_plan.get("tradeAllowed", False)):
        action = "HOLD"
        reason = cap_plan.get("blockReasonAr") or "RISK_PLAN_BLOCKED"
    if action in ("BUY", "SELL") and live_spread > int(config.get("max_spread_pts", 60)):
        action = "HOLD"
        reason = "MAX_SPREAD_EXCEEDED"
    if action in ("BUY", "SELL") and daily_net_r <= -abs(daily_loss_cap_r):
        action = "HOLD"
        reason = "DAILY_LOSS_LIMIT_REACHED"
    if not execution_allowed:
        action = "HOLD"
        reason = execution_gate_reason
    return JSONResponse(
        {
            "ok": True,
            "action": action,
            "executionAllowed": bool(execution_allowed),
            "executionGate": execution_gate_reason,
            "accountMode": account_mode,
            "reason": reason,
            "symbol": requested_symbol,
            "timeframe": requested_timeframe,
            "marketRegime": market_regime,
            "slDist": round(sl_dist, 2),
            "tpDist": round(tp_dist, 2),
            "atr14": round(atr14, 2),
            "riskPct": cap_plan["riskPct"],
            "lots": cap_plan["estimatedLots"],
            "dailyLossCapR": float(config.get("max_daily_loss_r", 3.0)),
            "lockTriggerR": float(trail_plan.get("lockTriggerR", 1.0)),
            "lockOffsetR": float(trail_plan.get("lockOffsetR", 0.15)),
            "trailActivateR": float(trail_plan.get("trailActivateR", 1.35)),
            "trailAtrMult": float(trail_plan.get("trailAtrMult", 1.4)),
            "championVersion": _champion_version_id or "SHADOW_ONLY",
        }
    )


@app.post("/api/bridge/event")
async def bridge_event(request: Request) -> JSONResponse:
    _verify_bridge_token(request)
    b = await request.json()
    evt_id = _safe_str(b.get("id"), 80, f"mt5-{int(time.time() * 1000)}")
    ts_iso = _safe_str(b.get("timestampIso"), 40, utc_now_iso())
    _emit_event(evt_id, _safe_str(b.get("type"), 24, "info"), _safe_str(b.get("severity"), 12, "info"), _safe_str(b.get("title"), 120, "حدث من MT5"), _safe_str(b.get("message"), 600, ""), "mt5", ts_iso, True)
    raw_trade = b.get("trade")
    if isinstance(raw_trade, dict):
        tr = {
            "id": _safe_str(raw_trade.get("id"), 64, evt_id), "ticket": _safe_str(raw_trade.get("ticket"), 32, evt_id),
            "side": "SELL" if _safe_str(raw_trade.get("side"), 4, "BUY").upper() == "SELL" else "BUY",
            "lots": _clamp(raw_trade.get("lots"), 0.0, 1000.0, 0.0), "openPrice": _clamp(raw_trade.get("openPrice"), 0.0, 1_000_000.0, 0.0),
            "closePrice": _clamp(raw_trade.get("closePrice"), 0.0, 1_000_000.0, 0.0), "pnlUsd": _clamp(raw_trade.get("pnlUsd"), -10_000_000.0, 10_000_000.0, 0.0),
            "netR": _clamp(raw_trade.get("netR"), -1000.0, 1000.0, 0.0), "spreadPts": int(_clamp(raw_trade.get("spreadPts"), 0, 50_000, 0)),
            "closeTimeIso": _safe_str(raw_trade.get("closeTimeIso"), 40, ts_iso), "note": _safe_str(raw_trade.get("note"), 240, ""),
        }
        if db.add_trade(tr):
            _broadcast_sse("trade_close", tr)
    return JSONResponse({"ok": True})


@app.post("/api/live/notify-test")
async def notify_test(request: Request) -> JSONResponse:
    raw = await request.body()
    body = json.loads(raw) if raw else {}
    mode = _safe_str(body.get("mode") if isinstance(body, dict) else "chime", 20, "chime")
    _emit_event(f"test-{int(time.time()*1000)}", "pre_open" if mode == "wakeup" else "info", "warn" if mode == "wakeup" else "info", "اختبار التنبيهات", "نظام التنبيهات المحلي يعمل بنجاح.", "brain", send_webhook=True)
    return JSONResponse({"ok": True})

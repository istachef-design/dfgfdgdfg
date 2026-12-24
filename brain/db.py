"""SQLite persistence layer storing all market bars, trades, events, and Champion/Challenger models on D:\\XAUUSD_AI\\data\\."""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_LOCK = threading.RLock()


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


class BrainDB:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _init_schema(self) -> None:
        with _LOCK, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS bars (
                    ts_sec      INTEGER PRIMARY KEY,
                    date_str    TEXT NOT NULL,
                    time_str    TEXT NOT NULL,
                    hour        INTEGER NOT NULL,
                    open        REAL NOT NULL,
                    high        REAL NOT NULL,
                    low         REAL NOT NULL,
                    close       REAL NOT NULL,
                    tick_vol    INTEGER NOT NULL,
                    spread_pts  INTEGER NOT NULL
                );

                CREATE TABLE IF NOT EXISTS events (
                    id          TEXT PRIMARY KEY,
                    type        TEXT NOT NULL,
                    severity    TEXT NOT NULL,
                    title       TEXT NOT NULL,
                    message     TEXT NOT NULL,
                    ts_iso      TEXT NOT NULL,
                    source      TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS trades (
                    id          TEXT PRIMARY KEY,
                    ticket      TEXT NOT NULL,
                    side        TEXT NOT NULL,
                    lots        REAL NOT NULL,
                    open_price  REAL NOT NULL,
                    close_price REAL NOT NULL,
                    pnl_usd     REAL NOT NULL,
                    net_r       REAL NOT NULL,
                    spread_pts  INTEGER NOT NULL,
                    close_ts    TEXT NOT NULL,
                    note        TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS model_versions (
                    version_id  TEXT PRIMARY KEY,
                    role        TEXT NOT NULL, -- 'champion' | 'challenger' | 'archived' | 'rejected'
                    created_at  TEXT NOT NULL,
                    promoted_at TEXT,
                    artifact_dir TEXT NOT NULL,
                    summary_json TEXT NOT NULL,
                    delta_json   TEXT
                );

                CREATE TABLE IF NOT EXISTS kv_store (
                    key         TEXT PRIMARY KEY,
                    value_json  TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS shadow_positions (
                    version_id  TEXT PRIMARY KEY,
                    side        TEXT NOT NULL,
                    entry_ts    INTEGER NOT NULL,
                    entry_iso   TEXT NOT NULL,
                    entry_price REAL NOT NULL,
                    sl_price    REAL NOT NULL,
                    tp_price    REAL NOT NULL,
                    sl_dist     REAL NOT NULL,
                    spread_pts  INTEGER NOT NULL,
                    prob        REAL NOT NULL,
                    bars_held   INTEGER NOT NULL DEFAULT 0,
                    max_hold    INTEGER NOT NULL
                );

                CREATE TABLE IF NOT EXISTS shadow_trades (
                    id          TEXT PRIMARY KEY,
                    version_id  TEXT NOT NULL,
                    side        TEXT NOT NULL,
                    entry_iso   TEXT NOT NULL,
                    exit_iso    TEXT NOT NULL,
                    entry_price REAL NOT NULL,
                    exit_price  REAL NOT NULL,
                    outcome     TEXT NOT NULL,
                    net_r       REAL NOT NULL,
                    spread_pts  INTEGER NOT NULL,
                    bars_held   INTEGER NOT NULL
                );

                CREATE TABLE IF NOT EXISTS rules_library (
                    id           TEXT PRIMARY KEY,
                    source       TEXT NOT NULL, -- 'book' | 'evolved'
                    version_id   TEXT,
                    title        TEXT NOT NULL,
                    category     TEXT NOT NULL,
                    description  TEXT NOT NULL,
                    diagram_type TEXT NOT NULL,
                    status       TEXT NOT NULL, -- 'active' | 'testing' | 'archived'
                    stats_text   TEXT NOT NULL,
                    params_json  TEXT NOT NULL,
                    created_at   TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS evolution_log (
                    id           TEXT PRIMARY KEY,
                    version_id   TEXT NOT NULL,
                    parent_id    TEXT,
                    created_at   TEXT NOT NULL,
                    summary_ar   TEXT NOT NULL,
                    changes_json TEXT NOT NULL,
                    before_json  TEXT NOT NULL,
                    after_json   TEXT NOT NULL,
                    genome_json  TEXT NOT NULL
                );
                """
            )
            # Safe forward migration for existing v4.x shadow_positions
            cols = {r["name"] for r in conn.execute("PRAGMA table_info(shadow_positions)").fetchall()}
            if "pattern_json" not in cols:
                conn.execute("ALTER TABLE shadow_positions ADD COLUMN pattern_json TEXT DEFAULT ''")
            if "trail_sl" not in cols:
                conn.execute("ALTER TABLE shadow_positions ADD COLUMN trail_sl REAL DEFAULT 0.0")
            if "locked" not in cols:
                conn.execute("ALTER TABLE shadow_positions ADD COLUMN locked INTEGER DEFAULT 0")

    def upsert_bars(self, rows: list[tuple[Any, ...]]) -> int:
        if not rows:
            return 0
        with _LOCK, self._connect() as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO bars
                (ts_sec, date_str, time_str, hour, open, high, low, close, tick_vol, spread_pts)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            return len(rows)

    def get_bars_stats(self) -> dict[str, Any]:
        with _LOCK, self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt, MIN(date_str) AS min_d, MAX(date_str) AS max_d, MAX(ts_sec) AS max_ts FROM bars"
            ).fetchone()
            return {
                "count": int(row["cnt"] or 0),
                "start_date": row["min_d"] or "",
                "end_date": row["max_d"] or "",
                "last_ts": int(row["max_ts"] or 0),
            }

    def fetch_recent_bars(self, limit: int = 1200) -> list[dict[str, Any]]:
        with _LOCK, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT ts_sec, date_str, time_str, hour, open, high, low, close, tick_vol, spread_pts
                FROM bars ORDER BY ts_sec DESC LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
            return [dict(r) for r in reversed(rows)]

    def fetch_all_bars(self) -> list[dict[str, Any]]:
        with _LOCK, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT ts_sec, date_str, time_str, hour, open, high, low, close, tick_vol, spread_pts
                FROM bars ORDER BY ts_sec ASC
                """
            ).fetchall()
            return [dict(r) for r in rows]

    def add_event(
        self,
        evt_id: str,
        evt_type: str,
        severity: str,
        title: str,
        message: str,
        ts_iso: str | None = None,
        source: str = "brain",
    ) -> bool:
        timestamp = ts_iso or utc_now_iso()
        with _LOCK, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO events (id, type, severity, title, message, ts_iso, source)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (evt_id[:80], evt_type[:24], severity[:12], title[:120], message[:800], timestamp[:40], source[:16]),
            )
            return cur.rowcount > 0

    def list_events(self, limit: int = 200) -> list[dict[str, Any]]:
        with _LOCK, self._connect() as conn:
            rows = conn.execute(
                "SELECT id, type, severity, title, message, ts_iso AS timestampIso, source FROM events ORDER BY rowid DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
            return [dict(r) for r in rows]

    def add_trade(self, trade: dict[str, Any]) -> bool:
        with _LOCK, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO trades
                (id, ticket, side, lots, open_price, close_price, pnl_usd, net_r, spread_pts, close_ts, note)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(trade["id"])[:64],
                    str(trade.get("ticket", trade["id"]))[:32],
                    "SELL" if str(trade.get("side", "BUY")).upper() == "SELL" else "BUY",
                    float(trade.get("lots", 0.0)),
                    float(trade.get("openPrice", 0.0)),
                    float(trade.get("closePrice", 0.0)),
                    float(trade.get("pnlUsd", 0.0)),
                    float(trade.get("netR", 0.0)),
                    int(trade.get("spreadPts", 0)),
                    str(trade.get("closeTimeIso", utc_now_iso()))[:40],
                    str(trade.get("note", ""))[:300],
                ),
            )
            return cur.rowcount > 0

    def list_trades(self, limit: int = 300) -> list[dict[str, Any]]:
        with _LOCK, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, ticket, side, lots, open_price AS openPrice, close_price AS closePrice,
                       pnl_usd AS pnlUsd, net_r AS netR, spread_pts AS spreadPts,
                       close_ts AS closeTimeIso, note
                FROM trades ORDER BY close_ts DESC, rowid DESC LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
            return [dict(r) for r in rows]

    def register_model_version(
        self,
        version_id: str,
        role: str,
        artifact_dir: str,
        summary: dict[str, Any],
        delta: dict[str, Any] | None = None,
    ) -> None:
        with _LOCK, self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO model_versions
                (version_id, role, created_at, promoted_at, artifact_dir, summary_json, delta_json)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    version_id,
                    role,
                    utc_now_iso(),
                    utc_now_iso() if role == "champion" else None,
                    artifact_dir,
                    json.dumps(summary, ensure_ascii=False),
                    json.dumps(delta, ensure_ascii=False) if delta else None,
                ),
            )

    def list_model_versions(self) -> list[dict[str, Any]]:
        with _LOCK, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM model_versions ORDER BY created_at DESC"
            ).fetchall()
            out: list[dict[str, Any]] = []
            for r in rows:
                out.append(
                    {
                        "versionId": r["version_id"],
                        "role": r["role"],
                        "createdAt": r["created_at"],
                        "promotedAt": r["promoted_at"],
                        "artifactDir": r["artifact_dir"],
                        "summary": json.loads(r["summary_json"]),
                        "delta": json.loads(r["delta_json"]) if r["delta_json"] else None,
                    }
                )
            return out

    def get_model_version(self, version_id: str) -> dict[str, Any] | None:
        with _LOCK, self._connect() as conn:
            r = conn.execute(
                "SELECT * FROM model_versions WHERE version_id = ?", (version_id,)
            ).fetchone()
            if not r:
                return None
            return {
                "versionId": r["version_id"],
                "role": r["role"],
                "createdAt": r["created_at"],
                "promotedAt": r["promoted_at"],
                "artifactDir": r["artifact_dir"],
                "summary": json.loads(r["summary_json"]),
                "delta": json.loads(r["delta_json"]) if r["delta_json"] else None,
            }

    def get_champion(self) -> dict[str, Any] | None:
        with _LOCK, self._connect() as conn:
            r = conn.execute(
                "SELECT * FROM model_versions WHERE role = 'champion' ORDER BY promoted_at DESC LIMIT 1"
            ).fetchone()
            if not r:
                return None
            return {
                "versionId": r["version_id"],
                "role": r["role"],
                "createdAt": r["created_at"],
                "promotedAt": r["promoted_at"],
                "artifactDir": r["artifact_dir"],
                "summary": json.loads(r["summary_json"]),
                "delta": json.loads(r["delta_json"]) if r["delta_json"] else None,
            }

    def promote_challenger(self, version_id: str) -> bool:
        with _LOCK, self._connect() as conn:
            target = conn.execute(
                "SELECT version_id FROM model_versions WHERE version_id = ?", (version_id,)
            ).fetchone()
            if not target:
                return False
            conn.execute("UPDATE model_versions SET role = 'archived' WHERE role = 'champion'")
            conn.execute(
                "UPDATE model_versions SET role = 'champion', promoted_at = ? WHERE version_id = ?",
                (utc_now_iso(), version_id),
            )
            return True

    def reject_challenger(self, version_id: str) -> bool:
        with _LOCK, self._connect() as conn:
            cur = conn.execute(
                "UPDATE model_versions SET role = 'rejected' WHERE version_id = ? AND role = 'challenger'",
                (version_id,),
            )
            return cur.rowcount > 0

    def get_kv(self, key: str, default: Any = None) -> Any:
        with _LOCK, self._connect() as conn:
            r = conn.execute("SELECT value_json FROM kv_store WHERE key = ?", (key,)).fetchone()
            if not r:
                return default
            return json.loads(r["value_json"])

    def set_kv(self, key: str, value: Any) -> None:
        with _LOCK, self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO kv_store (key, value_json) VALUES (?, ?)",
                (key, json.dumps(value, ensure_ascii=False)),
            )

    # === Shadow / Virtual Paper Trading Methods ===
    def get_shadow_position(self, version_id: str) -> dict[str, Any] | None:
        with _LOCK, self._connect() as conn:
            r = conn.execute(
                "SELECT * FROM shadow_positions WHERE version_id = ?", (version_id,)
            ).fetchone()
            return dict(r) if r else None

    def upsert_shadow_position(self, pos: dict[str, Any]) -> None:
        with _LOCK, self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO shadow_positions
                (version_id, side, entry_ts, entry_iso, entry_price, sl_price, tp_price,
                 sl_dist, spread_pts, prob, bars_held, max_hold, pattern_json, trail_sl, locked)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(pos["version_id"]),
                    str(pos["side"]),
                    int(pos["entry_ts"]),
                    str(pos["entry_iso"]),
                    float(pos["entry_price"]),
                    float(pos["sl_price"]),
                    float(pos["tp_price"]),
                    float(pos["sl_dist"]),
                    int(pos["spread_pts"]),
                    float(pos["prob"]),
                    int(pos.get("bars_held", 0)),
                    int(pos.get("max_hold", 72)),
                    json.dumps(pos.get("pattern") or {}, ensure_ascii=False) if isinstance(pos.get("pattern"), dict) else str(pos.get("pattern_json") or ""),
                    float(pos.get("trail_sl", 0.0)),
                    1 if pos.get("locked") else 0,
                ),
            )

    def delete_shadow_position(self, version_id: str) -> None:
        with _LOCK, self._connect() as conn:
            conn.execute("DELETE FROM shadow_positions WHERE version_id = ?", (version_id,))

    def list_shadow_positions(self) -> list[dict[str, Any]]:
        with _LOCK, self._connect() as conn:
            rows = conn.execute("SELECT * FROM shadow_positions ORDER BY entry_ts DESC").fetchall()
            return [dict(r) for r in rows]

    def add_shadow_trade(self, tr: dict[str, Any]) -> bool:
        with _LOCK, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO shadow_trades
                (id, version_id, side, entry_iso, exit_iso, entry_price, exit_price,
                 outcome, net_r, spread_pts, bars_held)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(tr["id"]),
                    str(tr["version_id"]),
                    str(tr["side"]),
                    str(tr["entry_iso"]),
                    str(tr["exit_iso"]),
                    float(tr["entry_price"]),
                    float(tr["exit_price"]),
                    str(tr["outcome"]),
                    float(tr["net_r"]),
                    int(tr["spread_pts"]),
                    int(tr["bars_held"]),
                ),
            )
            return cur.rowcount > 0

    def upsert_rule_card(self, rule: dict[str, Any]) -> None:
        with _LOCK, self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO rules_library
                (id, source, version_id, title, category, description, diagram_type,
                 status, stats_text, params_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(rule["id"]),
                    str(rule.get("source", "evolved")),
                    str(rule.get("versionId") or ""),
                    str(rule["title"]),
                    str(rule.get("category", "قاعدة مطوّرة")),
                    str(rule["description"]),
                    str(rule.get("diagramType", "trident_slope")),
                    str(rule.get("status", "active")),
                    str(rule.get("statsText", "")),
                    json.dumps(rule.get("params") or {}, ensure_ascii=False),
                    str(rule.get("createdAt") or utc_now_iso()),
                ),
            )

    def list_rules_library(self) -> list[dict[str, Any]]:
        with _LOCK, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM rules_library ORDER BY CASE WHEN source='book' THEN 0 ELSE 1 END, created_at DESC"
            ).fetchall()
            out: list[dict[str, Any]] = []
            for r in rows:
                out.append(
                    {
                        "id": r["id"],
                        "source": r["source"],
                        "versionId": r["version_id"],
                        "title": r["title"],
                        "category": r["category"],
                        "description": r["description"],
                        "diagramType": r["diagram_type"],
                        "status": r["status"],
                        "statsText": r["stats_text"],
                        "params": json.loads(r["params_json"]) if r["params_json"] else {},
                        "createdAt": r["created_at"],
                    }
                )
            return out

    def add_evolution_entry(self, entry: dict[str, Any]) -> None:
        with _LOCK, self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO evolution_log
                (id, version_id, parent_id, created_at, summary_ar, changes_json, before_json, after_json, genome_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(entry["id"]),
                    str(entry["versionId"]),
                    str(entry.get("parentId") or ""),
                    str(entry.get("createdAt") or utc_now_iso()),
                    str(entry["summaryAr"]),
                    json.dumps(entry.get("changes") or [], ensure_ascii=False),
                    json.dumps(entry.get("before") or {}, ensure_ascii=False),
                    json.dumps(entry.get("after") or {}, ensure_ascii=False),
                    json.dumps(entry.get("genome") or {}, ensure_ascii=False),
                ),
            )

    def list_evolution_log(self, limit: int = 50) -> list[dict[str, Any]]:
        with _LOCK, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM evolution_log ORDER BY created_at DESC, rowid DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
            return [
                {
                    "id": r["id"],
                    "versionId": r["version_id"],
                    "parentId": r["parent_id"],
                    "createdAt": r["created_at"],
                    "summaryAr": r["summary_ar"],
                    "changes": json.loads(r["changes_json"]),
                    "before": json.loads(r["before_json"]),
                    "after": json.loads(r["after_json"]),
                    "genome": json.loads(r["genome_json"]),
                }
                for r in rows
            ]

    def list_shadow_trades(self, version_id: str | None = None, limit: int = 200) -> list[dict[str, Any]]:
        with _LOCK, self._connect() as conn:
            if version_id:
                rows = conn.execute(
                    "SELECT * FROM shadow_trades WHERE version_id = ? ORDER BY exit_iso DESC, rowid DESC LIMIT ?",
                    (version_id, int(limit)),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM shadow_trades ORDER BY exit_iso DESC, rowid DESC LIMIT ?",
                    (int(limit),),
                ).fetchall()
            return [dict(r) for r in rows]

    def compute_shadow_stats(self, version_id: str) -> dict[str, Any]:
        with _LOCK, self._connect() as conn:
            rows = conn.execute(
                "SELECT net_r, outcome FROM shadow_trades WHERE version_id = ? ORDER BY rowid ASC",
                (version_id,),
            ).fetchall()
        cnt = len(rows)
        wins = 0
        losses = 0
        gross_win = 0.0
        gross_loss = 0.0
        cum = 0.0
        peak = 0.0
        max_dd = 0.0
        for r in rows:
            val = float(r["net_r"])
            if val > 0:
                wins += 1
                gross_win += val
            else:
                losses += 1
                gross_loss += abs(val)
            cum += val
            if cum > peak:
                peak = cum
            dd = peak - cum
            if dd > max_dd:
                max_dd = dd
        wr = (wins / cnt * 100.0) if cnt > 0 else 0.0
        exp_r = (cum / cnt) if cnt > 0 else 0.0
        pf = (gross_win / gross_loss) if gross_loss > 1e-6 else (99.0 if gross_win > 0 else 0.0)
        return {
            "trades": cnt,
            "wins": wins,
            "losses": losses,
            "winRatePct": round(wr, 1),
            "netR": round(cum, 2),
            "expectancyR": round(exp_r, 3),
            "profitFactor": round(pf, 2),
            "maxDrawdownR": round(max_dd, 2),
        }


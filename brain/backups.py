"""Automatic timestamped local backup manager for D:\\XAUUSD_AI\\data\\backups\\.

Safely snapshots:
- data/xauusd_ai.db (SQLite consistent online backup API — safe even under WAL!)
- config.json
- models/champion/ (if present)

Automatically keeps only the latest `keep` ZIP archives so disk space stays clean.
"""

from __future__ import annotations

import json
import sqlite3
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")


def create_backup(
    app_home: Path,
    db_path: Path,
    config_path: Path,
    models_root: Path,
    reason: str = "manual",
    keep: int = 10,
) -> dict[str, Any]:
    backups_dir = app_home / "data" / "backups"
    backups_dir.mkdir(parents=True, exist_ok=True)
    safe_reason = "".join(c if c.isalnum() or c in "-_" else "_" for c in reason)[:32] or "auto"
    zip_name = f"backup_{_stamp()}_{safe_reason}.zip"
    zip_path = backups_dir / zip_name

    included: list[str] = []
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        # 1) Consistent SQLite snapshot (handles WAL safely)
        if db_path.exists():
            with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tmp:
                tmp_db = Path(tmp.name)
            try:
                src = sqlite3.connect(str(db_path), timeout=30.0)
                dst = sqlite3.connect(str(tmp_db))
                with dst:
                    src.backup(dst)
                dst.close()
                src.close()
                zf.write(tmp_db, arcname="data/xauusd_ai.db")
                included.append("data/xauusd_ai.db")
            finally:
                try:
                    tmp_db.unlink(missing_ok=True)
                except Exception:
                    pass

        # 2) Config file
        if config_path.exists():
            zf.write(config_path, arcname="config.json")
            included.append("config.json")

        # 3) Current Champion model artifacts (if any)
        champ_dir = models_root / "champion"
        if champ_dir.exists():
            for fp in sorted(champ_dir.rglob("*")):
                if fp.is_file():
                    rel = fp.relative_to(models_root).as_posix()
                    zf.write(fp, arcname=f"models/{rel}")
                    included.append(f"models/{rel}")

        meta = {
            "createdAt": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
            "reason": reason,
            "included": included,
        }
        zf.writestr("backup_meta.json", json.dumps(meta, ensure_ascii=False, indent=2))

    # Rotate old backups
    pruned = 0
    archives = sorted(backups_dir.glob("backup_*.zip"), key=lambda p: p.stat().st_mtime, reverse=True)
    for old in archives[max(3, int(keep)):]:
        try:
            old.unlink(missing_ok=True)
            pruned += 1
        except Exception:
            pass

    size_kb = round(zip_path.stat().st_size / 1024.0, 1) if zip_path.exists() else 0.0
    return {
        "name": zip_name,
        "path": str(zip_path),
        "reason": reason,
        "sizeKb": size_kb,
        "includedCount": len(included),
        "prunedCount": pruned,
        "createdAt": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
    }


def list_backups(app_home: Path) -> list[dict[str, Any]]:
    backups_dir = app_home / "data" / "backups"
    if not backups_dir.exists():
        return []
    out: list[dict[str, Any]] = []
    for p in sorted(backups_dir.glob("backup_*.zip"), key=lambda x: x.stat().st_mtime, reverse=True):
        reason = "auto"
        created = datetime.fromtimestamp(p.stat().st_mtime, tz=timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
        try:
            with zipfile.ZipFile(p, "r") as zf:
                if "backup_meta.json" in zf.namelist():
                    meta = json.loads(zf.read("backup_meta.json").decode("utf-8"))
                    reason = str(meta.get("reason", "auto"))
                    created = str(meta.get("createdAt", created))
        except Exception:
            pass
        out.append(
            {
                "name": p.name,
                "reason": reason,
                "sizeKb": round(p.stat().st_size / 1024.0, 1),
                "createdAt": created,
            }
        )
    return out


def restore_backup(
    app_home: Path,
    name: str,
    db_path: Path,
    config_path: Path,
    models_root: Path,
) -> dict[str, Any]:
    backups_dir = (app_home / "data" / "backups").resolve()
    safe_name = Path(name).name
    target = (backups_dir / safe_name).resolve()
    if not str(target).startswith(str(backups_dir)) or not target.exists():
        raise FileNotFoundError(f"Backup not found: {safe_name}")

    restored: list[str] = []
    with zipfile.ZipFile(target, "r") as zf:
        names = set(zf.namelist())
        if "config.json" in names:
            config_path.write_bytes(zf.read("config.json"))
            restored.append("config.json")
        if "data/xauusd_ai.db" in names:
            db_path.parent.mkdir(parents=True, exist_ok=True)
            # Clean stale WAL/SHM before replacing
            for suffix in ("-wal", "-shm"):
                side = Path(str(db_path) + suffix)
                if side.exists():
                    try:
                        side.unlink()
                    except Exception:
                        pass
            db_path.write_bytes(zf.read("data/xauusd_ai.db"))
            restored.append("data/xauusd_ai.db")
        for member in names:
            if member.startswith("models/champion/") and not member.endswith("/"):
                rel = member[len("models/"):]
                dest = (models_root / rel).resolve()
                if str(dest).startswith(str(models_root.resolve())):
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(zf.read(member))
                    restored.append(member)

    return {"ok": True, "name": safe_name, "restored": restored}

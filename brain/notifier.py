"""Audit file logger + optional SSRF-guarded WhatsApp webhook notifier."""

from __future__ import annotations

import ipaddress
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote, urlparse

import httpx


def _is_safe_public_url(raw_url: str) -> bool:
    try:
        parsed = urlparse(raw_url)
        if parsed.scheme not in ("http", "https"):
            return False
        host = (parsed.hostname or "").lower()
        if not host or host in ("localhost", "0.0.0.0", "::1"):
            return False
        try:
            ip = ipaddress.ip_address(host)
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
                return False
        except ValueError:
            pass
        return True
    except Exception:
        return False


class Notifier:
    def __init__(self, logs_dir: Path) -> None:
        self.logs_dir = logs_dir
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.system_log = self.logs_dir / "system.log"
        self.audit_jsonl = self.logs_dir / "audit_events.jsonl"

    def write_log(self, line: str) -> None:
        ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
        try:
            with self.system_log.open("a", encoding="utf-8") as fh:
                fh.write(f"{ts} | {line}\n")
        except Exception:
            pass

    def append_audit(self, event: dict) -> None:
        try:
            with self.audit_jsonl.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(event, ensure_ascii=False) + "\n")
        except Exception:
            pass

    def is_webhook_configured(self) -> bool:
        return bool(os.getenv("WHATSAPP_WEBHOOK_URL", "").strip())

    def send_optional_webhook(self, message: str) -> tuple[bool, str]:
        tpl = os.getenv("WHATSAPP_WEBHOOK_URL", "").strip()
        if not tpl:
            return False, "WHATSAPP_WEBHOOK_URL is not configured in .env"
        encoded = quote(message, safe="")
        target = tpl.replace("{MSG}", encoded) if "{MSG}" in tpl else f"{tpl}{'&' if '?' in tpl else '?'}text={encoded}"
        if not _is_safe_public_url(target):
            return False, "Webhook URL blocked (must be public http/https URL)"
        try:
            with httpx.Client(timeout=5.0) as client:
                resp = client.get(target)
                if 200 <= resp.status_code < 300:
                    return True, "Webhook sent"
                return False, f"HTTP {resp.status_code}"
        except Exception as exc:
            self.write_log(f"Webhook failed: {exc}")
            return False, "Network error"

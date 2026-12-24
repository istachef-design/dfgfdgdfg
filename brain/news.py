"""Daily Economic News & Official Gold Market Holidays Engine.

- Fetches live weekly economic calendar JSON from FairEconomy's public feed
  (reliable alternative to Investing.com, which actively blocks bots via Cloudflare).
- Supports manual JSON/CSV upload as an optional offline fallback.
- Built-in official US/Gold market holidays calendar (computes movable holidays too:
  MLK Day, Presidents Day, Good Friday, Memorial Day, Juneteenth, Labor Day,
  Thanksgiving, Christmas, New Year).
- Enforces configurable High-Impact News Blackout (default: 5 min before / 5 min after).
"""

from __future__ import annotations

import csv
import io
import json
import threading
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx

CALENDAR_URLS = (
    "https://nfs.faireconomy.media/ff_calendar_thisweek.json",
    "https://nfs.faireconomy.media/ff_calendar_nextweek.json",
)

GOLD_IMPACT_MAP_AR: dict[str, tuple[str, str]] = {
    "non-farm": ("تقرير الوظائف الأمريكية (NFP)", "تذبذب عنيف جداً غالباً على الذهب — إذا جاء أقوى من المتوقع يضغط على الذهب هبوطاً والعكس."),
    "payroll": ("تقرير الوظائف الأمريكية (NFP)", "تذبذب عنيف جداً غالباً على الذهب — إذا جاء أقوى من المتوقع يضغط على الذهب هبوطاً والعكس."),
    "cpi": ("التضخم الأمريكي (CPI)", "أقوى محرّك للذهب — ارتفاع التضخم قد يضغط هبوطاً عبر رفع توقعات الفائدة، أو يرفعه كملاذ."),
    "fomc": ("قرار الفيدرالي / محضر الفائدة", "انفجار سعري واسع وانزلاق مرتفع — تجنّب فتح صفقات جديدة قبل وبعد الإعلان."),
    "federal funds": ("قرار سعر الفائدة الأمريكي", "ارتفاع الفائدة سلبي للذهب غالباً، وتثبيتها أو خفضها يدعم الصعود."),
    "powell": ("خطاب رئيس الفيدرالي (باول)", "كلمة واحدة قد تحرّك الذهب عشرات الدولارات خلال دقائق."),
    "pce": ("مؤشر الإنفاق الاستهلاكي الأساسي (PCE)", "مقياس التضخم المفضّل للفيدرالي — يؤثر بقوة على الدولار والذهب."),
    "ppi": ("مؤشر أسعار المنتجين (PPI)", "مؤشر مبكر للتضخم يحرّك الذهب بقوة عند صدور مفاجآت."),
    "gdp": ("الناتج المحلي الإجمالي (GDP)", "نمو أقوى يدعم الدولار ويضغط على الذهب؛ نمو أضعف يدعم الذهب."),
    "retail sales": ("مبيعات التجزئة الأمريكية", "تقيس قوة المستهلك الأمريكي وتؤثر مباشرة على الدولار والذهب."),
    "unemployment": ("معدل البطالة / إعانات البطالة", "ارتفاع البطالة يدعم الذهب عادةً بسبب ضعف الدولار وتوقعات التيسير."),
    "ism": ("مؤشر مديري المشتريات (ISM)", "يعكس نشاط الاقتصاد الأمريكي ويحرّك الذهب خلال دقائق الصدور."),
    "jolts": ("فرص العمل (JOLTS)", "مؤشر مهم لحرارة سوق العمل الأمريكي ويؤثر على توقعات الفائدة."),
    "adp": ("توظيف القطاع الخاص (ADP)", "تمهيد لتقرير الوظائف ويسبب قفزات سريعة على الذهب."),
}


def _easter_sunday(year: int) -> date:
    """Computes Gregorian Easter Sunday (Meeus/Jones/Butcher algorithm)."""
    a = year % 19
    b = year // 100
    c = year % 100
    d = b // 4
    e = b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i = c // 4
    k = c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = ((h + l - 7 * m + 114) % 31) + 1
    return date(year, month, day)


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    d = date(year, month, 1)
    shift = (weekday - d.weekday()) % 7
    return d + timedelta(days=shift + 7 * (n - 1))


def _last_weekday(year: int, month: int, weekday: int) -> date:
    nxt = date(year + 1, 1, 1) if month == 12 else date(year, month + 1, 1)
    d = nxt - timedelta(days=1)
    while d.weekday() != weekday:
        d -= timedelta(days=1)
    return d


def get_official_holidays(year: int) -> list[dict[str, str]]:
    """Official global/US market holidays that freeze or thin out Gold (XAUUSD) liquidity."""
    easter = _easter_sunday(year)
    good_friday = easter - timedelta(days=2)
    items = [
        (date(year, 1, 1), "رأس السنة الميلادية", "full_close"),
        (_nth_weekday(year, 1, 0, 3), "يوم مارتن لوثر كينغ (الولايات المتحدة)", "early_close"),
        (_nth_weekday(year, 2, 0, 3), "يوم الرؤساء (الولايات المتحدة)", "early_close"),
        (good_friday, "الجمعة العظيمة (إغلاق أسواق الذهب)", "full_close"),
        (_last_weekday(year, 5, 0), "يوم الذكرى (الولايات المتحدة)", "early_close"),
        (date(year, 6, 19), "يوم التحرير Juneteenth (أمريكا)", "early_close"),
        (date(year, 7, 4), "عيد الاستقلال الأمريكي", "early_close"),
        (_nth_weekday(year, 9, 0, 1), "عيد العمال الأمريكي", "early_close"),
        (_nth_weekday(year, 11, 3, 4), "عيد الشكر الأمريكي", "early_close"),
        (date(year, 12, 24), "عشية عيد الميلاد (سيولة ضعيفة جداً)", "early_close"),
        (date(year, 12, 25), "عيد الميلاد (إغلاق كامل)", "full_close"),
        (date(year, 12, 31), "ليلة رأس السنة (سيولة ضعيفة)", "early_close"),
    ]
    return [
        {"date": d.isoformat(), "nameAr": name, "severity": sev}
        for d, name, sev in sorted(items, key=lambda x: x[0])
    ]


def _translate_impact_ar(title: str) -> tuple[str, str]:
    low = title.lower()
    for kw, (ar_name, ar_eff) in GOLD_IMPACT_MAP_AR.items():
        if kw in low:
            return ar_name, ar_eff
    return title, "خبر اقتصادي أمريكي — قد يسبّب حركة مفاجئة في الدولار والذهب عند الصدور."


def _parse_iso_to_utc(raw: str) -> datetime | None:
    if not raw:
        return None
    try:
        s = raw.strip().replace("Z", "+00:00")
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except Exception:
        return None


class NewsCalendarManager:
    def __init__(self, cache_path: Path) -> None:
        self.cache_path = cache_path
        self._lock = threading.Lock()
        self._events: list[dict[str, Any]] = []
        self._last_fetch_ts: float = 0.0
        self._source: str = "offline"
        self._last_error: str | None = None
        self._load_cache()

    def _load_cache(self) -> None:
        if not self.cache_path.exists():
            return
        try:
            data = json.loads(self.cache_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                self._events = list(data.get("events") or [])
                self._last_fetch_ts = float(data.get("lastFetchTs") or 0.0)
                self._source = str(data.get("source") or "cache")
        except Exception:
            pass

    def _save_cache(self) -> None:
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(
                json.dumps(
                    {
                        "events": self._events,
                        "lastFetchTs": self._last_fetch_ts,
                        "source": self._source,
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
        except Exception:
            pass

    def refresh_from_web(self) -> dict[str, Any]:
        """Pull real weekly economic calendar JSON (free mirror, zero API key)."""
        collected: list[dict[str, Any]] = []
        err: str | None = None
        headers = {"User-Agent": "XAUUSD-AI-LocalBrain/5.0"}
        try:
            with httpx.Client(timeout=10.0, follow_redirects=True, headers=headers) as client:
                for url in CALENDAR_URLS:
                    try:
                        r = client.get(url)
                        if r.status_code != 200:
                            continue
                        rows = r.json()
                        if not isinstance(rows, list):
                            continue
                        for row in rows:
                            if not isinstance(row, dict):
                                continue
                            cur = str(row.get("country") or "").upper()
                            if cur not in ("USD", "XAU", "EUR"):
                                continue
                            imp_raw = str(row.get("impact") or "Low").capitalize()
                            if imp_raw == "Holiday":
                                imp = "Holiday"
                            elif imp_raw == "High":
                                imp = "High"
                            elif imp_raw == "Medium":
                                imp = "Medium"
                            else:
                                imp = "Low"
                            # Keep all USD events, plus High EUR/XAU events
                            if cur != "USD" and imp not in ("High", "Holiday"):
                                continue
                            dt = _parse_iso_to_utc(str(row.get("date") or ""))
                            if not dt:
                                continue
                            title = str(row.get("title") or "").strip()
                            ar_name, ar_eff = _translate_impact_ar(title)
                            if imp == "Holiday":
                                ar_eff = "عطلة رسمية — يُفضّل إيقاف التداول بسبب ضعف السيولة."
                            collected.append(
                                {
                                    "id": f"{cur}-{int(dt.timestamp())}-{title[:24]}",
                                    "tsSec": int(dt.timestamp()),
                                    "date": dt.strftime("%Y-%m-%d"),
                                    "timeUtc": dt.strftime("%H:%M"),
                                    "currency": cur,
                                    "impact": imp,
                                    "title": title,
                                    "titleAr": ar_name,
                                    "effectAr": ar_eff,
                                    "forecast": str(row.get("forecast") or ""),
                                    "previous": str(row.get("previous") or ""),
                                }
                            )
                    except Exception as inner:
                        err = str(inner)
        except Exception as exc:
            err = str(exc)

        if collected:
            # Deduplicate by id and sort chronologically
            seen: dict[str, dict[str, Any]] = {}
            for e in collected:
                seen[e["id"]] = e
            with self._lock:
                self._events = sorted(seen.values(), key=lambda x: x["tsSec"])
                self._last_fetch_ts = time.time()
                self._source = "faireconomy_live"
                self._last_error = None
                self._save_cache()
            return {"ok": True, "count": len(self._events), "source": self._source}

        with self._lock:
            self._last_error = err or "تعذّر الوصول لمصدر الأخبار حالياً (تعمل الحماية بالعطلات المدمجة والذاكرة المحلية)."
        return {"ok": False, "count": len(self._events), "error": self._last_error, "source": self._source}

    def import_manual_csv(self, raw_text: str) -> int:
        """Optional manual CSV import (columns: date,time,currency,impact,title,forecast,previous)."""
        reader = csv.DictReader(io.StringIO(raw_text))
        added: list[dict[str, Any]] = []
        for row in reader:
            try:
                d_s = (row.get("date") or "").strip()
                t_s = (row.get("time") or "12:30").strip()
                dt = _parse_iso_to_utc(f"{d_s}T{t_s}:00Z")
                if not dt:
                    continue
                cur = (row.get("currency") or "USD").strip().upper()
                imp = (row.get("impact") or "High").strip().capitalize()
                title = (row.get("title") or "News Event").strip()
                ar_name, ar_eff = _translate_impact_ar(title)
                added.append(
                    {
                        "id": f"man-{cur}-{int(dt.timestamp())}-{title[:20]}",
                        "tsSec": int(dt.timestamp()),
                        "date": dt.strftime("%Y-%m-%d"),
                        "timeUtc": dt.strftime("%H:%M"),
                        "currency": cur,
                        "impact": imp,
                        "title": title,
                        "titleAr": ar_name,
                        "effectAr": ar_eff,
                        "forecast": (row.get("forecast") or "").strip(),
                        "previous": (row.get("previous") or "").strip(),
                    }
                )
            except Exception:
                continue
        if added:
            with self._lock:
                merged = {e["id"]: e for e in self._events}
                for e in added:
                    merged[e["id"]] = e
                self._events = sorted(merged.values(), key=lambda x: x["tsSec"])
                self._last_fetch_ts = time.time()
                self._source = "manual_csv"
                self._save_cache()
        return len(added)

    def get_trade_shield_status(
        self,
        now_utc: datetime | None = None,
        before_min: int = 5,
        after_min: int = 5,
    ) -> dict[str, Any]:
        """Check whether trading MUST pause right now due to Holiday or High-Impact News (±5 min)."""
        now = now_utc or datetime.now(timezone.utc)
        now_ts = int(now.timestamp())
        today_iso = now.strftime("%Y-%m-%d")

        # 1) Official Holiday check
        holidays_all = get_official_holidays(now.year) + get_official_holidays(now.year + 1)
        today_holiday = next((h for h in holidays_all if h["date"] == today_iso), None)
        upcoming_holidays = [h for h in holidays_all if h["date"] >= today_iso][:6]

        # 2) News events check
        with self._lock:
            evts = list(self._events)

        today_events = [e for e in evts if e["date"] == today_iso]
        week_events = [e for e in evts if e["tsSec"] >= now_ts - 3600][:40]

        active_news = None
        next_high_news = None
        b_sec = max(1, int(before_min)) * 60
        a_sec = max(1, int(after_min)) * 60

        for e in evts:
            if e["impact"] not in ("High", "Holiday"):
                continue
            if e["impact"] == "Holiday" and e["date"] == today_iso and today_holiday is None:
                today_holiday = {"date": today_iso, "nameAr": e["titleAr"], "severity": "early_close"}
                continue
            if e["impact"] == "High":
                diff = e["tsSec"] - now_ts
                if -a_sec <= diff <= b_sec:
                    active_news = {**e, "secondsDelta": diff}
                elif diff > 0 and next_high_news is None:
                    next_high_news = {**e, "minutesAway": round(diff / 60.0, 1)}

        blocked = False
        reason_code = "CLEAR"
        reason_ar = "الأوضاع الإخبارية طبيعية — التداول مسموح."

        if today_holiday and today_holiday["severity"] == "full_close":
            blocked = True
            reason_code = "HOLIDAY_PAUSE"
            reason_ar = f"توقف تلقائي: عطلة رسمية ({today_holiday['nameAr']})."
        elif active_news is not None:
            blocked = True
            reason_code = "NEWS_BLACKOUT"
            reason_ar = f"توقف حماية الأخبار (±{before_min}/{after_min} د): {active_news['titleAr']}."
        elif today_holiday:
            reason_code = "HOLIDAY_CAUTION"
            reason_ar = f"تنبيه سيولة ضعيفة: {today_holiday['nameAr']}."

        return {
            "blocked": blocked,
            "reasonCode": reason_code,
            "reasonAr": reason_ar,
            "beforeMin": int(before_min),
            "afterMin": int(after_min),
            "todayHoliday": today_holiday,
            "activeNews": active_news,
            "nextHighNews": next_high_news,
            "todayEvents": today_events,
            "upcomingEvents": week_events,
            "upcomingHolidays": upcoming_holidays,
            "source": self._source,
            "lastFetchIso": datetime.fromtimestamp(self._last_fetch_ts, tz=timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z") if self._last_fetch_ts > 0 else None,
            "lastError": self._last_error,
        }

"""SQLite (当日の運用データ) の接続と時刻の共通処理。"""
from __future__ import annotations

import sqlite3
from datetime import date, datetime, timedelta, timezone
from importlib import resources
from pathlib import Path

from . import config

JST = timezone(timedelta(hours=9))


def now() -> datetime:
    return datetime.now(JST)


def now_jst() -> str:
    return now().isoformat(timespec="seconds")


def today_jst() -> str:
    return now().date().isoformat()


def shift(day: str, days: int) -> str:
    """日付の文字列を days 日ずらす。"""
    return (date.fromisoformat(day) + timedelta(days=days)).isoformat()


def parse_closed(text: str) -> datetime:
    return datetime.fromisoformat(text).replace(tzinfo=JST)


def connect(path: Path | str | None = None) -> sqlite3.Connection:
    path = path or config.DB_PATH
    if str(path) != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path, timeout=60)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA journal_mode = WAL")
    con.executescript(resources.files("kyotei_ai").joinpath("schema.sql").read_text(encoding="utf-8"))
    return con

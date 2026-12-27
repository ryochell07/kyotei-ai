"""礼儀正しい HTTP クライアント。robots.txt の遵守、間隔、上限、再試行、取得履歴、拒否されたときの待機を一元管理する。"""
from __future__ import annotations

import logging
import sqlite3
import time
from datetime import datetime, timedelta
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

import requests

from . import config
from .db import now, now_jst, today_jst
from .redact import mask_text

log = logging.getLogger(__name__)


class FetchStop(RuntimeError):
    """サイト側の拒否、または要求数の上限。実行全体を止め、回避しない。"""


class FetchLimit(FetchStop):
    """要求数の上限に到達。異常ではなく、次回の実行で続きを取得する。"""


class FetchFailed(RuntimeError):
    """再試行しても取得できなかった。"""


class NotFound(FetchFailed):
    """404。まだ公開されていない、または存在しない。"""


class PoliteClient:
    def __init__(self, source: str, conf: dict, con: sqlite3.Connection | None = None, session=None,
                 max_requests: int = 400, max_per_day: int | None = None, retries: int = 3, sleep=time.sleep):
        self.source, self.conf, self.con = source, conf, con
        self.session = session or requests.Session()
        self.session.headers["User-Agent"] = config.USER_AGENT
        self.min_interval = float(conf.get("min_interval_sec", 3.0))
        self.max_requests, self.max_per_day, self.retries, self.sleep = max_requests, max_per_day, retries, sleep
        self.requests_made = 0
        self.last_headers: dict = {}
        self._last = 0.0
        self._robots: dict[str, RobotFileParser] = {}

    # --- 許可の判定 ---
    def _robots_for(self, url: str) -> RobotFileParser:
        p = urlparse(url)
        base = f"{p.scheme}://{p.netloc}"
        if base not in self._robots:
            self._throttle()
            try:
                r = self.session.get(base + "/robots.txt", timeout=60, allow_redirects=False)
            except requests.RequestException:
                raise FetchFailed("robots.txt を確認できません") from None
            if r.status_code in (401, 403, 429):
                self._refuse(r.status_code, base + "/robots.txt")
            if r.status_code not in (200, 404, 410):
                raise FetchFailed(f"robots.txt HTTP {r.status_code}")   # 不明なら取得しない
            rp = RobotFileParser()
            rp.parse(r.text.splitlines() if r.status_code == 200 else [])
            delay = rp.crawl_delay(config.USER_AGENT)
            if delay:
                self.min_interval = max(self.min_interval, float(delay))
            self._robots[base] = rp
        return self._robots[base]

    def _check(self, url: str) -> None:
        if not self.conf.get("enabled"):
            raise FetchStop(f"{self.source}: 無効化されています")
        if self.con is not None:
            row = self.con.execute("SELECT http_status, until_at FROM fetch_cooldown WHERE source=?", (self.source,)).fetchone()
            if row and datetime.fromisoformat(row["until_at"]) > now():
                raise FetchStop(f"{self.source}: 前回の拒否 (HTTP {row['http_status']}) により {row['until_at']} まで待機中")
            if self.max_per_day is not None:
                n = self.con.execute("SELECT COUNT(*) FROM fetch_log WHERE source=? AND fetched_at>=?", (self.source, today_jst())).fetchone()[0]
                if n >= self.max_per_day:
                    raise FetchLimit(f"{self.source}: 1日の上限 {self.max_per_day} 件に到達")
        if self.conf.get("api"):
            return                                                    # 公開 API は robots.txt ではなく API の利用制限に従う
        if not self._robots_for(url).can_fetch(config.USER_AGENT, url):
            raise FetchStop(f"{self.source}: robots.txt で禁止されています")

    def _refuse(self, status: int, url: str) -> None:
        until = (now() + timedelta(hours=1 if status == 429 else 12)).isoformat(timespec="seconds")
        if self.con is not None:
            self.con.execute("INSERT OR REPLACE INTO fetch_cooldown VALUES (?,?,?)", (self.source, status, until))
        self._log(url, status, 0, 1, False, "拒否されたため停止")
        raise FetchStop(f"{self.source}: HTTP {status}。{until} まで要求しません")

    # --- 取得 ---
    def _throttle(self) -> None:
        wait = self.min_interval - (time.monotonic() - self._last)
        if wait > 0:
            self.sleep(wait)

    def _log(self, url, status, size, attempts, ok, error=None) -> None:
        if self.con is not None:
            self.con.execute("INSERT INTO fetch_log(source,url,fetched_at,http_status,bytes,attempts,ok,error) VALUES (?,?,?,?,?,?,?,?)",
                             (self.source, url, now_jst(), status, size, attempts, int(ok), mask_text(error) if error else None))
            self.con.commit()

    def fetch(self, url: str, timeout: int = 90, headers: dict | None = None) -> bytes | None:
        """本文を返す。headers に If-None-Match を渡して変更がなければ None。応答ヘッダーは last_headers に残す。"""
        self._check(url)
        status, err, attempt = None, None, 0
        for attempt in range(1, self.retries + 1):
            if self.requests_made >= self.max_requests:
                raise FetchLimit(f"{self.source}: 1回の実行の上限 {self.max_requests} 件に到達")
            self._throttle()
            self.requests_made += 1
            try:
                r = self.session.get(url, timeout=timeout, headers=headers)
                status, self.last_headers = r.status_code, r.headers
                if status == 200:
                    self._log(url, status, len(r.content), attempt, True)
                    return r.content
                if status == 304:
                    self._log(url, status, 0, attempt, True)
                    return None
                if status in (401, 403, 429):
                    self._refuse(status, url)
                err = f"HTTP {status}"
                if status == 404:
                    self._log(url, status, 0, attempt, False, err)
                    raise NotFound(err)
                if status < 500:
                    break
            except requests.RequestException as e:
                err = type(e).__name__
            finally:
                self._last = time.monotonic()    # 応答を受け取ってから数える。遅いサイトに連続で要求しない
            self.sleep(min(60.0, 5.0 * 2 ** (attempt - 1)))
        self._log(url, status, 0, attempt, False, err)
        raise FetchFailed(f"{self.source}: {err}")


def client(source: str, con=None, **kw) -> PoliteClient:
    return PoliteClient(source, config.load_sources()["sources"][source], con, **{"max_requests": 3000, "max_per_day": 5000, **kw})

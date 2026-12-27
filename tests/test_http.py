import pytest

from kyotei_ai import db, http


class Resp:
    def __init__(self, status=200, content=b"ok", headers=None):
        self.status_code, self.content, self.text, self.headers = status, content, content.decode(), headers or {}


class Session:
    def __init__(self, plan):
        self.plan, self.headers, self.calls = plan, {}, []

    def get(self, url, **kw):
        self.calls.append((url, kw.get("headers")))
        r = self.plan(url) if callable(self.plan) else self.plan.pop(0)
        return r


def make(plan, con=None, **kw):
    s = Session(plan)
    return http.PoliteClient("t", {"enabled": True, "min_interval_sec": 0, **kw.pop("conf", {})}, con, s, sleep=lambda x: None, **kw), s


def test_refusal_stops_and_blocks_following_runs(home):
    con = db.connect()
    c, s = make([Resp(404, b""), Resp(403)], con)
    with pytest.raises(http.FetchStop):
        c.fetch("https://e.test/a")
    assert len(s.calls) == 2                       # 再試行しない
    c2, s2 = make([], con)
    with pytest.raises(http.FetchStop, match="待機中"):
        c2.fetch("https://e.test/a")
    assert s2.calls == []                          # 次の実行でも、待機時間が過ぎるまで1回も要求しない


def test_refused_robots_is_a_refusal(home):
    con = db.connect()
    c, s = make([Resp(403)], con)
    with pytest.raises(http.FetchStop):
        c.fetch("https://e.test/a")
    assert len(s.calls) == 1 and con.execute("SELECT COUNT(*) FROM fetch_cooldown").fetchone()[0] == 1


def test_robots_disallow():
    c, s = make([Resp(200, b"User-agent: *\nDisallow: /private")])
    with pytest.raises(http.FetchStop, match="robots"):
        c.fetch("https://e.test/private/x")
    assert len(s.calls) == 1


def test_limits_and_disabled():
    c, _ = make(lambda u: Resp(), max_requests=2)
    c.fetch("https://e.test/1")
    c.fetch("https://e.test/2")
    with pytest.raises(http.FetchLimit):
        c.fetch("https://e.test/3")
    c, s = make([], conf={"enabled": False})
    with pytest.raises(http.FetchStop, match="無効"):
        c.fetch("https://e.test/1")
    assert s.calls == []


def test_not_modified_returns_none():
    c, s = make([Resp(304, b"")], conf={"api": True})
    assert c.fetch("https://e.test/a", headers={"If-None-Match": "x"}) is None
    assert s.calls == [("https://e.test/a", {"If-None-Match": "x"})]


def test_official_site_is_not_used():
    """www.boatrace.jp は 2026-12-27 に自動取得を拒否した。取得先に加えない。"""
    from kyotei_ai import config
    assert "www.boatrace.jp/" not in (config.ROOT / "config" / "sources.yaml").read_text(encoding="utf-8")
    assert not [p for p in (config.ROOT / "src").rglob("*.py") if "www.boatrace.jp" in p.read_text(encoding="utf-8")]

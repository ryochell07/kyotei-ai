"""画面用データの作成と公開。暗号化してから data ブランチに置き、画面 (GitHub Pages) が読みにいく。

data ブランチは毎回、履歴のない1つのコミットに置き換える。古いデータは残らない。
"""
from __future__ import annotations

import base64
import gzip
import hashlib
import hmac
import json
import logging
import os
import subprocess

import numpy as np
import pandas as pd
import yaml
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC

from . import config, history, ledger, picks, train
from .db import now_jst, shift
from .probs import BETS, bet_probs
from .value import VALUE_BETS

log = logging.getLogger(__name__)
ITER, BRANCH, KEEP_DAYS, MIN_PASSPHRASE = 600_000, "data", 7, 8
PAST = config.ROOT / "config" / "picks_past.json"      # おすすめを過去のデータで測った成績 (固定)
VIEW = 2                    # 画面データの形を変えたら増やす。次の自動運転で全ファイルを作り直す
EV_PER_BET = 6
TOP = {"trifecta": 12, "trio": 6, "exacta": 8, "quinella": 6, "wide": 6}
_key: tuple[str, bytes, bytes] | None = None


def site_key() -> tuple[bytes, bytes]:
    """(salt, 鍵)。salt は合言葉と無関係な秘密から作り、全ファイルで共通にする (画面での鍵の計算が1回で済む)。"""
    global _key
    pw = os.environ.get("KYOTEI_SITE_PASSPHRASE", "")
    if len(pw) < MIN_PASSPHRASE:
        raise RuntimeError(f"KYOTEI_SITE_PASSPHRASE が設定されていないか、短すぎます ({MIN_PASSPHRASE}文字以上)")
    if _key is None or _key[0] != pw:
        from .state import key as state_key
        salt = hmac.new(state_key(), b"site-salt", hashlib.sha256).digest()[:16]
        _key = (pw, salt, PBKDF2HMAC(algorithm=hashes.SHA256(), length=32, salt=salt, iterations=ITER).derive(pw.encode()))
    return _key[1], _key[2]


def view_mark() -> str:
    """公開中の画面データが、今の合言葉・形・過去の成績で作られたものかを見分ける印。"""
    from .state import key as state_key
    past = PAST.read_text(encoding="utf-8") if PAST.exists() else ""
    return hmac.new(state_key(), f"view:{VIEW}:{ITER}:{os.environ.get('KYOTEI_SITE_PASSPHRASE', '')}:{past}".encode(), hashlib.sha256).hexdigest()[:16]


def encrypt(payload: dict) -> bytes:
    salt, key = site_key()
    iv = os.urandom(12)
    ct = AESGCM(key).encrypt(iv, gzip.compress(ledger.dumps(payload).encode(), 9), None)
    b = lambda x: base64.b64encode(x).decode()      # noqa: E731
    return json.dumps({"v": 1, "iter": ITER, "salt": b(salt), "iv": b(iv), "ct": b(ct)}).encode()


def _r(x, n: int = 4):
    return None if x is None or not np.isfinite(x) else round(float(x), n)


def _prediction(p: dict) -> dict:
    p120 = p["p120"]
    out = {"stage": p["stage"], "at": p["predicted_at"], "left": _r(p["minutes_to_close"], 1), "model": p["model_id"],
           "win": [_r(v) for v in bet_probs(p120, "win")], "top2": [_r(v) for v in bet_probs(p120, "place")],
           "top3": [_r(p120[(PERM_HAS[:, i])].sum()) for i in range(6)], "absent": [int(x) for x in p["absent"].split(",") if x]}
    out["pick"] = picks.for_page(p120, p["payouts"], p["stage"])
    out["bets"], out["ev"] = {}, []
    for b in VALUE_BETS:
        names, pb, pay = BETS[b][0], bet_probs(p120, b), p["payouts"][b]
        out["bets"][b] = [[names[i], _r(pb[i], 5), _r(pay[i], 1)] for i in np.argsort(-pb)[:TOP[b]] if pb[i] > 0]
        ev = pb * pay
        out["ev"] += [[b, names[i], _r(pb[i], 5), _r(pay[i], 1), _r(ev[i], 3)] for i in np.argsort(-ev)[:EV_PER_BET] if ev[i] >= 1.0]
    return out


PERM_HAS = np.array([[str(i + 1) in c.split("-") for i in range(6)] for c in BETS["trifecta"][0]])


def _result(rows: pd.DataFrame, pays: pd.DataFrame | None) -> dict | None:
    place = rows["place"].to_numpy(dtype=float)
    if not np.isfinite(place).any():
        return None
    out = {"place": [_r(v, 0) for v in place], "st": [_r(v, 2) for v in rows["st"].to_numpy(dtype=float)], "course": [_r(v, 0) for v in rows["course"].to_numpy(dtype=float)],
           "tech": _r(rows["technique"].iloc[0], 0), "refunds": str(rows["refunds"].iloc[0] or "") if pd.notna(rows["refunds"].iloc[0]) else "", "pay": {}}
    if pays is not None:
        for b, c, a in pays[["bet", "combo", "amount"]].itertuples(index=False):
            out["pay"].setdefault(b, []).append([c, int(a)])
    return out


def build_day(day: str, entries: pd.DataFrame, pays: pd.DataFrame, preds: dict[str, dict[str, dict]], note: str = "") -> dict:
    """1日分の画面データ。entries は当日の最新の表でも、確定後の履歴でもよい。"""
    f = entries.sort_values(["venue", "rno", "lane"], kind="stable")
    by_race = {str(k): g for k, g in pays.groupby(pays["race_id"].astype(str))} if len(pays) else {}
    races = []
    for rid, g in f.groupby(f["race_id"].astype(str), sort=False):
        h = g.iloc[0]
        text = lambda c: "" if pd.isna(h[c]) else str(h[c])      # noqa: E731
        r = {"id": rid, "v": int(h["venue"]), "r": int(h["rno"]), "c": text("closed_at")[11:16], "t": text("title"), "s": text("subtitle"),
             "g": _r(h["grade"], 0), "day": _r(h["day_no"], 0),
             "b": [{"n": "" if pd.isna(x["name"]) else str(x["name"]).replace("\u3000", " "), "cls": _r(x["cls"], 0), "w": _r(x["nat_win"], 2), "m": _r(x["motor2"], 1),
                    "st": _r(x["avg_st"], 2), "et": _r(x["ex_time"], 2), "es": _r(x["ex_st"], 2), "ec": _r(x["ex_course"], 0), "f": _r(x["f_count"], 0)}
                   for x in g.to_dict("records")],
             "wx": {k: _r(h[f"pv_{k}"], 1) for k in ("wind", "wdir", "wave", "weather")}}
        p = preds.get(rid, {})
        if p:
            r["p"] = _prediction(p.get("late") or p["base"])
            if "late" in p and "base" in p:
                r["p0"] = [_r(v) for v in bet_probs(p["base"]["p120"], "win")]
        res = _result(g, by_race.get(rid))
        if res:
            r["res"] = res
        races.append(r)
    return {"date": day, "gen": now_jst(), "note": note, "races": races}


def past_days(con, today: str) -> dict[str, dict]:
    out = {}
    for i in range(1, KEEP_DAYS):
        d = shift(today, -i)
        e = history.load(d, d)
        if len(e):
            preds = ledger.latest(con, d)
            if preds:                                     # 予測を出していない日は載せない
                out[d] = build_day(d, e, history.load_payouts(d, d), preds)
    return out


def watch_list(reports: dict) -> dict:
    """確認中の買い方と、検証の各期間・実際の運用での成績。"""
    conf = yaml.safe_load((config.ROOT / "config" / "watch.yaml").read_text(encoding="utf-8"))
    for w in conf["watch"]:
        w["past"] = {}
        for name, rep in reports.items():
            rows = ((rep or {}).get("stages", {}).get(w["stage"]) or {}).get("rows", [])
            w["past"][name] = next(({k: r[k] for k in ("n_bets", "hits", "roi", "lo", "hi")} for r in rows if r["bet"] == w["bet"] and r["strategy"] == f"ev{w['ev']:.1f}"), None)
    return conf


def build_stats(con, today: str) -> dict:
    def report(name):
        p = config.REPORTS / f"{name}.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
    fetch = [dict(r) for r in con.execute("""SELECT source, COUNT(*) n, SUM(ok) ok, MAX(CASE WHEN ok THEN fetched_at END) last_ok FROM fetch_log
             WHERE fetched_at >= ? GROUP BY source""", (shift(today, -7),))]
    hist = history.load(columns=["date", "race_id"])
    reps = {n: report(n) for n in ("selection", "backtest", "forward")}
    return {"gen": now_jst(), "models": train.registry()[:12], "backtest": reps["backtest"], "forward": reps["forward"], "watch": watch_list(reps),
            "picks": {**(json.loads(PAST.read_text(encoding="utf-8")) if PAST.exists() else {}),
                      "forward": {s: v.get("picks") for s, v in ((reps["forward"] or {}).get("stages") or {}).items()}}, "ledger": ledger.summary(con), "fetch": fetch,
            "hist": {"first": str(hist["date"].min()), "last": str(hist["date"].max()), "races": int(len(hist) // 6)}}


# --- 公開 ---
def _api(method: str, path: str, body: dict | None = None, ok404: bool = False) -> dict | None:
    r = subprocess.run(["gh", "api", "-X", method, path, *(["--input", "-"] if body is not None else [])],
                       input=json.dumps(body) if body is not None else None, capture_output=True, text=True, cwd=config.ROOT)
    if r.returncode:
        if ok404 and ("404" in r.stderr or "422" in r.stderr):
            return None
        raise RuntimeError(f"GitHub API {method}: {r.stderr.strip()[:200]}")
    return json.loads(r.stdout) if r.stdout.strip() else {}


def publish(files: dict[str, bytes], replace: bool = False) -> None:
    """files を data ブランチに置く。replace=True なら、それ以外のファイルを消す。"""
    repo = os.environ.get("GITHUB_REPOSITORY") or "{owner}/{repo}"
    ref = _api("GET", f"repos/{repo}/git/ref/heads/{BRANCH}", ok404=True)
    tree = {"tree": [{"path": p, "mode": "100644", "type": "blob",
                      "sha": _api("POST", f"repos/{repo}/git/blobs", {"content": base64.b64encode(b).decode(), "encoding": "base64"})["sha"]} for p, b in files.items()]}
    if ref and not replace:
        tree["base_tree"] = ref["object"]["sha"]
    t = _api("POST", f"repos/{repo}/git/trees", tree)
    c = _api("POST", f"repos/{repo}/git/commits", {"message": "data", "tree": t["sha"], "parents": []})
    if ref:
        _api("PATCH", f"repos/{repo}/git/refs/heads/{BRANCH}", {"sha": c["sha"], "force": True})
    else:
        _api("POST", f"repos/{repo}/git/refs", {"ref": f"refs/heads/{BRANCH}", "sha": c["sha"]})


def publish_all(con, today: str, entries: pd.DataFrame, pays: pd.DataFrame, note: str = "") -> list[str]:
    days = {today: build_day(today, entries, pays, ledger.latest(con, today), note), **past_days(con, today)}
    files = {f"days/{d}.json": encrypt(v) for d, v in days.items()}
    files["stats.json"] = encrypt(build_stats(con, today))
    files["index.json"] = json.dumps({"days": sorted(days, reverse=True)}).encode()
    publish(files, replace=True)
    return sorted(files)

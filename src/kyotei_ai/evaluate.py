"""予測の精度と回収率の評価。回収率は公式の実際の払戻だけで計算する。"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .gbm import Labels, race_dates
from .probs import BET_LABEL, BETS, bet_probs
from .picks import RANKS, choose
from .value import MEMBERS, VALUE_BETS

EV_STEPS = (1.0, 1.1, 1.2, 1.3, 1.5)
SINGLE = {b: np.array([[int(c) - 1 for c in n.split("-")] for n in BETS[b][0]]) for b in ("win", "place")}


def payoff(keys: pd.DataFrame, pays: pd.DataFrame, bet: str) -> tuple[np.ndarray, np.ndarray]:
    """(レース, 組番数) の払戻倍率と、有効な買い目か。返還艇を含む買い目と、不成立の賭式は対象外 (返金される)。"""
    head = keys.iloc[::6]
    index = pd.Series(np.arange(len(head)), index=head["race_id"].astype(str))
    names = {c: i for i, c in enumerate(BETS[bet][0])}
    w = pays[pays["bet"] == bet]
    race, combo = w["race_id"].astype(str).map(index), w["combo"].map(names)
    ok = (race.notna() & combo.notna()).to_numpy()
    out = np.zeros((len(head), len(names)))
    r, c = race[ok].astype(int).to_numpy(), combo[ok].astype(int).to_numpy()
    out[r, c] = w["amount"].to_numpy()[ok] / 100.0
    valid = np.zeros_like(out, dtype=bool)
    valid[np.unique(r)] = True
    members = {**MEMBERS, **SINGLE}[bet]
    for i, text in enumerate(head["refunds"].fillna("").astype(str)):
        if text:
            gone = [int(b) - 1 for b in text.split(",")]
            valid[i] &= ~np.isin(members, gone).any(axis=1)
    return out, valid


def roi_row(stake: np.ndarray, ret: np.ndarray, hits: int, dates: np.ndarray, n_boot: int = 1000) -> dict:
    """stake / ret はレースごと。区間は開催日を単位に再標本化する (同じ日のレースは独立でないため)。"""
    days, inv = np.unique(dates, return_inverse=True)
    s, r = np.bincount(inv, stake, len(days)), np.bincount(inv, ret, len(days))
    total = s.sum()
    if total == 0:
        return {"n_bets": 0, "hits": 0, "roi": None, "lo": None, "hi": None}
    pick = np.random.default_rng(0).integers(0, len(days), (n_boot, len(days)))
    bs, br = s[pick].sum(axis=1), r[pick].sum(axis=1)
    lo, hi = np.percentile(br[bs > 0] / bs[bs > 0], [2.5, 97.5])
    curve = np.cumsum(r - s)
    drawdown = float((np.maximum.accumulate(np.r_[0, curve]) - np.r_[0, curve]).max() * 100)
    return {"n_bets": int(total), "hits": int(hits), "roi": float(r.sum() / total), "lo": float(lo), "hi": float(hi), "max_drawdown": drawdown}


def accuracy(p120: np.ndarray, lab: Labels) -> dict:
    ok, rows = lab.y >= 0, np.arange(len(lab.y))
    win, first = bet_probs(p120, "win"), np.maximum(lab.order[:, 0], 0)
    y1 = np.eye(6)[first]
    top5 = np.argsort(-p120, axis=1)[:, :5]
    return {"n_races": int(ok.sum()),
            "win_ll": float(-np.log(np.maximum(win[rows, first], 1e-12))[ok].mean()),
            "win_brier": float(((win - y1) ** 2).sum(axis=1)[ok].mean()),
            "top1": float((win.argmax(axis=1) == first)[ok].mean()),
            "tri_ll": float(-np.log(np.maximum(p120[rows, np.maximum(lab.y, 0)], 1e-12))[ok].mean()),
            "tri_top1": float((p120.argmax(axis=1) == lab.y)[ok].mean()),
            "tri_top5": float((top5 == lab.y[:, None]).any(axis=1)[ok].mean())}


def pick_rows(p120: np.ndarray, expected: dict[str, np.ndarray], stage: str, pay: dict, dates: np.ndarray) -> list[dict]:
    """画面のおすすめ (1レース1点) を、そのとおりに買い続けたときの成績。kind は main=おすすめ、dream=3連単の1点。"""
    c, rows, out = choose(p120, expected, stage), np.arange(len(p120)), []
    got, stake = np.zeros(len(rows)), np.zeros(len(rows))
    for i, bet in enumerate(VALUE_BETS):
        amount, valid = pay[bet]
        s = rows[c.bet == i]
        v = valid[s, c.combo[s]]
        stake[s], got[s] = v, np.where(v, amount[s, c.combo[s]], 0.0)
    amount, valid = pay["trifecta"]
    top = p120.argmax(axis=1)
    dv = valid[rows, top]
    for kind, st, g, p in (("main", stake, got, c.p), ("dream", dv.astype(float), np.where(dv, amount[rows, top], 0.0), p120[rows, top])):
        for r, name in [*enumerate(RANKS), (None, "all")]:
            m = (st > 0) & ((c.rank == r) if r is not None else True)
            out.append({"kind": kind, "rank": name, "p": float(p[m].mean()) if m.any() else None, **roi_row(st * m, g * m, int((g[m] > 0).sum()), dates)})
    return out


def report(p120: np.ndarray, keys: pd.DataFrame, pays: pd.DataFrame, expected: dict[str, np.ndarray] | None = None, stage: str = "late") -> dict:
    """1つの期間の全成績。expected は賭式 → 当たったときの平均払戻の推定。"""
    lab, dates = Labels.of(keys), race_dates(keys)
    venue = keys["venue"].to_numpy()[::6]
    out = {"period": [str(min(dates)), str(max(dates))], "summary": accuracy(p120, lab), "rows": []}
    ok, rows = lab.y >= 0, np.arange(len(p120))
    base = np.bincount(lab.y[ok], minlength=120) + 1.0
    lane = np.bincount(lab.order[ok, 0], minlength=6)
    share = lane / ok.sum()
    out["summary"].update(lane1_rate=float(share[0]), lane_win_ll=float(-(share * np.log(np.maximum(share, 1e-12))).sum()),
                          lane_tri_ll=float(-np.log(base / base.sum())[lab.y[ok]].mean()))
    pay = {b: payoff(keys, pays, b) for b in BET_LABEL}
    for bet in BET_LABEL:
        amount, valid = pay[bet]
        pb = bet_probs(p120, bet)
        order = np.argsort(-pb, axis=1)
        for n in ((1, 3, 5, 10) if bet == "trifecta" else (1, 3) if bet in ("trio", "exacta", "quinella") else (1,)):
            idx = order[:, :n]
            v = valid[rows[:, None], idx]
            got = np.where(v, amount[rows[:, None], idx], 0.0)
            out["rows"].append({"strategy": f"top{n}", "bet": bet, **roi_row(v.sum(1).astype(float), got.sum(1), (got > 0).sum(), dates)})
        if bet == "win":
            v = valid[:, 0]
            out["rows"].append({"strategy": "lane1", "bet": bet, **roi_row(v.astype(float), np.where(v, amount[:, 0], 0), (amount[:, 0][v] > 0).sum(), dates)})
        if expected and bet in expected:
            ev = pb * expected[bet]
            for step in EV_STEPS:
                sel = (ev >= step) & valid
                got = np.where(sel, amount, 0.0)
                out["rows"].append({"strategy": f"ev{step:.1f}", "bet": bet, "avg_ev": float(ev[sel].mean()) if sel.any() else None,
                                    **roi_row(sel.sum(1).astype(float), got.sum(1), (got > 0).sum(), dates)})
    if expected:
        out["picks"] = pick_rows(p120, expected, stage, pay, dates)
    # 確率の校正 (1着)
    win = bet_probs(p120, "win")
    y1 = np.eye(6)[np.maximum(lab.order[:, 0], 0)]
    p, y = win[ok].ravel(), y1[ok].ravel()
    edges = np.array([0, .02, .05, .1, .15, .2, .3, .4, .5, .6, .7, .8, 1.0001])
    b = np.digitize(p, edges) - 1
    out["calibration"] = [{"p": float(p[b == i].mean()), "y": float(y[b == i].mean()), "n": int((b == i).sum())} for i in range(len(edges) - 1) if (b == i).sum() >= 30]
    amount, valid = pay["trifecta"]
    pick = p120.argmax(axis=1)
    hit1 = win.argmax(axis=1) == lab.order[:, 0]
    ll = -np.log(np.maximum(p120[rows, np.maximum(lab.y, 0)], 1e-12))
    t = pd.DataFrame({"m": [d[:7] for d in dates], "v": venue, "hit": hit1, "ll": ll, "lane1": lab.order[:, 0] == 0,
                      "ret": np.where(valid[rows, pick], amount[rows, pick], 0.0), "n": valid[rows, pick].astype(float)})[ok]
    for key, name in (("m", "monthly"), ("v", "by_venue")):
        g = t.groupby(key).agg(n=("hit", "size"), top1=("hit", "mean"), ll=("ll", "mean"), lane1=("lane1", "mean"), ret=("ret", "sum"), st=("n", "sum")).reset_index()
        out[name] = [{"key": str(r[key]), "n": int(r.n), "top1": float(r.top1), "tri_ll": float(r.ll), "lane1": float(r.lane1),
                      "tri_roi": float(r.ret / r.st) if r.st else None} for _, r in g.iterrows()]
    # 本命の勝率で分けたときの実際の1着率
    top = win.max(axis=1)
    out["confidence"] = []
    for lo, hi, name in ((0.7, 1.01, "堅い"), (0.5, 0.7, "普通"), (0.0, 0.5, "混戦")):
        s = ok & (top >= lo) & (top < hi)
        if s.any():
            out["confidence"].append({"name": name, "lo": lo, "n": int(s.sum()), "p": float(top[s].mean()), "hit": float(hit1[s].mean()),
                                      "tri_top5": float((np.argsort(-p120[s], axis=1)[:, :5] == lab.y[s][:, None]).any(axis=1).mean())})
    return out


def passed(row: dict, min_bets: int = 500) -> bool:
    """回収率100%超と言える基準。点数が十分で、95%区間の下限が100%を超えるもの。"""
    return bool(row["roi"] is not None and row["n_bets"] >= min_bets and row["lo"] > 1.0)


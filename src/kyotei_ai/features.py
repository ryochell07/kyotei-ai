"""特徴量。学習と本番の予測で同じ関数を使う。

過去成績は「そのレースの前日まで」の結果だけから計算する。同じ日の前のレースの結果も使わない。
締切の30分前ごろまで分からない列 (LATE) は、late モデルだけが使う。本番の進入・ST・着順・気象 (course / st / place / rs_*) は、
当該レースの行では一切使わない。tests/test_leakage.py が検査する。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

EPOCH = pd.Timestamp("2020-01-01")
DAYS = 8192                      # キーと日付を1つの整数にまとめるときの日付側の幅
POINTS = np.array([0, 10, 8, 6, 4, 2, 1], dtype=float)
STAGES = [("優勝戦", 1), ("準優", 2), ("ドリーム", 3), ("特選", 4), ("特賞", 4), ("選抜", 4), ("予選", 5), ("一般", 6)]
CATEGORICAL = ["venue", "stage", "grade"]
SHRINK = 20.0


def day_index(dates: pd.Series) -> np.ndarray:
    return (pd.to_datetime(dates.astype(str)) - EPOCH).dt.days.to_numpy()


def six(x: np.ndarray) -> np.ndarray:
    return x.reshape(-1, 6)


class AsOf:
    """キーごとの過去の合計。query は指定日より前 (当日を含まない) の行だけを足す。"""

    def __init__(self, key: np.ndarray, day: np.ndarray, values: dict[str, np.ndarray]):
        comp = key.astype(np.int64) * DAYS + day
        order = np.argsort(comp, kind="stable")
        self.comp = comp[order]
        self.cum = {k: np.concatenate([[0.0], np.cumsum(np.nan_to_num(v.astype(float))[order])]) for k, v in values.items()}
        self.last_day = np.concatenate([[-1], day[order]])
        self.last_key = np.concatenate([[-1], key[order]])

    def query(self, key: np.ndarray, day: np.ndarray, window: int | None = None) -> dict[str, np.ndarray]:
        k = key.astype(np.int64) * DAYS
        hi = np.searchsorted(self.comp, k + day, "left")
        lo = np.searchsorted(self.comp, k + (np.maximum(day - window, 0) if window else 0), "left")
        return {n: c[hi] - c[lo] for n, c in self.cum.items()}

    def days_since(self, key: np.ndarray, day: np.ndarray) -> np.ndarray:
        hi = np.searchsorted(self.comp, key.astype(np.int64) * DAYS + day, "left")
        return np.where(self.last_key[hi] == key, day - self.last_day[hi], np.nan)


def rate(total: np.ndarray, n: np.ndarray, prior=0.0, strength: float = 0.0) -> np.ndarray:
    """件数の少ない率を prior に寄せる。strength=0 なら単純平均 (0件は欠損)。"""
    with np.errstate(invalid="ignore", divide="ignore"):
        return (total + prior * strength) / (n + strength)


@dataclass
class RatingParams:
    k_racer: float = 0.045
    k_new: float = 0.25          # 出走の少ない選手は大きく動かす
    n_new: float = 25.0
    k_motor: float = 0.05
    motor_decay: float = 0.994   # 1日ごと。モーターの調子は半減期 約115日で薄れる
    k_lane: float = 0.004


def ratings(racer: np.ndarray, motor: np.ndarray, venue: np.ndarray, day: np.ndarray, order: np.ndarray, alive: np.ndarray,
            reset: np.ndarray, p: RatingParams = RatingParams()) -> dict[str, np.ndarray]:
    """相手・コース・モーターの強さを同時に推定する逐次レーティング。引数はすべて (レース, 6)。

    各レースには、その日の朝の時点の値を割り当てる。更新はその日の全レースが終わってからまとめて行う。
    order は1〜3着の艇の位置 (なければ -1)、reset はその日にモーターが新しくなった場なら True。"""
    n = len(racer)
    R, M = np.zeros(int(racer.max()) + 1), np.zeros(int(motor.max()) + 1)
    seen = np.zeros(len(R))
    L = np.tile(np.log(np.array([0.55, 0.14, 0.12, 0.10, 0.06, 0.03])), (int(venue.max()) + 1, 1))
    out = {k: np.empty((n, 6)) for k in ("rt_racer", "rt_motor", "rt_lane", "rt_n")}
    starts = np.flatnonzero(np.r_[True, day[1:] != day[:-1]])
    for a, b in zip(starts, np.r_[starts[1:], n]):
        r, m, v = racer[a:b], motor[a:b], venue[a:b]
        gap = day[a] - day[a - 1] if a else 1
        M *= p.motor_decay ** gap
        if reset[a:b].any():
            for w in np.unique(v[reset[a:b]]):
                M[w * 1000:(w + 1) * 1000] = 0.0
        out["rt_racer"][a:b], out["rt_motor"][a:b], out["rt_lane"][a:b], out["rt_n"][a:b] = R[r], M[m], L[v], seen[r]
        s, live, od = R[r] + M[m] + L[v], alive[a:b].copy(), order[a:b]
        grad, rows = np.zeros_like(s), np.arange(b - a)
        for k in range(3):
            pick = od[:, k]
            has = pick >= 0
            if not has.any():
                break
            z = np.where(live, s, -np.inf)
            e = np.exp(z - z.max(axis=1, keepdims=True))
            e /= e.sum(axis=1, keepdims=True)
            grad -= np.where(has[:, None], e, 0.0)
            grad[rows[has], pick[has]] += 1.0
            live[rows[has], pick[has]] = False
        kr = p.k_racer + p.k_new / (1.0 + seen[r] / p.n_new)
        np.add.at(R, r, kr * grad)
        np.add.at(M, m, p.k_motor * grad)
        np.add.at(L, v, p.k_lane * grad)
        np.add.at(seen, r, (od[:, :1] >= 0).astype(float) * np.ones(6))
    return out


def finish_order(place: np.ndarray) -> np.ndarray:
    """(レース, 6) の着順 → 1〜3着の艇の位置。3着まで確定していない分は -1。"""
    p = np.where((place >= 1) & (place <= 6), place, 99.0)
    idx = np.argsort(p, axis=1, kind="stable")[:, :3]
    ok = np.take_along_axis(p, idx, 1) <= 6
    return np.where(ok, idx, -1)


def stage_code(subtitle: pd.Series) -> np.ndarray:
    s, out = subtitle.fillna("").astype(str), np.full(len(subtitle), 7.0)
    for word, code in reversed(STAGES):
        out[s.str.contains(word, regex=False).to_numpy()] = code
    return out


def _context(f: dict[str, np.ndarray], names: list[str]) -> None:
    """同じレースの相手との比較。"""
    for c in names:
        x = six(f[c])
        with np.errstate(invalid="ignore"):
            mean = np.nanmean(np.where(np.isfinite(x), x, np.nan), axis=1, keepdims=True) if np.isfinite(x).any() else np.nan
        f[f"{c}_d"] = (x - mean).ravel()
        f[f"{c}_l1"] = np.where(np.arange(6) == 0, np.nan, x[:, :1] - x).ravel()        # 1号艇との差
        inner, outer = np.full_like(x, np.nan), np.full_like(x, np.nan)
        inner[:, 1:], outer[:, :-1] = x[:, 1:] - x[:, :-1], x[:, :-1] - x[:, 1:]
        f[f"{c}_in"], f[f"{c}_out"] = inner.ravel(), outer.ravel()                       # 内隣・外隣との差


PRIOR_WIN = np.array([0, 0.55, 0.14, 0.12, 0.10, 0.06, 0.03])
PRIOR_TOP3 = np.array([0, 0.79, 0.57, 0.53, 0.48, 0.38, 0.27])


def course_stats(x: dict, c: np.ndarray, tag: str, lookup) -> None:
    """選手のコース別成績。lookup(コース) は前日までの合計を返す。"""
    valid = np.isfinite(c) & (c >= 1) & (c <= 6)
    ci = np.where(valid, c, 0).astype(int)
    q = lookup(ci)
    x[f"{tag}_n"] = np.where(valid, q["n"], np.nan)
    x[f"{tag}_win"] = np.where(valid, rate(q["win"], q["n"], PRIOR_WIN[ci], SHRINK), np.nan)
    x[f"{tag}_top3"] = np.where(valid, rate(q["top3"], q["n"], PRIOR_TOP3[ci], SHRINK), np.nan)
    x[f"{tag}_resid"] = np.where(valid, rate(q["resid"], q["n"], 0.0, SHRINK), np.nan)
    x[f"{tag}_st"] = np.where(valid, rate(q["st"], q["nst"], x["r_st365"], 8.0), np.nan)
    x[f"{tag}_makuri"] = np.where(valid, rate(q["makuri"] + q["mzashi"], q["n"], PRIOR_WIN[ci] / 2, SHRINK), np.nan)
    x[f"{tag}_sashi"] = np.where(valid, rate(q["sashi"], q["n"], PRIOR_WIN[ci] / 4, SHRINK), np.nan)


def spread(a: np.ndarray) -> np.ndarray:
    """レース共通の値を6艇に配る。"""
    return np.repeat(a, 6)


def add_late(x: dict, f: pd.DataFrame, lookup) -> None:
    """直前情報の列を x に足す。x は出走表までの特徴量、f は同じ並びの出走艇の表。"""
    lane = f["lane"].to_numpy().astype(int)
    for c in ("ex_time", "ex_course", "ex_st", "ex_tilt", "ex_adj", "ex_prop", "ex_parts", "ex_big"):
        x[c] = f[c].to_numpy(dtype=float)
    x["ex_weight_diff"] = f["ex_weight"].replace(0, np.nan).to_numpy(dtype=float) - x["weight"]
    x["ex_f"] = np.where(np.isfinite(x["ex_st"]), x["ex_st"] < 0, np.nan).astype(float)
    x["ex_st_abs"] = np.abs(x["ex_st"])
    wind, wdir = f["pv_wind"].to_numpy(dtype=float), f["pv_wdir"].to_numpy(dtype=float)
    ang = np.where((wdir >= 1) & (wdir <= 16), (wdir - 1) * np.pi / 8, np.nan)
    calm = wdir == 17
    x["pv_wind"], x["pv_wave"] = wind, f["pv_wave"].to_numpy(dtype=float)
    x["pv_tail"], x["pv_cross"] = np.where(calm, 0.0, wind * np.sin(ang)), np.where(calm, 0.0, wind * np.cos(ang))
    x["pv_weather"], x["pv_air"], x["pv_water"] = (f[c].to_numpy(dtype=float) for c in ("pv_weather", "pv_air", "pv_water"))
    course_stats(x, x["ex_course"], "rx", lookup)
    x["ex_moved"] = x["ex_course"] - lane
    x["ex_any_moved"] = spread(np.nansum(np.abs(six(x["ex_moved"])), axis=1))
    _context(x, ["ex_time", "ex_st", "rx_st", "rx_win"])
    x["ex_time_rank"] = pd.DataFrame(six(x["ex_time"])).rank(axis=1).to_numpy().ravel()
    x["ex_vs_racer"], x["ex_vs_motor"] = x["ex_time_d"] - x["r_ex365"], x["ex_time_d"] - x["m_ex45"]
    x["ex_vs_series"] = x["ex_time_d"] - x["se_ex"]
    x["l1_ex_d"], x["l1_ex_st"] = spread(six(x["ex_time_d"])[:, 0]), spread(six(x["ex_st"])[:, 0])


def build(frame: pd.DataFrame, target: np.ndarray | None = None, context: bool = False) -> tuple:
    """frame: 履歴と予測対象をまとめた出走艇の表。結果のない行は予測対象として扱う。

    戻り値は (レースと艇を識別する表, 特徴量)。target を渡すと、その行だけを返す (計算は全行で行う)。
    context=True なら3つ目に、当日の直前情報だけで late の特徴量を作り直せる DayContext を返す。"""
    f = frame.sort_values(["date", "venue", "rno", "lane"], kind="stable").reset_index(drop=True)
    if len(f) % 6 or (f["lane"].to_numpy().reshape(-1, 6) != np.arange(1, 7)).any():
        raise ValueError("1レース6艇にそろっていません")
    import warnings
    warnings.filterwarnings("ignore", message="Mean of empty slice", category=RuntimeWarning)
    day, lane, venue = day_index(f["date"]), f["lane"].to_numpy().astype(int), f["venue"].to_numpy().astype(int)
    racer = f["racer"].fillna(0).to_numpy().astype(int)
    motor = venue * 1000 + f["motor_no"].fillna(0).clip(0, 999).to_numpy().astype(int)
    place, course, st = (f[c].to_numpy(dtype=float) for c in ("place", "course", "st"))
    done = np.isfinite(place) & (place != 16)                                             # 出走した艇
    # --- モーターの入れ替え: その場のモーター2連率がほぼ全部 0 に戻った日 ---
    m2 = f["motor2"].to_numpy(dtype=float)
    vd = pd.DataFrame({"v": venue, "d": day, "z": (np.nan_to_num(m2) == 0)}).groupby(["v", "d"])["z"].mean()
    fresh = vd[vd > 0.8].reset_index()[["v", "d"]].sort_values(["v", "d"])
    prev = fresh.groupby("v")["d"].diff()
    fresh = fresh[prev.isna() | (prev > 60)]                                              # 入れ替え直後の数日は同じ1回とみなす
    key_fresh = np.sort((fresh["v"] * DAYS + fresh["d"]).to_numpy())
    since = np.searchsorted(key_fresh, venue * DAYS + day, "right") - 1
    has_epoch = (since >= 0) & (np.where(since >= 0, key_fresh[np.maximum(since, 0)] // DAYS, -1) == venue) if len(key_fresh) else np.zeros(len(f), bool)
    epoch_day = np.where(has_epoch, key_fresh[np.maximum(since, 0)] % DAYS, -1) if len(key_fresh) else np.full(len(f), -1)
    motor_key = pd.factorize(motor.astype(np.int64) * DAYS + np.maximum(epoch_day, 0))[0]
    reset = six(epoch_day == day)[:, 0]

    x: dict[str, np.ndarray] = {}
    # --- 出走表 ---
    for c in ("grade", "distance", "day_no", "rno", "cls", "age", "weight", "f_count", "l_count", "avg_st", "nat_win", "nat2", "nat3",
              "loc_win", "loc2", "loc3", "motor2", "motor3", "boat2", "boat3"):
        x[c] = f[c].to_numpy(dtype=float)
    x["avg_st"] = np.where(x["avg_st"] > 0, x["avg_st"], np.nan)
    for c in ("weight", "nat_win", "loc_win"):
        x[c] = np.where(x[c] > 0, x[c], np.nan)
    x["lane"], x["venue"], x["stage"] = lane.astype(float), venue.astype(float), stage_code(f["subtitle"])
    x["month"] = pd.to_datetime(f["date"].astype(str)).dt.month.to_numpy(dtype=float)
    x["hour"] = pd.to_numeric(f["closed_at"].astype(str).str[11:13], errors="coerce").to_numpy(dtype=float)
    home = pd.Series(venue).map({1: 10, 2: 11, 3: 13, 4: 13, 5: 13, 6: 22, 7: 23, 8: 23, 9: 24, 10: 18, 11: 25, 12: 27, 13: 28, 14: 36, 15: 37,
                                 16: 33, 17: 34, 18: 35, 19: 35, 20: 40, 21: 40, 22: 40, 23: 41, 24: 42}).to_numpy()
    x["home"] = (f["branch"].to_numpy(dtype=float) == home).astype(float)
    x["motor_age"] = np.where(epoch_day >= 0, day - epoch_day, np.nan).astype(float)

    # --- レーティング ---
    od = finish_order(six(place))
    alive = six(~(np.isfinite(place) & (place == 16)))
    rt = ratings(six(racer), six(motor), six(venue)[:, 0], six(day)[:, 0], od, alive, reset)
    for k, v in rt.items():
        x[k] = v.ravel()
    s = rt["rt_racer"] + rt["rt_motor"] + rt["rt_lane"]
    e = np.exp(s - s.max(axis=1, keepdims=True))
    p_rt = e / e.sum(axis=1, keepdims=True)
    x["rt_s"], x["rt_p"] = s.ravel(), p_rt.ravel()

    # --- 過去成績 (前日まで) ---
    win, top2, top3 = (np.where(done, place <= k, 0.0) for k in (1, 2, 3))
    pts = np.where(done & (place <= 6), POINTS[np.where(done & (place <= 6), place, 0).astype(int)], 0.0)
    resid = np.where(done, win - x["rt_p"], 0.0)                                           # 予想より勝ったか
    st_ok = done & np.isfinite(st) & (st >= 0)
    ex = f["ex_time"].to_numpy(dtype=float)
    ex_rel = (six(ex) - np.nanmean(six(ex), axis=1, keepdims=True)).ravel()
    ex_ok = done & np.isfinite(ex_rel)
    tech = f["technique"].to_numpy(dtype=float)
    d = done
    vals = {"n": np.ones(d.sum()), "win": win[d], "top2": top2[d], "top3": top3[d], "pts": pts[d], "resid": resid[d],
            "nst": st_ok[d], "st": np.where(st_ok, st, 0.0)[d], "st2": np.where(st_ok, st * st, 0.0)[d],
            "nex": ex_ok[d], "ex": np.where(ex_ok, ex_rel, 0.0)[d], "f": (place[d] == 14)}
    racer_all = AsOf(racer[d], day[d], vals)
    for w in (30, 120, 365):
        q = racer_all.query(racer, day, w)
        x[f"r_n{w}"] = q["n"]
        x[f"r_pts{w}"], x[f"r_resid{w}"] = rate(q["pts"], q["n"], 5.2, 6.0), rate(q["resid"], q["n"], 0.0, SHRINK)
        x[f"r_st{w}"] = rate(q["st"], q["nst"], 0.165, 5.0)
        if w == 365:
            x["r_win365"], x["r_top3_365"] = rate(q["win"], q["n"], 1 / 6, SHRINK), rate(q["top3"], q["n"], 0.5, SHRINK)
            x["r_stsd"] = np.sqrt(np.maximum(rate(q["st2"], q["nst"]) - rate(q["st"], q["nst"]) ** 2, 0))
            x["r_ex365"], x["r_f365"] = rate(q["ex"], q["nex"], 0.0, 5.0), q["f"]
    x["r_rest"] = np.minimum(racer_all.days_since(racer, day), 365)
    # コース別 (過去は本番の進入コース、当該レースは枠番 = 進入の予想)
    ok = d & np.isfinite(course) & (course >= 1)
    ck = racer * 10 + np.nan_to_num(course).astype(int)
    tk = [np.where(ok, (place == 1) & (tech == t), 0.0) for t in (2, 3, 4)]
    by_course = AsOf(ck[ok], day[ok], {"n": np.ones(ok.sum()), "win": win[ok], "top2": top2[ok], "top3": top3[ok], "resid": resid[ok],
                                       "nst": st_ok[ok], "st": np.where(st_ok, st, 0.0)[ok], "sashi": tk[0][ok], "makuri": tk[1][ok], "mzashi": tk[2][ok]})
    def lookup(ci: np.ndarray) -> dict[str, np.ndarray]:
        return by_course.query(racer * 10 + ci, day, 1095)
    course_stats(x, lane.astype(float), "rc", lookup)
    # 前付け: 枠より内に入る傾向
    lm = AsOf(racer[ok], day[ok], {"n": np.ones(ok.sum()), "move": (course - lane)[ok], "keep": (course == lane)[ok]})
    q = lm.query(racer, day, 730)
    x["r_move"], x["r_keep"] = rate(q["move"], q["n"], 0.0, 10.0), rate(q["keep"], q["n"], 0.95, 10.0)
    # 場・節・モーター・場のコース傾向
    q = AsOf(racer[d] * 100 + venue[d], day[d], {k: vals[k] for k in ("n", "resid")}).query(racer * 100 + venue, day, 1460)
    x["rv_n"], x["rv_resid"] = q["n"], rate(q["resid"], q["n"], 0.0, SHRINK)
    series = pd.factorize(pd.Series(venue).astype(str) + "|" + f["title"].fillna("").astype(str))[0].astype(np.int64) * 10000 + racer
    q = AsOf(series[d], day[d], {k: vals[k] for k in ("n", "pts", "resid", "nst", "st", "nex", "ex")}).query(series, day, 10)
    x["se_n"], x["se_pts"], x["se_resid"] = q["n"], rate(q["pts"], q["n"]), rate(q["resid"], q["n"], 0.0, 4.0)
    x["se_st"], x["se_ex"] = rate(q["st"], q["nst"]), rate(q["ex"], q["nex"])
    mv = AsOf(motor_key[d], day[d], {k: vals[k] for k in ("n", "resid", "top2", "nex", "ex")})
    for w in (45, 365):
        q = mv.query(motor_key, day, w)
        x[f"m_n{w}"], x[f"m_resid{w}"] = q["n"], rate(q["resid"], q["n"], 0.0, SHRINK)
        x[f"m_ex{w}"] = rate(q["ex"], q["nex"], 0.0, 8.0)
    boat = venue.astype(np.int64) * 1000 + f["boat_no"].fillna(0).clip(0, 999).to_numpy().astype(int)
    q = AsOf(boat[d], day[d], {k: vals[k] for k in ("n", "resid")}).query(boat, day, 180)
    x["b_resid"] = rate(q["resid"], q["n"], 0.0, SHRINK)
    vl = AsOf((venue * 10 + lane)[d], day[d], {k: vals[k] for k in ("n", "win", "top3")})
    for w in (60, 365):
        q = vl.query(venue * 10 + lane, day, w)
        x[f"v_win{w}"], x[f"v_top3_{w}"] = rate(q["win"], q["n"], PRIOR_WIN[lane], 50.0), rate(q["top3"], q["n"], PRIOR_TOP3[lane], 50.0)

    # --- 相手との比較 ---
    _context(x, ["rt_racer", "rt_s", "rt_motor", "nat_win", "nat2", "motor2", "r_st120", "rc_st", "rc_win", "rc_top3", "r_pts120", "weight", "m_ex45"])
    for c in ("rt_racer", "rt_s", "rc_st"):
        x[f"{c}_rank"] = (np.argsort(np.argsort(np.nan_to_num(six(x[c]), nan=-9), axis=1), axis=1) + 1.0).ravel()
    x["l1_s"], x["l1_win"], x["l1_st"] = spread(six(x["rt_s"])[:, 0]), spread(six(x["rc_win"])[:, 0]), spread(six(x["rc_st"])[:, 0])
    att = six(x["rc_makuri"])
    x["att_max"], x["att_34"] = spread(att[:, 1:].max(axis=1)), spread(att[:, 2:4].sum(axis=1))
    x["ent"] = spread(-(p_rt * np.log(np.maximum(p_rt, 1e-9))).sum(axis=1))                # 混戦の度合い

    # --- 直前情報 (LATE) ---
    late0 = set(x)
    base = dict(x) if context else {}
    add_late(x, f, lookup)

    feats = pd.DataFrame({k: v.astype(np.float32) for k, v in x.items()})
    feats.attrs["late"] = [c for c in feats.columns if c not in late0]
    keys = f[["race_id", "date", "venue", "rno", "lane", "racer", "place", "refunds"]].copy()
    keep = f["race_id"].isin(pd.Index(target)).to_numpy() if target is not None else np.ones(len(f), bool)
    late = feats.attrs["late"]
    feats, keys = feats[keep].reset_index(drop=True), keys[keep].reset_index(drop=True)
    feats.attrs["late"] = late
    if not context:
        return keys, feats
    tables = [by_course.query(racer[keep] * 10 + c, day[keep], 1095) for c in range(7)]
    ctx = DayContext(keys[["race_id", "lane", "racer"]].copy(), {k: v[keep] for k, v in base.items()},
                     {k: np.stack([q[k] for q in tables], axis=1) for k in tables[0]}, list(feats.columns))
    return keys, feats, ctx


@dataclass
class DayContext:
    """当日用。前日までの履歴から計算し終えた値だけを持ち、履歴なしで late の特徴量を作る。"""
    ids: pd.DataFrame
    base: dict[str, np.ndarray]
    by_course: dict[str, np.ndarray]        # 合計 (行, コース 0〜6)
    columns: list[str]

    def feats(self, frame: pd.DataFrame) -> pd.DataFrame:
        """frame は ids と同じ並びの、直前情報の入った出走艇の表。"""
        same = (frame["race_id"].astype(str).to_numpy() == self.ids["race_id"].astype(str).to_numpy()) & (frame["lane"].to_numpy() == self.ids["lane"].to_numpy())
        if not same.all():
            raise ValueError("レースの並びが合いません")
        x, rows = dict(self.base), np.arange(len(frame))
        add_late(x, frame, lambda ci: {k: v[rows, ci] for k, v in self.by_course.items()})
        return pd.DataFrame({k: x[k].astype(np.float32) for k in self.columns})

    def pick(self, race_ids) -> "DayContext":
        m = self.ids["race_id"].isin(pd.Index(race_ids)).to_numpy()
        return DayContext(self.ids[m].reset_index(drop=True), {k: v[m] for k, v in self.base.items()}, {k: v[m] for k, v in self.by_course.items()}, self.columns)


# 直前情報に由来する列。base モデルには渡さない
def late_columns(columns) -> list[str]:
    return [c for c in columns if c.startswith(("ex_", "pv_", "rx_")) or c in ("l1_ex_d", "l1_ex_st")]

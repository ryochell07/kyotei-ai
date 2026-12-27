"""自動運転。auto が、その日にまだ済んでいない処理を順に行う。何度実行しても結果は同じになる。"""
from __future__ import annotations

import hashlib
import json
import logging
import time
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from . import config, evaluate, history, http, ledger, predict, site, state, train
from .db import now, now_jst, parse_closed, shift, today_jst
from .providers import openapi
from .value import VALUE_BETS

log = logging.getLogger(__name__)
FORWARD_DAYS = 365


def forward(con) -> dict | None:
    """台帳と実際の結果の照合。締切前に残した最後の予測だけを使う。"""
    last = str(history.load(columns=["date"])["date"].max())
    start = shift(last, -FORWARD_DAYS)
    f = ledger.frame(con, start, last)
    if f.empty:
        return None
    first = f["race_id"].min()
    first = f"{first[:4]}-{first[4:6]}-{first[6:8]}"
    hist, pays, out = history.load(first, last), history.load_payouts(first, last), {"created_at": now_jst(), "stages": {}}
    late_ids = set(f.loc[f["stage"] == "late", "race_id"])
    for stage in ("late", "base"):
        s = f[f["stage"] == stage]
        k = hist[hist["race_id"].astype(str).isin(set(s["race_id"]))].sort_values(["date", "venue", "rno", "lane"], kind="stable").reset_index(drop=True)
        ids = k["race_id"].astype(str).to_numpy()[::6]
        if len(ids) < 1:
            continue
        s = s.set_index("race_id").loc[ids]
        p = np.stack(s["p120"].to_list())
        e = {b: np.stack([x[b] for x in s["payouts"]]) for b in VALUE_BETS}
        if evaluate.Labels.of(k).y.max() < 0:
            continue
        r = evaluate.report(p, k, pays, e, stage)
        r["coverage"] = float(np.mean([i in late_ids for i in ids])) if stage == "base" else None
        out["stages"][stage] = r
    train.write_report("forward", out)
    return out


def daily(con, publish: bool = True) -> dict:
    """前日までの結果を取り込み、照合し、当日の全レースを予測して公開する。"""
    day = today_jst()
    got = history.import_days(history.missing_days(shift(day, -1)), con)
    forward(con)
    with con:
        con.execute("DELETE FROM fetch_log WHERE fetched_at < ?", ((now() - timedelta(days=60)).isoformat(),))
    st = predict.DayState.load()
    active = train.load_active()
    if st is None or st.day != day or (active and st.model_id != active[0].model_id):
        st = predict.prepare(con, day)
    if publish:
        site.publish_all(con, day, st.card, pd.DataFrame(columns=["race_id", "date", "bet", "combo", "amount"]))
    return {"imported": got, "races": len(st.card) // 6}


def _finished(live: pd.DataFrame, at: datetime) -> bool:
    """全レースの締切から40分が過ぎたか、全レースの結果が出たら終わり。"""
    if at > predict.last_close(live) + timedelta(minutes=40):
        return True
    return bool(live.groupby("race_id")["place"].apply(lambda s: s.notna().any()).all())


def raceday(con, max_minutes: float = 325, publish: bool = True, save: bool = True, sleep=time.sleep) -> dict:
    """開催中、更新を見張って直前の予測と結果を反映する。"""
    conf, t0, day = config.load_sources()["raceday"], time.monotonic(), today_jst()
    active = train.load_active()
    st = predict.DayState.load()
    if st is None or st.day != day or st.model_id != active[0].model_id:
        st = predict.prepare(con, day)
    src, seen, rebuilt, saved = predict.LiveSource(con), None, set(), time.monotonic()
    body, shown = None, None                                      # 公開を待つ画面データと、公開済みの内容
    stats = {"polls": 0, "updates": 0, "late": 0, "errors": 0}
    live = None
    while True:
        stats["polls"] += 1
        try:
            raw = src.poll(day)
        except (http.FetchFailed, http.FetchStop) as e:
            stats["errors"] += 1
            log.warning("当日データを取得できません: %s", type(e).__name__)
            raw = None
        mark = hashlib.sha256(raw).hexdigest() if raw else seen
        if raw and mark != seen:
            seen = mark
            e, pays = openapi.parse_day(raw)
            if len(e):
                live, stats["updates"] = e, stats["updates"] + 1
                changed = set(predict.align(st, live)[1]) - rebuilt
                if changed:                                       # 選手が替わった。出走表から作り直す
                    log.info("出走表の変更 %d レース。特徴量を作り直します", len(changed))
                    rebuilt |= changed
                    st = predict.prepare(con, day)
                n = predict.update(con, st, live, active, conf["close_margin_min"])
                stats["late"] += n
                body = site.build_day(day, live, pays, ledger.latest(con, day))
                log.info("更新 %d 回目: 直前の予測 +%d", stats["updates"], n)
        content = {**body, "gen": ""} if body else None
        if publish and content != shown:                          # 失敗したら次の確認のときに出し直す
            try:
                site.publish({f"days/{day}.json": site.encrypt(body)})
                shown = content
            except RuntimeError as err:
                stats["errors"] += 1
                log.warning("公開に失敗: %s", err)
        if save and time.monotonic() - saved >= conf["save_every_min"] * 60:
            state.push(["live"])
            saved = time.monotonic()
        if (live is not None and _finished(live, now())) or (time.monotonic() - t0) / 60 >= max_minutes or today_jst() != day:
            break
        sleep(conf["poll_sec"])
    if save:
        state.push(["live"])
    return stats




def auto(con, max_minutes: float = 325) -> dict:
    """毎日の処理が済んでいなければ行い、開催中なら終わりまで見張る。"""
    t0, day, out = time.monotonic(), today_jst(), {}
    mark = config.REPORTS / "daily.json"
    done, view = json.loads(mark.read_text()) if mark.exists() else {}, site.view_mark()
    remake = done.get("day") == day and done.get("view") != view           # 合言葉か画面の形が変わった。全部作り直す
    if done.get("day") != day or remake:
        out["daily"] = daily(con)
        train.write_report("daily", {"day": day, "at": now_jst(), "view": view})
        state.push(["live", "hist"])
    st = predict.DayState.load()
    first, last = parse_closed(str(st.card["closed_at"].min())), predict.last_close(st.card)
    if first - timedelta(minutes=60) <= now() <= last + timedelta(minutes=40):
        out["raceday"] = raceday(con, max_minutes - (time.monotonic() - t0) / 60)
    elif remake:
        out["raceday"] = raceday(con, 0)                                   # 終わった日の結果を、作り直した画面に戻す
    return out

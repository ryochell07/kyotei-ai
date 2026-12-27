"""学習 → 朝の予測 → 開催中の更新 → 翌日の照合 までを、通信なしで通す。"""
import base64
import gzip
import json
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest
from conftest import make_history
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from test_providers import day_json

from kyotei_ai import db, features, gbm, history, http, ledger, picks, predict, run, site, state, train
from kyotei_ai.gbm import Labels, Model, take, train_stage, usable
from kyotei_ai.probs import BETS
from kyotei_ai.value import ValueModel

DAY = "2024-04-30"                      # 人工データの最終日を「今日」とみなす


class Clock:
    def __init__(self, at):
        self.at = datetime.fromisoformat(at).replace(tzinfo=db.JST)

    def __call__(self):
        return self.at

    def sleep(self, sec):
        self.at += timedelta(seconds=sec)


@pytest.fixture(scope="module")
def world():
    f, pays = make_history(days=121, races=6)
    keys, feats = features.build(f[f["date"] < DAY])
    k = {}
    small = {"num_leaves": 7, "min_data_in_leaf": 20, "learning_rate": .1}
    for stage in train.STAGES:
        m = train_stage(keys, feats, stage, valid_days=20, rounds=[30, 20, 20], params=small)
        ok = usable(keys, feats, stage)
        kk, x = take(keys, feats, ok)
        p = m.probs(x, Labels.of(kk).alive)
        k[stage] = (m, ValueModel.fit(p, kk, x, pays, stage, rounds=5))
    model = Model("m-test", k["base"][0], k["late"][0], "2024-01-01", "2024-04-01")
    return f, pays, model, {s: v[1] for s, v in k.items()}


@pytest.fixture
def ready(home, world, monkeypatch):
    """朝の時点の環境。前日までの履歴とモデルがそろっている。"""
    f, pays, model, values = world
    past = f["date"] < DAY
    history.store(f[past], pays[pays["date"] < DAY], set(f.loc[past, "date"]))
    con, clock = db.connect(), Clock(f"{DAY}T00:47:00")
    for m in (db, predict, run, ledger, http):
        if hasattr(m, "now"):
            monkeypatch.setattr(m, "now", clock)
        if hasattr(m, "today_jst"):
            monkeypatch.setattr(m, "today_jst", lambda: clock().date().isoformat())
    train.save(model, values)
    train._register([{"model_id": "m-test", "created_at": "x", "adopted_at": "x", "status": "active", "train_start": "a", "train_end": "b", "metrics": {}, "comparison": None}])
    today, tp = f[f["date"] == DAY], pays[pays["date"] == DAY]

    class Source:
        """10分ごとに更新される配信元。展示は締切の20分前、結果は締切の15分後に出る。"""
        last = None

        def __init__(self, con=None):
            pass

        def poll(self, day):
            at = clock()
            if self.last and at - self.last < timedelta(minutes=10):
                return None
            self.last = at
            t = pd.to_datetime(today["closed_at"].astype(str)).dt.tz_localize(db.JST)
            e = today.copy()
            e.loc[t - timedelta(minutes=20) > at, predict.SHOWN] = np.nan
            hide = t + timedelta(minutes=15) > at
            e.loc[hide, predict.AFTER] = np.nan
            p = tp[~tp["race_id"].isin(set(e.loc[hide, "race_id"]))]
            return day_json(e, p)
    monkeypatch.setattr(predict, "LiveSource", Source)
    files = {}
    monkeypatch.setattr(site, "publish", lambda new, replace=False: (files.clear() if replace else None, files.update(new)))
    monkeypatch.setattr(state, "push", lambda *a, **k: [])
    return con, clock, files, f, pays


def opened(blob: bytes) -> dict:
    e = json.loads(blob)
    b = {k: base64.b64decode(e[k]) for k in ("salt", "iv", "ct")}
    assert b["salt"] == site.site_key()[0]
    return json.loads(gzip.decompress(AESGCM(site.site_key()[1]).decrypt(b["iv"], b["ct"], None)))


def test_one_day(ready):
    con, clock, files, f, pays = ready
    n = f[f["date"] == DAY]["race_id"].nunique()
    assert run.daily(con)["races"] == n
    assert f"days/{DAY}.json" in files and "stats.json" in files
    d = opened(files[f"days/{DAY}.json"])
    assert len(d["races"]) == n and all(r["p"]["stage"] == "base" for r in d["races"])
    assert "選手" not in files[f"days/{DAY}.json"].decode()

    clock.at = datetime.fromisoformat(f"{DAY}T10:31:00").replace(tzinfo=db.JST)
    s = run.raceday(con, max_minutes=1e9, sleep=clock.sleep)
    assert s["errors"] == 0 and s["late"] == n
    d = opened(files[f"days/{DAY}.json"])
    assert all(r["p"]["stage"] == "late" and r["res"]["pay"]["trifecta"] for r in d["races"])
    assert all(r["p"]["pick"]["rank"] in picks.RANKS and r["p"]["pick"]["main"][1] and r["p"]["pick"]["dream"][0] == "trifecta" for r in d["races"])
    rows = con.execute("SELECT * FROM prediction").fetchall()
    assert len(rows) == 2 * n and all(r["minutes_to_close"] > 0 and r["predicted_at"] < r["closed_at"].replace(" ", "T") + "+09:00" for r in rows)

    # 当日に作った予測が、履歴から作り直した予測と一致する
    keys, feats = features.build(f, f.loc[f["date"] == DAY, "race_id"].unique())
    model = train.load_active()[0]
    p = model.late.probs(feats, Labels.of(keys).alive)
    got = ledger.latest(con, DAY)
    for i, rid in enumerate(keys["race_id"].astype(str)[::6]):
        np.testing.assert_allclose(got[rid]["late"]["p120"], p[i], rtol=1e-3)

    # 翌日: 結果を取り込むと、台帳と照合される
    history.store(f, pays, set(f["date"]))
    r = run.forward(con)
    assert r["stages"]["late"]["summary"]["n_races"] == n == r["stages"]["base"]["summary"]["n_races"]
    # 画面に出したおすすめと、成績に数えるおすすめが一致する
    shown = pd.Series([x["p"]["pick"]["rank"] for x in d["races"]]).value_counts()
    counted = {x["rank"]: x["n_bets"] for x in r["stages"]["late"]["picks"] if x["kind"] == "main"}
    assert all(counted[k] == shown.get(k, 0) for k in picks.RANKS)


def test_daily_is_idempotent(ready):
    con, *_ = ready
    run.daily(con)
    a = con.execute("SELECT COUNT(*) FROM prediction").fetchone()[0]
    run.daily(con)
    assert con.execute("SELECT COUNT(*) FROM prediction").fetchone()[0] == a


def test_new_passphrase_remakes_every_file(ready, monkeypatch):
    """合言葉を変えたら、その日の処理が済んでいても、結果を含む全ファイルが新しい合言葉で作り直される。"""
    con, clock, files, f, _ = ready
    run.daily(con)
    train.write_report("daily", {"day": DAY, "at": "x", "view": site.view_mark()})
    clock.at = datetime.fromisoformat(f"{DAY}T23:30:00").replace(tzinfo=db.JST)
    assert run.auto(con) == {}
    monkeypatch.setenv("KYOTEI_SITE_PASSPHRASE", "newword-10")
    assert set(run.auto(con)) == {"daily", "raceday"}
    d = opened(files[f"days/{DAY}.json"])
    assert all("res" in r for r in d["races"]) and opened(files["stats.json"])
    assert run.auto(con) == {}


def test_replaced_racer_is_not_predicted_with_old_features(ready):
    con, clock, _, f, _ = ready
    st = predict.prepare(con, DAY)
    live = f[f["date"] == DAY].sort_values(["venue", "rno", "lane"]).reset_index(drop=True)
    rid = live["race_id"].iloc[0]
    live.loc[0, "racer"] = 1059 if live.loc[0, "racer"] != 1059 else 1058
    assert predict.align(st, live)[1] == [rid]
    predict.update(con, st, live, train.load_active())
    assert "late" not in ledger.latest(con, DAY)[rid] and len(ledger.latest(con, DAY)) == live["race_id"].nunique()


def test_absent_boat_is_excluded(ready):
    con, _, _, f, _ = ready
    st = predict.prepare(con, DAY)
    live = f[f["date"] == DAY].sort_values(["venue", "rno", "lane"]).reset_index(drop=True)
    live.loc[2, ["ex_time", "ex_st", "ex_course"]] = np.nan
    predict.update(con, st, live, train.load_active())
    p = ledger.latest(con, DAY)[live["race_id"].iloc[0]]["late"]
    has3 = np.array(["3" in c for c in BETS["trifecta"][0]])
    assert p["absent"] == "3" and p["p120"][has3].sum() == 0 and np.isclose(p["p120"].sum(), 1, atol=1e-5)


def test_model_file_roundtrip(home, world):
    f, _, model, _ = world
    keys, feats = features.build(f[f["date"] < "2024-01-20"])
    model.save(home / "m.pkl")
    np.testing.assert_allclose(gbm.Model.load(home / "m.pkl").late.probs(feats), model.late.probs(feats))


def test_auto_does_each_job_once(ready, monkeypatch):
    con, clock, files, f, _ = ready
    seen = []
    monkeypatch.setattr(run, "raceday", lambda *a, **k: seen.append(clock.at.hour) or {})
    assert "daily" in run.auto(con) and seen == []                     # 朝: 毎日の処理だけ
    assert run.auto(con) == {}                                         # 同じ日の2回目は何もしない
    clock.at = clock.at.replace(hour=11)
    assert list(run.auto(con)) == ["raceday"] and seen == [11]         # 開催中: 見張りだけ
    clock.at = clock.at.replace(hour=22)
    assert run.auto(con) == {}


def test_registry_adopt_and_rollback(home, world):
    _, _, model, values = world
    rows = []
    for i in range(5):
        train.save(Model(f"m{i}", model.base, model.late, "a", "b"), values)
        rows = [{"model_id": f"m{i}", "created_at": str(i), "adopted_at": None, "status": "rejected"}, *rows]
        train.adopt(rows, f"m{i}")
        rows[0]["adopted_at"] = str(i)
        train._register(rows)
    assert train.load_active()[0].model_id == "m4" and len(list((home / "models").glob("*.value.pkl"))) == 3
    assert "m3" in train.rollback() and train.load_active()[0].model_id == "m3"
    assert [r["status"] for r in train.registry()].count("active") == 1

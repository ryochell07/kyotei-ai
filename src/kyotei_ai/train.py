"""学習・検証・採用。

A. 末尾1年を除いた期間で学習し、その1年を予測する。この「学習に使っていない確率」から、払戻の推定を作る
B. 末尾 HOLDOUT 日を除いた全期間で学習し、これを新しい候補にする
C. 末尾 HOLDOUT 日で、使用中のモデルと候補を同じレースで比べ、候補が明らかに悪ければ採用しない
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

from . import config, evaluate, features, gbm, history, value
from .db import now, now_jst, shift
from .gbm import Labels, Model, StageModel, race_dates, ready, take, train_stage, usable

log = logging.getLogger(__name__)
TRAIN_START = "2021-01-01"        # 2020年は過去成績とレーティングの助走にだけ使う
OOS_DAYS, HOLDOUT = 365, 21
STAGES = ("base", "late")
REFIT_SCALE = 1.1
TOLERANCE = 0.003                 # 3連単の Log Loss がこれより悪化したら採用しない


def fit(keys, feats, pays, end: str, seeds: int = 2, start: str = TRAIN_START, params=None) -> tuple[Model, dict]:
    """end までの情報だけでモデル一式を作る。"""
    d = race_dates(keys)
    oos_from = shift(end, -OOS_DAYS)
    models, values, info = {}, {}, {}
    oos_k, oos_x = take(keys, feats, (d > oos_from) & (d <= end))
    for stage in STAGES:
        a = train_stage(*take(keys, feats, (d >= start) & (d <= oos_from)), stage, seeds=1, params=params)
        k, x = take(oos_k, oos_x, ready(oos_x, stage))
        p = predict_all(a, k, x, stage)
        values[stage] = value.ValueModel.fit(p, k, x, pays, stage)
        rounds = [max(1, round(n * REFIT_SCALE)) for n in a.metrics["rounds"]]      # データが増える分だけ木を増やす
        m = train_stage(*take(keys, feats, (d >= start) & (d <= end)), stage, seeds=seeds, params=params, rounds=rounds)
        m.metrics["oos"] = evaluate.accuracy(p, Labels.of(k))
        models[stage], info[stage] = m, m.metrics
        log.info("%s: 学習 %d レース、木 %s", stage, m.metrics["n_train"], rounds)
    model = Model(now().strftime("m%Y%m%d%H%M%S"), models["base"], models["late"], start, end)
    return model, values


def predict_all(m: StageModel, keys, feats, stage: str) -> np.ndarray:
    """過去のレースを、その時点で分かることだけで予測する。欠場は、展示のときに分かるので late だけに反映する。"""
    return m.probs(feats, Labels.of(keys).alive if stage == "late" else None)


def save(model: Model, values) -> None:
    model.save(config.MODELS / f"{model.model_id}.pkl")
    value.save(values, config.MODELS / f"{model.model_id}.value.pkl")


def registry() -> list[dict]:
    """モデルの一覧 (新しい順)。status は active (使用中) / retired (交代済み) / rejected (不採用)。"""
    p = config.MODELS / "registry.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else []


def _register(rows: list[dict]) -> None:
    """一覧を書き、使用中と直前のモデル以外のファイルを消す (記録は残す)。"""
    tmp = config.MODELS / "registry.tmp"
    tmp.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(config.MODELS / "registry.json")
    adopted = sorted((r for r in rows if r["adopted_at"]), key=lambda r: r["adopted_at"], reverse=True)
    keep = {r["model_id"] for r in rows if r["status"] == "active"} | {r["model_id"] for r in adopted[:3]}
    for f in config.MODELS.glob("*.pkl"):
        if f.name.split(".")[0] not in keep:
            f.unlink()


def adopt(rows: list[dict], model_id: str) -> None:
    for r in rows:
        if r["model_id"] == model_id:
            r.update(status="active", adopted_at=now_jst())
        elif r["status"] == "active":
            r["status"] = "retired"


def load_active() -> tuple[Model, dict] | None:
    r = next((r for r in registry() if r["status"] == "active"), None)
    return (Model.load(config.MODELS / f"{r['model_id']}.pkl"), value.load(config.MODELS / f"{r['model_id']}.value.pkl")) if r else None


def write_report(name: str, data: dict) -> None:
    config.REPORTS.mkdir(parents=True, exist_ok=True)
    (config.REPORTS / f"{name}.json").write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


def backtest(keys, feats, pays, cut: str, end: str, seeds: int = 2, params=None, keep: Path | None = None) -> dict:
    """cut までで学習し、cut より後を1回だけ評価する。"""
    model, values = fit(keys, feats, pays, cut, seeds, params=params)
    d = race_dates(keys)
    k, x = take(keys, feats, (d > cut) & (d <= end))
    out = {"created_at": now_jst(), "train_end": cut, "stages": {}}
    for stage in STAGES:
        kk, xx = take(k, x, ready(x, stage))
        p = predict_all(model.stage(stage), kk, xx, stage)
        e = {b: values[stage].expected_payout(p, xx, b) for b in value.VALUE_BETS}
        if keep:                                    # 学習し直さずに集計だけをやり直せるよう、予測を手元に残す
            keep.mkdir(parents=True, exist_ok=True)
            np.savez(keep / f"{stage}.npz", race_id=kk["race_id"].astype(str).to_numpy()[::6], p120=p, **{f"pay_{b}": v.astype(np.float32) for b, v in e.items()})
        out["stages"][stage] = evaluate.report(p, kk, pays, e, stage)
    return out


def compare(champion: Model, candidate: Model, keys, feats) -> dict:
    out = {}
    for stage in STAGES:
        ok = usable(keys, feats, stage)
        k, x = take(keys, feats, ok)
        y = Labels.of(k).y
        rows = np.arange(len(y))
        ll = [-np.log(np.maximum(predict_all(m.stage(stage), k, x, stage)[rows, y], 1e-12)) for m in (champion, candidate)]
        out[stage] = {"n_races": len(rows), "old": float(ll[0].mean()), "new": float(ll[1].mean()), "diff": float((ll[1] - ll[0]).mean())}
    return out


def run(end: str | None = None, seeds: int = 2, force: bool = False) -> dict:
    """再学習して、使用中のモデルより悪くなければ採用する。"""
    f, pays = history.load(), history.load_payouts()
    last = str(f.loc[f["place"].notna(), "date"].max())
    end = min(end or last, last)
    keys, feats = features.build(f)
    del f
    active, cut = load_active(), shift(end, -HOLDOUT)
    candidate, values = fit(keys, feats, pays, cut, seeds)
    comparison, ok = None, True
    if active:
        # 使用中のモデルが学習していない日だけで比べる
        d = race_dates(keys)
        mask = (d > max(cut, active[0].train_end)) & (d <= end)
        if mask.sum() >= 300:
            comparison = compare(active[0], candidate, *take(keys, feats, mask))
            ok = force or all(v["diff"] <= TOLERANCE for v in comparison.values())
    save(candidate, values)
    rows = [{"model_id": candidate.model_id, "created_at": now_jst(), "adopted_at": None, "status": "rejected", "train_start": candidate.train_start, "train_end": cut,
             "metrics": {s: candidate.stage(s).metrics for s in STAGES}, "comparison": comparison}, *registry()]
    if ok:
        adopt(rows, candidate.model_id)
    _register(rows)
    return {"model_id": candidate.model_id, "status": rows[0]["status"], "train_end": cut, "comparison": comparison}


def rollback() -> str:
    """1つ前に使っていたモデルに戻す。"""
    rows = registry()
    old = sorted((r for r in rows if r["adopted_at"] and r["status"] == "retired" and (config.MODELS / f"{r['model_id']}.pkl").exists()), key=lambda r: r["adopted_at"])
    if not old:
        return "戻せるモデルがありません"
    adopt(rows, old[-1]["model_id"])
    _register(rows)
    return f"{old[-1]['model_id']} に戻しました"

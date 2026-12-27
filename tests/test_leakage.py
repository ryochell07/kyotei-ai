"""予測に、その時点で分からない情報が混ざっていないか。"""
import numpy as np
import pandas as pd

from kyotei_ai import features, predict
from kyotei_ai.features import late_columns
from kyotei_ai.gbm import stage_columns

DAY = "2024-02-05"
AFTER = predict.AFTER


def same(a: pd.DataFrame, b: pd.DataFrame, columns=None) -> None:
    c = list(columns if columns is not None else a.columns)
    np.testing.assert_allclose(a[c].to_numpy(float), b[c].to_numpy(float), rtol=1e-5, atol=1e-6, equal_nan=True)


def scramble(f: pd.DataFrame, rows, cols) -> pd.DataFrame:
    """指定した行の指定した列を、でたらめな値に変える。"""
    f, rng = f.copy(), np.random.default_rng(1)
    for c in cols:
        if c == "refunds":
            continue
        f.loc[rows, c] = rng.permutation(np.tile(np.arange(1, 7), rows.sum() // 6)) if c == "place" else rng.integers(1, 5, rows.sum())
    return f


def test_same_day_and_future_results_do_not_change_features(hist):
    f, _ = hist
    ids = f.loc[f["date"] == DAY, "race_id"].unique()
    _, a = features.build(f, ids)
    _, b = features.build(scramble(f, f["date"] >= DAY, AFTER), ids)
    same(a, b)


def test_past_results_do_change_features(hist):
    f, _ = hist
    ids = f.loc[f["date"] == DAY, "race_id"].unique()
    _, a = features.build(f, ids)
    _, b = features.build(scramble(f, f["date"] < DAY, ["place"]), ids)
    assert not np.allclose(a["rt_racer"], b["rt_racer"])


def test_base_columns_do_not_depend_on_exhibition(hist):
    f, _ = hist
    today = (f["date"] == DAY).to_numpy()
    ids = f.loc[today, "race_id"].unique()
    g = f.copy()
    g.loc[today, predict.SHOWN] = np.nan
    _, a = features.build(f, ids)
    _, b = features.build(g, ids)
    base = stage_columns(a.columns, "base")
    assert set(a.columns) - set(base) == set(late_columns(a.columns)) and set(a.attrs["late"]) == set(late_columns(a.columns))
    same(a, b, base)


def test_day_context_reproduces_training_features(hist):
    """当日に履歴なしで作る特徴量が、学習時の特徴量と一致する。"""
    f, _ = hist
    today = (f["date"] == DAY).to_numpy()
    ids = f.loc[today, "race_id"].unique()
    keys, want = features.build(f[f["date"] <= DAY], ids)
    blank = f[f["date"] <= DAY].copy()
    blank.loc[blank["date"] == DAY, AFTER + predict.SHOWN] = np.nan
    _, _, ctx = features.build(blank, ids, context=True)
    card = f[today].sort_values(["venue", "rno", "lane"]).reset_index(drop=True)
    assert keys["race_id"].tolist() == card["race_id"].tolist()
    got = ctx.feats(card)
    assert list(got.columns) == list(want.columns)
    same(want, got)
    some = ids[2:4]
    same(want[keys["race_id"].isin(some)].reset_index(drop=True), ctx.pick(some).feats(card[card["race_id"].isin(some)].reset_index(drop=True)))


def test_after_race_columns_cover_everything_known_only_later():
    from kyotei_ai.providers.openapi import ENTRY_COLS
    assert {"place", "st", "course", "technique"} | {c for c in ENTRY_COLS if c.startswith("rs_")} == set(AFTER)

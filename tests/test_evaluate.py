import numpy as np
import pandas as pd

from kyotei_ai import evaluate, features, value
from kyotei_ai.gbm import Labels
from kyotei_ai.probs import BETS, COMBO_INDEX


def keys_of(f):
    return features.build(f)[0]


def test_perfect_prediction_gets_exact_payouts(hist):
    f, pays = hist
    k = keys_of(f)
    lab = Labels.of(k)
    p = np.eye(120)[lab.y] * .999 + .001 / 120
    r = evaluate.report(p, k, pays)
    row = {(x["strategy"], x["bet"]): x for x in r["rows"]}
    want = pays.loc[pays["bet"] == "trifecta", "amount"].mean() / 100
    assert np.isclose(row["top1", "trifecta"]["roi"], want) and row["top1", "trifecta"]["hits"] == len(lab.y)
    assert r["summary"]["tri_top1"] == 1 and r["summary"]["top1"] == 1


def test_refunded_boats_are_not_counted(hist):
    f, pays = hist
    f = f.copy()
    rid = f["race_id"].iloc[0]
    f.loc[f["race_id"] == rid, "refunds"] = "1"
    amount, valid = evaluate.payoff(keys_of(f), pays, "trifecta")
    names = BETS["trifecta"][0]
    assert not valid[0, [i for i, n in enumerate(names) if "1" in n]].any() and valid[0, COMBO_INDEX["2-3-4"]] and valid[1:].all()


def test_race_without_payout_is_excluded(hist):
    f, pays = hist
    rid = str(f["race_id"].iloc[0])
    _, valid = evaluate.payoff(keys_of(f), pays[~((pays["race_id"] == rid) & (pays["bet"] == "trio"))], "trio")
    assert not valid[0].any() and valid[1:].all()


def test_bootstrap_interval_contains_mean():
    d = np.repeat([f"2024-01-{i:02d}" for i in range(1, 29)], 10)
    r = evaluate.roi_row(np.ones(280), np.tile([0, 0, 0, 3.0], 70), 70, d)
    assert r["lo"] <= r["roi"] <= r["hi"] and np.isclose(r["roi"], .75)


def test_expected_payout_is_unbiased_on_average(hist):
    """推定した期待値の平均が、実際に全組番を買ったときの回収率とおおむね合う。"""
    f, pays = hist
    k, x = features.build(f)
    lab = Labels.of(k)
    p = np.full((len(lab.y), 120), 1 / 120)
    m = value.ValueModel.fit(p, k, x, pays, "late", bets=("trio",), rounds=20)
    pay = m.expected_payout(p, x, "trio")
    real = pays.loc[pays["bet"] == "trio", "amount"].mean() / 100
    assert pay.shape == (len(lab.y), 20) and abs(pay.mean() / real - 1) < .1
    again = value.ValueModel.restore(m.dump())
    np.testing.assert_allclose(again.expected_payout(p, x, "trio"), pay)
    assert isinstance(pays, pd.DataFrame)

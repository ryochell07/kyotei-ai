import numpy as np
import pandas as pd

from kyotei_ai import probs
from kyotei_ai.features import six
from kyotei_ai.gbm import Labels, StageModel, _Choice, conditional, names, softmax

RNG = np.random.default_rng(0)


def test_all_bets_are_consistent():
    p = RNG.dirichlet(np.ones(120), 50)
    for bet, total in {"win": 1, "place": 2, "exacta": 1, "quinella": 1, "wide": 3, "trio": 1, "trifecta": 1}.items():
        np.testing.assert_allclose(probs.bet_probs(p, bet).sum(1), total)
    assert [len(probs.BETS[b][0]) for b in probs.BET_LABEL] == [6, 6, 30, 15, 15, 120, 20]


def test_outcome_index():
    assert probs.outcome_index(np.array([[0, 1, 2], [5, 4, 3], [0, -1, -1]])).tolist() == [0, 119, -1]


def _toy(n=8, m=1):
    lab = Labels(np.array([RNG.permutation(6)[:3] for _ in range(n)]), np.ones((n, 6), bool), np.zeros(n))
    lab.alive[0, [i for i in range(6) if i not in lab.order[0]][0]] = False
    x = RNG.normal(size=(n * 6, 3)).astype(np.float32)
    return x, lab, _Choice(x, ["rt_s", "ex_st", "other"], lab, m)


def test_choice_gradient_and_rows():
    for m in range(3):
        _, lab, c = _toy(m=m)
        assert len(c.x) == lab.alive.sum() - m * len(lab.y)     # 先着した艇と欠場の艇は選択肢に入らない
        s = RNG.normal(size=len(c.x))
        g, _ = c.grad(s)
        for i in range(len(s)):
            d = np.zeros(len(s))
            d[i] = 1e-5
            assert abs((c.loss(s + d)[1] - c.loss(s - d)[1]) / 2e-5 * len(lab.y) - g[i]) < 1e-5


def test_conditional_adds_leader_information():
    x, lab, _ = _toy()
    cols = ["rt_s", "ex_st", "other"]
    z = pd.DataFrame(conditional(x, cols, lab.order[:, :2]), columns=names(cols, 2))
    assert (six(z["first1"].to_numpy())[:, 0] == lab.order[:, 1]).all()
    lead = six(x[:, 0])[np.arange(8), lab.order[:, 0]]
    np.testing.assert_allclose(six(z["lead_rt_s0"].to_numpy())[:, 3], lead)
    np.testing.assert_allclose(six(z["diff_rt_s0"].to_numpy())[:, 3], six(x[:, 0])[:, 3] - lead, rtol=1e-5)


class Fake:
    def __init__(self, f):
        self.predict = f


def test_probability_is_product_of_choices():
    """2着・3着のモデルが、先着した艇を正しく受け取っているか。"""
    m = StageModel(["rt_s"])
    m.boosters = {0: [Fake(lambda z: z[:, 0])], 1: [Fake(lambda z: z[:, 2])], 2: [Fake(lambda z: z[:, 6])]}      # 2着は1着から、3着は2着から外の艇ほど強い
    x = pd.DataFrame({"rt_s": RNG.normal(size=30).astype(np.float32)})
    p = m.probs(x)
    np.testing.assert_allclose(p.sum(1), 1)
    s, lane = six(x["rt_s"].to_numpy()), np.tile(np.arange(6.0), (5, 1))
    first = softmax(s, np.ones((5, 6), bool))[:, 1]
    second = softmax(lane, lane != 1)[:, 5]
    third = softmax(lane, (lane != 1) & (lane != 5))[:, 0]
    np.testing.assert_allclose(p[:, probs.COMBO_INDEX["2-6-1"]], first * second * third, rtol=1e-5)


def test_absent_boat_gets_zero():
    m = StageModel(["rt_s"])
    m.boosters = {i: [Fake(lambda z: z[:, 0])] for i in range(3)}
    alive = np.ones((5, 6), bool)
    alive[:, 2] = False
    p = m.probs(pd.DataFrame({"rt_s": RNG.normal(size=30).astype(np.float32)}), alive)
    assert np.allclose(probs.bet_probs(p, "win")[:, 2], 0) and np.allclose(p.sum(1), 1)

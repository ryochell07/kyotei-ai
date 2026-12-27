import numpy as np
import yaml

from kyotei_ai import config, evaluate, picks
from kyotei_ai.probs import BETS, bet_probs
from kyotei_ai.value import VALUE_BETS


def _sample(n=300, seed=1):
    rng = np.random.default_rng(seed)
    p = rng.dirichlet(np.full(120, 0.15), n)
    return p, {b: rng.uniform(0.6, 1.3, (n, len(BETS[b][0]))) / np.maximum(bet_probs(p, b), 1e-3) for b in VALUE_BETS}


def test_marks_follow_the_fixed_watch_conditions():
    conf = {w["bet"]: w for w in yaml.safe_load((config.ROOT / "config" / "watch.yaml").read_text(encoding="utf-8"))["watch"]}
    assert conf["wide"]["ev"] == conf["exacta"]["ev"] == picks.WATCH_EV and conf["wide"]["stage"] == conf["exacta"]["stage"] == "late"
    p, e = _sample()
    c = picks.choose(p, e, "late")
    wide, exacta = ((bet_probs(p, b) * e[b]).max(axis=1) >= 1.1 for b in ("wide", "exacta"))
    assert ((c.rank == 0) == wide).all() and ((c.rank == 1) == (exacta & ~wide)).all()
    assert set(c.bet[c.rank == 0]) <= {VALUE_BETS.index("wide")} and set(c.bet[c.rank == 1]) <= {VALUE_BETS.index("exacta")}


def test_morning_never_shows_hot_marks():
    p, e = _sample()
    assert set(picks.choose(p, e, "base").rank) <= {2, 3}


def test_page_and_record_use_the_same_pick():
    p, e = _sample(40)
    c = picks.choose(p, e, "late")
    for i in range(len(p)):
        one = picks.for_page(p[i], {b: e[b][i] for b in VALUE_BETS}, "late")
        bet = VALUE_BETS[c.bet[i]]
        assert one["rank"] == picks.RANKS[c.rank[i]] and one["main"][:2] == [bet, BETS[bet][0][c.combo[i]]]


def test_pick_rows_count_every_race_once():
    p, e = _sample(200)
    pay = {b: (np.full((200, len(BETS[b][0])), 2.0), np.ones((200, len(BETS[b][0])), bool)) for b in VALUE_BETS}
    rows = {(r["kind"], r["rank"]): r for r in evaluate.pick_rows(p, e, "late", pay, np.array(["2026-01-01"] * 100 + ["2026-01-02"] * 100))}
    assert rows["main", "all"]["n_bets"] == 200 == sum(rows["main", k]["n_bets"] for k in picks.RANKS)
    assert rows["main", "all"]["roi"] == 2.0 and rows["dream", "all"]["hits"] == 200

"""3連単120通りの確率と、そこから作る全賭式の確率。

3連単の同時確率を先に作り、ほかの賭式はその合計で求める。だから賭式どうしの確率は必ず矛盾しない。
"""
from __future__ import annotations

from itertools import permutations

import numpy as np

PERMS = np.array(list(permutations(range(6), 3)))          # 120通り (0始まり)
COMBOS = ["-".join(str(b + 1) for b in p) for p in PERMS]
COMBO_INDEX = {c: i for i, c in enumerate(COMBOS)}
I, J, K = PERMS.T
BET_LABEL = {"win": "単勝", "place": "複勝", "exacta": "2連単", "quinella": "2連複", "wide": "拡連複", "trifecta": "3連単", "trio": "3連複"}


def _groups(bet: str) -> tuple[list[str], np.ndarray]:
    """賭式の組番と、120通りからの足し合わせ行列 (120, 組番数)。"""
    def keys(p):
        a, b, c = (int(x) + 1 for x in p)
        s = lambda *v: "-".join(map(str, sorted(v)))       # noqa: E731
        return {"win": [str(a)], "place": [str(a), str(b)], "exacta": [f"{a}-{b}"], "quinella": [s(a, b)],
                "wide": [s(a, b), s(a, c), s(b, c)], "trio": [s(a, b, c)], "trifecta": [f"{a}-{b}-{c}"]}[bet]
    names = sorted({k for p in PERMS for k in keys(p)}) if bet != "trifecta" else COMBOS
    mat = np.zeros((120, len(names)))
    for i, p in enumerate(PERMS):
        for k in keys(p):
            mat[i, names.index(k)] = 1.0
    return names, mat


BETS = {b: _groups(b) for b in BET_LABEL}


def bet_probs(p120: np.ndarray, bet: str) -> np.ndarray:
    """(…, 120) → (…, 組番数)。複勝は2着以内 (6艇立ての払戻対象)。"""
    return p120 @ BETS[bet][1]


def outcome_index(order: np.ndarray) -> np.ndarray:
    """1〜3着の位置 (レース, 3) → 120通りの番号。3着まで決まらないレースは -1。"""
    table = np.full((6, 6, 6), -1)
    table[I, J, K] = np.arange(120)
    ok = (order >= 0).all(axis=1)
    o = np.where(ok[:, None], order, 0)
    return np.where(ok, table[o[:, 0], o[:, 1], o[:, 2]], -1)

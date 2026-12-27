"""画面のおすすめ。1レースにつき1点だけ選び、印を付ける。画面の表示と成績の計算は、必ずこの同じ関数を使う。

  hot   激アツ … 直前の予測で、拡連複の推定期待値が110%以上 (config/watch.yaml の確認中の買い方)
  gem   お宝   … 直前の予測で、2連単の推定期待値が110%以上 (同上)
  solid 鉄板   … ◎の勝率が70%以上
  skip  見送り … どれにも当てはまらない
激アツとお宝は、その賭式で推定期待値が最も高い1点。鉄板と見送りは、当たる確率が50%以上の買い目のうち推定期待値が最も高い1点
(50%以上がなければ、最も当たりやすい1点)。
条件は 2026-12-27 に決めた。過去の成績を見て変えない。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .probs import BETS, bet_probs
from .value import VALUE_BETS

RANKS = ("hot", "gem", "solid", "skip")
WATCH_EV, SOLID_WIN, SAFE_P = 1.1, 0.7, 0.5
_COLS = [(b, i) for b in VALUE_BETS for i in range(len(BETS[b][0]))]           # 全賭式の買い目を1列に並べたもの
_BET = np.array([VALUE_BETS.index(b) for b, _ in _COLS])
_COMBO = np.array([i for _, i in _COLS])


@dataclass
class Picks:
    rank: np.ndarray        # RANKS の番号
    bet: np.ndarray         # VALUE_BETS の番号
    combo: np.ndarray       # 組番の番号
    p: np.ndarray           # 当たる確率
    pay: np.ndarray         # 当たったときの平均払戻の推定 (倍率)

    def __len__(self) -> int:
        return len(self.rank)


def choose(p120: np.ndarray, expected: dict[str, np.ndarray], stage: str) -> Picks:
    """p120 (レース, 120) と expected {賭式: (レース, 組番数)} から、レースごとに1点を選ぶ。"""
    p = np.concatenate([bet_probs(p120, b) for b in VALUE_BETS], axis=1)
    pay = np.concatenate([expected[b] for b in VALUE_BETS], axis=1)
    ev, rows = p * pay, np.arange(len(p120))
    best = lambda ok: np.where(ok, ev, -1.0).argmax(axis=1)                    # noqa: E731
    safe = p >= SAFE_P
    pick = np.where(safe.any(axis=1), best(safe), p.argmax(axis=1))
    rank = np.where(bet_probs(p120, "win").max(axis=1) >= SOLID_WIN, RANKS.index("solid"), RANKS.index("skip"))
    if stage == "late":
        for name, bet in (("gem", "exacta"), ("hot", "wide")):                 # 後に書いたほうが優先
            i = best(np.broadcast_to(_BET == VALUE_BETS.index(bet), ev.shape))
            ok = ev[rows, i] >= WATCH_EV
            pick, rank = np.where(ok, i, pick), np.where(ok, RANKS.index(name), rank)
    return Picks(rank, _BET[pick], _COMBO[pick], p[rows, pick], pay[rows, pick])


def for_page(p120: np.ndarray, expected: dict[str, np.ndarray], stage: str) -> dict:
    """1レース分。main がおすすめ、dream が最も当たりやすい3連単。"""
    c = choose(p120[None], {b: expected[b][None] for b in VALUE_BETS}, stage)
    bet, t = VALUE_BETS[int(c.bet[0])], int(np.argmax(p120))
    return {"rank": RANKS[int(c.rank[0])], "main": [bet, BETS[bet][0][int(c.combo[0])], round(float(c.p[0]), 4), round(float(c.pay[0]), 2)],
            "dream": ["trifecta", BETS["trifecta"][0][t], round(float(p120[t]), 4), round(float(expected["trifecta"][t]), 2)]}

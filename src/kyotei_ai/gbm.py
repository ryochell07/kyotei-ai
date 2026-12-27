"""3連単の着順を、1着・2着・3着の順に1つずつ予測する LightGBM。

  1着: P(i)          … 6艇から1着を選ぶ
  2着: P(j | i)      … 1着の艇の情報を足して、残り5艇から選ぶ
  3着: P(k | i, j)   … 1・2着の艇の情報を足して、残り4艇から選ぶ
この積が120通りの同時確率になる。競艇では「誰が、どのコースから勝ったか」で後続の決まり方が変わるので、
1つの強さで全着順を説明する Plackett-Luce より当てはまりが良い (docs/EVALUATION.md)。

base: 出走表と前日までの成績だけ (朝の予測用)
late: base に直前情報 (展示タイム、スタート展示、気象) を加えたもの (締切前の予測用)
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from .db import shift
from .features import CATEGORICAL, finish_order, late_columns, six
from .probs import I, J, K, outcome_index

PARAMS = dict(learning_rate=0.03, num_leaves=31, min_data_in_leaf=400, feature_fraction=0.2, bagging_fraction=0.8, bagging_freq=1,
              lambda_l2=20.0, max_cat_to_onehot=4, cat_smooth=50, max_bin=127, verbosity=-1, num_threads=0)
POSITIONS = (0, 1, 2)
# 先着した艇について、2着・3着のモデルに渡す情報。各艇との差も加える
LEADER = ["rt_s", "rt_racer", "rc_st", "rc_makuri", "rc_sashi", "nat_win", "ex_st", "ex_time_d", "rx_win"]
ROUNDS = 4000
MIN_SHOWN = 5             # 展示タイムが何艇分そろえば、直前情報が出たとみなすか (欠場が1艇あるレースも使う)
BATCH = 4000


@dataclass
class Labels:
    order: np.ndarray       # 1〜3着の位置
    alive: np.ndarray       # 出走した艇
    y: np.ndarray           # 3連単の番号 (-1 は不成立)

    @classmethod
    def of(cls, keys: pd.DataFrame) -> "Labels":
        place = six(keys["place"].to_numpy(dtype=float))
        order = finish_order(place)
        return cls(order, ~(place == 16), outcome_index(order))


def conditional(x: np.ndarray, columns: list[str], prev: np.ndarray) -> np.ndarray:
    """x (レース×6, 列) に、先着した艇 prev (レース, 0〜2隻) の情報を足す。"""
    if not prev.shape[1]:
        return x
    rows, lane, out = np.arange(len(prev)), np.tile(np.arange(6, dtype=np.float32), len(prev)), [x]
    for w in prev.T:
        first = np.repeat(w, 6).astype(np.float32)
        out += [first[:, None], (lane - first)[:, None]]
        for c in LEADER:
            if c in columns:
                v = six(x[:, columns.index(c)])
                lead = np.repeat(v[rows, w], 6)
                out += [lead[:, None], (v.ravel() - lead)[:, None]]
    return np.concatenate(out, axis=1, dtype=np.float32)


def names(columns: list[str], n_prev: int) -> list[str]:
    return columns + [f"{t}{m}" for m in range(n_prev) for t in ["first", "gap", *(a + c for c in LEADER if c in columns for a in ("lead_", "diff_"))]]


def softmax(score: np.ndarray, live: np.ndarray) -> np.ndarray:
    z = np.where(live, score.astype(float), -np.inf)
    top = z.max(axis=1, keepdims=True)
    e = np.exp(z - np.where(np.isfinite(top), top, 0.0))
    return e / np.maximum(e.sum(axis=1, keepdims=True), 1e-300)


@dataclass
class StageModel:
    """1つの予測段階 (base / late) のモデル。"""
    columns: list[str]
    boosters: dict = field(default_factory=lambda: {m: [] for m in POSITIONS})
    metrics: dict = field(default_factory=dict)

    def _choose(self, x: np.ndarray, prev: np.ndarray, live: np.ndarray) -> np.ndarray:
        m = prev.shape[1]
        z = conditional(x, self.columns, prev)
        return softmax(six(np.mean([b.predict(z) for b in self.boosters[m]], axis=0)), live)

    def probs(self, feats: pd.DataFrame, alive: np.ndarray | None = None) -> np.ndarray:
        """(レース, 120) の3連単の確率。alive=False の艇 (欠場) を含む組番は 0。"""
        n = len(feats) // 6
        alive = np.ones((n, 6), bool) if alive is None else alive
        out = np.empty((n, 120))
        for a in range(0, n, BATCH):
            x, live = feats.iloc[a * 6:(a + BATCH) * 6][self.columns].to_numpy(np.float32), alive[a:a + BATCH]
            r = len(live)
            p1, p2, p3 = self._choose(x, np.empty((r, 0), int), live), np.zeros((r, 6, 6)), np.zeros((r, 6, 6, 6))
            for i in range(6):
                rest = live.copy()
                rest[:, i] = False
                p2[:, i] = self._choose(x, np.full((r, 1), i), rest)
                for j in range(6):
                    if j != i:
                        last = rest.copy()
                        last[:, j] = False
                        p3[:, i, j] = self._choose(x, np.tile([i, j], (r, 1)), last)
            out[a:a + r] = np.where(live[:, I] & live[:, J] & live[:, K], p1[:, I] * p2[:, I, J] * p3[:, I, J, K], 0.0)
        return out


@dataclass
class Model:
    model_id: str
    base: StageModel
    late: StageModel
    train_start: str
    train_end: str

    def stage(self, name: str) -> StageModel:
        return self.late if name == "late" else self.base

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        d = {"model_id": self.model_id, "train_start": self.train_start, "train_end": self.train_end}
        for n in ("base", "late"):
            m = self.stage(n)
            d[n] = {"columns": m.columns, "boosters": {k: [b.model_to_string() for b in bs] for k, bs in m.boosters.items()}, "metrics": m.metrics}
        path.write_bytes(pickle.dumps(d))

    @classmethod
    def load(cls, path: Path) -> "Model":
        d = pickle.loads(path.read_bytes())            # 自分で暗号化・認証して保存したファイルだけを読む
        for n in ("base", "late"):
            m = d[n]
            d[n] = StageModel(m["columns"], {k: [lgb.Booster(model_str=s) for s in bs] for k, bs in m["boosters"].items()}, m["metrics"])
        return cls(**d)


def stage_columns(columns, stage: str) -> list[str]:
    late = set(late_columns(columns))
    return [c for c in columns if stage == "late" or c not in late]


class _Choice:
    """「残りの艇から1艇を選ぶ」学習データ。選ばれ終わった艇と欠場の艇の行は含めない。"""

    def __init__(self, x: np.ndarray, columns: list[str], lab: Labels, m: int):
        live = lab.alive.copy()
        for q in range(m):
            live[np.arange(len(live)), lab.order[:, q]] = False
        self.live, self.pick, self.rows = live, lab.order[:, m], np.arange(len(live))
        self.x = conditional(x, columns, lab.order[:, :m])[live.ravel()]

    def prob(self, score: np.ndarray) -> np.ndarray:
        s = np.full(self.live.shape, -np.inf)
        s[self.live] = score
        return softmax(s, self.live)

    def grad(self, score: np.ndarray, _data=None):
        p = self.prob(score)
        g, h = p.copy(), np.maximum(p * (1 - p), 1e-6)
        g[self.rows, self.pick] -= 1
        return g[self.live], h[self.live]

    def loss(self, score: np.ndarray, _data=None):
        return "nll", float(-np.log(np.maximum(self.prob(score)[self.rows, self.pick], 1e-12)).mean()), False


def _train(columns: list[str], data: _Choice, m: int, params: dict, rounds: int, valid: _Choice | None) -> lgb.Booster:
    cols = names(columns, m)
    conf = dict(feature_name=cols, categorical_feature=[c for c in CATEGORICAL if c in cols])
    ds, opt = lgb.Dataset(data.x, **conf), {**params, "objective": data.grad}
    if valid is None:
        return lgb.train(opt, ds, rounds)
    b = lgb.train(opt, ds, rounds, valid_sets=[lgb.Dataset(valid.x, reference=ds, **conf)], feval=valid.loss, callbacks=[lgb.early_stopping(80, verbose=False)])
    return lgb.Booster(model_str=b.model_to_string(num_iteration=b.best_iteration))


def race_dates(keys: pd.DataFrame) -> np.ndarray:
    return keys["date"].to_numpy()[::6].astype(str)


def take(keys: pd.DataFrame, feats: pd.DataFrame, mask: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame]:
    """レース単位の mask で行を選ぶ。"""
    m = np.repeat(mask, 6)
    return keys[m].reset_index(drop=True), feats[m].reset_index(drop=True)


def ready(feats: pd.DataFrame, stage: str) -> np.ndarray:
    """その段階の予測を出せるレース。late は展示タイムがそろっているもの。結果は見ない。"""
    return np.isfinite(six(feats["ex_time"].to_numpy())).sum(axis=1) >= MIN_SHOWN if stage == "late" else np.ones(len(feats) // 6, bool)


def usable(keys: pd.DataFrame, feats: pd.DataFrame, stage: str) -> np.ndarray:
    """学習に使えるレース。予測を出せて、3着まで確定しているもの。"""
    return ready(feats, stage) & (Labels.of(keys).y >= 0)


def train_stage(keys: pd.DataFrame, feats: pd.DataFrame, stage: str, valid_days: int = 90, seeds: int = 1, params: dict | None = None,
                rounds: list[int] | None = None) -> StageModel:
    """keys の期間だけで学習する。rounds (着順ごとの木の本数) を渡すと、全期間をその本数で学習する。
    渡さなければ、時系列の末尾 valid_days を検証にして本数を決める。"""
    cols, p = stage_columns(feats.columns, stage), {**PARAMS, **(params or {})}
    k, f = take(keys, feats, usable(keys, feats, stage))
    x, dates, model = f[cols].to_numpy(np.float32), race_dates(k), StageModel(cols)
    if len(dates) < 500:
        raise ValueError(f"学習レース数が不足しています ({len(dates)})")
    cut = None if rounds else shift(str(max(dates)), -valid_days)
    tr = np.ones(len(dates), bool) if rounds else dates <= cut
    lab, used, loss = Labels.of(k), [], []

    def part(mask: np.ndarray, m: int) -> _Choice:
        return _Choice(x[np.repeat(mask, 6)], cols, Labels(lab.order[mask], lab.alive[mask], lab.y[mask]), m)
    for m in POSITIONS:
        data, valid, n = part(tr, m), None if rounds else part(~tr, m), []
        for seed in range(seeds):
            b = _train(cols, data, m, {**p, "seed": seed + 1}, rounds[m] if rounds else ROUNDS, valid)
            n.append(b.num_trees())
            model.boosters[m].append(b)
        used.append(int(np.mean(n)))
        if valid is not None:
            loss.append(valid.loss(np.mean([b.predict(valid.x) for b in model.boosters[m]], axis=0))[1])
    model.metrics = {"stage": stage, "n_train": int(tr.sum()), "valid_from": cut, "rounds": used, "valid_nll": loss}
    return model

"""期待値の推定。公式のオッズを使わず、過去の実際の払戻だけから作る。

期待値 = P(的中) × E[払戻 | 的中, 発走前の情報]。右の項は、的中した組番の払戻をその時点の情報で回帰すれば偏りなく推定できる
(外れた組番のオッズは要らない)。実際のオッズを見られるときは、画面の「基準オッズ」と比べて判断する。
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from .features import six
from .probs import BETS, bet_probs

VALUE_BETS = ("trifecta", "trio", "exacta", "quinella", "wide")
BOAT_FEATS = ["rt_s_d", "rt_racer_d", "nat_win", "nat2", "cls", "loc_win", "motor2", "rc_win", "rc_st", "f_count", "se_pts", "r_pts120", "age"]
BOAT_LATE = ["ex_time_d", "ex_st", "ex_moved", "ex_tilt"]
RACE_FEATS = ["venue", "stage", "grade", "rno", "hour", "ent", "l1_s", "l1_win"]
RACE_LATE = ["pv_wind", "pv_wave", "pv_tail"]
PARAMS = dict(objective="gamma", learning_rate=0.05, num_leaves=31, min_data_in_leaf=300, feature_fraction=0.6, bagging_fraction=0.8,
              bagging_freq=1, lambda_l2=5.0, max_bin=127, verbosity=-1, num_threads=0)
MEMBERS = {b: np.array([[int(c) - 1 for c in name.split("-")] for name in BETS[b][0]]) for b in VALUE_BETS}


def combo_features(p120: np.ndarray, feats: pd.DataFrame, bet: str, race: np.ndarray, combo: np.ndarray, stage: str) -> pd.DataFrame:
    """race (レース番号の配列) と combo (組番の番号) の組ごとの入力。"""
    pb, win = bet_probs(p120, bet), bet_probs(p120, "win")
    mem = MEMBERS[bet][combo]
    out = {"logp": np.log(np.maximum(pb[race, combo], 1e-9)), "logp_max": np.log(np.maximum(pb.max(axis=1), 1e-9))[race],
           "rank": (pb.shape[1] - np.argsort(np.argsort(pb, axis=1), axis=1))[race, combo].astype(float)}
    boat, whole = BOAT_FEATS + (BOAT_LATE if stage == "late" else []), RACE_FEATS + (RACE_LATE if stage == "late" else [])
    for pos in range(mem.shape[1]):
        out[f"lane{pos}"], out[f"pwin{pos}"] = mem[:, pos].astype(float), win[race, mem[:, pos]]
        for c in boat:
            out[f"{c}{pos}"] = six(feats[c].to_numpy())[race, mem[:, pos]]
    for c in whole:
        out[c] = six(feats[c].to_numpy())[race, 0]
    return pd.DataFrame({k: np.asarray(v, dtype=np.float32) for k, v in out.items()})


def winners(keys: pd.DataFrame, pays: pd.DataFrame, bet: str) -> pd.DataFrame:
    """払戻のあった (レース番号, 組番の番号, 払戻)。返還艇のあったレースは、オッズが組み直されるので除く。"""
    head = keys.iloc[::6]
    clean = head["refunds"].fillna("").eq("").to_numpy()
    index = pd.Series(np.arange(len(head)), index=head["race_id"].astype(str))
    w = pays[pays["bet"] == bet]
    race = w["race_id"].astype(str).map(index)
    combo = w["combo"].map({c: i for i, c in enumerate(BETS[bet][0])})
    ok = race.notna() & combo.notna() & (w["amount"] >= 100)
    w = pd.DataFrame({"race": race[ok].astype(int), "combo": combo[ok].astype(int), "amount": w.loc[ok, "amount"].astype(float)})
    return w[clean[w["race"].to_numpy()]].reset_index(drop=True)


@dataclass
class ValueModel:
    stage: str
    boosters: dict = field(default_factory=dict)
    scale: dict = field(default_factory=dict)

    @classmethod
    def fit(cls, p120: np.ndarray, keys: pd.DataFrame, feats: pd.DataFrame, pays: pd.DataFrame, stage: str, bets=VALUE_BETS, rounds: int = 1500) -> "ValueModel":
        """p120 は、そのレースを学習に使っていないモデルの確率 (本番と同じ条件にそろえるため)。"""
        m = cls(stage)
        for bet in bets:
            w = winners(keys, pays, bet)
            x = combo_features(p120, feats, bet, w["race"].to_numpy(), w["combo"].to_numpy(), stage)
            y = w["amount"].to_numpy() / 100.0
            cut = int(len(w) * 0.85)                              # 時系列の末尾で木の本数を決める
            cat = ["venue", "stage", "grade"]
            tr = lgb.Dataset(x.iloc[:cut], y[:cut], categorical_feature=cat)
            va = lgb.Dataset(x.iloc[cut:], y[cut:], reference=tr, categorical_feature=cat)
            b = lgb.train(PARAMS, tr, rounds, valid_sets=[va], callbacks=[lgb.early_stopping(60, verbose=False)])
            n = max(1, b.best_iteration)
            m.scale[bet] = float(y[cut:].mean() / b.predict(x.iloc[cut:], num_iteration=n).mean())
            m.boosters[bet] = lgb.Booster(model_str=b.model_to_string(num_iteration=n))
        return m

    def expected_payout(self, p120: np.ndarray, feats: pd.DataFrame, bet: str) -> np.ndarray:
        """(レース, 組番数) の「当たったときの平均払戻 (倍率)」。"""
        n, k = len(p120), len(BETS[bet][0])
        race, combo = np.repeat(np.arange(n), k), np.tile(np.arange(k), n)
        out = np.empty(n * k)
        for a in range(0, n * k, 600_000):
            s = slice(a, a + 600_000)
            out[s] = self.boosters[bet].predict(combo_features(p120, feats, bet, race[s], combo[s], self.stage))
        return np.maximum(out * self.scale[bet], 1.0).reshape(n, k)

    def dump(self) -> dict:
        return {"stage": self.stage, "scale": self.scale, "boosters": {k: b.model_to_string() for k, b in self.boosters.items()}}

    @classmethod
    def restore(cls, d: dict) -> "ValueModel":
        return cls(d["stage"], {k: lgb.Booster(model_str=s) for k, s in d["boosters"].items()}, d["scale"])


def save(models: dict[str, ValueModel], path: Path) -> None:
    path.write_bytes(pickle.dumps({k: m.dump() for k, m in models.items()}))


def load(path: Path) -> dict[str, ValueModel]:
    return {k: ValueModel.restore(d) for k, d in pickle.loads(path.read_bytes()).items()}

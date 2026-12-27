"""当日の予測。

prepare: 朝に1回。履歴から当日の全レースの特徴量を作り、出走表だけの予測 (base) を台帳に残す
update:  直前情報 (展示タイム、スタート展示、気象) が出たレースの予測 (late) を台帳に残す
"""
from __future__ import annotations

import json
import logging
import os
import pickle
import warnings
from dataclasses import dataclass
from datetime import timedelta

import numpy as np
import pandas as pd

from . import config, features, history, http, ledger, train
from .db import now, now_jst, parse_closed, shift
from .features import DayContext, six
from .providers import official_files, openapi
from .value import VALUE_BETS

log = logging.getLogger(__name__)
# 当日の行は結果の列がすべて空なので出る。型は normalize でそろえてあり、影響はない
warnings.filterwarnings("ignore", message="The behavior of DataFrame concatenation with empty", category=FutureWarning)
AFTER = ["course", "st", "place", "technique", *[c for c in openapi.RS_COLS if c.startswith("rs_")]]     # 発走後に分かる列
SHOWN = [*openapi.EX_COLS, *openapi.PV_COLS]                                                             # 直前情報
MIN_SHOWN = 3            # 展示タイムが何艇分出ていれば、直前情報が公開されたとみなすか


class LiveSource:
    """当日の JSON。GitHub API で更新の有無を確認し、変わったときだけ本文を取得する。"""

    def __init__(self, con=None):
        self.api, self.pages = http.client("github_api", con), http.client("openapi", con)
        token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
        self.auth = {"Authorization": f"Bearer {token}"} if token else {}
        self.etag, self.sha = None, None

    def poll(self, day: str) -> bytes | None:
        """更新があれば本文、なければ None。GitHub API が使えなければ Pages から取る。"""
        y, ymd = day[:4], day.replace("-", "")
        try:
            head = {**self.auth, "Accept": "application/vnd.github+json", **({"If-None-Match": self.etag} if self.etag else {})}
            body = self.api.fetch(self.api.conf["head"], headers=head)
            if body is None:
                return None
            etag, sha = self.api.last_headers.get("ETag"), json.loads(body)[0]["sha"]
            if sha == self.sha:
                return None
            raw = self.api.fetch(self.api.conf["file"].format(y=y, ymd=ymd, ref=sha), headers={**self.auth, "Accept": "application/vnd.github.raw+json"})
            self.etag, self.sha = etag, sha
            return raw
        except (http.FetchFailed, http.FetchStop, ValueError, LookupError) as e:
            log.warning("GitHub API: %s。Pages から取得します", type(e).__name__)
            return self.pages.fetch(self.pages.conf["current"].format(y=y, ymd=ymd))


@dataclass
class DayState:
    """当日の作業状態。朝に作って保存し、当日の処理は履歴を読まずにこれだけを使う。"""
    day: str
    model_id: str
    created_at: str
    card: pd.DataFrame          # 出走表 (ctx.ids と同じ並び)
    ctx: DayContext

    @staticmethod
    def path():
        return config.DATA / "day.pkl"

    def save(self) -> None:
        self.path().write_bytes(pickle.dumps(self))

    @classmethod
    def load(cls) -> "DayState | None":
        try:
            return pickle.loads(cls.path().read_bytes())      # 自分で暗号化・認証して保存したファイルだけを読む
        except (FileNotFoundError, AttributeError, pickle.UnpicklingError, EOFError):
            return None


def fetch_card(day: str, con=None) -> pd.DataFrame:
    """当日の出走表。openapi が使えないときは公式の番組表ファイル。"""
    try:
        raw = LiveSource(con).poll(day)
        e, _ = openapi.parse_day(raw)
        if not e.empty:
            return e
    except (http.FetchFailed, http.FetchStop, ValueError) as err:
        log.warning("openapi: %s", type(err).__name__)
    log.warning("公式の番組表ファイルから出走表を読みます")
    return official_files.fetch_program(day, con)


def absent_lanes(rows: pd.DataFrame) -> list[int]:
    """1レース分の表から、欠場と分かる艇。ほかの艇の展示タイムが出ているのに、その艇だけないもの。"""
    t = rows["ex_time"].to_numpy(dtype=float)
    return [int(x) for x in rows["lane"].to_numpy()[~np.isfinite(t)]] if np.isfinite(t).sum() >= MIN_SHOWN else []


def _write(con, model, values, stage: str, card: pd.DataFrame, feats: pd.DataFrame, at) -> int:
    """予測して台帳に残す。card と feats は同じ並びで、1レース6行。"""
    if card.empty:
        return 0
    m = model.stage(stage)
    alive = np.ones((len(card) // 6, 6), bool)
    if stage == "late":
        for i in range(len(alive)):
            for lane in absent_lanes(card.iloc[i * 6:i * 6 + 6]):
                alive[i, lane - 1] = False
    p = m.probs(feats, alive)
    pay = {b: values[stage].expected_payout(p, feats, b) for b in VALUE_BETS}
    x, n, head = six(np.arange(len(feats))), 0, card.iloc[::6]
    cols = feats[m.columns].to_numpy()
    for i, (rid, closed) in enumerate(zip(head["race_id"].astype(str), head["closed_at"].astype(str))):
        gone = ",".join(str(j + 1) for j in np.flatnonzero(~alive[i]))
        n += ledger.append(con, rid, closed, stage, model.model_id, ledger.input_hash(cols[x[i]]), gone, p[i], {b: v[i] for b, v in pay.items()}, at)
    return n


def prepare(con, day: str) -> DayState:
    """履歴から当日の特徴量を作り、base の予測を残す。"""
    active = train.load_active()
    if active is None:
        raise RuntimeError("使用中のモデルがありません。kyotei train を実行してください")
    card = fetch_card(day, con).sort_values(["venue", "rno", "lane"], kind="stable").reset_index(drop=True)
    if card.empty:
        raise http.FetchFailed(f"{day} の出走表がありません")
    blank = card.copy()
    blank[AFTER + SHOWN] = np.nan
    past = history.load(end=shift(day, -1))
    keys, feats, ctx = features.build(pd.concat([past, blank], ignore_index=True), target=card["race_id"].unique(), context=True)
    assert keys["race_id"].astype(str).tolist() == card["race_id"].astype(str).tolist()
    model, values = active
    state = DayState(day, model.model_id, now_jst(), blank, ctx)
    n = _write(con, model, values, "base", blank, feats, now())
    log.info("%s: %d レース、base の予測 %d 件を記録", day, len(card) // 6, n)
    state.save()
    return state


def align(state: DayState, live: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """最新の表を state と同じ並びにする。選手が替わったレースは別に返す (特徴量を作り直す必要がある)。"""
    k = ["race_id", "lane"]
    ids = state.ctx.ids[k].astype({"race_id": str, "lane": int})
    m = ids.merge(live.astype({"race_id": str, "lane": int}), on=k, how="left")
    # 出走表から消えたレースは、朝の時点の行のまま残す
    lost = m["racer"].isna()
    if lost.any():
        for c in state.card.columns:
            if c not in k:
                m.loc[lost, c] = state.card.loc[lost.to_numpy(), c].to_numpy()
    changed = m["racer"].to_numpy(dtype=float) != state.ctx.ids["racer"].to_numpy(dtype=float)
    return m[live.columns], sorted(set(m["race_id"][changed]))


def update(con, state: DayState, live: pd.DataFrame, active, margin_min: float = 1.0) -> int:
    """直前情報が出ていて、締切前のレースを予測する。"""
    table, changed = align(state, live)
    at = now()
    limit = (at + timedelta(minutes=margin_min)).strftime("%Y-%m-%d %H:%M:%S")
    shown = np.isfinite(six(table["ex_time"].to_numpy(dtype=float))).sum(axis=1) >= MIN_SHOWN
    head = table.iloc[::6]
    go = shown & (head["closed_at"].astype(str) > limit).to_numpy() & ~head["race_id"].isin(changed).to_numpy()
    if not go.any():
        return 0
    rows = np.repeat(go, 6)
    card = table[rows].reset_index(drop=True)
    card[AFTER] = np.nan                       # 発走後の列は、締切前の予測には決して渡さない
    feats = state.ctx.pick(card["race_id"].unique()).feats(card)
    return _write(con, *active, "late", card, feats, at)


def last_close(live: pd.DataFrame):
    return parse_closed(str(live["closed_at"].astype(str).max()))

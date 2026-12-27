"""予測台帳。締切前に出した予測だけを追記し、あとから書き換えられない形で残す。"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import subprocess
import zlib
from datetime import datetime

import numpy as np
import pandas as pd

from . import config
from .db import now, parse_closed
from .probs import BETS
from .value import VALUE_BETS

SIZES = [len(BETS[b][0]) for b in VALUE_BETS]


def pack(a: np.ndarray, dtype) -> bytes:
    return zlib.compress(np.asarray(a, dtype=dtype).tobytes(), 6)


def unpack(b: bytes, dtype) -> np.ndarray:
    return np.frombuffer(zlib.decompress(b), dtype=dtype).astype(float)


def git_commit() -> str | None:
    sha = os.environ.get("GITHUB_SHA")
    if not sha:
        r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=config.ROOT, capture_output=True, text=True)
        sha = r.stdout.strip() if r.returncode == 0 else None
    return sha[:12] if sha else None


def input_hash(row: np.ndarray) -> str:
    return hashlib.sha256(np.nan_to_num(np.asarray(row, dtype=np.float32), nan=-9999.0).tobytes()).hexdigest()[:16]


def append(con: sqlite3.Connection, race_id: str, closed_at: str, stage: str, model_id: str, ihash: str, absent: str,
           p120: np.ndarray, payouts: dict[str, np.ndarray], at: datetime | None = None) -> bool:
    """締切前なら追記する。同じ入力・同じモデルの予測がすでにあれば何もしない。"""
    at = at or now()
    left = (parse_closed(closed_at) - at).total_seconds() / 60
    pid = hashlib.sha256(f"{race_id}|{stage}|{model_id}|{ihash}".encode()).hexdigest()[:24]
    if left <= 0 or con.execute("SELECT 1 FROM prediction WHERE prediction_id=?", (pid,)).fetchone():
        return False
    logp = np.log(np.maximum(p120, 1e-12))
    pays = np.concatenate([np.minimum(payouts[b], 60000) for b in VALUE_BETS])
    con.execute("INSERT INTO prediction VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (pid, race_id, at.isoformat(timespec="seconds"), closed_at, left, stage, model_id, git_commit(), ihash, absent,
                 pack(logp, np.float32), pack(pays, np.float16)))
    con.commit()
    return True


def _decode(r: sqlite3.Row) -> dict:
    pays = np.split(unpack(r["payouts"], np.float16), np.cumsum(SIZES)[:-1])
    p = np.exp(unpack(r["probs"], np.float32))
    return {**{k: r[k] for k in ("race_id", "predicted_at", "closed_at", "minutes_to_close", "stage", "model_id", "absent")},
            "p120": np.where(p <= 1.01e-12, 0.0, p), "payouts": dict(zip(VALUE_BETS, pays))}


def latest(con: sqlite3.Connection, day: str) -> dict[str, dict[str, dict]]:
    """race_id → {stage: 締切前の最後の予測}。"""
    out: dict[str, dict[str, dict]] = {}
    for r in con.execute("SELECT * FROM prediction WHERE race_id LIKE ? ORDER BY predicted_at", (day.replace("-", "") + "-%",)):
        out.setdefault(r["race_id"], {})[r["stage"]] = _decode(r)
    return out


def frame(con: sqlite3.Connection, start: str, end: str) -> pd.DataFrame:
    """期間内の、レースと段階ごとの最後の予測。"""
    q = """SELECT * FROM (SELECT *, ROW_NUMBER() OVER (PARTITION BY race_id, stage ORDER BY predicted_at DESC) AS rn FROM prediction
           WHERE race_id >= ? AND race_id < ?) WHERE rn = 1 ORDER BY race_id"""
    rows = [_decode(r) for r in con.execute(q, (start.replace("-", ""), end.replace("-", "") + "~"))]
    return pd.DataFrame(rows)


def summary(con: sqlite3.Connection) -> dict:
    r = con.execute("SELECT COUNT(*) n, COUNT(DISTINCT race_id) races, MIN(predicted_at) first, MAX(predicted_at) last FROM prediction").fetchone()
    return {**dict(r), "by_stage": {x["stage"]: x["n"] for x in con.execute("SELECT stage, COUNT(*) n FROM prediction GROUP BY stage")}}


def dumps(o) -> str:
    return json.dumps(o, ensure_ascii=False, separators=(",", ":"))

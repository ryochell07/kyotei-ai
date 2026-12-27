"""運用データの保管。暗号化して GitHub Release の添付ファイルに置く。リポジトリが公開でも、鍵がなければ中身は読めない。

まとまりごとに別のファイルにし、変わったものだけを送る。送信が終わってから古い版を消すので、途中で止まってもデータは残る。
  live      … 予測台帳、当日の作業状態、検証結果 (毎日・開催中に更新)
  models    … モデルと、その採用の記録 (再学習したとき)
  hist-YYYY … 年ごとの確定成績
書き込む処理は、live と hist が auto、models が retrain だけ。だから同時に動いても上書きし合わない。
"""
from __future__ import annotations

import hashlib
import hmac
import io
import json
import logging
import os
import sqlite3
import subprocess
import tarfile
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from . import config

log = logging.getLogger(__name__)
MAGIC, TAG = b"KYOTEI1\n", "state"
KEEP = {"live": 4, "models": 2}
MARK = ".pulled.json"


class StateError(RuntimeError):
    pass


def key() -> bytes:
    text = os.environ.get("KYOTEI_STATE_KEY", "")
    if len(text) < 32:
        raise StateError("KYOTEI_STATE_KEY が設定されていません")
    return hashlib.sha256(text.encode()).digest()


def seal(plain: bytes, group: str) -> bytes:
    nonce = os.urandom(12)
    return MAGIC + nonce + AESGCM(key()).encrypt(nonce, plain, group.encode())


def unseal(data: bytes, group: str) -> bytes:
    if not data.startswith(MAGIC):
        raise StateError(f"{group}: 形式が違います")
    n = len(MAGIC)
    try:
        return AESGCM(key()).decrypt(data[n:n + 12], data[n + 12:], group.encode())
    except InvalidTag:
        raise StateError(f"{group}: 復号できません (鍵が違うか、ファイルが壊れています)") from None


def files_of(group: str) -> list[Path]:
    d = config.DATA
    if group == "live":
        return [p for p in (d / "live.db", d / "day.pkl", *sorted(config.REPORTS.glob("*.json"))) if p.exists()]
    if group == "models":
        return sorted([*config.MODELS.glob("*.pkl"), *config.MODELS.glob("registry.json")])
    return [p for p in (config.HIST / f"entries_{group[5:]}.parquet", config.HIST / f"payouts_{group[5:]}.parquet") if p.exists()]


def groups() -> list[str]:
    return ["live", "models", *sorted(f"hist-{p.stem[-4:]}" for p in config.HIST.glob("entries_*.parquet"))]


def counts() -> dict[str, int]:
    """減っていないかを確かめるための件数。"""
    import pyarrow.parquet as pq

    out = {f"hist-{p.stem[-4:]}": pq.ParquetFile(p).metadata.num_rows for p in config.HIST.glob("entries_*.parquet")}
    reg = config.MODELS / "registry.json"
    out["models"] = len(json.loads(reg.read_text(encoding="utf-8"))) if reg.exists() else 0
    if config.DB_PATH.exists():
        con = sqlite3.connect(config.DB_PATH)
        try:
            out["live"] = con.execute("SELECT COUNT(*) FROM prediction").fetchone()[0]
        finally:
            con.close()
    return out


def pack(group: str) -> tuple[bytes, str]:
    """(tar.gz, 内容の指紋)。指紋は鍵付きなので、公開されても内容は推測できない。"""
    if group == "live" and config.DB_PATH.exists():
        con = sqlite3.connect(config.DB_PATH)
        con.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        con.close()
    buf, mac = io.BytesIO(), hmac.new(key(), group.encode(), hashlib.sha256)
    with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=1 if group.startswith("hist") else 6) as t:
        for p in files_of(group):
            data = p.read_bytes()
            info = tarfile.TarInfo(str(p.relative_to(config.DATA)))
            info.size = len(data)
            t.addfile(info, io.BytesIO(data))
            mac.update(info.name.encode() + b"\0" + data)
    return buf.getvalue(), mac.hexdigest()[:12]


def unpack(blob: bytes) -> None:
    config.ensure_dirs()
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as t:
        names = t.getnames()
        if "live.db" in names:                       # 前の実行の WAL が残っていると、古い内容が混ざる
            for s in ("-wal", "-shm"):
                Path(f"{config.DB_PATH}{s}").unlink(missing_ok=True)
        t.extractall(config.DATA, filter="data")


def _gh(*args: str) -> str:
    r = subprocess.run(["gh", *args], capture_output=True, text=True, cwd=config.ROOT)
    if r.returncode:
        raise StateError(f"gh {args[0]} {args[1]}: {r.stderr.strip()[:300]}")
    return r.stdout


def remote() -> dict[str, list[dict]]:
    """まとまり → 添付ファイル (新しい順)。名前は {まとまり}.{UTC時刻}.{指紋}.enc"""
    out: dict[str, list[dict]] = {}
    for a in json.loads(_gh("release", "view", TAG, "--json", "assets"))["assets"]:
        parts = a["name"].split(".")
        if len(parts) == 4 and parts[3] == "enc" and a.get("state", "uploaded") == "uploaded":
            out.setdefault(parts[0], []).append({"name": a["name"], "stamp": parts[1], "mark": parts[2], "size": a["size"]})
    return {g: sorted(v, key=lambda x: x["stamp"], reverse=True) for g, v in out.items()}


def pull(only: list[str] | None = None) -> list[str]:
    """最新の版を取り出す。復号できなければ1つ前の版を使う。"""
    have, done = remote(), []
    for g, versions in sorted(have.items()):
        if only and not any(g == o or g.startswith(o + "-") for o in only):
            continue
        for v in versions:
            with tempfile.TemporaryDirectory() as tmp:
                _gh("release", "download", TAG, "--pattern", v["name"], "--dir", tmp)
                try:
                    unpack(unseal((Path(tmp) / v["name"]).read_bytes(), g))
                except (StateError, tarfile.TarError) as e:
                    log.warning("%s: %s。1つ前の版を試します", g, e)
                    continue
            done.append(g)
            break
        else:
            raise StateError(f"{g}: 読める版がありません")
    (config.DATA / MARK).write_text(json.dumps(counts()))
    return done


def push(only: list[str] | None = None, force: bool = False) -> list[str]:
    """変わったまとまりだけを送る。取り出したときより件数が減っていたら送らない。"""
    mark, now_n = config.DATA / MARK, counts()
    before = json.loads(mark.read_text()) if mark.exists() else {}
    have, sent = remote(), []
    for g in groups():
        if only and g not in only and g.split("-")[0] not in only:
            continue
        if not files_of(g):
            continue
        if not force and now_n.get(g, 0) < before.get(g, 0):
            raise StateError(f"{g}: 件数が {before[g]} から {now_n.get(g, 0)} に減っています。保存を中止しました")
        if g in have and not mark.exists() and not force:
            raise StateError("取り出していない状態で上書きしようとしています。先に state pull を実行してください")
        plain, fp = pack(g)
        old = have.get(g, [])
        if old and old[0]["mark"] == fp:
            continue
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / f"{g}.{datetime.now(timezone.utc):%Y%m%d%H%M%S}.{fp}.enc"
            p.write_bytes(seal(plain, g))
            _gh("release", "upload", TAG, str(p))
        for v in old[KEEP.get(g, 2) - 1:]:
            _gh("release", "delete-asset", TAG, v["name"], "--yes")
        sent.append(g)
    mark.write_text(json.dumps(now_n))
    return sent


def usage_mb() -> float:
    return sum(v["size"] for vs in remote().values() for v in vs) / 1e6

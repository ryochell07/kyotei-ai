"""確定済みの履歴。年ごとの parquet に保存し、日ごとに差し替えて更新する。"""
from __future__ import annotations

import gzip
import logging
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from . import config, http
from .db import shift, today_jst
from .providers import openapi

log = logging.getLogger(__name__)
KEYS = ["date", "venue", "rno", "lane"]


def _paths(year: int) -> tuple[Path, Path]:
    return config.HIST / f"entries_{year}.parquet", config.HIST / f"payouts_{year}.parquet"


def load(start: str | None = None, end: str | None = None, columns: list[str] | None = None) -> pd.DataFrame:
    """[start, end] の出走艇。"""
    parts = []
    for p in sorted(config.HIST.glob("entries_*.parquet")):
        year = p.stem[-4:]
        if (start and year < start[:4]) or (end and year > end[:4]):
            continue
        parts.append(pd.read_parquet(p, columns=columns))
    if not parts:
        return openapi.normalize(pd.DataFrame(columns=columns or openapi.ENTRY_COLS))
    f = pd.concat(parts, ignore_index=True)
    if start:
        f = f[f["date"] >= start]
    if end:
        f = f[f["date"] <= end]
    return f.reset_index(drop=True)


def load_payouts(start: str | None = None, end: str | None = None) -> pd.DataFrame:
    parts = [pd.read_parquet(p) for p in sorted(config.HIST.glob("payouts_*.parquet"))
             if not ((start and p.stem[-4:] < start[:4]) or (end and p.stem[-4:] > end[:4]))]
    f = pd.concat(parts, ignore_index=True)
    return f[(f["date"] >= (start or "")) & (f["date"] <= (end or "9999"))].reset_index(drop=True)


def _write(path: Path, frame: pd.DataFrame) -> None:
    tmp = path.with_suffix(".tmp")
    frame.to_parquet(tmp, index=False, compression="zstd")
    tmp.replace(path)          # 途中で止まっても、壊れたファイルを残さない


def store(entries: pd.DataFrame, payouts: pd.DataFrame, dates: set[str]) -> None:
    """dates の分をまるごと差し替える。"""
    config.HIST.mkdir(parents=True, exist_ok=True)
    for year in sorted({int(d[:4]) for d in dates}):
        ep, pp = _paths(year)
        for path, new, keys in ((ep, entries, KEYS), (pp, payouts, ["date", "race_id", "bet", "combo"])):
            new = new[new["date"].str.startswith(str(year))]
            if path.exists():
                old = pd.read_parquet(path)
                new = pd.concat([old[~old["date"].isin(dates)], new], ignore_index=True)
            _write(path, new.drop_duplicates(keys).sort_values(keys).reset_index(drop=True))


def _parse_chunk(args) -> tuple[pd.DataFrame, pd.DataFrame]:
    zip_path, names = args
    es, ps = [], []
    with zipfile.ZipFile(zip_path) as z:
        for n in names:
            e, p = openapi.parse_day(z.read(n))
            es.append(e)
            ps.append(p)
    return pd.concat(es, ignore_index=True), pd.concat(ps, ignore_index=True)


def import_zip(path: Path, workers: int = 6) -> int:
    with zipfile.ZipFile(path) as z:
        names = sorted(n for n in z.namelist() if n.endswith(".json"))
    chunks = [(path, names[i:i + 20]) for i in range(0, len(names), 20)]
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(_parse_chunk, chunks))
    e = pd.concat([r[0] for r in res], ignore_index=True)
    p = pd.concat([r[1] for r in res], ignore_index=True)
    store(e, p, set(e["date"]))
    return e["race_id"].nunique()


def fetch_day(client: http.PoliteClient, day: str) -> bytes:
    """当年と前年は api、それより前は api-archive から取る。"""
    conf = client.conf
    ymd, y = day.replace("-", ""), day[:4]
    order = ("current", "archive") if int(y) >= int(today_jst()[:4]) - 1 else ("archive", "current")
    try:
        return client.fetch(conf[order[0]].format(y=y, ymd=ymd))
    except http.NotFound:
        return client.fetch(conf[order[1]].format(y=y, ymd=ymd))


def missing_days(until: str, lookback: int = 45) -> list[str]:
    """結果がまだ入っていない日。直近だけを調べる。"""
    first = shift(until, -lookback)
    f = load(first, until, columns=["date", "place"])
    done = set(f.loc[f["place"].notna(), "date"])
    return [d for d in (shift(first, i) for i in range(lookback + 1)) if d not in done]


def import_days(days: list[str], con=None, raw_dir: Path | None = None) -> dict:
    """指定した日を取り込む。openapi が使えない日は、公式の番組表・競走成績ファイルで補う。"""
    from .providers import official_files

    client, stats = http.client("openapi", con), {"days": 0, "races": 0, "fallback": 0, "failed": []}
    es, ps, got = [], [], set()
    for day in days:
        cached = raw_dir / f"{day.replace('-', '')}.json.gz" if raw_dir else None
        try:
            raw = gzip.decompress(cached.read_bytes()) if cached and cached.exists() else fetch_day(client, day)
            e, p = openapi.parse_day(raw)
            if e.empty or e["place"].notna().sum() == 0:
                raise http.FetchFailed("結果がまだありません")
        except (http.FetchFailed, http.FetchStop, ValueError) as err:
            log.warning("openapi %s: %s。公式ファイルで補います", day, type(err).__name__)
            try:
                e, p = official_files.fetch_day(day, con)
                stats["fallback"] += 1
            except (http.FetchFailed, http.FetchStop, ValueError) as err2:
                log.warning("公式ファイル %s: %s", day, type(err2).__name__)
                stats["failed"].append(day)
                continue
        es.append(e)
        ps.append(p)
        got.add(day)
    if got:
        e = pd.concat(es, ignore_index=True)
        store(e, pd.concat(ps, ignore_index=True), got)
        stats.update(days=len(got), races=int(e["race_id"].nunique()))
    return stats

"""パスと設定の読み込み。"""
from __future__ import annotations

import os
from pathlib import Path

import yaml

ROOT = Path(os.environ.get("KYOTEI_ROOT", Path(__file__).resolve().parents[2]))
DATA = Path(os.environ.get("KYOTEI_DATA", ROOT / "data"))
RAW = DATA / "raw"
HIST = DATA / "hist"          # 確定済みの履歴 (年ごとの parquet)
MODELS = DATA / "models"
REPORTS = DATA / "reports"
PUBLIC = ROOT / "public"
DB_PATH = DATA / "live.db"
USER_AGENT = "kyotei-ai-personal-research/0.1 (personal non-commercial; low rate)"

VENUES = {1: "桐生", 2: "戸田", 3: "江戸川", 4: "平和島", 5: "多摩川", 6: "浜名湖", 7: "蒲郡", 8: "常滑", 9: "津", 10: "三国",
          11: "びわこ", 12: "住之江", 13: "尼崎", 14: "鳴門", 15: "丸亀", 16: "児島", 17: "宮島", 18: "徳山", 19: "下関",
          20: "若松", 21: "芦屋", 22: "福岡", 23: "唐津", 24: "大村"}


def load_sources(path: Path | None = None) -> dict:
    with open(path or ROOT / "config" / "sources.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_dirs() -> None:
    for p in (DATA, RAW, HIST, MODELS, REPORTS, PUBLIC):
        p.mkdir(parents=True, exist_ok=True)

"""公式の番組表 (B) と競走成績 (K) のダウンロードファイル。openapi が止まったときの予備に使う。

F・L 回数、平均 ST、3連対率、グレード、チルト、スタート展示はこのファイルにないので欠損になる。
風向は方角で書かれていて、openapi の「スタートラインに対する向き」とは別物なので使わない。
"""
from __future__ import annotations

import re
import unicodedata

import pandas as pd

from .. import config, http
from . import lzh
from .openapi import ENTRY_COLS, WEATHER, normalize, race_id

CLS = {"A1": 1, "A2": 2, "B1": 3, "B2": 4}
PREF = dict(zip("群馬 埼玉 東京 福井 静岡 愛知 三重 滋賀 大阪 兵庫 徳島 香川 岡山 広島 山口 福岡 佐賀 長崎".split(),
                (10, 11, 13, 18, 22, 23, 24, 25, 27, 28, 36, 37, 33, 34, 35, 40, 41, 42)))
WCODE = {"晴": 1, "曇": 2, "曇り": 2, "雨": 3, "雪": 4, "霧": 5}
TECH = {"逃げ": 1, "差し": 2, "まくり": 3, "まくり差し": 4, "抜き": 5, "恵まれ": 6}
PLACE = {"F": 14, "L": 15, "K": 16, "S": 13}
BET = {"単勝": "win", "複勝": "place", "2連単": "exacta", "2連複": "quinella", "拡連複": "wide", "3連単": "trifecta", "3連複": "trio"}
ENTRY = re.compile(rb"^([1-6]) (\d{4})(.{8})(\d\d)(.{4})(\d\d)([AB][12])(.{5})(.{6})(.{5})(.{6})(.{3})(.{6})(.{3})(.{6})")
RESULT = re.compile(r"^\s{1,2}(0[1-6]|F|L[01]?|K[01]?|S[0-2]?)\s+([1-6]) (\d{4}) .{8}\s*\d+\s+\d+\s+(K|\d\.\d\d)?[ .]*\s+([1-6])?\s*([FLK])?\s*(\d?\.\d\d)?")


def _n(text: str) -> str:
    return unicodedata.normalize("NFKC", text)


def _f(raw: bytes) -> float | None:
    try:
        return float(raw)
    except ValueError:
        return None


def parse_program(raw: bytes, day: str) -> pd.DataFrame:
    rows, venue, title, race, day_no = [], None, None, {}, None
    lines = raw.replace(b"\r", b"").split(b"\n")
    for i, line in enumerate(lines):
        text = _n(line.decode("cp932", "replace"))
        if m := re.match(r"(\d\d)BBGN", text):
            venue, title, race, day_no = int(m.group(1)), None, {}, None
        elif "番組表" in text and "*" in text:
            title = _n(lines[i + 2].decode("cp932", "replace")).strip()
        elif title and day_no is None and (m := re.search(r"第\s*(\d+)\s*日", text)):
            day_no = int(m.group(1))
        elif m := re.match(r"\s*(\d+)R\s+(.*?)\s+(?:進入固定\s+)?H(\d+)m.*?(\d+):(\d+)", text):
            rno = int(m.group(1))
            race = {"race_id": race_id(day, venue, rno), "date": day, "venue": venue, "rno": rno, "title": title, "subtitle": m.group(2).strip(),
                    "distance": int(m.group(3)), "closed_at": f"{day} {int(m.group(4)):02d}:{m.group(5)}:00", "day_no": day_no}
        elif race and (m := ENTRY.match(line)):
            g = m.groups()
            rows.append({**race, "lane": int(g[0]), "racer": int(g[1]), "name": g[2].decode("cp932", "replace").replace("\u3000", ""), "age": int(g[3]),
                         "branch": PREF.get(g[4].decode("cp932", "replace")), "weight": float(g[5]), "cls": CLS[g[6].decode()],
                         "nat_win": _f(g[7]), "nat2": _f(g[8]), "loc_win": _f(g[9]), "loc2": _f(g[10]),
                         "motor_no": _f(g[11]), "motor2": _f(g[12]), "boat_no": _f(g[13]), "boat2": _f(g[14])})
    f = pd.DataFrame(rows, columns=ENTRY_COLS)
    return normalize(f[f.groupby("race_id")["lane"].transform("size") == 6].reset_index(drop=True))


def parse_result(raw: bytes, day: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, pays, venue, race, bet = [], [], None, None, None
    for line in raw.decode("cp932", "replace").replace("\r", "").split("\n"):
        text = _n(line)
        if m := re.match(r"(\d\d)KBGN", text):
            venue, race = int(m.group(1)), None
        elif m := re.match(r"\s+(\d+)R\s+.*H(\d+)m\s+(\S*)\s+風\s+(\S*)\s+(\d+)m\s+波\s+(\d+)cm", text):
            race = {"race_id": race_id(day, venue, int(m.group(1))), "rs_weather": WCODE.get(m.group(3)), "rs_wdir": None,
                    "rs_wind": float(m.group(5)), "rs_wave": float(m.group(6)), "technique": None}
            bet = None
        elif race and "レースタイム" in text:
            race["technique"] = TECH.get(text.split("レースタイム")[1].strip())
        elif race and (m := RESULT.match(text)):
            code, lane, racer, ex, course, flag, st = m.groups()
            st = float(st) if st else None
            rows.append({**race, "lane": int(lane), "racer": int(racer), "ex_time": float(ex) if ex and ex != "K" else None,
                         "course": int(course) if course else None, "st": -st if st and flag == "F" else st,
                         "place": int(code) if code.isdigit() else PLACE[code[0]]})
        elif race and (m := re.match(r"\s+(単勝|複勝|2連単|2連複|拡連複|3連単|3連複)?\s+((?:\d(?:-\d){0,2}\s+\d+\s*)+)", text)):
            bet = BET[m.group(1)] if m.group(1) else bet
            if bet:
                for combo, amount in re.findall(r"(\d(?:-\d){0,2})\s+(\d+)", re.sub(r"人気.*", "", text)):
                    pays.append((race["race_id"], day, bet, combo, int(amount)))
    res = pd.DataFrame(rows)
    if not res.empty:
        lost = res[res["place"].isin([14, 15, 16])].groupby("race_id")["lane"].agg(lambda s: ",".join(map(str, sorted(s))))
        res["refunds"] = res["race_id"].map(lost).fillna("")
    return res, pd.DataFrame(pays, columns=["race_id", "date", "bet", "combo", "amount"])


def _fetch(client, key: str, day: str) -> bytes:
    y, m, d = day.split("-")
    return lzh.extract(client.fetch(client.conf[key].format(ym=y + m, ymd6=y[2:] + m + d)))


def fetch_program(day: str, con=None) -> pd.DataFrame:
    return parse_program(_fetch(http.client("official_files", con), "program", day), day)


def fetch_day(day: str, con=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    client = http.client("official_files", con)
    return merge(parse_program(_fetch(client, "program", day), day), *parse_result(_fetch(client, "result", day), day))


def merge(program: pd.DataFrame, res: pd.DataFrame, pays: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    if res.empty:
        raise ValueError("競走成績がありません")
    cols = [c for c in res.columns if c not in ("race_id", "lane")]
    f = program.drop(columns=[c for c in cols if c != "racer"]).merge(res.rename(columns={"racer": "ran"}), on=["race_id", "lane"], how="left")
    changed = f["ran"].notna() & (f["ran"] != f["racer"])      # 選手変更: 元の選手の成績にしない
    f.loc[changed, ["course", "st", "place"]] = None
    for v in WEATHER.values():                                  # 直前の気象はないので、本番の値で代用しない (欠損のまま)
        f[f"pv_{v}"] = None
    return normalize(f.reindex(columns=ENTRY_COLS)), pays[pays["race_id"].isin(set(f["race_id"]))].reset_index(drop=True)

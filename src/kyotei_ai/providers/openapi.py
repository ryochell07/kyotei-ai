"""Boatrace Open API の JSON を、1行1艇の表と払戻の表に変換する。

列の分かる時点: 出走表の列は前日まで、ex_ と pv_ は締切の30〜7分前ごろ、rs_ と place / course / st は発走後。
"""
from __future__ import annotations

import json

import pandas as pd

BETS = {"trifecta": "trifecta", "trio": "trio", "exacta": "exacta", "quinella": "quinella", "quinella_place": "wide", "win": "win", "place": "place"}
PROGRAM = {"number": "racer", "name": "name", "rank_number": "cls", "branch_number": "branch", "birthplace_number": "birth", "age": "age",
           "weight": "weight", "flying_count": "f_count", "late_count": "l_count", "average_start_timing": "avg_st",
           "national_win_rate": "nat_win", "national_top_2_percent": "nat2", "national_top_3_percent": "nat3",
           "local_win_rate": "loc_win", "local_top_2_percent": "loc2", "local_top_3_percent": "loc3",
           "motor_number": "motor_no", "motor_top_2_percent": "motor2", "motor_top_3_percent": "motor3",
           "boat_number": "boat_no", "boat_top_2_percent": "boat2", "boat_top_3_percent": "boat3"}
PREVIEW = {"course_number": "ex_course", "start_timing": "ex_st", "weight": "ex_weight", "weight_adjustment": "ex_adj",
           "exhibition_time": "ex_time", "tilt_adjustment": "ex_tilt"}
WEATHER = {"wind_speed": "wind", "wind_direction_number": "wdir", "wave_height": "wave", "weather_number": "weather",
           "air_temperature": "air", "water_temperature": "water"}
BIG_PARTS = {1, 5, 6, 8}
RACE_COLS = ["race_id", "date", "venue", "rno", "closed_at", "grade", "title", "subtitle", "distance", "day_no"]
PV_COLS = [f"pv_{v}" for v in WEATHER.values()]
RS_COLS = [f"rs_{v}" for v in WEATHER.values()] + ["technique", "refunds"]
EX_COLS = [*PREVIEW.values(), "ex_prop", "ex_parts", "ex_big"]
TEXT = {"race_id", "date", "closed_at", "title", "subtitle", "name", "refunds"}
ENTRY_COLS = [*RACE_COLS, "lane", *PROGRAM.values(), *PV_COLS, *EX_COLS, *RS_COLS, "course", "st", "place"]


def race_id(date: str, venue: int, rno: int) -> str:
    return f"{date.replace('-', '')}-{int(venue):02d}-{int(rno):02d}"


def _races(day: dict):
    for stadium in ((day.get("programs") or {}).get("stadiums") or {}).values():
        yield from (stadium.get("races") or {}).values()


def parse_day(raw: bytes | str | dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """1日分の JSON → (出走艇の表, 払戻の表)。出走表のないレースは除く。"""
    day = raw if isinstance(raw, dict) else json.loads(raw)
    entries, pays = [], []
    for r in _races(day):
        racers = r.get("racers") or {}
        if not r.get("closed_at") or len(racers) != 6 or r.get("day_number_source") in ("中止", "順延"):
            continue
        rid = race_id(r["date"], r["stadium_number"], r["race_number"])
        pv, rs = r.get("preview") or {}, r.get("result") or {}
        base = {"race_id": rid, "date": r["date"], "venue": r["stadium_number"], "rno": r["race_number"], "closed_at": r["closed_at"],
                "grade": r.get("grade_number"), "title": r.get("title"), "subtitle": r.get("subtitle"), "distance": r.get("distance"),
                "day_no": r.get("day_number"), "technique": rs.get("technique_number"),
                "refunds": ",".join(str(x) for x in rs.get("refunds") or [])}
        for k, v in WEATHER.items():
            base[f"pv_{v}"], base[f"rs_{v}"] = pv.get(k), rs.get(k)
        for key, p in racers.items():
            lane = int(key)
            q, s = (pv.get("racers") or {}).get(key) or {}, (rs.get("racers") or {}).get(key) or {}
            row = {**base, "lane": lane, **{v: p.get(k) for k, v in PROGRAM.items()}, **{v: q.get(k) for k, v in PREVIEW.items()}}
            row["ex_time"] = row["ex_time"] or None
            parts = q.get("parts") or []
            shown = row["ex_time"] is not None
            row["ex_prop"] = int(bool(q.get("propeller"))) if shown else None
            row["ex_parts"] = len(parts) if shown else None
            row["ex_big"] = int(any(x.get("number") in BIG_PARTS for x in parts)) if shown else None
            # 本番で別の選手に替わっていたら (選手変更)、結果を元の選手の成績にしない
            same = s.get("number") in (None, p.get("number"))
            row.update(course=s.get("course_number") if same else None, st=s.get("start_timing") if same else None, place=s.get("place_number") if same else None)
            entries.append(row)
        for bet, items in (rs.get("payouts") or {}).items():
            for x in items or []:
                if x.get("amount") and x.get("combination"):
                    combo = x["combination"].replace("=", "-")
                    pays.append((rid, r["date"], BETS.get(bet, bet), combo, int(x["amount"])))
    return normalize(pd.DataFrame(entries, columns=ENTRY_COLS)), pd.DataFrame(pays, columns=["race_id", "date", "bet", "combo", "amount"])


def normalize(frame: pd.DataFrame) -> pd.DataFrame:
    for c in frame.columns:
        if c in TEXT:
            frame[c] = frame[c].astype("string")
        elif c in ("venue", "rno", "lane"):
            frame[c] = frame[c].astype("int16")
        else:
            frame[c] = pd.to_numeric(frame[c], errors="coerce").astype("float32")
    return frame

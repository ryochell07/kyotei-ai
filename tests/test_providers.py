import json
import struct

import pytest

from kyotei_ai.providers import lzh, openapi


def day_json(entries, pays, results=True, preview=True) -> bytes:
    """parse_day の逆。履歴の表から、配信元と同じ形の JSON を作る。"""
    num = lambda v: None if v is None or v != v else float(v)      # noqa: E731
    stadiums: dict = {}
    for rid, g in entries.groupby("race_id", sort=False):
        h = g.iloc[0]
        r = {"date": h["date"], "stadium_number": int(h["venue"]), "race_number": int(h["rno"]), "closed_at": h["closed_at"], "grade_number": 5, "title": h["title"],
             "subtitle": h["subtitle"], "distance": 1800, "day_number": 1, "racers": {}}
        if preview:
            r["preview"] = {**{k: num(h[f"pv_{v}"]) for k, v in openapi.WEATHER.items()}, "racers": {}}
        if results:
            r["result"] = {**{k: num(h[f"rs_{v}"]) for k, v in openapi.WEATHER.items()}, "technique_number": num(h["technique"]), "refunds": [], "racers": {}, "payouts": {}}
            back = {v: k for k, v in openapi.BETS.items()}
            for _, _, bet, combo, amount in pays[pays["race_id"] == rid].itertuples(index=False):
                r["result"]["payouts"].setdefault(back[bet], []).append({"combination": combo, "amount": amount})
        for x in g.to_dict("records"):
            key = str(int(x["lane"]))
            r["racers"][key] = {k: x[v] if v == "name" else num(x[v]) for k, v in openapi.PROGRAM.items()}
            if preview:
                r["preview"]["racers"][key] = {k: num(x[v]) for k, v in openapi.PREVIEW.items()}
            if results:
                r["result"]["racers"][key] = {"number": num(x["racer"]), "course_number": num(x["course"]), "start_timing": num(x["st"]), "place_number": num(x["place"])}
        stadiums.setdefault(str(int(h["venue"])), {"races": {}})["races"][str(int(h["rno"]))] = r
    return json.dumps({"programs": {"stadiums": stadiums}}).encode()


def test_parse_day_roundtrip(hist):
    f, pays = hist
    d = f["date"].iloc[0]
    e, p = pays[pays["date"] == d], f[f["date"] == d]
    got, gp = openapi.parse_day(day_json(p, e))
    for c in ("race_id", "lane", "racer", "place", "ex_time", "nat_win", "pv_wind", "closed_at"):
        assert got[c].tolist() == p.reset_index(drop=True)[c].tolist(), c
    assert sorted(gp.itertuples(index=False, name=None)) == sorted(e.itertuples(index=False, name=None))


def test_replaced_racer_result_is_not_attributed(hist):
    f, pays = hist
    d = f["date"].iloc[0]
    raw = json.loads(day_json(f[f["date"] == d], pays[pays["date"] == d]))
    race = raw["programs"]["stadiums"]["1"]["races"]["1"]
    race["result"]["racers"]["2"]["number"] = 9999
    got, _ = openapi.parse_day(raw)
    row = got[(got["race_id"] == got["race_id"].iloc[0]) & (got["lane"] == 2)].iloc[0]
    assert row["place"] != row["place"] and row["racer"] != 9999


def test_cancelled_or_incomplete_races_are_skipped(hist):
    f, pays = hist
    d = f["date"].iloc[0]
    raw = json.loads(day_json(f[f["date"] == d], pays[pays["date"] == d]))
    races = raw["programs"]["stadiums"]["1"]["races"]
    races["1"]["day_number_source"] = "中止"
    del races["2"]["racers"]["6"]
    got, _ = openapi.parse_day(raw)
    assert len(got) == len(f[f["date"] == d]) - 12


def archive(method: bytes, body: bytes, plain: bytes) -> bytes:
    """レベル0のヘッダーをもつ LZH。"""
    name = b"T.TXT"
    head = method + struct.pack("<II", len(body), len(plain)) + b"\0\0\0\0" + b"\x20\x00" + bytes([len(name)]) + name + struct.pack("<H", lzh._crc16(plain))
    return bytes([len(head), sum(head) & 255]) + head + body + b"\0"


def lh5(plain: bytes) -> bytes:
    """全部の文字を8ビットの固定長符号で表した、最も単純な -lh5- のブロック。"""
    bits = f"{len(plain):016b}" + f"{0:05b}{10:05b}" + f"{256:09b}" + f"{0:04b}{0:04b}" + "".join(f"{b:08b}" for b in plain)
    bits += "0" * (-len(bits) % 8)
    return bytes(int(bits[i:i + 8], 2) for i in range(0, len(bits), 8))


def test_lzh():
    text = "競走成績 テスト\r\n".encode("cp932") * 3
    assert lzh.extract(archive(b"-lh0-", text, text)) == text
    assert lzh.extract(archive(b"-lh5-", lh5(text), text)) == text
    broken = bytearray(archive(b"-lh0-", text, text))
    broken[40] ^= 1
    with pytest.raises(ValueError, match="CRC"):
        lzh.extract(bytes(broken))
    with pytest.raises(ValueError):
        lzh.extract(b"<html>not found</html>")

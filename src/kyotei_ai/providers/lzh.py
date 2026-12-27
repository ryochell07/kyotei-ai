"""LZH (-lh5- / -lh0-) の展開。公式の番組表・競走成績ファイルだけに使う最小の実装。"""
from __future__ import annotations

import struct


class _Bits:
    def __init__(self, data: bytes):
        self.data, self.pos = data, 0

    def peek(self, n: int) -> int:
        byte, shift = divmod(self.pos, 8)
        chunk = int.from_bytes(self.data[byte:byte + 4].ljust(4, b"\0"), "big")
        return (chunk >> (32 - shift - n)) & ((1 << n) - 1)

    def get(self, n: int) -> int:
        if n == 0:
            return 0
        v = self.peek(n)
        self.pos += n
        return v


def _table(lengths: list[int], bits: int) -> list[tuple[int, int]]:
    """符号長から、先頭 bits ビットで引く (記号, 符号長) の表を作る。"""
    table = [(0, 0)] * (1 << bits)
    code = 0
    for ln in range(1, bits + 1):
        for sym, n in enumerate(lengths):
            if n == ln:
                start = code << (bits - ln)
                table[start:start + (1 << (bits - ln))] = [(sym, ln)] * (1 << (bits - ln))
                code += 1
        code <<= 1
    return table


def _read_pt(b: _Bits, count_bits: int, special: int) -> list[tuple[int, int]]:
    n = b.get(count_bits)
    if n == 0:
        return [(b.get(count_bits), 0)] * (1 << 16)
    lens: list[int] = []
    while len(lens) < n:
        c = b.get(3)
        if c == 7:
            while b.get(1):
                c += 1
        lens.append(c)
        if len(lens) == special:
            lens += [0] * b.get(2)
    return _table(lens, 16)


def _read_c(b: _Bits, pt: list[tuple[int, int]]) -> list[tuple[int, int]]:
    n = b.get(9)
    if n == 0:
        return [(b.get(9), 0)] * (1 << 16)
    lens: list[int] = []
    while len(lens) < n:
        sym, ln = pt[b.peek(16)]
        b.pos += ln
        if sym == 0:
            lens.append(0)
        elif sym == 1:
            lens += [0] * (b.get(4) + 3)
        elif sym == 2:
            lens += [0] * (b.get(9) + 20)
        else:
            lens.append(sym - 2)
    return _table(lens, 16)


def _lh5(data: bytes, size: int) -> bytes:
    b, out = _Bits(data), bytearray()
    while len(out) < size:
        block = b.get(16) or 65536
        ctab = _read_c(b, _read_pt(b, 5, 3))
        ptab = _read_pt(b, 4, -1)
        for _ in range(block):
            sym, ln = ctab[b.peek(16)]
            b.pos += ln
            if sym < 256:
                out.append(sym)
            else:
                p, ln = ptab[b.peek(16)]
                b.pos += ln
                dist = p if p < 2 else (1 << (p - 1)) + b.get(p - 1)
                start = len(out) - dist - 1
                if start < 0:
                    raise ValueError("LZH: 参照位置が不正です")
                for i in range(sym - 253):
                    out.append(out[start + i])
            if len(out) >= size:
                break
    return bytes(out[:size])


def _crc16(data: bytes) -> int:
    crc = 0
    for x in data:
        crc ^= x
        for _ in range(8):
            crc = (crc >> 1) ^ 0xA001 if crc & 1 else crc >> 1
    return crc


def extract(raw: bytes) -> bytes:
    """先頭のファイルを展開する。CRC が合わなければ例外にする。"""
    if len(raw) < 24 or raw[2:5] != b"-lh":
        raise ValueError("LZH ではありません")
    method, packed, size, level = raw[2:7], *struct.unpack("<II", raw[7:15]), raw[20]
    if level in (0, 1):
        name = raw[21]
        crc = struct.unpack("<H", raw[22 + name:24 + name])[0]
        start = 2 + raw[0]
        if level == 1:
            nxt = struct.unpack("<H", raw[start - 2:start])[0]
            while nxt:
                start += nxt
                packed -= nxt
                nxt = struct.unpack("<H", raw[start - 2:start])[0]
    elif level == 2:
        crc, start = struct.unpack("<H", raw[21:23])[0], struct.unpack("<H", raw[:2])[0]
    else:
        raise ValueError(f"LZH: 未対応のヘッダ {level}")
    body = raw[start:start + packed]
    out = body[:size] if method == b"-lh0-" else _lh5(body, size) if method == b"-lh5-" else None
    if out is None:
        raise ValueError(f"LZH: 未対応の方式 {method!r}")
    if _crc16(out) != crc:
        raise ValueError("LZH: CRC が一致しません")
    return out

import sqlite3
from datetime import timedelta

import numpy as np
import pytest

from kyotei_ai import config, db, ledger, state
from kyotei_ai.probs import BETS
from kyotei_ai.value import VALUE_BETS


def add(con, left=20, ihash="a", stage="late", rid="20240105-01-01"):
    at = db.now()
    p = np.full(120, 1 / 120)
    pays = {b: np.full(len(BETS[b][0]), 50.0) for b in VALUE_BETS}
    return ledger.append(con, rid, (at + timedelta(minutes=left)).strftime("%Y-%m-%d %H:%M:%S"), stage, "m1", ihash, "3", p, pays, at)


def test_ledger_is_append_only(home):
    con = db.connect()
    assert add(con) and not add(con)                    # 同じ入力は二重に記録しない
    assert not add(con, left=-1, ihash="b")             # 締切後は記録しない
    for sql in ("UPDATE prediction SET model_id='x'", "DELETE FROM prediction"):
        with pytest.raises(sqlite3.IntegrityError):
            con.execute(sql)
    with pytest.raises(sqlite3.IntegrityError):
        con.execute("INSERT INTO prediction SELECT 'z',race_id,predicted_at,closed_at,-1,stage,model_id,git_commit,input_hash,absent,probs,payouts FROM prediction")


def test_ledger_roundtrip(home):
    con = db.connect()
    add(con)
    add(con, ihash="b", stage="base")
    got = ledger.latest(con, "2024-01-05")["20240105-01-01"]
    assert set(got) == {"late", "base"} and got["late"]["absent"] == "3"
    np.testing.assert_allclose(got["late"]["p120"], 1 / 120, rtol=1e-6)
    np.testing.assert_allclose(got["late"]["payouts"]["trio"], 50)
    assert len(ledger.frame(con, "2024-01-01", "2024-01-05")) == 2


def test_seal_detects_tampering_and_swaps(home, monkeypatch):
    blob = state.seal(b"secret", "live")
    assert b"secret" not in blob and state.unseal(blob, "live") == b"secret"
    for bad, group in ((blob[:-1] + bytes([blob[-1] ^ 1]), "live"), (blob, "models"), (b"x" + blob, "live")):
        with pytest.raises(state.StateError):
            state.unseal(bad, group)
    monkeypatch.setenv("KYOTEI_STATE_KEY", "z" * 40)
    with pytest.raises(state.StateError):
        state.unseal(blob, "live")


class FakeRelease:
    """gh release の代わり。"""

    def __init__(self):
        self.files = {}

    def __call__(self, *a):
        import json
        from pathlib import Path
        if a[1] == "view":
            return json.dumps({"assets": [{"name": n, "size": len(b), "state": "uploaded"} for n, b in self.files.items()]})
        if a[1] == "upload":
            self.files[Path(a[3]).name] = Path(a[3]).read_bytes()
        elif a[1] == "download":
            name = a[a.index("--pattern") + 1]
            (Path(a[a.index("--dir") + 1]) / name).write_bytes(self.files[name])
        elif a[1] == "delete-asset":
            del self.files[a[3]]
        return ""


def test_state_roundtrip_and_guards(home, monkeypatch, hist):
    from kyotei_ai import history
    rel = FakeRelease()
    monkeypatch.setattr(state, "_gh", rel)
    con = db.connect()
    add(con)
    history.store(*hist, set(hist[0]["date"]))
    assert set(state.push()) == {"live", "hist-2024"}
    assert state.push() == []                                          # 変わっていなければ送らない
    con.close()
    config.DB_PATH.unlink()
    (home / "hist" / "entries_2024.parquet").unlink()
    assert set(state.pull()) == {"live", "hist-2024"}
    con = db.connect()
    assert con.execute("SELECT COUNT(*) FROM prediction").fetchone()[0] == 1
    assert len(history.load()) == len(hist[0])
    con.close()
    # 件数が減ったら保存しない
    for p in home.glob("live.db*"):
        p.unlink()
    db.connect().close()
    with pytest.raises(state.StateError, match="減っています"):
        state.push(["live"])
    # 取り出していない状態では上書きしない
    (home / state.MARK).unlink()
    with pytest.raises(state.StateError, match="先に state pull"):
        state.push(["live"])


def test_broken_version_falls_back_to_previous(home, monkeypatch):
    import time
    rel = FakeRelease()
    monkeypatch.setattr(state, "_gh", rel)
    con = db.connect()
    add(con)
    state.push(["live"])
    time.sleep(1.1)                                                    # 名前の時刻は1秒単位
    add(con, ihash="b")
    state.push(["live"])
    con.close()
    newest = max(rel.files)
    rel.files[newest] = rel.files[newest][:-5]
    state.pull(["live"])
    assert db.connect().execute("SELECT COUNT(*) FROM prediction").fetchone()[0] == 1

import numpy as np
import pandas as pd
import pytest

from kyotei_ai import config
from kyotei_ai.providers import openapi


def make_history(days: int = 40, races: int = 4, venues=(1, 4), start: str = "2024-01-01", seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """実データと同じ列をもつ、人工の履歴。"""
    rng = np.random.default_rng(seed)
    rows, pays = [], []
    skill = rng.normal(0, 0.6, 60)
    for d in pd.date_range(start, periods=days).strftime("%Y-%m-%d"):
        for v in venues:
            for r in range(1, races + 1):
                rid = openapi.race_id(d, v, r)
                who = rng.choice(60, 6, replace=False)
                s = skill[who] + np.log([.55, .14, .12, .1, .06, .03]) + rng.gumbel(size=6)
                place = np.empty(6)
                place[np.argsort(-s)] = np.arange(1, 7)
                wind, wdir = rng.integers(0, 8), rng.integers(1, 18)
                for i in range(6):
                    row = dict.fromkeys(openapi.ENTRY_COLS)
                    row.update(race_id=rid, date=d, venue=v, rno=r, closed_at=f"{d} {10 + r}:30:00", grade=5, title="テスト杯", subtitle="予選", distance=1800, day_no=1,
                               lane=i + 1, racer=1000 + who[i], name=f"選手{who[i]}", cls=rng.integers(1, 5), branch=10, birth=10, age=30, weight=52.0, f_count=0, l_count=0,
                               avg_st=.15, nat_win=5 + skill[who[i]], nat2=30, nat3=50, loc_win=5, loc2=30, loc3=50, motor_no=rng.integers(1, 40), motor2=33, motor3=50,
                               boat_no=rng.integers(1, 40), boat2=33, boat3=50, ex_course=i + 1, ex_st=round(rng.uniform(0, .2), 2), ex_weight=52.0, ex_adj=0, ex_time=round(rng.uniform(6.6, 7), 2),
                               ex_tilt=-.5, ex_prop=0, ex_parts=0, ex_big=0, pv_wind=wind, pv_wdir=wdir, pv_wave=2, pv_weather=1, pv_air=15, pv_water=15, rs_wind=wind, rs_wdir=wdir,
                               rs_wave=2, rs_weather=1, rs_air=15, rs_water=15, technique=rng.integers(1, 5), refunds="", course=i + 1, st=round(rng.uniform(.05, .2), 2), place=place[i])
                    rows.append(row)
                o = np.argsort(place) + 1
                u = lambda *x: "-".join(map(str, sorted(x)))      # noqa: E731
                for bet, combo in (("trifecta", f"{o[0]}-{o[1]}-{o[2]}"), ("trio", u(*o[:3])), ("exacta", f"{o[0]}-{o[1]}"), ("quinella", u(*o[:2])), ("wide", u(o[0], o[1])),
                                   ("wide", u(o[0], o[2])), ("wide", u(o[1], o[2])), ("win", str(o[0])), ("place", str(o[0])), ("place", str(o[1]))):
                    pays.append((rid, d, bet, combo, int(rng.integers(100, 5000))))
    return openapi.normalize(pd.DataFrame(rows, columns=openapi.ENTRY_COLS)), pd.DataFrame(pays, columns=["race_id", "date", "bet", "combo", "amount"])


@pytest.fixture(scope="session")
def hist():
    return make_history()


@pytest.fixture
def home(tmp_path, monkeypatch):
    """データの置き場所を一時フォルダーに差し替える。"""
    for name, p in {"DATA": "", "RAW": "raw", "HIST": "hist", "MODELS": "models", "REPORTS": "reports"}.items():
        monkeypatch.setattr(config, name, tmp_path / p)
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "live.db")
    monkeypatch.setattr(config, "PUBLIC", tmp_path / "public")
    config.ensure_dirs()
    monkeypatch.setenv("KYOTEI_STATE_KEY", "k" * 40)
    monkeypatch.setenv("KYOTEI_SITE_PASSPHRASE", "test-passphrase-1234")
    return tmp_path

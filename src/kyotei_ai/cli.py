"""コマンド。`kyotei <コマンド>`"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys

from . import config, db
from .redact import mask_text


class _Mask(logging.Formatter):
    """公開されるログに秘密を出さない。"""

    def format(self, record):
        return mask_text(super().format(record))


def load_env() -> None:
    """手元での実行用。.env の値を、まだ設定されていない環境変数にだけ入れる。"""
    p = config.ROOT / ".env"
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            k, eq, v = line.partition("=")
            if eq and not line.lstrip().startswith("#"):
                os.environ.setdefault(k.strip(), v.strip().strip("\"'"))


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="kyotei", description="競艇の全自動分析")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("import-zip", help="年ごとの過去データ (zip) を取り込む")
    p.add_argument("paths", nargs="+")
    p = sub.add_parser("import-days", help="指定した期間を取り込む")
    p.add_argument("start")
    p.add_argument("end")
    p = sub.add_parser("train", help="再学習し、悪くなければ採用する")
    p.add_argument("--end")
    p.add_argument("--seeds", type=int, default=2)
    p.add_argument("--force", action="store_true", help="比較の結果にかかわらず採用する")
    p = sub.add_parser("backtest", help="CUT までで学習し、その後 END までを評価する")
    p.add_argument("cut")
    p.add_argument("end")
    p.add_argument("--name", default="backtest")
    p.add_argument("--seeds", type=int, default=2)
    sub.add_parser("rollback", help="1つ前のモデルに戻す")
    p = sub.add_parser("auto", help="保存先から取り出し、まだ済んでいない処理をすべて行う (GitHub Actions 用)")
    p.add_argument("--max-minutes", type=float, default=325)
    p = sub.add_parser("daily", help="毎日の処理")
    p.add_argument("--no-publish", action="store_true")
    p = sub.add_parser("raceday", help="開催中の処理")
    p.add_argument("--max-minutes", type=float, default=325)
    p.add_argument("--no-publish", action="store_true")
    p.add_argument("--no-save", action="store_true")
    p = sub.add_parser("state", help="暗号化した運用データの取り出しと保存")
    p.add_argument("action", choices=["pull", "push", "list"])
    p.add_argument("--only", nargs="*")
    p.add_argument("--force", action="store_true")
    sub.add_parser("status", help="状態の一覧")
    return ap


def main(argv: list[str] | None = None) -> int:
    a = _parser().parse_args(argv)
    load_env()
    h = logging.StreamHandler(sys.stderr)
    h.setFormatter(_Mask("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S"))
    logging.basicConfig(level=logging.INFO, handlers=[h])
    config.ensure_dirs()
    show = lambda o: print(mask_text(json.dumps(o, ensure_ascii=False, indent=1, default=str)))      # noqa: E731

    if a.cmd == "state":
        from . import state
        if a.action == "list":
            show({"files": state.remote(), "mb": round(state.usage_mb(), 1)})
        else:
            show({a.action: state.pull(a.only) if a.action == "pull" else state.push(a.only, a.force)})
        return 0
    if a.cmd == "auto":
        from . import state
        state.pull()                          # DB を開く前に取り出す
    con = db.connect()
    if a.cmd == "import-zip":
        from pathlib import Path

        from . import history
        for p in a.paths:
            show({p: history.import_zip(Path(p))})
    elif a.cmd == "import-days":
        from . import history
        days = [a.start]
        while days[-1] < a.end:
            days.append(db.shift(days[-1], 1))
        show(history.import_days(days, con))
    elif a.cmd == "train":
        from . import train
        show(train.run(a.end, a.seeds, a.force))
    elif a.cmd == "backtest":
        from . import features, history, train
        k, x = features.build(history.load(end=a.end))
        r = train.backtest(k, x, history.load_payouts(end=a.end), a.cut, a.end, a.seeds, keep=config.DATA / "cache" / a.name)
        train.write_report(a.name, r)
        show({s: v["summary"] for s, v in r["stages"].items()})
    elif a.cmd == "rollback":
        from . import train
        show(train.rollback())
    elif a.cmd == "auto":
        from . import run
        show(run.auto(con, a.max_minutes))
    elif a.cmd == "daily":
        from . import run
        show(run.daily(con, not a.no_publish))
    elif a.cmd == "raceday":
        from . import run
        show(run.raceday(con, a.max_minutes, not a.no_publish, not a.no_save))
    elif a.cmd == "status":
        from . import ledger, train
        show({"models": [{k: r[k] for k in ("model_id", "status", "train_end", "adopted_at")} for r in train.registry()[:5]],
              "ledger": ledger.summary(con),
              "cooldown": [dict(r) for r in con.execute("SELECT * FROM fetch_cooldown WHERE until_at > ?", (db.now_jst(),))]})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

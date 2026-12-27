"""公開リポジトリで動かすための約束を、設定ファイルに対して確かめる。"""
import re

import yaml

from kyotei_ai import config

FILES = sorted((config.ROOT / ".github").rglob("*.yml"))


def steps():
    for p in FILES:
        d = yaml.safe_load(p.read_text(encoding="utf-8"))
        for job in d.get("jobs", {}).values():
            for s in job["steps"]:
                yield p, job, s


def test_actions_are_pinned():
    for p in FILES:
        for ref in re.findall(r"uses:\s*(\S+)", p.read_text(encoding="utf-8")):
            assert ref.startswith("./") or re.search(r"@[0-9a-f]{40}$", ref), (p.name, ref)


def test_secrets_are_given_only_to_own_commands():
    for p, job, s in steps():
        assert "secrets." not in str({k: v for k, v in job.items() if k != "steps"}), p.name
        if "secrets." in str(s):
            assert "uses" not in s and ".venv/bin/kyotei" in s["run"], p.name


def test_scheduled_jobs_have_guard_and_avoid_busy_minutes():
    for p in FILES:
        d = yaml.safe_load(p.read_text(encoding="utf-8"))
        cron = [c["cron"] for c in (d.get(True) or {}).get("schedule", [])]
        if cron:
            assert all(c.split()[0] not in ("0", "30") for c in cron)
            assert all(any(s.get("uses") == "./.github/actions/guard" for s in j["steps"]) for j in d["jobs"].values())


def test_only_free_runners():
    for _, job, _ in steps():
        assert job["runs-on"] == "ubuntu-latest"


def test_no_private_data_in_repository():
    ignored = (config.ROOT / ".gitignore").read_text().split()
    assert {".env", "/data/"} <= set(ignored)

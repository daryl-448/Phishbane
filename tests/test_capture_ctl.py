"""capture/deploy: each target file, and ctl.sh run in a copy of the deploy folder with shims for ssh, rsync, and the
clock. The copy's target files name TEST-NET hosts. No host is contacted."""

import gzip
import json
import os
import re
import shutil
import subprocess
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from livecapture import __main__ as cli

DEPLOY = Path(__file__).parent.parent / "capture" / "deploy"
U4 = "root@u4.invalid"
PY = (
    "cd /opt/anti-phish/capture && runuser -u capture -- env PLAYWRIGHT_BROWSERS_PATH=/opt/anti-phish/ms-playwright"
    " /opt/anti-phish/venv/bin/python -m livecapture"
)
KEY = "fake-key-0123"
TEST2_END = datetime.fromisoformat("2026-12-12T08:41:29Z")  # timeline.SPLITS["test2"]
C6_TEST_END = datetime.fromisoformat("2026-12-13T22:33:11Z")  # the end of C6's held-out split (docs/PLAN.md, C6)
TARGET_VARS = ("CTL_HOST", "CTL_PULL", "CTL_FROZEN_UNTIL", "LIVECAPTURE_DATA", "LIVECAPTURE_ARGS")
SHIM = """#!{python}
import json, os, sys
with open(os.environ["SHIM_LOG"], "a") as f:
    f.write(json.dumps({{"cmd": {name!r}, "argv": sys.argv[1:], "stdin": sys.stdin.read(), "env": dict(os.environ)}}) + "\\n")
# SHIM_NO_FILES plays a droplet that holds none of the files ctl.sh asks about.
if os.environ.get("SHIM_NO_FILES") and sys.argv[2:4] == ["test", "-f"]:
    sys.exit(1)
"""
DATE = """#!{python}
import os, sys
args = sys.argv[1:]
if not any(a == "-d" or a.startswith("--date") for a in args):
    args = ["-d", "@" + os.environ["SHIM_NOW"], *args]
os.execv({real!r}, ["date", *args])
"""


def target_env(path: Path) -> dict[str, str]:
    """The variables that a target file sets, read in a shell that starts with an empty environment."""
    show = f'source "$1"; for v in {" ".join(TARGET_VARS)}; do if [ -n "${{!v+x}}" ]; then printf "%s=%s\\0" "$v" "${{!v}}"; fi; done'
    out = subprocess.run([shutil.which("bash"), "-c", show, "_", str(path)], env={}, capture_output=True, text=True, check=True)
    return dict(item.split("=", 1) for item in out.stdout.split("\0") if item)


def pull_commands(host: str, data: str, dest: Path) -> list[tuple[str, list[str]]]:
    """The commands that ctl.sh pull issued before targets existed, at 74902d8, for this host and data folder."""
    backup = f"sqlite3.connect(\"file:{data}/state/tasks.sqlite?mode=ro\", uri=True).backup(sqlite3.connect(\"/root/tasks-pull.sqlite\"))"
    return [
        ("ssh", [host, f"python3 -c 'import sqlite3; {backup}'"]),
        ("rsync", ["-a", "--exclude", ".*", "--exclude", "*.tmp", f"{host}:{data}/captures", f"{host}:{data}/feeds", f"{dest}/"]),
        ("rsync", ["-a", f"{host}:/root/tasks-pull.sqlite", f"{dest}/tasks.sqlite"]),
    ]


@pytest.fixture
def ctl(tmp_path):
    repo = tmp_path / "repo"
    deploy = repo / "capture" / "deploy"
    deploy.mkdir(parents=True)
    shutil.copy(DEPLOY / "ctl.sh", deploy)
    # A real ssh, if one ever ran, would find ~/.ssh through the passwd entry whatever HOME says. Each copied target
    # names its own TEST-NET-1 host instead of its droplet, so it would reach none.
    hosts = {}
    for n, path in enumerate(sorted(DEPLOY.glob("*.env")), 1):
        hosts[path.stem] = f"root@192.0.2.{n}"
        text, count = re.subn(r"^CTL_HOST=.*$", f"CTL_HOST={hosts[path.stem]}", path.read_text(), flags=re.MULTILINE)
        assert count == 1, path.name
        (deploy / path.name).write_text(text)
    git = ["git", "-C", str(repo), "-c", "user.name=test", "-c", "user.email=test@example.com"]
    for args in (["init", "-q"], ["add", "."], ["commit", "-qm", "targets"]):
        subprocess.run(git + args, check=True, capture_output=True)
    root = Path(subprocess.check_output(["git", "-C", str(repo), "rev-parse", "--show-toplevel"], text=True).strip())
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    shims = {name: SHIM.format(python=sys.executable, name=name) for name in ("ssh", "rsync")}
    shims["date"] = DATE.format(python=sys.executable, real=shutil.which("date"))
    for name, text in shims.items():
        (bin_dir / name).write_text(text)
        (bin_dir / name).chmod(0o755)
    log = tmp_path / "calls.jsonl"

    def run(*args, now="2026-12-14T00:00:00Z", env=None, xtrace=False):  # the default is after every thaw
        env = {k: v for k, v in os.environ.items() if k not in ("CHAIN_PATROL_API", "SSH_AUTH_SOCK")} | {
            "PATH": f"{bin_dir}:{os.environ['PATH']}", "HOME": str(tmp_path), "SHIM_LOG": str(log),
            "SHIM_NOW": str(int(datetime.fromisoformat(now).timestamp())),
        } | (env or {})
        out = subprocess.run(
            ["bash", *(["-x"] if xtrace else []), str(deploy / "ctl.sh"), *args], env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True,
            timeout=60,
        )
        calls = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
        log.unlink(missing_ok=True)
        return out, calls

    return SimpleNamespace(root=root, run=run, version=root / "capture" / "VERSION", host=hosts)


def test_every_target_has_its_own_pull_folder_a_data_folder_the_unit_can_write_and_arguments_run_accepts():
    targets = sorted(DEPLOY.glob("*.env"))
    assert {t.stem for t in targets} >= {"u4", "c5-pilot", "c5-week"}
    pulls = []
    for target in targets:
        show = 'set -eu; source "$1"; printf "%s\\n" "$CTL_HOST" "$CTL_PULL" "$LIVECAPTURE_DATA" "$LIVECAPTURE_ARGS"'
        out = subprocess.run(["bash", "-c", show, "_", str(target)], capture_output=True, text=True, check=True).stdout
        host, pull, data, args = out.splitlines()
        assert host.startswith("root@") and data.split("/")[:3] == ["", "srv", "capture"], target.name
        pulls.append(Path(pull))
        # systemd splits an unbraced $LIVECAPTURE_ARGS at whitespace.
        run = cli.parser().parse_args(["run", "--data", "/x", *args.split()])
        assert run.command == "run", target.name
    assert not [(a, b) for a in pulls for b in pulls if a is not b and a.is_relative_to(b)]


def test_no_target_value_holds_a_variable_or_an_empty_quoted_argument():
    for target in DEPLOY.glob("*.env"):
        values = dict(re.findall(r"^(\w+)=(.*)$", target.read_text(), re.MULTILINE))
        assert "LIVECAPTURE_ARGS" in values, target.name
        # The unit's EnvironmentFile does not expand variables, where bash, which reads the file in ctl.sh, does.
        assert [name for name, value in values.items() if "$" in value] == [], target.name
        # An argument such as --benign "" splits differently in the unit than in bash and in the tests here.
        assert not re.search(r"""(^|[\s=])(""|'')(\s|$)""", target_env(target)["LIVECAPTURE_ARGS"]), target.name


def test_targets_on_u4s_host_stay_frozen_until_test2_ends_and_no_host_runs_two_on_one_data_folder():
    targets = {t.stem: target_env(t) for t in DEPLOY.glob("*.env")}
    for name, env in targets.items():
        if env["CTL_HOST"] == U4:
            assert "CTL_FROZEN_UNTIL" in env and datetime.fromisoformat(env["CTL_FROZEN_UNTIL"]) >= TEST2_END, name
    shared = Counter((env["CTL_HOST"], env["LIVECAPTURE_DATA"]) for env in targets.values())
    assert [pair for pair, n in shared.items() if n > 1] == []


def test_every_variable_the_unit_reads_is_set_by_every_target():
    unit = (DEPLOY / "livecapture.service").read_text()
    exec_start = next(line for line in unit.splitlines() if line.startswith("ExecStart="))
    # systemd passes ${VAR} as one argument and splits $VAR at whitespace.
    braced, unbraced = set(re.findall(r"\$\{(\w+)\}", exec_start)), set(re.findall(r"\$(\w+)", exec_start))
    assert "LIVECAPTURE_DATA" in braced - unbraced and "LIVECAPTURE_ARGS" in unbraced - braced
    for target in DEPLOY.glob("*.env"):
        assert braced | unbraced <= set(target_env(target)), target.name


def test_setup_makes_apt_wait_for_the_dpkg_lock_before_its_first_apt_call():
    lines = [line.strip() for line in (DEPLOY / "setup.sh").read_text().splitlines()]
    lock = lines.index("""echo 'DPkg::Lock::Timeout "600";' >/etc/apt/apt.conf.d/90livecapture-lock""")
    # playwright install-deps runs apt-get too.
    apt = [i for i, line in enumerate(lines) if not line.startswith("#") and re.search(r"\bapt-get\b|install-deps", line)]
    assert apt and lock < min(apt)


def test_u4_deploy_refuses_before_its_time_and_runs_after_it(ctl):
    u4 = ctl.host["u4"]
    out, calls = ctl.run("u4", "deploy", now="2026-12-12T08:41:28Z")
    assert out.returncode == 1 and "2026-12-12T08:41:29Z" in out.stderr
    assert calls == [] and not ctl.version.exists()

    out, calls = ctl.run("u4", "deploy", now="2026-12-12T08:41:29Z")
    assert out.returncode == 0, out.stderr
    assert ctl.version.exists()
    ssh = [c["argv"] for c in calls if c["cmd"] == "ssh"]
    assert ssh[-1] == [u4, "bash", "/opt/anti-phish/capture/deploy/setup.sh", "u4"]
    assert [u4, "test", "-f", "/srv/capture/feeds/tranco/GQ9JK.csv"] in ssh
    # A key that an earlier target left on the host is gone before setup.sh restarts the crawler.
    assert [argv for argv in ssh if "secrets" in " ".join(argv)] == [ssh[-2]] == [[u4, "rm", "-f", "/etc/livecapture/secrets.env"]]


def test_u4_once_refuses_before_its_time_and_runs_after_it(ctl):
    u4 = ctl.host["u4"]
    out, calls = ctl.run("u4", "once", "https://a.test/", "phish", now="2026-12-12T08:41:28Z")
    assert out.returncode == 1 and "2026-12-12T08:41:29Z" in out.stderr and calls == []

    out, calls = ctl.run("u4", "once", "https://a.test/", "phish", now="2026-12-12T08:41:29Z")
    assert out.returncode == 0, out.stderr
    smoke = "/var/lib/livecapture/smoke"
    assert [(c["cmd"], c["argv"]) for c in calls] == [
        ("ssh", [u4, f"install -d -o capture -g capture {smoke} && {PY} once https://a.test/ --data {smoke} --label phish"])
    ]


def test_a_target_variable_from_the_operators_shell_does_not_override_the_targets_own(ctl):
    week = ctl.host["c5-week"]
    out, calls = ctl.run("c5-week", "once", "https://a.test/", env={"CTL_FROZEN_UNTIL": "2099-01-01T00:00:00Z"})
    assert out.returncode == 0, out.stderr
    assert [(c["cmd"], c["argv"][0]) for c in calls] == [("ssh", week)]


def test_the_pilot_runs_no_deploy_or_once_during_the_week_and_still_reports_its_status(ctl):
    # The pilot and the week share the C5 host's one unit and run.env, so a pilot deploy would end the week.
    thaw = target_env(DEPLOY / "c5-pilot.env")["CTL_FROZEN_UNTIL"]
    assert datetime.fromisoformat(thaw) >= datetime.fromisoformat("2026-12-14T00:00:00Z")
    for args in (["deploy"], ["once", "https://a.test/"]):
        out, calls = ctl.run("c5-pilot", *args, now="2026-12-07T12:00:00Z")
        assert out.returncode == 1 and thaw in out.stderr and calls == [], args
    out, calls = ctl.run("c5-pilot", "status", now="2026-12-07T12:00:00Z")
    assert out.returncode == 0 and [c["argv"][0] for c in calls] == [ctl.host["c5-pilot"]]


@pytest.mark.parametrize("args", [
    ["u5", "pull"], ["pull"], [], ["../deploy/u4", "pull"], ["u4", "restart"],
    ["c5-pilot", "logs", "10; reboot"], ["c5-pilot", "logs", "-5"],
    ["c5-week", "once", "https://a.test/", "phish;reboot"], ["c5-week", "once", "https://a.test/", "Phish"],
    ["c5-week", "once"], ["c5-week", "once", ""],
])
def test_an_unknown_target_command_or_argument_prints_the_usage(ctl, args):
    out, calls = ctl.run(*args)
    assert out.returncode == 2 and "ctl.sh <target> pull" in out.stdout and calls == []


def test_the_week_runs_no_deploy_or_once_before_c6s_held_out_split_ends(ctl):
    thaw = target_env(DEPLOY / "c5-week.env")["CTL_FROZEN_UNTIL"]
    assert datetime.fromisoformat(thaw) >= C6_TEST_END
    for args in (["deploy"], ["once", "https://a.test/"]):
        out, calls = ctl.run("c5-week", *args, now="2026-12-13T22:33:10Z")
        assert out.returncode == 1 and thaw in out.stderr and calls == [], args
    out, calls = ctl.run("c5-week", "pull", now="2026-12-13T22:33:10Z")
    assert out.returncode == 0 and calls, out.stderr


def test_logs_asks_the_journal_for_n_lines(ctl):
    pilot = ctl.host["c5-pilot"]
    out, calls = ctl.run("c5-pilot", "logs", "20")
    assert out.returncode == 0, out.stderr
    assert [(c["cmd"], c["argv"]) for c in calls] == [("ssh", [pilot, "journalctl", "-u", "livecapture", "-n", "20", "--no-pager"])]


def test_u4_pull_and_status_issue_the_commands_they_issued_before_targets(ctl):
    u4 = ctl.host["u4"]
    out, calls = ctl.run("u4", "pull")
    dest = ctl.root / "data" / "captures"
    assert out.returncode == 0, out.stderr
    assert [(c["cmd"], c["argv"]) for c in calls] == pull_commands(u4, "/srv/capture", dest) and dest.is_dir()
    out, calls = ctl.run("u4", "status")
    assert [(c["cmd"], c["argv"]) for c in calls] == [("ssh", [u4, f"{PY} status --data /srv/capture"])]


def test_the_pilot_pulls_from_its_host_into_its_own_folder(ctl):
    pilot = ctl.host["c5-pilot"]
    out, calls = ctl.run("c5-pilot", "pull")
    dest = ctl.root / "data" / "captures-c5" / "pilot"
    assert out.returncode == 0, out.stderr
    assert [(c["cmd"], c["argv"]) for c in calls] == pull_commands(pilot, "/srv/capture/pilot", dest)
    assert dest.is_dir() and not (ctl.root / "data" / "captures").exists()
    out, calls = ctl.run("c5-pilot", "status")
    assert [(c["cmd"], c["argv"]) for c in calls] == [("ssh", [pilot, f"{PY} status --data /srv/capture/pilot"])]


def test_the_week_deploy_sends_the_key_on_stdin_only(ctl):
    week = ctl.host["c5-week"]
    (ctl.root / ".env").write_text(f'OTHER=1\nCHAIN_PATROL_API= "{KEY}"\t\r\n')
    out, calls = ctl.run("c5-week", "deploy")
    assert out.returncode == 0, out.stderr
    secret = [i for i, c in enumerate(calls) if KEY in c["stdin"]]
    assert len(secret) == 1
    call = calls[secret[0]]
    assert (call["cmd"], call["argv"][0], call["stdin"]) == ("ssh", week, f"CHAIN_PATROL_API={KEY}\n")
    assert all(part in call["argv"][-1] for part in ("umask 077", "/etc/livecapture/secrets.env", "chmod 600"))
    assert not [c["argv"] for c in calls if c["cmd"] == "ssh" and re.search(r"\brm\b", " ".join(c["argv"]))]
    assert not any(KEY in json.dumps([c["argv"], c["env"]]) for c in calls) and KEY not in out.stdout + out.stderr
    ssh = [c["argv"] for c in calls if c["cmd"] == "ssh"]
    assert ssh[-1] == [week, "bash", "/opt/anti-phish/capture/deploy/setup.sh", "c5-week"] and secret[0] < len(calls) - 1
    assert [c["argv"][-1] for c in calls if c["cmd"] == "rsync"] == [f"{week}:/opt/anti-phish/capture/"]


def test_the_week_deploy_keeps_the_key_out_of_a_bash_x_trace(ctl):
    (ctl.root / ".env").write_text(f"CHAIN_PATROL_API={KEY}\n")
    out, calls = ctl.run("c5-week", "deploy", xtrace=True)
    assert out.returncode == 0, out.stderr
    assert f"+ HOST={ctl.host['c5-week']}" in out.stderr  # the trace ran up to the deploy
    assert KEY not in out.stdout + out.stderr
    assert [c["stdin"] for c in calls if KEY in c["stdin"]] == [f"CHAIN_PATROL_API={KEY}\n"]


@pytest.mark.parametrize("line", [
    f"export CHAIN_PATROL_API={KEY}\n", f"CHAIN_PATROL_API={KEY} # from email\n",
    f'export\tCHAIN_PATROL_API="{KEY}"\t# from email\r\n', f"CHAIN_PATROL_API='{KEY}'#note\n",
])
def test_the_week_deploy_reads_an_exported_key_and_drops_an_inline_comment(ctl, line):
    (ctl.root / ".env").write_text(f"OTHER=1\n{line}")
    out, calls = ctl.run("c5-week", "deploy")
    assert out.returncode == 0, out.stderr
    assert [c["stdin"] for c in calls if "CHAIN_PATROL_API" in c["stdin"]] == [f"CHAIN_PATROL_API={KEY}\n"]


def test_a_deploy_uploads_the_tranco_list_only_to_a_target_that_reads_it(ctl):
    u4 = ctl.host["u4"]
    (ctl.root / ".env").write_text(f"CHAIN_PATROL_API={KEY}\n")
    no_files = {"SHIM_NO_FILES": "1"}
    uploads = lambda calls: [c for c in calls if "GQ9JK" in " ".join(c["argv"])]
    # The fixture's repo holds no Tranco archive, and c5-pilot reads no Tranco list. Its freeze ends on 2026-12-14.
    out, calls = ctl.run("c5-pilot", "deploy", now="2026-12-14T00:00:00Z", env=no_files)
    assert out.returncode == 0, out.stderr
    assert uploads(calls) == [] and calls[-1]["argv"][-1] == "c5-pilot"

    archive = ctl.root / "data" / "brands" / "raw" / "tranco-5eb0b33de1e2.gz"
    archive.parent.mkdir(parents=True)
    archive.write_bytes(gzip.compress(b"1,a.test\n2,b.test\n"))
    out, calls = ctl.run("c5-pilot", "deploy", now="2026-12-14T00:00:00Z", env=no_files)
    assert out.returncode == 0 and uploads(calls) == []

    out, calls = ctl.run("u4", "deploy", now="2026-12-12T08:41:29Z", env=no_files)
    assert out.returncode == 0, out.stderr
    assert [(c["argv"], c["stdin"]) for c in uploads(calls)] == [
        ([u4, "test", "-f", "/srv/capture/feeds/tranco/GQ9JK.csv"], ""),
        ([u4, "cat >/opt/anti-phish/capture/deploy/tranco-GQ9JK.csv"], "1,a.test\n2,b.test\n"),
    ]
    out, calls = ctl.run("u4", "deploy", now="2026-12-12T08:41:29Z")
    assert out.returncode == 0 and [c["argv"][1:] for c in uploads(calls)] == [["test", "-f", "/srv/capture/feeds/tranco/GQ9JK.csv"]]

    # The week reads Tranco among three benign lists and polls ChainPatrol, so it gets both the list and the key.
    week = ctl.host["c5-week"]
    out, calls = ctl.run("c5-week", "deploy", env=no_files)
    assert out.returncode == 0, out.stderr
    assert [(c["argv"], c["stdin"]) for c in uploads(calls)] == [
        ([week, "test", "-f", "/srv/capture/week/feeds/tranco/GQ9JK.csv"], ""),
        ([week, "cat >/opt/anti-phish/capture/deploy/tranco-GQ9JK.csv"], "1,a.test\n2,b.test\n"),
    ]
    assert [c["stdin"] for c in calls if "CHAIN_PATROL_API" in c["stdin"]] == [f"CHAIN_PATROL_API={KEY}\n"]
    assert calls[-1]["argv"] == [week, "bash", "/opt/anti-phish/capture/deploy/setup.sh", "c5-week"]


@pytest.mark.parametrize("env_file", [None, "OTHER=1\n", "CHAIN_PATROL_API=\n", 'CHAIN_PATROL_API= " \t"\r\n'])
def test_a_week_deploy_without_the_key_copies_nothing(ctl, env_file):
    if env_file is not None:
        (ctl.root / ".env").write_text(env_file)
    out, calls = ctl.run("c5-week", "deploy")
    assert out.returncode == 1 and "CHAIN_PATROL_API" in out.stderr
    assert calls == [] and not ctl.version.exists()

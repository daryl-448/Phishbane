"""The service loop, the derived benign tasks, and the CLI, against local fixtures."""

import gzip
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from livecapture import __main__ as cli
from livecapture import crawl, feeds, service
from livecapture.taskdb import TaskDB, new_task

CAPTURE = Path(__file__).parent.parent / "capture"


def test_serve_captures_feed_tasks_and_exits_zero_on_sigterm(capture_server, tmp_path):
    first, second = f"{capture_server.url}/login.html", f"{capture_server.url}/late_field.html"
    feed = tmp_path / "feed.txt"
    feed.write_text(f"{first}\nnot a url\n{second}\n{first}\n")
    data = tmp_path / "data"
    db_path = data / "state" / "tasks.sqlite"
    code = (
        "import logging, sys; from pathlib import Path; from livecapture import service; logging.basicConfig(level=20); "
        f"sys.exit(service.serve(Path({str(data)!r}), phish_feeds={{'fixture': service.feeds.Feed({feed.as_uri()!r})}}, benign_lists={{}}, benign_queue=0))"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", code], env=os.environ | {"PYTHONPATH": str(CAPTURE)}, stderr=subprocess.PIPE, text=True
    )
    try:
        deadline = time.monotonic() + 60
        while not (db_path.exists() and TaskDB(db_path).summary()["by_state"].get("done") == 1):
            assert time.monotonic() < deadline and proc.poll() is None
            time.sleep(0.2)
        time.sleep(1)
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(timeout=60) == 0
    finally:
        proc.kill()
    log = proc.stderr.read()

    db = TaskDB(db_path)
    done, queued = db.state(new_task(first, "phish", "", "", 0).task_id), db.state(new_task(second, "phish", "", "", 0).task_id)
    assert (done["state"], done["outcome"]) == ("done", "loaded")
    assert (queued["state"], queued["attempts"]) == ("queued", 0)
    assert f"{queued['task_id']} abandoned on shutdown" in log and "stopped" in log
    record = json.loads(gzip.decompress((data / "captures" / done["record"]).read_bytes()))
    assert record["task"]["label"] == "phish" and record["task"]["sources"] == ["fixture"]
    assert [p.name.endswith(".txt.gz") for p in (data / "feeds" / "fixture").iterdir()] == [True]
    assert db.summary()["feeds"]["fixture"]["urls"] == 2


@pytest.mark.parametrize("source, rank, tranco_list", [("tranco", 42, "GQ9JK"), ("defillama", None, None)])
def test_loaded_home_queues_same_site_benign_tasks(browser, capture_server, tmp_path, source, rank, tranco_list):
    paths = service.Paths(tmp_path)
    db = TaskDB(paths.db)
    home = new_task(f"{capture_server.url}/home.html", "benign", source, "home", 1.0, rank=rank, tranco_list=tranco_list)
    db.enqueue([home], seen_at=1.0)
    cap, record = service.process(db, browser, db.claim(), paths, "test")
    derived = {t.kind: t for t in service.derived_tasks(home, cap, 2.0)}
    assert set(derived) == {"deep", "login", "notfound"}
    assert derived["login"].url == f"{capture_server.url}/login.html"
    assert derived["deep"].url == f"{capture_server.url}/apis.html"
    assert derived["notfound"].url.startswith(capture_server.url + "/") and len(derived["notfound"].url.rsplit("/", 1)[1]) == 16
    assert {(t.parent, t.source, t.rank, t.tranco_list, t.label) for t in derived.values()} == {
        (home.task_id, source, rank, tranco_list, "benign")
    }
    assert record.exists() and db.state(home.task_id)["state"] == "done"


def test_once_then_status_from_the_cli(capture_server, tmp_path):
    env = os.environ | {"PYTHONPATH": str(CAPTURE)}
    url = f"{capture_server.url}/login.html"
    run = lambda *args: subprocess.run(
        [sys.executable, "-m", "livecapture", *args, "--data", str(tmp_path)], env=env, capture_output=True, text=True, timeout=120
    )
    once = run("once", url, "--label", "phish")
    assert once.returncode == 0, once.stderr
    record = Path(once.stdout.strip())
    assert record.is_file() and record.parent.parent == tmp_path / "captures"
    status = run("status")
    assert status.returncode == 0, status.stderr
    out = json.loads(status.stdout)
    assert out["by_state"] == {"done": 1} and out["by_outcome"] == {"loaded": 1}
    assert list(out["captures_per_day"].values()) == [{"phish": 1}]
    assert out["queue"]["total"] == 0 and out["last_capture_at"] and out["free_disk_gb"] > 0



def test_a_feed_body_that_does_not_parse_is_a_failed_poll(tmp_path):
    body = tmp_path / "feed.txt"
    body.write_text("rate limited")
    paths = service.Paths(tmp_path / "data")
    db = TaskDB(paths.db)
    service.poll(db, paths, "bad", service.feeds.Feed(body.as_uri(), parse=int))
    poll = db.summary()["feeds"]["bad"]
    assert poll["ok"] is False and "invalid literal" in poll["error"]
    assert db.summary()["queue"]["total"] == 0 and not (paths.feeds / "bad").exists()


def test_a_feed_with_a_download_is_polled_through_it(tmp_path):
    paths = service.Paths(tmp_path / "data")
    db = TaskDB(paths.db)
    gets = []

    def download(get):
        gets.append(get)
        return b"https://drainer.test/claim\n"

    feed = service.feeds.Feed((tmp_path / "missing.txt").as_uri(), download=download)
    service.poll(db, paths, "api", feed)
    assert gets == [feeds.fetch] and db.summary()["feeds"]["api"]["ok"] is True
    assert db.claim().url == "https://drainer.test/claim"
    assert feeds.latest_snapshot(paths.feeds / "api") == b"https://drainer.test/claim\n"


def test_a_growing_list_queues_only_its_new_entries(tmp_path):
    body = tmp_path / "domains.txt"
    paths = service.Paths(tmp_path / "data")
    db = TaskDB(paths.db)
    feed = service.feeds.Feed(body.as_uri(), parse=service.feeds.parse_domains, new_only=True)
    body.write_text("old-1.test\nold-2.test\n")
    service.poll(db, paths, "certpl", feed)
    assert db.summary()["queue"]["total"] == 0 and len(list((paths.feeds / "certpl").iterdir())) == 1
    assert db.summary()["feeds"]["certpl"]["urls"] == 2
    body.write_text("old-1.test\nnew.test\nold-2.test\n")
    service.poll(db, paths, "certpl", feed)
    service.poll(db, paths, "certpl", feed)
    task = db.claim()
    assert (task.url, task.source, task.label) == ("https://new.test/", "certpl", "phish") and db.claim() is None


def test_a_download_that_lists_nothing_keeps_the_baseline(tmp_path):
    body = tmp_path / "domains.txt"
    paths = service.Paths(tmp_path / "data")
    db = TaskDB(paths.db)
    feed = service.feeds.Feed(body.as_uri(), parse=service.feeds.parse_domains, new_only=True)
    error = "<html>\n<head><title>502 Bad Gateway</title></head>\n<body>\n<hr><center>nginx</center>\n</body>\n</html>\n"
    for text in ("old-1.test\nold-2.test\n", error, "old-1.test\nold-2.test\nnew.test\n"):
        body.write_text(text)
        service.poll(db, paths, "seal_domain", feed)
    assert db.summary()["feeds"]["seal_domain"]["ok"] is True
    task = db.claim()
    assert task.url == "https://new.test/" and db.claim() is None


def test_an_entry_a_list_drops_and_re_adds_is_queued_once(tmp_path):
    body = tmp_path / "config.json"
    paths = service.Paths(tmp_path / "data")
    db = TaskDB(paths.db)
    feed = service.feeds.Feed(body.as_uri(), parse=feeds.PHISH_FEEDS["metamask"].parse, new_only=True)
    config = lambda *domains: json.dumps({"version": 2, "tolerance": 1, "fuzzylist": [], "whitelist": [], "blacklist": domains})
    for domains in (["old.test"], ["old.test", "drainer.test"]):
        body.write_text(config(*domains))
        service.poll(db, paths, "metamask", feed)
    task = db.claim()
    assert (task.url, task.source) == ("https://drainer.test/", "metamask")
    db.finish(task, "done", "loaded", 3.0, 4.0, None)
    for domains in (["old.test"], ["old.test", "drainer.test"]):
        body.write_text(config(*domains))
        service.poll(db, paths, "metamask", feed)
    assert db.claim() is None and db.summary()["by_state"] == {"done": 1}


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def test_homepages_come_from_the_enabled_lists_in_turn(tmp_path):
    paths = service.Paths(tmp_path)
    _write(paths.feeds / "tranco" / "GQ9JK.csv", "".join(f"{r},site{r}.test\n" for r in range(1, 6)))
    _write(paths.feeds / "defillama" / "protocols.json", json.dumps([{"url": f"https://dapp{i}.test"} for i in range(3)]))
    lists = {name: feeds.BENIGN_LISTS[name] for name in ("tranco", "defillama")}
    db = TaskDB(paths.db)
    benign = service.Benign(lists)
    benign.load(paths.feeds)
    db.enqueue(benign.take(db, 7), seen_at=1.0)
    claimed = [db.claim() for _ in range(7)]
    assert [t.source for t in claimed] == ["tranco", "defillama"] * 3 + ["tranco"]
    crypto = [t for t in claimed if t.source == "defillama"]
    assert sorted(t.url for t in crypto) == [f"https://dapp{i}.test/" for i in range(3)]
    assert {(t.label, t.kind, t.rank, t.tranco_list) for t in crypto} == {("benign", "home", None, None)}
    assert {(t.label, t.kind, t.tranco_list) for t in claimed if t.source == "tranco"} == {("benign", "home", "GQ9JK")}
    assert all(t.url == f"https://site{t.rank}.test/" for t in claimed if t.source == "tranco")
    # A crypto list is walked in a shuffle seeded by its name, and Tranco in U4's order.
    dapps = feeds.home_order([feeds.Home(f"https://dapp{i}.test/") for i in range(3)], "defillama")
    assert [t.url for t in crypto] == [h.url for h in dapps]
    sites = feeds.home_order([feeds.Home(f"https://site{r}.test/", r) for r in range(1, 6)], "GQ9JK")
    assert [t.url for t in claimed if t.source == "tranco"] == [h.url for h in sites[:4]]

    # After a restart the lists are walked in the same order, past the homepages that already have a task.
    again = service.Benign(lists)
    again.load(paths.feeds)
    assert [t.source for t in again.take(db, 5)] == ["tranco"]
    fresh = TaskDB(tmp_path / "fresh.sqlite")
    replay = service.Benign(lists)
    replay.load(paths.feeds)
    assert [t.url for t in replay.take(fresh, 7)] == [t.url for t in claimed]


def test_a_used_up_list_keeps_the_others_in_turn(tmp_path):
    paths = service.Paths(tmp_path)
    _write(paths.feeds / "tranco" / "GQ9JK.csv", "".join(f"{r},site{r}.test\n" for r in range(1, 6)))
    _write(paths.feeds / "defillama" / "protocols.json", json.dumps([{"url": "https://dapp.test"}]))
    _write(paths.feeds / "coingecko" / "exchanges.json", json.dumps([{"url": f"https://cex{i}.test"} for i in range(3)]))
    benign = service.Benign({name: feeds.BENIGN_LISTS[name] for name in ("tranco", "defillama", "coingecko")})
    benign.load(paths.feeds)
    db = TaskDB(paths.db)
    taken = []
    for _ in range(8):
        tasks = benign.take(db, 1)
        db.enqueue(tasks, seen_at=1.0)
        taken += [t.source for t in tasks]
    assert taken == ["tranco", "defillama", "coingecko", "tranco", "coingecko", "tranco", "coingecko", "tranco"]


def test_a_site_an_earlier_crypto_list_holds_drops_from_the_later_ones(tmp_path):
    paths = service.Paths(tmp_path)
    _write(paths.feeds / "tranco" / "GQ9JK.csv", "1,uniswap.org\n")
    _write(paths.feeds / "defillama" / "protocols.json", json.dumps([
        {"url": "https://app.uniswap.org/"}, {"url": "https://lido.fi"}, {"url": "https://stake.lido.fi/"},
    ]))
    _write(paths.feeds / "coingecko" / "exchanges.json", json.dumps([{"url": "https://www.uniswap.org"}, {"url": "https://www.kraken.com/"}]))
    _write(paths.feeds / "esma_casps" / "CASPS.csv", "\n".join([
        "ae_lei_name,ae_commercial_name,ae_website,ae_website_platform",
        "Payward Europe,Kraken,https://kraken.com/eu,",
        "Bitpanda GmbH,Bitpanda,https://www.bitpanda.com,https://web.lido.fi/",
    ]))
    db = TaskDB(paths.db)
    benign = service.Benign(feeds.BENIGN_LISTS)
    benign.load(paths.feeds)
    by_source: dict[str, list[str]] = {}
    for t in benign.take(db, 20):
        by_source.setdefault(t.source, []).append(t.url)
    assert {s: sorted(urls) for s, urls in by_source.items()} == {
        "tranco": ["https://uniswap.org/"],
        "defillama": ["https://app.uniswap.org/", "https://lido.fi/"],
        "coingecko": ["https://www.kraken.com/"],
        "esma_casps": ["https://www.bitpanda.com/"],
    }


def test_a_list_that_fails_to_load_is_tried_again_and_later_crypto_lists_wait_for_it(tmp_path, caplog):
    paths = service.Paths(tmp_path)
    attempts = []

    def flaky(get):
        attempts.append(get)
        if len(attempts) == 1:
            raise OSError("rate limited")
        return json.dumps([{"url": "https://dapp.io/"}]).encode()

    _write(paths.feeds / "second" / "second.json", json.dumps([{"url": "https://www.dapp.io/"}, {"url": "https://swap.xyz/"}]))
    lists = {
        "first": feeds.BenignList("first.json", flaky, feeds.parse_coingecko),
        "second": feeds.BenignList("second.json", flaky, feeds.parse_coingecko),
    }
    db = TaskDB(paths.db)
    benign = service.Benign(lists)
    benign.load(paths.feeds)
    assert benign.take(db, 5) == [] and "benign list first unavailable: rate limited" in caplog.text
    benign.load(paths.feeds)
    assert [(t.source, t.url) for t in benign.take(db, 5)] == [("first", "https://dapp.io/"), ("second", "https://swap.xyz/")]
    assert len(attempts) == 2


def test_run_options_pick_sources_and_the_holdings_mode(tmp_path, monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(service, "serve", lambda data, **kwargs: calls.append((data, kwargs)) or 0)
    monkeypatch.setattr(service, "once", lambda *args: calls.append(args) or tmp_path / "record.json.gz")
    data = ["--data", str(tmp_path)]

    assert cli.main(["run", *data, "--feeds", "metamask, certpl", "--benign", "", "--holdings", "split"]) == 0
    _, kwargs = calls.pop()
    assert list(kwargs["phish_feeds"]) == ["certpl", "metamask"] and kwargs["phish_feeds"]["metamask"] is feeds.PHISH_FEEDS["metamask"]
    assert kwargs["benign_lists"] == {} and kwargs["holdings"] == "split"
    assert cli.main(["run", *data, "--benign", "coingecko,defillama", "--feeds", ""]) == 0
    _, kwargs = calls.pop()
    assert list(kwargs["benign_lists"]) == ["defillama", "coingecko"] and kwargs["phish_feeds"] == {}
    assert kwargs["holdings"] == "empty"

    assert cli.main(["once", "https://a.test/", *data, "--holdings", "fake"]) == 0
    assert calls.pop() == (tmp_path, "https://a.test/", "benign", "fake")
    assert cli.main(["once", "https://a.test/", *data]) == 0
    assert calls.pop() == (tmp_path, "https://a.test/", "benign", "empty")

    capsys.readouterr()
    with pytest.raises(SystemExit) as exit:
        cli.main(["once", "https://a.test/", *data, "--holdings", "half"])
    assert exit.value.code == 2 and "half" in capsys.readouterr().err
    for option, value in (("--feeds", "openphish,metamaks"), ("--benign", "tranco,coinmarketcap")):
        with pytest.raises(SystemExit) as exit:
            cli.main(["run", *data, "--feeds", "", "--benign", "", option, value])
        err = capsys.readouterr().err
        assert exit.value.code == 2 and value.split(",")[1] in err
        assert ", ".join(feeds.PHISH_FEEDS if option == "--feeds" else feeds.BENIGN_LISTS) in err
    assert calls == []


@pytest.mark.parametrize("missing", ["--feeds", "--benign"])
def test_run_names_its_feeds_and_benign_lists(tmp_path, monkeypatch, capsys, missing):
    monkeypatch.setattr(service, "serve", lambda data, **kwargs: pytest.fail("serve ran"))
    options = {"--feeds": "openphish", "--benign": "tranco"}
    del options[missing]
    with pytest.raises(SystemExit) as exit:
        cli.main(["run", "--data", str(tmp_path), *[w for pair in options.items() for w in pair]])
    assert exit.value.code == 2 and missing in capsys.readouterr().err


def fakes_holdings(task_id: str) -> bool:
    return int(hashlib.sha256(b"holdings:" + task_id.encode()).hexdigest(), 16) % 2 == 1


@pytest.mark.parametrize("mode", ["empty", "fake", "split"])
def test_process_gives_each_task_the_holdings_of_its_mode(tmp_path, monkeypatch, mode):
    arms = {}

    def capture(browser, task, *, fake_holdings, **kwargs):
        arms[task.task_id] = fake_holdings
        return crawl.Capture({"task": task.record(), "started_at": 1.0, "finished_at": 2.0, "outcome": "loaded"})

    monkeypatch.setattr(crawl, "capture", capture)
    paths = service.Paths(tmp_path)
    db = TaskDB(paths.db)
    tasks = [new_task(f"https://site{i}.test/", "phish", "metamask", "feed", 1.0) for i in range(20)]
    db.enqueue(tasks, seen_at=1.0)
    for _ in tasks:
        service.process(db, None, db.claim(), paths, "test", holdings=mode)
    expected = {"empty": lambda _: False, "fake": lambda _: True, "split": fakes_holdings}[mode]
    assert arms == {t.task_id: expected(t.task_id) for t in tasks}


class FakeBrowser:
    dead, captures = False, 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        pass


@pytest.mark.parametrize("mode, fake", [("empty", False), ("fake", True)])
def test_once_and_serve_give_crawl_capture_the_holdings_of_their_mode(tmp_path, monkeypatch, mode, fake):
    arms = []

    def capture(browser, task, *, fake_holdings, **kwargs):
        arms.append((task.url, fake_holdings))
        if task.url == "https://served.test/":
            signal.raise_signal(signal.SIGTERM)  # serve stops after this task, as on a systemd stop
        return crawl.Capture({"task": task.record(), "started_at": 1.0, "finished_at": 2.0, "outcome": "loaded"})

    monkeypatch.setattr(crawl, "Browser", FakeBrowser)
    monkeypatch.setattr(crawl, "capture", capture)
    assert service.once(tmp_path / "once", "https://once.test/", "phish", mode) is not None
    db = TaskDB(service.Paths(tmp_path / "serve").db)
    db.enqueue([new_task("https://served.test/", "phish", "metamask", "feed", 1.0)], seen_at=1.0)
    assert service.serve(tmp_path / "serve", phish_feeds={}, benign_lists={}, benign_queue=0, holdings=mode) == 0
    assert arms == [("https://once.test/", fake), ("https://served.test/", fake)]


def test_serve_gives_each_task_its_own_arm_when_split(tmp_path, monkeypatch):
    candidates = [new_task(f"https://site{i}.test/", "phish", "metamask", "feed", 1.0) for i in range(20)]
    tasks = [next(t for t in candidates if fakes_holdings(t.task_id) is fake) for fake in (False, True)]
    arms = {}

    def capture(browser, task, *, fake_holdings, **kwargs):
        arms[task.url] = fake_holdings
        if len(arms) == len(tasks):
            signal.raise_signal(signal.SIGTERM)
        return crawl.Capture({"task": task.record(), "started_at": 1.0, "finished_at": 2.0, "outcome": "loaded"})

    monkeypatch.setattr(crawl, "Browser", FakeBrowser)
    monkeypatch.setattr(crawl, "capture", capture)
    TaskDB(service.Paths(tmp_path).db).enqueue(tasks, seen_at=1.0)
    assert service.serve(tmp_path, phish_feeds={}, benign_lists={}, benign_queue=0, holdings="split") == 0
    assert arms == {tasks[0].url: False, tasks[1].url: True}


def test_split_holdings_depend_on_the_task_id_alone_and_halve_the_tasks():
    ids = [new_task(f"https://site{i}.test/", "phish", "x", "feed", 0).task_id for i in range(1000)]
    split = service.HOLDINGS["split"]
    assert [split(i) for i in ids] == [fakes_holdings(i) for i in ids] == [split(i) for i in ids]
    assert 450 <= sum(map(split, ids)) <= 550


def test_chainpatrol_needs_its_key_which_reaches_only_the_feed(tmp_path, monkeypatch, capsys):
    runs = []
    monkeypatch.setattr(service, "serve", lambda data, **kwargs: runs.append((os.environ.get("CHAIN_PATROL_API"), kwargs)) or 0)
    run = ["run", "--data", str(tmp_path), "--feeds", "metamask,chainpatrol", "--benign", ""]
    for missing in (None, "", " \t\n"):
        if missing is None:
            monkeypatch.delenv("CHAIN_PATROL_API", raising=False)
        else:
            monkeypatch.setenv("CHAIN_PATROL_API", missing)
        with pytest.raises(SystemExit) as exit:
            cli.main(run)
        assert exit.value.code == 2 and "CHAIN_PATROL_API" in capsys.readouterr().err and runs == []

    monkeypatch.setenv("CHAIN_PATROL_API", " fake-key\n")
    assert cli.main(run) == 0
    key_in_environment, kwargs = runs.pop()
    assert key_in_environment is None and "CHAIN_PATROL_API" not in os.environ
    chosen = kwargs["phish_feeds"]
    assert list(chosen) == ["metamask", "chainpatrol"] and chosen["metamask"] is feeds.PHISH_FEEDS["metamask"]
    sent = []

    def get(url, data=None, headers=None, timeout=30, deadline=300):
        sent.append(headers)
        return json.dumps({"assets": [], "next_page": None}).encode()

    chosen["chainpatrol"].download(get, wait=lambda s: None)
    assert [h["X-API-KEY"] for h in sent] == ["fake-key", "fake-key"]
    with pytest.raises(TypeError):
        feeds.PHISH_FEEDS["chainpatrol"].download(get, wait=lambda s: None)


@pytest.mark.parametrize("argv", [["status"], ["once", "https://a.test/"], ["run", "--feeds", "openphish", "--benign", ""]])
def test_every_command_takes_the_chainpatrol_key_out_of_the_environment(tmp_path, monkeypatch, argv):
    monkeypatch.setenv("CHAIN_PATROL_API", "fake-key")
    seen = []
    key = lambda: seen.append(os.environ.get("CHAIN_PATROL_API"))
    monkeypatch.setattr(service, "serve", lambda data, **kwargs: key() or 0)
    monkeypatch.setattr(service, "once", lambda *args: key() or tmp_path / "record.json.gz")
    monkeypatch.setattr(service, "status", lambda data: key() or {})
    assert cli.main([*argv, "--data", str(tmp_path)]) == 0
    assert seen == [None] and "CHAIN_PATROL_API" not in os.environ

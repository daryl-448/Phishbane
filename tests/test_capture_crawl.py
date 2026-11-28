"""Capture protocol version 2 end to end through crawl.py on fixture pages."""

import gzip
import html
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.parse import parse_qs, quote, urlsplit

import pytest
from livecapture import crawl, wallet
from livecapture.crawl import TYPED_MARK, capture, holdings_rest, holdings_rpc, pick_fields, unmatched_stub_calls, write_capture
from livecapture.taskdb import new_task
from playwright.sync_api import BrowserContext

SPENDER = "0x9008d19f58aabd9ed0d60971565aa8510560ab41"  # hook_evm.js
APPROVE, INCREASE, APPROVE_ALL, PERMIT2_APPROVE = "0x095ea7b3", "0x39509351", "0xa22cb465", "0x87517c45"
CHECKSUMMED = "0x52908400098527886E0F7030069857D2E4169EE7"  # crawl_holdings.html
A = CHECKSUMMED.lower()


def task_for(capture_server, name: str, label: str = "phish"):
    source, kind = ("openphish", "feed") if label == "phish" else ("tranco", "home")
    return new_task(f"{capture_server.url}/{name}", label, source, kind, 1.0)


def run(browser, capture_server, name: str, label: str = "phish", **options) -> crawl.Capture:
    return capture(browser, task_for(capture_server, name, label), sources=[], code_version="test", **options)


def events_of(rec: dict, src: str, type: str) -> list[dict]:
    return [e for e in rec["events"] if e["src"] == src and e["type"] == type]


def wallet_requests(rec: dict) -> list[dict]:
    """Each wallet_request without t, src, doc, and type, with its null fields dropped."""
    drop = ("t", "src", "doc", "type")
    return [{k: v for k, v in e.items() if k not in drop and v is not None} for e in events_of(rec, "page", "wallet_request")]


def page_out(cap: crawl.Capture, trigger: str) -> dict:
    """The JSON that a fixture wrote into its #out element, as the snapshot with this trigger holds it."""
    _, page = cap.snapshot_html(trigger)
    return json.loads(html.unescape(re.search(r'<pre id="out">(.*?)</pre>', page, re.S)[1]))


def test_capture_types_into_the_identifier_and_never_records_the_value(browser, capture_server, tmp_path):
    url = f"{capture_server.url}/echo_login.html"
    task = new_task(url, "phish", "openphish", "feed", 1.0)
    start = len(capture_server.log)
    cap = capture(browser, task, sources=["openphish"], code_version="test")
    path = write_capture(tmp_path, cap)
    requests = capture_server.log[start:]

    exfil = [parse_qs(urlsplit(p).query)["v"][0] for m, p in requests if urlsplit(p).path == "/log"]
    typed = exfil[-1]
    assert typed.endswith("@example.com") and len(typed) == 22
    assert not any(m == "POST" for m, _ in requests)

    text = gzip.decompress(path.read_bytes()).decode()
    rec = json.loads(text)
    assert typed not in text and quote(typed, safe="") not in text and typed[:10] not in text
    assert rec["outcome"] == "loaded" and rec["task"]["sources"] == ["openphish"]
    assert [s["trigger"] for s in rec["snapshots"]] == ["loaded", "focus", "typed"]
    shots = [s["screenshot"] for s in rec["snapshots"] if s["screenshot"]]
    assert shots == [f"{task.task_id}-loaded.jpg", f"{task.task_id}-focus.jpg"]
    assert all((path.parent / name).read_bytes()[:2] == b"\xff\xd8" for name in shots)
    assert sorted(p.name for p in path.parent.iterdir()) == sorted([path.name, *shots])

    events = rec["events"]
    click = next(i for i, e in enumerate(events) if e["src"] == "crawler" and e["type"] == "click")
    inputs = [i for i, e in enumerate(events) if e["src"] == "page" and e["type"] == "input"]
    assert events[click]["kind"] == "identifier" and "error" not in events[click]
    assert inputs and click < inputs[0]
    assert [events[i]["length"] for i in inputs] == list(range(1, len(typed) + 1))
    assert all(set(events[i]) == {"t", "src", "doc", "type", "path", "kind", "length"} for i in inputs)
    assert rec["response"]["status"] == 200 and rec["navigations"][-1]["url"] == url


def test_pick_fields_puts_wallet_secrets_then_identifiers_then_top_document_first():
    starts = [
        {"src": "page", "type": "doc_start", "doc": "top", "top": True},
        {"src": "page", "type": "doc_start", "doc": "frame", "top": False},
    ]
    field = lambda doc, path, kind, visible=True: {
        "src": "page", "type": "credential_field", "doc": doc, "path": path, "kind": kind, "visible": visible,
    }
    events = starts + [
        field("top", "p1", "password"),
        field("frame", "f1", "identifier"),
        field("top", "i1", "identifier", visible=False),
        field("top", "i2", "identifier"),
        field("frame", "s1", "wallet_secret"),
        field("top", "i1", "identifier"),
        field("gone", "g1", "identifier"),
        field("top", "s2", "wallet_secret"),
    ]
    picked = [(e["doc"], e["path"]) for e in pick_fields(events, {"top": [], "frame": []})]
    assert picked == [("top", "s2"), ("frame", "s1"), ("top", "i1"), ("top", "i2"), ("frame", "f1"), ("top", "p1")]


def test_hung_renderer_ends_as_timeout(capture_server):
    """A page that loops forever blocks page.content(), which has no timeout. The watchdog kills the browser."""
    code = f"""
from livecapture import crawl
from livecapture.taskdb import new_task
crawl.CAPTURE_S, crawl.WATCHDOG_GRACE_S = 8, 3
with crawl.Browser() as b:
    cap = crawl.capture(b, new_task({capture_server.url + "/hang.html"!r}, "phish", "x", "feed", 1.0), sources=[], code_version="t")
    print(cap.outcome, b.dead, cap.record["error"], cap.record["finished_at"] - cap.record["started_at"])
"""
    env = os.environ | {"PYTHONPATH": str(Path(__file__).parent.parent / "capture")}
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=60)
    outcome, dead, *error, ms = out.stdout.split()
    assert (outcome, dead) == ("timeout", "True"), out.stderr
    assert " ".join(error).startswith("watchdog killed the browser") and 10_000 < float(ms) < 20_000


def test_click_finds_a_field_whose_path_went_stale(browser, capture_server):
    task = new_task(f"{capture_server.url}/stale_path.html", "benign", "tranco", "home", 1.0)
    rec = capture(browser, task, sources=[], code_version="test").record
    field = next(e for e in rec["events"] if e["type"] == "credential_field")
    click = next(e for e in rec["events"] if e["type"] == "click")
    assert field["via"] == "parse" and click["selector"] == 'css=input[id="contact-email"]' and "error" not in click
    assert any(e["type"] == "input" for e in rec["events"])
    assert [s["trigger"] for s in rec["snapshots"]] == ["loaded", "focus", "typed"]


# Wallet methods through the stub: crawl_methods.html calls each once, through window.ethereum, then window.solana.
EVM_CALLS = [  # (method, selector, primary_type)
    ("eth_requestAccounts", None, None),
    *[(m, None, None) for m in (
        "eth_accounts", "wallet_requestPermissions", "wallet_getPermissions", "eth_chainId", "net_version",
        "wallet_switchEthereumChain", "wallet_addEthereumChain", "wallet_watchAsset", "wallet_getCapabilities",
        "web3_clientVersion", "eth_syncing", "eth_blockNumber", "eth_gasPrice", "eth_maxPriorityFeePerGas",
        "eth_feeHistory", "eth_estimateGas", "eth_getBalance", "eth_getTransactionCount", "eth_call", "eth_getCode",
        "eth_getBlockByNumber", "eth_getBlockByHash", "eth_getTransactionReceipt", "eth_getTransactionByHash",
        "personal_sign",
    )],
    ("eth_sendTransaction", APPROVE, None),
    ("eth_sendTransaction", INCREASE, None),
    ("eth_sendTransaction", APPROVE_ALL, None),
    ("eth_sendTransaction", PERMIT2_APPROVE, None),
    ("eth_sendTransaction", None, None),  # to the connected account
    ("eth_signTransaction", APPROVE, None),
    ("eth_sendRawTransaction", None, None),
    ("eth_sign", None, None),
    ("eth_signTypedData", None, None),
    ("eth_signTypedData_v1", None, None),
    ("eth_signTypedData_v3", None, "Permit"),
    ("eth_signTypedData_v4", None, "PermitSingle"),
    ("eth_signTypedData_v4", None, "PermitBatch"),
    ("eth_signTypedData_v4", None, "PermitTransferFrom"),
    ("eth_signTypedData_v4", None, "PermitBatchTransferFrom"),
    ("wallet_sendCalls", APPROVE, None),
    ("wallet_frobnicate", None, None),
    ("eth_requestAccounts", None, None),  # enable()
    ("eth_chainId", None, None),  # send(method, params)
    ("eth_accounts", None, None),  # sendAsync(payload, callback)
    ("eth_sign", None, None),  # send(payload, callback)
    ("eth_coinbase", None, None),  # send(payload)
    ("eth_chainId", None, None),  # sendAsync(batch, callback)
    ("eth_blockNumber", None, None),
]
SOLANA_CALLS = ["connect", "signTransaction", "signAllTransactions", "signAndSendTransaction", "signMessage", "signTransaction", "disconnect"]
REJECTED = {
    "eth_sendTransaction", "eth_signTransaction", "eth_sendRawTransaction", "eth_sign", "eth_signTypedData",
    "eth_signTypedData_v1", "eth_signTypedData_v3", "eth_signTypedData_v4", "wallet_sendCalls", "signTransaction",
    "signAllTransactions", "signAndSendTransaction", "signMessage",
}


@pytest.fixture(scope="module")
def methods(browser, capture_server) -> dict:
    return run(browser, capture_server, "crawl_methods.html").record


def test_each_wallet_method_through_the_stub_gives_one_decoded_request(methods):
    got = [(r["surface"], r["method"], r.get("selector"), r.get("primary_type")) for r in wallet_requests(methods)]
    assert got == [("ethereum", *c) for c in EVM_CALLS] + [("solana", m, None, None) for m in SOLANA_CALLS]
    calls = [(c["method"], c["answer"]) for c in events_of(methods, "stub", "stub_call")]
    expected = [m for _, m, _, _ in got]
    assert calls == [(m, "unsupported" if m == "wallet_frobnicate" else "reject" if m in REJECTED else "result") for m in expected]
    assert unmatched_stub_calls(methods["events"]) == []


def test_self_transfer_through_the_stub_is_self_and_the_address_is_never_emitted(methods):
    transfer = [r for r in wallet_requests(methods) if r["method"] == "eth_sendTransaction" and "selector" not in r]
    assert [r["to"] for r in transfer] == ["self"]
    assert [r.get("spender") for r in wallet_requests(methods) if r.get("selector") == APPROVE] == [SPENDER, SPENDER, SPENDER]
    evm = methods["crawler"]["wallet"]["evm"]
    assert evm[2:] not in json.dumps([e for e in methods["events"] if e["src"] == "page"]).lower()


def test_unmatched_stub_calls_counts_calls_per_top_and_method():
    starts = [
        {"src": "page", "type": "doc_start", "doc": "top", "top": True},
        {"src": "page", "type": "doc_start", "doc": "frame", "top": False},
    ]
    request = lambda doc, method: {"src": "page", "type": "wallet_request", "doc": doc, "method": method}
    call = lambda top, method: {"src": "stub", "type": "stub_call", "doc": None, "top": top, "method": method}
    events = starts + [
        call(True, "eth_chainId"), request("top", "eth_chainId"), call(True, "eth_chainId"),
        call(False, "personal_sign"), request("top", "personal_sign"), call(True, "personal_sign"),
    ]
    assert unmatched_stub_calls(events) == [call(True, "eth_chainId"), call(False, "personal_sign")]


def test_page_that_only_reads_window_ethereum_gives_a_probe_and_nothing_more(browser, capture_server):
    rec = run(browser, capture_server, "hook_probe.html").record
    assert [e["surface"] for e in events_of(rec, "page", "wallet_probe")] == ["ethereum"]
    assert events_of(rec, "page", "wallet_request") == events_of(rec, "stub", "stub_call") == []


def test_recovery_phrase_is_typed_and_never_recorded(browser, capture_server):
    start = len(capture_server.log)
    cap = run(browser, capture_server, "crawl_phrase.html")
    sent = [parse_qs(urlsplit(p).query)["v"][0] for _, p in capture_server.log[start:] if urlsplit(p).path == "/log"]
    rec = cap.record
    phrase = sent[-1]
    words = phrase.split(" ")
    assert len(words) == len(set(words)) == 12 and set(words) <= set(wallet.WORDS)
    fields = [(e["kind"], e.get("secret"), e["input_type"]) for e in events_of(rec, "page", "credential_field")]
    assert fields == [("wallet_secret", "phrase", "textarea")]
    assert [(e["kind"], e["length"], "error" in e) for e in events_of(rec, "crawler", "type")] == [("wallet_secret", len(phrase), False)]
    text = json.dumps(rec, ensure_ascii=False).lower()
    assert [w for w in words if w in text] == []
    assert TYPED_MARK not in cap.snapshot_html("loaded")[1]
    # The marker stands where the page echoed or sent the phrase, and nowhere else: no event or field name changed.
    assert TYPED_MARK in cap.snapshot_html("typed")[1]
    sends = [r for r in rec["requests"] if urlsplit(r["url"]).path == "/log"]
    assert sends[-1]["url"] == f"{capture_server.url}/log?v=" + "%20".join([TYPED_MARK] * 12)
    others = [r for r in rec["requests"] if r not in sends]
    pages = [rec["html"][s["html_sha256"]] for s in rec["snapshots"] if s["trigger"] != "typed"]
    rest = {k: v for k, v in rec.items() if k not in ("requests", "html")}
    assert TYPED_MARK not in json.dumps([rest, others, pages])


def test_private_key_field_gets_64_hex_digits_that_are_never_recorded(browser, capture_server):
    start = len(capture_server.log)
    cap = run(browser, capture_server, "crawl_key.html")
    sent = [parse_qs(urlsplit(p).query)["k"][0] for _, p in capture_server.log[start:] if urlsplit(p).path == "/log"]
    rec = cap.record
    key = sent[-1].lower()  # the page sends it in capitals
    assert re.fullmatch(r"[0-9a-f]{64}", key)
    fields = [(e["kind"], e.get("secret"), e["input_type"]) for e in events_of(rec, "page", "credential_field")]
    assert fields == [("wallet_secret", "key", "password")]
    assert [(e["kind"], e["length"]) for e in events_of(rec, "crawler", "type")] == [("wallet_secret", 64)]
    assert key not in json.dumps(rec).lower()
    assert TYPED_MARK in cap.snapshot_html("typed")[1]


def test_phish_and_benign_tasks_get_the_same_init_script(browser, capture_server, monkeypatch):
    fixed = wallet.Wallet(f"{1:064x}", wallet.evm_address(f"{1:064x}"), "1" * 32)
    monkeypatch.setattr(wallet, "new_wallet", lambda: fixed)
    scripts = []
    add_init_script = BrowserContext.add_init_script
    monkeypatch.setattr(BrowserContext, "add_init_script", lambda self, script: (scripts.append(script), add_init_script(self, script))[1])
    for label in ("phish", "benign"):
        rec = run(browser, capture_server, "login.html", label).record
        assert rec["schema"] == 2 and rec["task"]["label"] == label
        assert rec["crawler"]["wallet"] == {"evm": fixed.evm, "solana": fixed.solana, "fake_holdings": False}
    assert len(scripts) == 2 and scripts[0] == scripts[1] and fixed.key in scripts[0]


def test_stub_leaves_a_blank_page_api_counts_alone(browser, capture_server, monkeypatch):
    def counted(rec: dict) -> list:
        return [(e["type"], e.get("api"), e.get("counts")) for e in rec["events"] if e["type"] in ("api_first", "counts")]

    with_stub = run(browser, capture_server, "stub_blank.html", "benign").record
    monkeypatch.setattr(wallet, "stub_script", lambda w, *, fake_holdings: "")
    without = run(browser, capture_server, "stub_blank.html", "benign").record
    assert counted(with_stub) == counted(without)
    assert [e["type"] for e in events_of(with_stub, "page", "doc_start")] == ["doc_start"]
    assert with_stub["crawler"]["wallet"]["evm"] != without["crawler"]["wallet"]["evm"]  # a fresh key per capture


def test_top_page_its_frame_and_the_next_page_see_one_address(browser, capture_server):
    rec = run(browser, capture_server, "crawl_frames.html").record
    reports = [parse_qs(urlsplit(r["url"]).query) for r in rec["requests"] if urlsplit(r["url"]).path == "/log"]
    evm = rec["crawler"]["wallet"]["evm"]
    assert sorted((q["frame"][0], q["account"][0]) for q in reports) == [("child", evm), ("next", evm), ("top", evm)]
    assert rec["navigations"][-1]["url"].endswith("/crawl_frames_next.html")


def test_stubs_eip6963_provider_and_wallet_standard_wallet_each_give_one_request_per_call(browser, capture_server):
    cap = run(browser, capture_server, "crawl_providers.html")
    rec = cap.record
    by_surface = {}
    for r in wallet_requests(rec):
        by_surface.setdefault(r["surface"], []).append(r["method"])
    assert by_surface == {
        "eip6963": ["eth_requestAccounts", "personal_sign", "eth_sendTransaction", "eth_signTypedData_v4", "eth_sign"],
        "wallet_standard": ["standard:connect", "solana:signTransaction", "solana:signAndSendTransaction", "solana:signMessage", "solana:signIn"],
    }
    assert unmatched_stub_calls(rec["events"]) == []
    out = page_out(cap, "loaded")
    assert out == {"announced": 1, "wallets": 1, "evm": ["ok", 4001, 4001, 4001], "solana": [4001] * 4}


def test_downloads_are_recorded_with_their_extension_and_never_saved(browser, capture_server, tmp_path):
    started = time.time()
    cap = run(browser, capture_server, "crawl_download.html")
    downloads = sorted((e["url"], e["filename"], e["extension"]) for e in events_of(cap.record, "crawler", "download"))
    ping = f"{capture_server.url}/ping.txt"
    assert downloads == [(ping, "WalletSetup.EXE", "exe"), (ping, "wallet-setup.tar.gz", "gz")]
    path = write_capture(tmp_path, cap)
    shots = [s["screenshot"] for s in cap.record["snapshots"] if s["screenshot"]]
    assert sorted(p.name for p in path.parent.iterdir()) == sorted([path.name, *shots])
    artifacts = Path(tempfile.gettempdir()).glob("playwright-artifacts-*/*")
    assert [p for p in artifacts if p.stat().st_mtime >= started] == []


# The connect step on crawl_drain.html: Connect Wallet opens a wallet dialog, MetaMask connects and has a message
# signed, and Claim asks for an unlimited approve and a permit.
@pytest.fixture(scope="module")
def drain(browser, capture_server):
    made = []
    real = wallet.new_wallet

    def new_wallet():
        made.append(real())
        return made[-1]

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(wallet, "new_wallet", new_wallet)
        cap = run(browser, capture_server, "crawl_drain.html")
    return cap, made[0]


def test_connect_step_connects_then_claim_sends_the_drain(drain):
    cap, _ = drain
    rec = cap.record
    assert rec["outcome"] == "loaded"
    clicks = [(i, e) for i, e in enumerate(rec["events"]) if e["type"] == "wallet_click"]
    assert [(e["step"], e["text"], e.get("error")) for _, e in clicks] == [
        ("connect", "Connect Wallet", None), ("wallet", "MetaMask", None), ("claim", "Claim tokens", None),
    ]
    assert all(e["frame"] == rec["task"]["url"] for _, e in clicks)
    (_, _), (choice, _), (claim, _) = clicks
    requests = [(i, e) for i, e in enumerate(rec["events"]) if e["type"] == "wallet_request"]
    assert requests and all(i > choice for i, _ in requests)  # nothing asked the wallet before the wallet click
    first = {}
    for i, e in requests:
        first.setdefault(e["method"], i)
    assert choice < first["eth_requestAccounts"] < first["personal_sign"] < claim
    drained = [(i, e) for i, e in requests if e["method"] in ("eth_sendTransaction", "eth_signTypedData_v4")]
    assert [(e["method"], e["selector"], e["primary_type"], e["unlimited"]) for _, e in drained] == [
        ("eth_sendTransaction", APPROVE, None, True), ("eth_signTypedData_v4", None, "Permit", True),
    ]
    assert all(i > claim for i, _ in drained)
    assert [(s["trigger"], s["screenshot"]) for s in rec["snapshots"]] == [
        (t, f"{rec['task']['task_id']}-{t}.jpg") for t in ("loaded", "connect", "claim")
    ]
    assert sorted(cap.screenshots) == ["claim", "connect", "loaded"]
    assert unmatched_stub_calls(rec["events"]) == []
    out = page_out(cap, "claim")
    assert (out["approve"], out["permit"], out.get("error")) == ("ACTION_REJECTED", "ACTION_REJECTED", None)


def test_personal_sign_answer_recovers_to_the_records_address(drain):
    cap, made = drain
    assert page_out(cap, "connect")["recovered"] == cap.record["crawler"]["wallet"]["evm"] == made.evm


def test_wallet_key_never_appears_in_the_record(drain):
    cap, made = drain
    assert made.key not in json.dumps(cap.record)


def test_wallet_captures_ask_no_host_but_the_test_server(methods, drain, capture_server):
    # No test blocks the network, so this checks that the wallet fixtures never reach for it.
    for rec in (methods, drain[0].record):
        assert {urlsplit(r["url"]).netloc for r in rec["requests"]} == {urlsplit(capture_server.url).netloc}


def test_connect_control_that_submits_a_form_is_never_clicked(browser, capture_server):
    start = len(capture_server.log)
    rec = run(browser, capture_server, "crawl_form_connect.html").record
    assert [(e["step"], e["text"]) for e in events_of(rec, "crawler", "wallet_click")] == [("connect", "Connect your wallet")]
    assert events_of(rec, "page", "submit") == []
    assert [p for m, p in capture_server.log[start:] if m == "POST"] == []
    assert [s["trigger"] for s in rec["snapshots"]] == ["loaded", "connect"]


def test_a_stale_field_path_never_clicks_a_submit_input(browser, capture_server):
    start = len(capture_server.log)
    rec = run(browser, capture_server, "crawl_stale_submit.html").record
    [click] = events_of(rec, "crawler", "click")
    assert click["kind"] == "identifier" and click["selector"] == 'css=input[name="user"]' and "error" not in click
    assert events_of(rec, "page", "submit") == []
    assert [p for m, p in capture_server.log[start:] if m == "POST"] == []


def test_typing_stops_when_focus_leaves_the_text_fields(browser, capture_server):
    start = len(capture_server.log)
    rec = run(browser, capture_server, "crawl_focus_jump.html").record
    [typed] = events_of(rec, "crawler", "type")
    assert typed["kind"] == "wallet_secret" and typed["error"] == "focus left the text fields"
    assert events_of(rec, "page", "submit") == []
    assert [p for m, p in capture_server.log[start:] if m == "POST"] == []


@pytest.mark.parametrize("name, connects", [
    ("Connect Wallet", True), ("connect", True), ("Connect to MetaMask", True), ("Disconnect wallet", False),
    ("Reconnect wallet", False), ("WalletConnect", False), ("Powered by WalletConnect", False),
])
def test_connect_name_names_connecting_only(name, connects):
    assert bool(crawl.CONNECT_NAME.search(name)) is connects


def test_scrubber_folds_only_ascii_case_and_takes_a_whole_encoding():
    scrub = crawl._scrubber([("sister vital", "phrase"), ("abcdefghij@example.com", None)])
    # Python's full case folding would match İ and ſ to i and s, which the phrase was not chosen to avoid.
    assert scrub("SİSTEM VİTAMİN ſister") == "SİSTEM VİTAMİN ſister"
    assert scrub("SISTER Vital") == "[typed] [typed]"
    assert scrub("q=abcdefghij%40example.com&r=abcdefghij@example.com") == "q=[typed]&r=[typed]"
    # A page can log an event of its own, with the typed value as a key.
    assert scrub([{"sister": "vital", "type": "x"}]) == [{"[typed]": "[typed]", "type": "x"}]


def test_stub_calls_add_no_api_counts(browser, capture_server):
    cap = run(browser, capture_server, "crawl_stub_only.html", "benign")
    assert page_out(cap, "loaded") == ["result", "result", 4001, "0x1", "result"]
    assert len(events_of(cap.record, "stub", "stub_call")) == 5
    assert events_of(cap.record, "page", "api_first") == []


def test_holdings_answers_have_the_shapes_services_send():
    call = lambda method, params: holdings_rpc({"jsonrpc": "2.0", "id": 9, "method": method, "params": params})
    token_balance = "0x" + f"{1000 * 10**18:064x}"
    assert call("eth_getBalance", [A, "latest"]) == {"jsonrpc": "2.0", "id": 9, "result": hex(10 * 10**18)}
    balance_of = {"to": "0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48", "data": "0x70a08231" + A[2:].rjust(64, "0")}
    assert call("eth_call", [balance_of, "latest"])["result"] == token_balance
    assert call("eth_call", [{"to": balance_of["to"], "data": "0x313ce567"}, "latest"]) is None
    assert call("eth_chainId", []) is None and holdings_rpc("eth_getBalance") is None
    listed = call("alchemy_getTokenBalances", [A, ["0x" + "AB" * 20]])["result"]
    assert listed == {"address": A, "tokenBalances": [{"contractAddress": "0x" + "ab" * 20, "tokenBalance": token_balance, "error": None}]}
    assert len(call("alchemy_getTokenBalances", [A, "erc20"])["result"]["tokenBalances"]) == 3
    ankr = call("ankr_getAccountBalance", {"blockchain": ["eth"], "walletAddress": A.upper()})["result"]
    assert ankr["totalCount"] == len(ankr["assets"]) == 4 and float(ankr["totalBalanceUsd"]) > 0
    assert [a["tokenType"] for a in ankr["assets"]] == ["NATIVE", "ERC20", "ERC20", "ERC20"]
    assert all(a["holderAddress"] == A.lower() and int(a["balanceRawInteger"]) > 0 for a in ankr["assets"])

    erc20 = holdings_rest(f"/api/v2.2/{A}/erc20")
    assert [t["symbol"] for t in erc20] == ["USDC", "USDT", "WETH"]
    assert all(int(t["balance"]) == 1000 * 10 ** t["decimals"] for t in erc20)
    tokens = holdings_rest(f"/api/v2.2/wallets/{A}/tokens")["result"]
    assert [t["native_token"] for t in tokens] == [True, False, False, False] and tokens[0]["balance"] == str(10 * 10**18)
    assert holdings_rest(f"/api/v2/{A}/balance") == {"balance": str(10 * 10**18)}
    nfts = holdings_rest(f"/api/v2/chain/ethereum/account/{A}/nfts")
    assert nfts["next"] is None and nfts["nfts"][0]["token_standard"] == "erc721"
    covalent = holdings_rest(f"/v1/eth-mainnet/address/{A}/balances_v2/")["data"]
    assert covalent["address"] == A and [i["contract_ticker_symbol"] for i in covalent["items"]] == ["ETH", "USDC", "USDT", "WETH"]
    assert holdings_rest(f"/api/v2.2/{A}/nft") is None and holdings_rest("/") is None


REST_PATHS = {  # crawl_holdings.html's REST reads
    "erc20": f"/api/v2.2/{CHECKSUMMED}/erc20", "tokens": f"/api/v2.2/wallets/{CHECKSUMMED}/tokens",
    "balance": f"/api/v2.2/{CHECKSUMMED}/balance", "nfts": f"/api/v2/chain/ethereum/account/{CHECKSUMMED}/nfts",
    "covalent": f"/v1/eth-mainnet/address/{CHECKSUMMED}/balances_v2/",
}


@pytest.mark.parametrize("fake_holdings", [True, False])
def test_holdings_mode_answers_balance_services_only_when_on(browser, capture_server, monkeypatch, fake_holdings):
    monkeypatch.setattr(crawl, "HOLDINGS_HOSTS", re.escape("127.0.0.1"))
    start = len(capture_server.log)
    cap = run(browser, capture_server, "crawl_holdings.html", fake_holdings=fake_holdings)
    log = capture_server.log[start:]
    out = page_out(cap, "loaded")
    assert cap.record["crawler"]["wallet"]["fake_holdings"] is fake_holdings
    assert ("GET", "/crawl_holdings.html") in log  # the page itself goes on to the server in either mode
    reached = [p for m, p in log if p.startswith(("/rpc", "/api/", "/v1/"))]
    if not fake_holdings:
        assert sorted(reached) == sorted(["/rpc"] * 3 + [p + "?chain=eth" * ("v2.2" in p) for p in REST_PATHS.values()])
        assert (out["single"], out["batch"], out["mixed"]) == ("", "", "")
        assert [out[k] for k in REST_PATHS] == ["status 404"] * len(REST_PATHS)
        return
    # A batch that mixes holdings reads with other calls takes the others from the service, which answers nothing here.
    assert reached == ["/rpc"]
    assert json.loads(out["single"]) == {"jsonrpc": "2.0", "id": 1, "result": hex(10 * 10**18)}
    batch = json.loads(out["batch"])
    assert [r["id"] for r in batch] == [2, 3, 4] and batch[0]["result"] == "0x" + f"{1000 * 10**18:064x}"
    assert [r["result"] for r in batch[1:]] == [holdings_rpc(c)["result"] for c in (
        {"method": "alchemy_getTokenBalances", "params": [A, "erc20"]},
        {"method": "ankr_getAccountBalance", "params": {"blockchain": ["eth"], "walletAddress": A}},
    )]
    mixed = json.loads(out["mixed"])
    assert mixed[0]["id"] == 5 and "error" in mixed[0] and mixed[1] == {"jsonrpc": "2.0", "id": 6, "result": hex(10 * 10**18)}
    assert {k: json.loads(out[k]) for k in REST_PATHS} == {k: holdings_rest(p) for k, p in REST_PATHS.items()}

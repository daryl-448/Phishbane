"""capture/instrument.js through a real browser and the crawler's transport."""

import json

import pytest
from livecapture.crawl import INSTRUMENT, Session


@pytest.fixture
def load(browser, capture_server):
    sessions = []

    def load(name: str, wait_ms: int = 1500, before=None) -> Session:
        s = Session(browser)
        sessions.append(s)
        s.page_errors = []
        s.page.on("pageerror", lambda e: s.page_errors.append(str(e)))
        s.page.on("console", lambda m: m.type == "error" and "Failed to load resource" not in m.text and s.page_errors.append(m.text))
        if before:
            before(s)
        s.page.goto(f"{capture_server.url}/{name}")
        s.page.wait_for_timeout(wait_ms)
        return s

    yield load
    for s in sessions:
        s.close()


def doc_events(s: Session, url_suffix: str) -> list[dict]:
    """Page events of the one document whose doc_start URL ends with url_suffix."""
    docs = [e["doc"] for e in s.page_events("doc_start") if e["url"].endswith(url_suffix)]
    assert len(docs) == 1, docs
    return [e for e in s.events if e["src"] == "page" and e["doc"] == docs[0]]


def types(events: list[dict]) -> list[str]:
    return [e["type"] for e in events]


def last_counts(events: list[dict]) -> dict:
    return [e for e in events if e["type"] == "counts"][-1]["counts"]


def test_static_login_page_reports_fields_at_parse(load):
    s = load("login.html")
    events = doc_events(s, "/login.html")
    order = [e["type"] for e in events if e["type"] in ("doc_start", "credential_field", "dom_ready", "load")]
    assert order == ["doc_start", "credential_field", "credential_field", "dom_ready", "load"]
    fields = {e["kind"]: e for e in events if e["type"] == "credential_field"}
    assert fields["password"]["visible"] is True and fields["password"]["via"] == "parse"
    assert fields["identifier"]["input_type"] == "email"
    for e in fields.values():
        assert s.page.locator("css=" + e["path"]).get_attribute("id") == e["id"]


def test_field_added_after_load_follows_counts(load):
    events = doc_events(load("late_field.html"), "/late_field.html")
    field = next(i for i, e in enumerate(events) if e["type"] == "credential_field")
    assert events[field]["kind"] == "password" and events[field]["via"] == "mutation"
    assert types(events).index("load") < field
    assert {"api": "setTimeout", "category": "code"}.items() <= next(
        e for e in events if e["type"] == "api_first" and e["api"] == "setTimeout"
    ).items()
    assert any(e["type"] == "counts" and e["counts"].get("setTimeout", 0) >= 1 for e in events[:field])


def test_hidden_field_reported_again_when_visible(load):
    events = doc_events(load("hidden_field.html"), "/hidden_field.html")
    fields = [e for e in events if e["type"] == "credential_field"]
    assert [(e["kind"], e["visible"]) for e in fields] == [("identifier", False), ("identifier", True)]
    assert fields[0]["path"] == fields[1]["path"]


def test_wrapped_apis_count_each_call_and_look_native(load):
    s = load("apis.html")
    counts = last_counts(doc_events(s, "/apis.html"))
    expected = {
        "eval": 2, "atob": 3, "fetch": 1, "Storage.setItem": 1, "canvas.toDataURL": 1,
        "clipboard.writeText": 1, "setTimeout:string": 1,
    }
    assert {k: counts.get(k) for k in expected} == expected
    out = json.loads(s.page.locator("#out").text_content())
    assert out["fetch"] == "function fetch() { [native code] }"
    assert "[native code]" in out["cookieGetter"] and "[native code]" in out["toString"]
    assert out["fetchName"] == "fetch"
    assert s.page.locator("#errors").text_content() == ""
    assert any(r["url"].endswith("/ping.txt") and r["status"] == 200 for r in s.requests)


def test_double_injection_installs_once(load):
    s = load("apis.html", before=lambda s: s.context.add_init_script(INSTRUMENT))
    events = doc_events(s, "/apis.html")
    assert types(events).count("doc_start") == 1
    assert last_counts(events)["eval"] == 2


def test_overwritten_globals_do_not_break_transport(load):
    events = doc_events(load("overwrite.html"), "/overwrite.html")
    late = [e for e in events if e["type"] == "credential_field"]
    assert len(late) == 1 and late[0]["kind"] == "password" and late[0]["via"] == "mutation"


def test_events_from_frames_are_not_top(load):
    s = load("iframe.html")
    starts = {e["doc"]: e for e in s.page_events("doc_start")}
    fields = s.page_events("credential_field")
    child_urls = sorted(starts[e["doc"]]["url"].split("//")[1].split(":")[0] for e in fields)
    assert child_urls == ["127.0.0.1", "localhost"]
    assert all(starts[e["doc"]]["top"] is False for e in fields)
    assert [e["top"] for e in starts.values() if e["url"].endswith("/iframe.html")] == [True]
    docs = s.current_docs()
    for e in fields:
        assert sum(f.locator("css=" + e["path"]).count() for f in docs[e["doc"]]) == 1


def fields_by_id(events: list[dict]) -> dict[str, tuple]:
    return {e["id"]: (e["kind"], e.get("secret")) for e in events if e["type"] == "credential_field"}


def test_field_names_give_wallet_secret_and_password_kinds(load):
    events = doc_events(load("field_names.html"), "/field_names.html")
    key, phrase = ("wallet_secret", "key"), ("wallet_secret", "phrase")
    expected = {f"k{i}": key for i in range(1, 7)} | {f"p{i}": phrase for i in range(1, 15)}
    expected |= {"n1": ("password", None)} | {f"w{i}": ("password", None) for i in range(1, 8)} | {"x3": ("otp", None)}
    # A name that names a password and then an identifier names the identifier.
    expected |= {"password-reset-email": ("identifier", None), "x4": ("identifier", None)}
    assert fields_by_id(events) == expected
    assert all("secret" not in e for e in events if e["type"] == "credential_field" and e["kind"] != "wallet_secret")
    assert {e["input_type"] for e in events if e.get("id") == "k6"} == {"password"}


def test_seed_grid_in_a_form_is_wallet_secret(load):
    events = doc_events(load("field_grid_form.html"), "/field_grid_form.html")
    assert fields_by_id(events) == {f"word{i}": ("wallet_secret", "phrase") for i in range(1, 13)}


def test_seed_grid_without_a_form_counts_only_formless_inputs(load):
    events = doc_events(load("field_grid_loose.html"), "/field_grid_loose.html")
    assert fields_by_id(events) == {f"w{i}": ("wallet_secret", "phrase") for i in range(1, 13)}


def test_twelve_inputs_without_phrase_words_are_not_wallet_secret(load):
    events = doc_events(load("field_scotrail.html"), "/field_scotrail.html")
    assert fields_by_id(events) == {"email": ("identifier", None)}


def test_recovery_phrase_textarea_reports_focus_and_length_only(load):
    s = load("field_textarea.html")
    s.page.click("#phrase")
    phrase = "ocean legal"
    s.page.keyboard.type(phrase, delay=20)
    s.page.wait_for_timeout(500)
    events = doc_events(s, "/field_textarea.html")
    field = next(e for e in events if e["type"] == "credential_field")
    assert (field["kind"], field["secret"], field["input_type"], field["visible"]) == ("wallet_secret", "phrase", "textarea", True)
    focus = [e for e in events if e["type"] == "focus"]
    assert [(e["kind"], e["credential"], e["path"]) for e in focus] == [("wallet_secret", True, field["path"])]
    inputs = [e for e in events if e["type"] == "input"]
    assert [(e["kind"], e["length"]) for e in inputs] == [("wallet_secret", n) for n in range(1, len(phrase) + 1)]
    assert "ocean" not in json.dumps(s.events)


A = "0x52908400098527886e0f7030069857d2e4169ee7"
TOKEN = "0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48"
NFT = "0xbc4ca0eda7647a8ab7c2061c2e118a18a936f13d"
SPENDER = "0x9008d19f58aabd9ed0d60971565aa8510560ab41"
OPERATOR = "0x1e0049783f008a0085193e00003d00cd54003c71"
ROUTER = "0x3fc91a3afd70395cd496c647d5a6cc9d4b2b7fad"
OTHER = "0x8ba1f109551bd432803012645ac136ddd64dba72"
APPROVE, APPROVE_ALL = "0x095ea7b3", "0xa22cb465"
TX_HASH, TYPED_SIG, PERSONAL_SIG = "0x" + "ab" * 32, "0x" + "cd" * 65, "0x" + "ef" * 65


def page_out(s: Session) -> dict:
    out = json.loads(s.page.locator("#out").text_content())
    assert "error" not in out, out["error"]
    assert s.page_errors == []
    return out


def wallet_requests(events: list[dict]) -> list[dict]:
    """Each wallet_request without t, src, doc, and type, with its null fields dropped."""
    out = []
    for e in events:
        if e["type"] == "wallet_request":
            assert set(e) == {"t", "src", "doc", "type", "surface", "method", "chain", "selector", "to", "spender",
                              "primary_type", "domain_name", "unlimited", "n_calls"}
            out.append({k: v for k, v in e.items() if k not in ("t", "src", "doc", "type") and v is not None})
    return out


def probes(events: list[dict]) -> list[str]:
    return [e["surface"] for e in events if e["type"] == "wallet_probe"]


def test_reading_window_ethereum_is_a_probe_and_nothing_more(load):
    s = load("hook_probe.html")
    events = doc_events(s, "/hook_probe.html")
    assert page_out(s)["same"] is True
    assert probes(events) == ["ethereum"]
    assert wallet_requests(events) == []


def test_each_ethereum_call_gives_one_decoded_request(load):
    s = load("hook_ethereum.html")
    out = page_out(s)
    events = doc_events(s, "/hook_ethereum.html")
    eth = {"surface": "ethereum"}
    assert wallet_requests(events) == [
        eth | {"method": "eth_chainId"},
        eth | {"method": "eth_sendTransaction", "chain": "0x1", "selector": APPROVE, "to": TOKEN, "spender": SPENDER, "unlimited": True},
        eth | {"method": "eth_sendTransaction", "chain": "0x1", "selector": APPROVE, "to": TOKEN, "spender": SPENDER, "unlimited": False},
        eth | {"method": "eth_sendTransaction", "chain": "0x89", "selector": APPROVE_ALL, "to": NFT, "spender": OPERATOR, "unlimited": True},
        eth | {"method": "eth_signTypedData_v4", "chain": "0x1", "primary_type": "Permit", "domain_name": "USD Coin",
               "spender": SPENDER, "unlimited": True},
        eth | {"method": "eth_signTypedData_v4", "chain": "0x89", "primary_type": "PermitSingle", "domain_name": "Permit2",
               "spender": ROUTER, "unlimited": False},
        eth | {"method": "personal_sign", "chain": "0x89"},
        eth | {"method": "wallet_sendCalls", "chain": "0x2105", "selector": APPROVE, "to": TOKEN, "spender": SPENDER,
               "unlimited": True, "n_calls": 2},
        eth | {"method": "eth_requestAccounts", "chain": "0x89"},
        eth | {"method": "eth_sendTransaction", "chain": "0x89", "to": OTHER},
    ]
    assert probes(events) == ["ethereum"]
    checksummed = "0x52908400098527886E0F7030069857D2E4169EE7"
    assert out["results"] == [
        "0x89", TX_HASH, TX_HASH, TX_HASH, TYPED_SIG, TYPED_SIG, PERSONAL_SIG, {"id": "0x01"}, [checksummed],
        {"id": 7, "jsonrpc": "2.0", "result": TX_HASH},
    ]
    assert out["isFixture"] is True and out["same"] is True
    assert "Promise.resolve(ANSWERS[args.method])" in out["source"]


def test_connected_account_is_self_and_never_emitted(load):
    s = load("hook_self.html")
    page_out(s)
    events = doc_events(s, "/hook_self.html")
    assert [(e["method"], e.get("to"), e.get("spender")) for e in wallet_requests(events)] == [
        ("eth_requestAccounts", None, None),
        ("eth_sendTransaction", "self", None),
        ("eth_sendTransaction", TOKEN, "self"),
        ("eth_signTypedData_v4", None, "self"),
    ]
    page = json.dumps([e for e in s.events if e["src"] == "page"]).lower()
    assert A[2:] not in page


def test_frozen_eip6963_provider_works_through_its_proxy(load):
    s = load("hook_eip6963.html")
    out = page_out(s)
    events = doc_events(s, "/hook_eip6963.html")
    eip = {"surface": "eip6963"}
    assert wallet_requests(events) == [
        eip | {"method": "eth_chainId"},
        eip | {"method": "eth_requestAccounts", "chain": "0x1"},
        eip | {"method": "personal_sign", "chain": "0x1"},
        eip | {"method": "eth_sendTransaction", "chain": "0x1", "selector": APPROVE, "to": TOKEN, "spender": SPENDER, "unlimited": True},
        eip | {"method": "eth_signTypedData_v4", "chain": "0x1", "primary_type": "Permit", "domain_name": "USD Coin",
               "spender": SPENDER, "unlimited": False},
    ]
    assert probes(events) == ["eip6963"]
    assert out["chainId"] == "0x1" and out["accounts"] == ["0x52908400098527886E0F7030069857D2E4169EE7"]
    assert (out["personal"], out["tx"], out["typed"]) == (PERSONAL_SIG, TX_HASH, TYPED_SIG)
    assert out["frozen"] is True and out["handler"] is True and out["removedCalls"] == 0 and out["chained"] is True
    assert "this.#chainId" in out["source"]


@pytest.mark.parametrize("order", ["wallet-first", "app-first"])
def test_wallet_standard_wallet_is_proxied_in_either_order(load, order):
    s = load(f"hook_wallet_standard.html?{order}")
    out = page_out(s)
    events = doc_events(s, f"/hook_wallet_standard.html?{order}")
    ws = {"surface": "wallet_standard"}
    assert wallet_requests(events) == [
        ws | {"method": "standard:connect"},
        ws | {"method": "solana:signTransaction", "chain": "solana:devnet"},
        ws | {"method": "solana:signMessage"},
    ]
    assert probes(events) == ["wallet_standard"]
    assert out["count"] == 1 and out["changes"] == 1 and out["signed"] == [1, 2, 3] and out["text"] == "[object Object]"
    assert out["message"] == [9] and out["own"] == "signMessage feature"
    assert out["accounts"] == ["FixtureAccount1111111111111111111111111111"]
    assert "this.#accounts = [" in out["source"]


def test_hook_keeps_provider_semantics_and_learns_accounts_and_chains_early(load):
    s = load("hook_edges.html")
    out = page_out(s)
    events = doc_events(s, "/hook_edges.html")
    eth = {"surface": "ethereum"}
    assert wallet_requests(events) == [
        eth | {"method": "eth_chainId"},
        # The listener's transfer goes to the account the wallet announced before it answered.
        eth | {"method": "eth_requestAccounts"},
        eth | {"method": "eth_sendTransaction", "to": "self"},
        eth | {"method": "eth_sendTransaction", "to": "self"},
        eth | {"method": "eth_chainId"},
        eth | {"method": "eth_sendTransaction", "selector": APPROVE, "to": TOKEN, "spender": SPENDER, "unlimited": True},
        eth | {"method": "eth_chainId"},
        eth | {"method": "wallet_switchEthereumChain", "chain": "0x89"},
        eth | {"method": "eth_sendTransaction", "chain": "0x89", "to": OTHER},
        eth | {"method": "eth_sendTransaction", "chain": "0x2105", "to": OTHER},
    ]
    assert probes(events) == ["ethereum", "eip6963"]
    keys = ["enable", "isFixture", "request", "sendAsync"]  # marked is not enumerable
    assert out["freeze"] == {"marked": 1, "keys": keys, "isFrozen": True, "chain": "0x89"}
    assert out["batch"] == ["0x89", TX_HASH]
    assert out["announce"] == [{"window": True, "path": 1, "custom": True, "proxied": True, "isFixture": True}]
    page = json.dumps([e for e in s.events if e["src"] == "page"]).lower()
    assert "00000000219ab540356cbb839cbe05303d7705fa" not in page and "dafea492d9c6733ae3d56b7ed1adb60692c98bc5" not in page


def test_hook_follows_pages_that_reshape_their_provider(load):
    s = load("hook_shims.html")
    out = page_out(s)
    events = doc_events(s, "/hook_shims.html")
    eth = {"surface": "ethereum"}
    assert wallet_requests(events) == [
        # removeAllListeners does not stop the hook from hearing the account and the chain.
        eth | {"method": "eth_requestAccounts"},
        eth | {"method": "eth_sendTransaction", "to": "self"},
        eth | {"method": "eth_sendTransaction", "chain": "0xa", "to": OTHER},
        # The accounts in eth_coinbase's answer and in a permission are connected accounts.
        eth | {"method": "eth_coinbase"},
        eth | {"method": "eth_sendTransaction", "to": "self"},
        eth | {"method": "wallet_getPermissions"},
        eth | {"method": "eth_sendTransaction", "to": "self"},
        # A reversed batch answer is read by id.
        eth | {"method": "eth_accounts"},
        eth | {"method": "eth_chainId"},
        eth | {"method": "eth_sendTransaction", "chain": "0x89", "to": "self"},
        # A page's wrapper around request gives one request, not two.
        eth | {"method": "eth_chainId"},
        # So does each facade that passes the request on.
        *[eth | {"method": "eth_blockNumber"}] * 4,
        # A wallet's address and chain from before the page asked.
        eth | {"method": "eth_sendTransaction", "chain": "0x38", "to": "self"},
        eth | {"method": "eth_gasPrice"},
        eth | {"method": "eth_chainId"},
    ]
    assert out["helper"] == [True, 7] and out["solana"] is True and out["locked"] is False
    assert out["frozen"] == [True, True, "0x89"]
    page = json.dumps([e for e in s.events if e["src"] == "page"]).lower()
    assert not any(c * 20 in page for c in ("1a", "2b", "3c", "4d", "5e"))


def test_grid_seen_while_parsing_becomes_wallet_secrets(load):
    # The script after the sixth input lets the hook see half the grid, before the phrase words further down.
    events = doc_events(load("hook_grid_parse.html"), "/hook_grid_parse.html")
    latest = {e["id"]: e["kind"] for e in events if e["type"] == "credential_field"}
    assert latest == {f"w{i}": "wallet_secret" for i in range(1, 13)}


def test_legacy_solana_calls_through_both_globals(load):
    s = load("hook_solana.html")
    out = page_out(s)
    events = doc_events(s, "/hook_solana.html")
    assert wallet_requests(events) == [
        {"surface": "solana", "method": m}
        for m in ("connect", "signTransaction", "signAllTransactions", "signAndSendTransaction", "signMessage", "signTransaction",
                  "disconnect")
    ]
    assert probes(events) == ["solana"]
    key = "FixtureKey11111111111111111111111111111111"
    assert out["same"] is True and out["key"] == key and out["publicKey"] == key
    assert out["signed"] == {"signed": "tx1"} and out["all"] == [{"signed": "tx2"}, {"signed": "tx3"}]
    assert out["sent"] == {"signature": "sig-tx4"} and out["message"] == {"signature": [2, 1]}
    assert out["request"] == {"method": "signTransaction", "params": {"message": "tx5"}}
    assert out["disconnected"] is None


def test_submit_by_event_and_by_call(load, capture_server):
    events = doc_events(load("submit.html"), "/submit.html")
    submits = [(e["via"], e["action"], e["method"]) for e in events if e["type"] == "submit"]
    assert submits == [("event", f"{capture_server.url}/submit", "post"), ("call", f"{capture_server.url}/collect", "get")]
    assert last_counts(events)["form.submit"] == 1

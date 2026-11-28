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
    expected |= {"n1": ("password", None)} | {f"w{i}": ("password", None) for i in range(1, 7)} | {"x3": ("otp", None)}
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


def test_submit_by_event_and_by_call(load, capture_server):
    events = doc_events(load("submit.html"), "/submit.html")
    submits = [(e["via"], e["action"], e["method"]) for e in events if e["type"] == "submit"]
    assert submits == [("event", f"{capture_server.url}/submit", "post"), ("call", f"{capture_server.url}/collect", "get")]
    assert last_counts(events)["form.submit"] == 1

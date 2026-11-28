import gzip

from antiphish.population import block_page, drop_reason, tranco_top

TRANCO = frozenset({"google.com", "allegrolokalnie.pl"})


def row(**kw):
    return {"kind": "feed", "loaded_status": 200, "loaded_reg_domain": "kit.example", "task_reg_domain": "kit.example",
            "loaded_html_length": 5_000, "title": "Sign in", "text": "Email Password Next", **kw}


def test_a_live_looking_page_on_its_own_domain_is_in_the_population():
    assert drop_reason(row(), TRANCO) is None
    # Landing on another domain is fine when that domain is not a Tranco top site: lure to kit.
    assert drop_reason(row(loaded_reg_domain="kit2.example"), TRANCO) is None
    # A Tranco site's own pages stay in, so a phish hosted on a big platform is kept.
    assert drop_reason(row(loaded_reg_domain="google.com", task_reg_domain="google.com"), TRANCO) is None


def test_each_rule_drops_a_capture_in_order():
    assert drop_reason(row(kind="notfound", loaded_status=404), TRANCO) == "notfound"
    assert drop_reason(row(loaded_status=403), TRANCO) == "status"
    assert drop_reason(row(loaded_status=None), TRANCO) == "status"
    assert drop_reason(row(loaded_reg_domain="allegrolokalnie.pl"), TRANCO) == "tranco_redirect"
    assert drop_reason(row(loaded_html_length=499), TRANCO) == "short"
    assert drop_reason(row(title="", text="Page not found"), TRANCO) == "block:not_found"


def test_block_pages_read_the_title_and_only_the_start_of_the_text():
    assert block_page("Just a moment...", "") == "challenge"
    assert block_page("", "openseadeals.shop has expired and is parked free, courtesy of GoDaddy.com.") == "parked"
    assert block_page("Welcome to nginx!", "") == "default_server"
    assert block_page("", "Fatal error : Uncaught mysqli_sql_exception") == "server_error"
    assert block_page("Home Page", "WARNING: Fake DOI schemes Learn more") is None
    assert block_page("Shop", "x" * 300 + " page not found") is None


def test_tranco_top_reads_the_first_n_domains(tmp_path):
    path = tmp_path / "tranco.gz"
    path.write_bytes(gzip.compress(b"1,google.com\n2,cloudflare.com\n3,example.org\n"))
    assert tranco_top(path, 2) == {"google.com", "cloudflare.com"}

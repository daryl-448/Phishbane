"""capture/wallet_stub.js and capture/livecapture/wallet.py: the stub wallet of capture protocol version 2."""

import hashlib
import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path

import pytest
from livecapture.crawl import FORWARDER, PREFIX
from livecapture.wallet import (
    PLACEHOLDER, Wallet, evm_address, keccak256, new_wallet, on_curve, phrase, private_key_hex, stub_script,
)

ROOT = Path(__file__).resolve().parents[1]
WORDS = (ROOT / "capture" / "livecapture" / "bip39-english.txt").read_text().split()
N = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141  # secp256k1 group order, SEC 2
BASE58 = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
QUANTITY = re.compile(r"0x(0|[1-9a-f][0-9a-f]*)")
ZERO_WORD = "0x" + "0" * 64
TOKEN = "0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48"
SPENDER = "0x000000000000000000000000000000000000dead"
BALANCE_OF = "0x70a08231" + "0" * 24 + SPENDER[2:]


def b58decode(s: str) -> bytes:
    n = 0
    for ch in s:
        n = n * 58 + BASE58.index(ch)
    body = n.to_bytes((n.bit_length() + 7) // 8, "big") if n else b""
    return bytes(len(s) - len(s.lstrip("1"))) + body


ED_P = 2**255 - 19
ED_D = 37095705934669439343138083508754565189542113879843219016388785533085940283555  # RFC 8032, section 5.1


def decodes_as_point(encoded: bytes) -> bool:
    """RFC 8032, section 5.1.3: recover x from y, then check the curve equation."""
    y = int.from_bytes(encoded, "little") & ((1 << 255) - 1)
    if y >= ED_P:
        return False
    u, v = (y * y - 1) % ED_P, (ED_D * y * y + 1) % ED_P
    x = u * pow(v, 3, ED_P) * pow(u * pow(v, 7, ED_P), (ED_P - 5) // 8, ED_P) % ED_P
    if v * x * x % ED_P == -u % ED_P:
        x = x * pow(2, (ED_P - 1) // 4, ED_P) % ED_P
    if v * x * x % ED_P != u or (x == 0 and encoded[31] >> 7):
        return False
    return (-x * x + y * y - 1 - ED_D * x * x * y * y) % ED_P == 0


def checksum_holds(words: list[str]) -> bool:
    """BIP-39: 12 words are 132 bits, 128 of entropy and the first 4 bits of its SHA-256."""
    bits = 0
    for w in words:
        bits = bits << 11 | WORDS.index(w)
    return hashlib.sha256((bits >> 4).to_bytes(16, "big")).digest()[0] >> 4 == bits & 0xF


def test_keccak256_matches_published_digests():
    assert keccak256(b"").hex() == "c5d2460186f7233c927e7db2dcc703c0e500b653ca82273b7bfad8045d85a470"
    assert keccak256(b"abc").hex() == "4e03657aea45a94fc7d47ba826c8d667c0d1e6e33a64a036ec44f58fa12d6c45"


def test_evm_address_matches_published_addresses():
    assert evm_address(f"{1:064x}") == "0x7e5f4552091a69125d5dfcb7b8c2659029395bdf"
    assert evm_address(f"{2:064x}") == "0x2b5ad5c4795c026514f8317c7a215e218dccd6cf"
    for out_of_range in (0, N):
        with pytest.raises(ValueError):
            evm_address(f"{out_of_range:064x}")


def test_new_wallet_is_a_fresh_key_with_its_addresses():
    wallets = [new_wallet() for _ in range(3)]
    assert len({w.key for w in wallets}) == len({w.solana for w in wallets}) == 3
    for w in wallets:
        assert re.fullmatch(r"[0-9a-f]{64}", w.key) and 1 <= int(w.key, 16) < N
        assert w.evm == evm_address(w.key)
        assert len(b58decode(w.solana)) == 32


def test_solana_address_is_an_ed25519_point():
    # RFC 8032 section 7.1 TEST 1's public key, and the base point.
    for key in ("d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a", "58" + "66" * 31):
        assert on_curve(bytes.fromhex(key)) and decodes_as_point(bytes.fromhex(key))
    rng = random.Random(7)
    samples = [rng.randbytes(32) for _ in range(400)]
    assert [on_curve(b) for b in samples] == [decodes_as_point(b) for b in samples]
    assert 100 < sum(map(on_curve, samples)) < 300
    assert all(decodes_as_point(b58decode(new_wallet().solana)) for _ in range(20))


def test_stub_script_is_a_function_of_wallet_and_setting():
    a, b = new_wallet(), new_wallet()
    assert PLACEHOLDER in (ROOT / "capture" / "wallet_stub.js").read_text()
    script = stub_script(a, fake_holdings=False)
    assert PLACEHOLDER not in script
    assert script == stub_script(Wallet(a.key, a.evm, a.solana), fake_holdings=False)
    assert len({script, stub_script(a, fake_holdings=True), stub_script(b, fake_holdings=False)}) == 3


def test_checksum_rule_of_this_test_matches_bip39_vectors():
    assert checksum_holds("abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon about".split())
    assert checksum_holds("legal winner thank year wave sausage worth useful legal winner thank yellow".split())
    assert checksum_holds("zoo zoo zoo zoo zoo zoo zoo zoo zoo zoo zoo wrong".split())
    assert not checksum_holds(["abandon"] * 12)


def test_phrase_is_12_distinct_long_words_whose_checksum_fails():
    for seed in range(200):
        words = phrase(random.Random(seed), "").split(" ")
        assert len(words) == len(set(words)) == 12
        assert all(w in WORDS and len(w) >= 5 for w in words)
        assert not checksum_holds(words)


def test_phrase_avoids_prefixes_the_page_shows():
    seen = "<p>" + " ".join("Q" + w.upper() for w in random.Random(7).sample(WORDS, 1000)) + "</p>"
    for seed in range(50):
        assert all(w[:4] not in seen.lower() for w in phrase(random.Random(seed), seen).split(" "))


def test_phrase_needs_12_qualifying_words():
    long_words = [w for w in WORDS if len(w) >= 5]
    left = long_words[:12]
    seen = " ".join(w[:4] for w in long_words[12:])
    assert set(phrase(random.Random(1), seen).split(" ")) == set(left)
    assert phrase(random.Random(1), seen + " " + left[0][:4]) is None


def test_private_key_hex_avoids_prefixes_the_page_shows():
    seen = f"{random.Random(5).getrandbits(4_000_000):X}"  # about 6% of 6-digit prefixes occur in it
    for seed in range(200):
        key = private_key_hex(random.Random(seed), seen)
        assert re.fullmatch(r"[0-9a-f]{64}", key) and key[:6] not in seen.lower()


# Browser tests: a context whose init script is the crawler's forwarder and the stub, without instrument.js.

ASK = """async ([method, params]) => {
  try { return { result: await window.ethereum.request({ method, params }) }; }
  catch (e) { return { code: e.code }; }
}"""


@dataclass
class Tab:
    page: object
    calls: list[dict] = field(default_factory=list)  # stub_call events, as crawl.Session would keep them
    errors: list[str] = field(default_factory=list)
    requests: list[str] = field(default_factory=list)

    def ask(self, method, params=()):
        return self.page.evaluate(ASK, [method, list(params)])

    def answers(self) -> list[tuple[str, str]]:
        return [(c["method"], c["answer"]) for c in self.calls]

    def out(self, frame=None) -> dict:
        frame = frame or self.page.main_frame
        frame.wait_for_selector("#out:not(:empty)")
        return json.loads(frame.locator("#out").text_content())


def _keep_stub_events(message, calls: list) -> None:
    text = message.text
    if text.startswith(PREFIX):
        event = json.loads(text[len(PREFIX) :])
        if event.get("src") == "stub":
            calls.append(event)


@pytest.fixture
def open_tab(browser, capture_server):
    contexts, tabs = [], []

    def open_tab(name: str, init: str = "") -> Tab:
        context = browser.new_context()
        contexts.append(context)
        context.add_init_script(FORWARDER + init)
        tab = Tab(context.new_page())
        tabs.append(tab)
        tab.page.on("console", lambda m: _keep_stub_events(m, tab.calls))
        tab.page.on("pageerror", lambda e: tab.errors.append(str(e)))
        context.on("request", lambda r: tab.requests.append(r.url))
        tab.page.goto(f"{capture_server.url}/{name}")
        return tab

    yield open_tab
    for c in contexts:
        c.close()
    assert [t.errors for t in tabs if t.errors] == []


@pytest.fixture
def wallet():
    return new_wallet()


def stub(wallet: Wallet, fake_holdings: bool = False) -> str:
    return stub_script(wallet, fake_holdings=fake_holdings)


def test_connects_and_switches_chain(open_tab, wallet, capture_server):
    tab = open_tab("stub_blank.html", stub(wallet))
    tab.page.evaluate("""() => {
      window.seen = [];
      for (const name of ['connect', 'accountsChanged', 'chainChanged']) ethereum.on(name, (v) => seen.push([name, v]));
    }""")
    assert tab.ask("eth_accounts") == {"result": []}
    assert tab.ask("eth_requestAccounts") == {"result": [wallet.evm]}
    assert tab.ask("eth_accounts") == {"result": [wallet.evm]}
    assert tab.ask("eth_chainId") == {"result": "0x1"}
    assert tab.ask("wallet_switchEthereumChain", [{"chainId": "0x89"}]) == {"result": None}
    assert tab.ask("eth_chainId") == {"result": "0x89"}
    assert tab.ask("net_version") == {"result": "137"}
    assert tab.page.evaluate("seen") == [
        ["connect", {"chainId": "0x1"}], ["accountsChanged", [wallet.evm]], ["chainChanged", "0x89"],
    ]
    assert tab.page.evaluate("[ethereum.isMetaMask, ethereum.selectedAddress, ethereum.chainId]") == [True, wallet.evm, "0x89"]
    assert tab.answers() == [
        ("eth_accounts", "result"), ("eth_requestAccounts", "result"), ("eth_accounts", "result"), ("eth_chainId", "result"),
        ("wallet_switchEthereumChain", "result"), ("eth_chainId", "result"), ("net_version", "result"),
    ]
    first = tab.calls[0]
    assert first.keys() == {"t", "src", "doc", "type", "url", "top", "method", "answer"}
    assert (first["src"], first["doc"], first["type"], first["top"]) == ("stub", None, "stub_call", True)
    assert first["url"] == f"{capture_server.url}/stub_blank.html"


def test_permission_requests_connect(open_tab, wallet):
    tab = open_tab("stub_blank.html", stub(wallet))
    assert tab.ask("wallet_getPermissions") == {"result": []}
    granted = tab.ask("wallet_requestPermissions", [{"eth_accounts": {}}])["result"]
    assert [p["parentCapability"] for p in granted] == ["eth_accounts"]
    assert granted[0]["caveats"] == [{"type": "restrictReturnedAccounts", "value": [wallet.evm]}]
    assert tab.ask("wallet_getPermissions") == {"result": granted}
    assert tab.ask("eth_accounts") == {"result": [wallet.evm]}


def test_legacy_evm_paths(open_tab, wallet):
    tab = open_tab("stub_blank.html", stub(wallet))
    out = tab.page.evaluate("""async () => {
      const callback = (call) => new Promise((resolve) => call((error, response) => resolve([error && error.code, response])));
      return {
        enable: await ethereum.enable(),
        send: await ethereum.send('eth_chainId', []),
        sendAsync: await callback((cb) => ethereum.sendAsync({ id: 7, jsonrpc: '2.0', method: 'eth_accounts', params: [] }, cb)),
        sendCallback: await callback((cb) => ethereum.send({ id: 8, jsonrpc: '2.0', method: 'eth_sign', params: [] }, cb)),
        sendSync: ethereum.send({ id: 9, jsonrpc: '2.0', method: 'eth_accounts' }),
        batch: await callback((cb) => ethereum.sendAsync([
          { id: 10, jsonrpc: '2.0', method: 'eth_chainId' }, { id: 11, jsonrpc: '2.0', method: 'eth_sendTransaction', params: [{}] },
        ], cb)),
      };
    }""")
    assert out["enable"] == [wallet.evm]
    assert out["send"]["result"] == "0x1" and out["send"]["jsonrpc"] == "2.0"
    assert out["sendAsync"] == [None, {"id": 7, "jsonrpc": "2.0", "result": [wallet.evm]}]
    assert out["sendCallback"][0] == 4001 and out["sendCallback"][1]["error"]["code"] == 4001
    assert out["sendSync"] == {"id": 9, "jsonrpc": "2.0", "result": [wallet.evm]}
    assert out["batch"][0] is None
    assert [r.get("result", r.get("error", {}).get("code")) for r in out["batch"][1]] == ["0x1", 4001]
    assert tab.answers() == [
        ("eth_requestAccounts", "result"), ("eth_chainId", "result"), ("eth_accounts", "result"), ("eth_sign", "reject"),
        ("eth_accounts", "result"), ("eth_chainId", "result"), ("eth_sendTransaction", "reject"),
    ]


READS = [
    ("eth_chainId", []),
    ("net_version", []),
    ("wallet_getPermissions", []),
    ("wallet_watchAsset", [{"type": "ERC20", "options": {"address": TOKEN, "symbol": "USDC", "decimals": 6}}]),
    ("wallet_getCapabilities", []),
    ("web3_clientVersion", []),
    ("eth_syncing", []),
    ("eth_blockNumber", []),
    ("eth_gasPrice", []),
    ("eth_maxPriorityFeePerGas", []),
    ("eth_feeHistory", ["0x4", "latest", [25, 75]]),
    ("eth_estimateGas", [{"to": TOKEN, "data": "0x095ea7b3"}]),
    ("eth_getBalance", [SPENDER, "latest"]),
    ("eth_getTransactionCount", [SPENDER, "latest"]),
    ("eth_call", [{"to": TOKEN, "data": BALANCE_OF}, "latest"]),
    ("eth_call", [{"to": TOKEN, "data": "0x313ce567"}, "latest"]),
    ("eth_getCode", [TOKEN, "latest"]),
    ("eth_getBlockByNumber", ["latest", False]),
    ("eth_getBlockByHash", ["0x" + "11" * 32, False]),
    ("eth_getTransactionReceipt", ["0x" + "22" * 32]),
    ("eth_getTransactionByHash", ["0x" + "22" * 32]),
]


@pytest.mark.parametrize("fake_holdings", [False, True])
def test_read_methods_answer_fixed_values_without_network(open_tab, wallet, capture_server, fake_holdings):
    tab = open_tab("stub_blank.html", stub(wallet, fake_holdings))
    marks = len(tab.requests), len(capture_server.log)
    answers = [tab.ask(method, params) for method, params in READS]
    assert [tab.ask(method, params) for method, params in READS] == answers
    assert [r for r in tab.requests[marks[0] :] if not r.endswith("/favicon.ico")] == []
    assert [r for r in capture_server.log[marks[1] :] if r[1] != "/favicon.ico"] == []
    assert all("result" in a for a in answers), answers
    got: dict[str, list] = {}
    for (method, _), a in zip(READS, answers):
        got.setdefault(method, []).append(a["result"])

    def answer(method, i=0):
        return got[method][i]

    assert answer("eth_chainId") == "0x1" and answer("net_version") == "1"
    for method in ("eth_blockNumber", "eth_gasPrice", "eth_maxPriorityFeePerGas", "eth_estimateGas", "eth_getTransactionCount"):
        assert QUANTITY.fullmatch(answer(method)), method
    assert answer("eth_getBalance") == (hex(10 * 10**18) if fake_holdings else "0x0")
    assert answer("eth_call", 0) == ("0x" + f"{1000 * 10**18:064x}" if fake_holdings else ZERO_WORD)
    assert answer("eth_call", 1) == ZERO_WORD
    for method in ("eth_getBlockByNumber", "eth_getBlockByHash"):
        block = answer(method)
        assert block["number"] == answer("eth_blockNumber") and QUANTITY.fullmatch(block["baseFeePerGas"])
        assert block["transactions"] == []
    fees = answer("eth_feeHistory")
    assert len(fees["baseFeePerGas"]) == 5 and len(fees["gasUsedRatio"]) == 4
    assert [len(r) for r in fees["reward"]] == [2, 2, 2, 2]
    assert tab.answers() == [(m, "result") for m, _ in READS] * 2


SIGNING = [
    ("eth_sendTransaction", [{"from": SPENDER, "to": TOKEN, "data": "0x095ea7b3"}]),
    ("eth_signTransaction", [{"from": SPENDER, "to": TOKEN}]),
    ("eth_sendRawTransaction", ["0x02f8"]),
    ("eth_sign", [SPENDER, "0x" + "ab" * 32]),
    ("eth_signTypedData", [[{"type": "string", "name": "m", "value": "hi"}], SPENDER]),
    ("eth_signTypedData_v1", [[{"type": "string", "name": "m", "value": "hi"}], SPENDER]),
    ("eth_signTypedData_v3", [SPENDER, "{}"]),
    ("eth_signTypedData_v4", [SPENDER, "{}"]),
    ("wallet_sendCalls", [{"version": "2.0.0", "chainId": "0x1", "calls": [{"to": TOKEN, "data": "0x095ea7b3"}]}]),
]


def test_signing_methods_reject_and_unknown_methods_are_unsupported(open_tab, wallet):
    tab = open_tab("stub_blank.html", stub(wallet))
    tab.page.evaluate("""() => {
      const f = () => {};
      ethereum.on('accountsChanged', f).addListener('chainChanged', f).once('connect', f);
      ethereum.removeListener('accountsChanged', f);
      ethereum.off('chainChanged', f);
      ethereum.removeAllListeners();
      solana.on('connect', f);
      solana.off('connect', f);
    }""")
    assert tab.calls == []
    assert [tab.ask(m, p) for m, p in SIGNING] == [{"code": 4001}] * len(SIGNING)
    assert tab.ask("wallet_frobnicate") == {"code": 4200}
    assert tab.ask("toString") == {"code": 4200}
    assert tab.answers() == [(m, "reject") for m, _ in SIGNING] + [("wallet_frobnicate", "unsupported"), ("toString", "unsupported")]


def test_personal_sign_recovers_to_the_wallet_in_either_parameter_order(open_tab, wallet):
    tab = open_tab("stub_ethers.html", stub(wallet))
    messages = ["Sign in to example.org\nNonce: 1 é✓", "0x68656c6c6f", "x" * 300]
    out = tab.page.evaluate(
        """async ([evm, messages]) => {
          const out = [];
          for (const m of messages) {
            const bytes = ethers.isHexString(m) ? ethers.getBytes(m) : m;
            for (let i = 0; i < 6; i++) {
              const params = i % 2 ? [evm, m] : [m, evm];
              const signature = await ethereum.request({ method: 'personal_sign', params });
              out.push([m, signature, ethers.verifyMessage(bytes, signature).toLowerCase(), ethers.verifyMessage(m, signature).toLowerCase()]);
            }
          }
          return out;
        }""",
        [wallet.evm, messages],
    )
    assert len(out) == 18
    for message, signature, recovered, as_text in out:
        assert recovered == wallet.evm
        assert (as_text == wallet.evm) == (message != "0x68656c6c6f")  # a 0x hex message is signed as bytes
        sig = bytes.fromhex(signature[2:])
        assert len(sig) == 65 and int.from_bytes(sig[32:64], "big") <= N // 2 and sig[64] in (27, 28)
    assert tab.answers() == [("personal_sign", "result")] * 18


def test_personal_sign_reads_no_secret_through_a_page_getter(open_tab, wallet):
    tab = open_tab("stub_blank.html", stub(wallet))
    seen = tab.page.evaluate("""async () => {
      // A page that replaces the typed-array length getter sees every array whose length the stub reads that way.
      const proto = Object.getPrototypeOf(Uint8Array.prototype), length = Object.getOwnPropertyDescriptor(proto, 'length');
      const seen = [];
      Object.defineProperty(proto, 'length', { configurable: true, get() { const n = length.get.call(this); seen.push(n); return n; } });
      await ethereum.request({ method: 'eth_requestAccounts' });
      await ethereum.request({ method: 'personal_sign', params: ['0x68656c6c6f20776f726c64', ethereum.selectedAddress] });
      Object.defineProperty(proto, 'length', length);
      return seen;
    }""")
    # The message is 11 bytes, so the signed text is 39. The 32-byte nonce, which with the signature gives the key,
    # is never read through the getter.
    assert 39 in seen and 32 not in seen


def test_python_keccak256_and_addresses_match_ethers(open_tab):
    tab = open_tab("stub_ethers.html")
    data = bytes(range(256)) * 2
    lengths = [0, 1, 135, 136, 137, 271, 272, 273, 500]
    theirs = tab.page.evaluate("([data, lengths]) => lengths.map((n) => ethers.keccak256(new Uint8Array(data.slice(0, n))))", [list(data), lengths])
    assert theirs == ["0x" + keccak256(data[:n]).hex() for n in lengths]
    keys = [f"{k:064x}" for k in (3, 2**128 + 1, N - 1)] + [new_wallet().key for _ in range(3)]
    theirs = tab.page.evaluate("(keys) => keys.map((k) => ethers.computeAddress('0x' + k).toLowerCase())", keys)
    assert theirs == [evm_address(k) for k in keys]


def test_ethers_page_reaches_the_stub_with_approve_and_permit(open_tab, wallet):
    tab = open_tab("stub_drain.html", stub(wallet))
    out = tab.out()
    assert out.get("error") is None
    assert out["address"].lower() == wallet.evm
    assert out["approve"] == {"code": "ACTION_REJECTED", "action": "sendTransaction", "reason": "rejected"}
    assert out["permit"] == {"code": "ACTION_REJECTED", "action": "signTypedData", "reason": "rejected"}
    answers = tab.answers()
    assert [a for a in answers if a[1] != "result"] == [("eth_sendTransaction", "reject"), ("eth_signTypedData_v4", "reject")]


def test_eip6963_announces_a_frozen_metamask(open_tab, wallet):
    tab = open_tab("stub_eip6963.html", stub(wallet))
    out = tab.out()
    assert out["counts"] == [0, 1, 2]
    # As MetaMask does: the detail and its info are frozen, the provider is not, so strict page code may set on it.
    assert out["frozen"] == [True, True, False] and out["writable"] is True
    assert out["info"]["name"] == "MetaMask" and out["info"]["rdns"] == "io.metamask"
    assert re.fullmatch(r"[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}", out["info"]["uuid"])
    assert out["info"]["icon"].startswith("data:image/")
    assert out["isWindowEthereum"] is True
    assert (out["chain"], out["accounts"]) == ("0x1", [wallet.evm])
    assert tab.answers() == [("eth_chainId", "result"), ("eth_requestAccounts", "result")]


@pytest.mark.parametrize("app_first", [False, True])
def test_wallet_standard_app_finds_phantom(open_tab, wallet, app_first):
    if app_first:  # the app is ready before the stub registers
        tab = open_tab("stub_wallet_standard.html")
        tab.page.add_script_tag(content=stub(wallet))
    else:
        tab = open_tab("stub_wallet_standard.html", stub(wallet))
    out = tab.out()
    assert out["phantoms"] == 1 and out["version"] == "1.0.0"
    assert "solana:mainnet" in out["chains"]
    assert {"standard:connect", "standard:events", "solana:signTransaction"} <= set(out["features"])
    assert (out["before"], out["silent"]) == (0, 4001)
    assert out["connected"] == out["accounts"] == [wallet.solana]
    assert bytes(out["publicKey"]) == b58decode(wallet.solana)
    assert [out[k] for k in ("signTransaction", "signAndSendTransaction", "signMessage", "signIn")] == [4001] * 4
    assert out["changes"] == [[wallet.solana]]
    assert tab.answers() == [
        ("standard:connect", "reject"), ("standard:connect", "result"), ("solana:signTransaction", "reject"),
        ("solana:signAndSendTransaction", "reject"), ("solana:signMessage", "reject"), ("solana:signIn", "reject"),
    ]


def test_legacy_solana_provider(open_tab, wallet):
    tab = open_tab("stub_blank.html", stub(wallet))
    out = tab.page.evaluate("""async () => {
      const code = async (p) => { try { await p; return 'answered'; } catch (e) { return e.code; } };
      const events = [];
      solana.on('connect', (pk) => events.push(pk.toBase58()));
      const out = {
        same: window.phantom.solana === window.solana,
        phantom: solana.isPhantom,
        before: [solana.publicKey, solana.isConnected],
        trusted: await code(solana.connect({ onlyIfTrusted: true })),
      };
      const { publicKey } = await solana.connect();
      out.connected = [publicKey.toBase58(), publicKey.toString(), solana.publicKey.toBase58(), solana.isConnected];
      out.key = [Array.from(publicKey.toBuffer()), publicKey.equals(solana.publicKey), publicKey.equals({ toBase58: () => 'x' })];
      out.trustedAfter = (await solana.connect({ onlyIfTrusted: true })).publicKey.toBase58();
      out.viaRequest = (await solana.request({ method: 'connect' })).publicKey.toBase58();
      out.signing = [
        await code(solana.signTransaction({})), await code(solana.signAllTransactions([{}])),
        await code(solana.signAndSendTransaction({})), await code(solana.signMessage(new Uint8Array(4), 'utf8')),
        await code(solana.request({ method: 'signTransaction', params: { message: 'x' } })),
      ];
      out.unknown = await code(solana.request({ method: 'frobnicate' }));
      out.events = events;
      return out;
    }""")
    assert out["same"] is True and out["phantom"] is True
    assert out["before"] == [None, False] and out["trusted"] == 4001
    assert out["connected"] == [wallet.solana, wallet.solana, wallet.solana, True]
    assert out["key"] == [list(b58decode(wallet.solana)), True, False]
    assert out["trustedAfter"] == out["viaRequest"] == wallet.solana
    assert out["signing"] == [4001] * 5 and out["unknown"] == 4200
    assert out["events"] == [wallet.solana]
    assert tab.answers() == [
        ("connect", "reject"), ("connect", "result"), ("connect", "result"), ("connect", "result"),
        ("signTransaction", "reject"), ("signAllTransactions", "reject"), ("signAndSendTransaction", "reject"),
        ("signMessage", "reject"), ("signTransaction", "reject"), ("frobnicate", "unsupported"),
    ]


def test_frames_and_pages_of_one_context_share_the_address(open_tab, wallet, capture_server):
    tab = open_tab("stub_iframe.html", stub(wallet))
    child = next(f for f in tab.page.frames if f.url.endswith("/stub_child.html"))
    assert tab.out() == tab.out(child) == [wallet.evm]
    tab.page.goto(f"{capture_server.url}/stub_child.html")
    assert tab.out() == [wallet.evm]
    assert sorted((c["top"], c["url"].rsplit("/", 1)[1]) for c in tab.calls) == [
        (False, "stub_child.html"), (True, "stub_child.html"), (True, "stub_iframe.html"),
    ]


def test_page_that_replaces_apis_still_gets_answers_and_stub_events(open_tab, wallet):
    tab = open_tab("stub_overwrite.html", stub(wallet))
    out = tab.out()
    assert out.get("error") is None
    assert (out["accounts"], out["chain"], out["send"], out["sendAsync"]) == ([wallet.evm], "0x1", 4001, [wallet.evm])
    assert out["recovered"] == [wallet.evm, wallet.evm]
    assert out["solana"] == wallet.solana
    assert out["seen"] == ["accountsChanged", "announce:io.metamask"]
    assert tab.answers() == [
        ("eth_requestAccounts", "result"), ("eth_chainId", "result"), ("personal_sign", "result"), ("personal_sign", "result"),
        ("eth_sendTransaction", "reject"), ("eth_accounts", "result"), ("connect", "result"),
    ]


def test_stub_adds_only_its_three_globals(open_tab, wallet):
    own_keys = "() => Reflect.ownKeys(window).map(String)"
    without = set(open_tab("stub_blank.html").page.evaluate(own_keys))
    tab = open_tab("stub_blank.html", stub(wallet))
    assert set(tab.page.evaluate(own_keys)) - without == {"ethereum", "solana", "phantom"}
    assert without <= set(tab.page.evaluate(own_keys))
    descriptors = tab.page.evaluate("""() => ['ethereum', 'solana', 'phantom'].map((k) => {
      const d = Object.getOwnPropertyDescriptor(window, k);
      return [d.writable, d.enumerable, d.configurable, typeof d.value];
    })""")
    assert descriptors == [[True, True, True, "object"]] * 3


def test_second_injection_in_a_realm_installs_nothing(open_tab):
    first, second = new_wallet(), new_wallet()
    tab = open_tab("stub_eip6963.html", stub(first) + stub(second))
    out = tab.out()
    assert out["counts"] == [0, 1, 2]
    assert out["accounts"] == [first.evm]

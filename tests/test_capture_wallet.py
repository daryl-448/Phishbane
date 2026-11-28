"""capture/livecapture/wallet.py: the keys and synthetic secrets of capture protocol version 2."""

import hashlib
import random
import re
from pathlib import Path

import pytest
from livecapture.wallet import evm_address, keccak256, new_wallet, phrase, private_key_hex

ROOT = Path(__file__).resolve().parents[1]
WORDS = (ROOT / "capture" / "livecapture" / "bip39-english.txt").read_text().split()
N = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141  # secp256k1 group order, SEC 2
BASE58 = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"


def b58decode(s: str) -> bytes:
    n = 0
    for ch in s:
        n = n * 58 + BASE58.index(ch)
    body = n.to_bytes((n.bit_length() + 7) // 8, "big") if n else b""
    return bytes(len(s) - len(s.lstrip("1"))) + body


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

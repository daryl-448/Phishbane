"""The crawler's stub wallet (protocol version 2): a fresh key per capture, the script that installs it, and the
synthetic secrets the crawler types into wallet-secret fields. DESIGN.md "Crypto scams", "Crawler", is the spec."""

from __future__ import annotations

import hashlib
import json
import re
import secrets
from dataclasses import dataclass
from pathlib import Path

STUB = (Path(__file__).resolve().parent.parent / "wallet_stub.js").read_text()
PLACEHOLDER = "__WALLET_CONFIG__"
WORDS = Path(__file__).with_name("bip39-english.txt").read_text().split()
_INDEX = {w: i for i, w in enumerate(WORDS)}

# secp256k1 (SEC 2).
P = 2**256 - 2**32 - 977
N = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141
G = (
    0x79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798,
    0x483ADA7726A3C4655DA4FBFC0E1108A8FD17B448A68554199C47D08FFB10D4B8,
)
BASE58 = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
# ed25519 (RFC 8032), whose points are Solana addresses.
ED_P = 2**255 - 19
ED_D = -121665 * pow(121666, -1, ED_P) % ED_P

# Keccak-f[1600]: round constants, and rotation offsets by lane x + 5y.
_RC = (
    0x0000000000000001, 0x0000000000008082, 0x800000000000808A, 0x8000000080008000,
    0x000000000000808B, 0x0000000080000001, 0x8000000080008081, 0x8000000000008009,
    0x000000000000008A, 0x0000000000000088, 0x0000000080008009, 0x000000008000000A,
    0x000000008000808B, 0x800000000000008B, 0x8000000000008089, 0x8000000000008003,
    0x8000000000008002, 0x8000000000000080, 0x000000000000800A, 0x800000008000000A,
    0x8000000080008081, 0x8000000000008080, 0x0000000080000001, 0x8000000080008008,
)
_ROT = (0, 1, 62, 28, 27, 36, 44, 6, 55, 20, 3, 10, 43, 25, 39, 41, 45, 15, 21, 8, 18, 2, 61, 56, 14)
_MASK = (1 << 64) - 1
_RATE = 136


@dataclass(frozen=True)
class Wallet:
    key: str  # secp256k1 private key, 64 lowercase hex digits
    evm: str  # lowercase 0x address of key
    solana: str  # base58 of a random ed25519 point; nothing is ever signed with it


def new_wallet() -> Wallet:
    key = f"{secrets.randbelow(N - 1) + 1:064x}"
    return Wallet(key, evm_address(key), _base58(_ed25519_point()))


def on_curve(encoded: bytes) -> bool:
    """Whether 32 bytes encode an ed25519 point. Kits reject a Solana wallet whose address is off the curve, as
    @solana/spl-token's getAssociatedTokenAddressSync does."""
    y = int.from_bytes(encoded, "little") & ((1 << 255) - 1)
    if y >= ED_P:
        return False
    x2 = (y * y - 1) * pow(ED_D * y * y + 1, -1, ED_P) % ED_P
    if x2 == 0:
        return encoded[31] >> 7 == 0
    return pow(x2, (ED_P - 1) // 2, ED_P) == 1


def _ed25519_point() -> bytes:
    while True:
        b = secrets.token_bytes(32)
        if on_curve(b):
            return b


def stub_script(wallet: Wallet, *, fake_holdings: bool) -> str:
    config = {"key": wallet.key, "evm": wallet.evm, "solana": wallet.solana, "fake_holdings": fake_holdings}
    return STUB.replace(PLACEHOLDER, json.dumps(config))


def _rotl(v: int, n: int) -> int:
    return ((v << n) | (v >> (64 - n))) & _MASK


def _permute(s: list[int]) -> None:
    for rc in _RC:
        c = [s[x] ^ s[x + 5] ^ s[x + 10] ^ s[x + 15] ^ s[x + 20] for x in range(5)]
        for x in range(5):
            d = c[x - 1] ^ _rotl(c[(x + 1) % 5], 1)
            for y in range(0, 25, 5):
                s[y + x] ^= d
        b = [0] * 25
        for i in range(25):
            x, y = i % 5, i // 5
            b[y + 5 * ((2 * x + 3 * y) % 5)] = _rotl(s[i], _ROT[i])
        for y in range(0, 25, 5):
            for x in range(5):
                s[y + x] = b[y + x] ^ (~b[y + (x + 1) % 5] & b[y + (x + 2) % 5])
        s[0] ^= rc


def keccak256(data: bytes) -> bytes:
    """Keccak-256 as Ethereum uses it. hashlib's sha3_256 pads differently."""
    padded = bytearray(data) + bytes(_RATE - len(data) % _RATE)
    padded[len(data)] ^= 0x01
    padded[-1] ^= 0x80
    s = [0] * 25
    for off in range(0, len(padded), _RATE):
        for i in range(_RATE // 8):
            s[i] ^= int.from_bytes(padded[off + 8 * i : off + 8 * i + 8], "little")
        _permute(s)
    return b"".join(lane.to_bytes(8, "little") for lane in s[:4])


def _add(a: tuple[int, int] | None, b: tuple[int, int] | None) -> tuple[int, int] | None:
    if a is None:
        return b
    if b is None:
        return a
    if a[0] == b[0]:
        if (a[1] + b[1]) % P == 0:
            return None
        m = 3 * a[0] * a[0] * pow(2 * a[1], -1, P)
    else:
        m = (b[1] - a[1]) * pow(b[0] - a[0], -1, P)
    x = (m * m - a[0] - b[0]) % P
    return x, (m * (a[0] - x) - a[1]) % P


def evm_address(key_hex: str) -> str:
    d = int(key_hex, 16)
    if not 1 <= d < N:
        raise ValueError("not a secp256k1 private key")
    point, out = G, None
    while d:
        if d & 1:
            out = _add(out, point)
        point, d = _add(point, point), d >> 1
    x, y = out
    return "0x" + keccak256(x.to_bytes(32, "big") + y.to_bytes(32, "big"))[-20:].hex()


def _base58(data: bytes) -> str:
    n, out = int.from_bytes(data, "big"), ""
    while n:
        n, r = divmod(n, 58)
        out = BASE58[r] + out
    return "1" * (len(data) - len(data.lstrip(b"\0"))) + out


def _checksum_holds(words: list[str]) -> bool:
    bits = 0
    for w in words:
        bits = bits << 11 | _INDEX[w]
    return hashlib.sha256((bits >> 4).to_bytes(16, "big")).digest()[0] >> 4 == bits & 0xF


def phrase(rng, seen: str) -> str | None:
    """12 distinct BIP-39 words of 5 or more letters whose 4-letter prefix is absent from seen, with a failing
    checksum, so the phrase opens no wallet. A BIP-39 word is unique by its first 4 letters. A prefix is all
    letters, so the letter runs of seen hold every prefix it contains."""
    grams = {run[i : i + 4] for run in set(re.findall(r"[a-z]{4,}", seen.lower())) for i in range(len(run) - 3)}
    pool = [w for w in WORDS if len(w) >= 5 and w[:4] not in grams]
    if len(pool) < 12:
        return None
    while True:
        words = rng.sample(pool, 12)
        if not _checksum_holds(words):
            return " ".join(words)


def private_key_hex(rng, seen: str) -> str:
    """64 random hex digits whose first 6 are absent from seen: a key that holds nothing."""
    seen = seen.lower()
    while True:
        key = f"{rng.getrandbits(256):064x}"
        if key[:6] not in seen:
            return key

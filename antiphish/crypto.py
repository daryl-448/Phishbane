"""The frozen crypto rule: C1's crypto slices of PhreshPhish, and later C2's `crypto` column (docs/PLAN.md, C1).

`is_crypto` says whether a page is about crypto, from the label, target, title and text of its StaticView row.
`asks_for` says what a crypto phish asks the user for, from the saved HTML that static_view parses. The HTML is
parsed, never executed or followed. The rule was frozen before any test score was read, so a change to it after C1
needs a new gate in docs/PLAN.md.
"""

import re
from typing import Literal

from selectolax.lexbor import LexborHTMLParser

CRYPTO_TARGETS = frozenset(
    """
    aerodrome_finance agorainvest arbitrum arcadiafinance arculus_wallet asterdex atomicwallet beefy_finance binance
    bitbank bitbuy bitcoin bitget bitgo bitmart bitpanda bitpay bitpie bitso bitstamp bitvavo blockchain blockfi
    btc_bull_token btc_markets bybit chainlink chivo_wallet coinbase coinberry coinex coinhouse coinledger coinsmart
    coinspot coinsquare coinstats cointree cow_swap crypto crypto_drainer crypto_general cryptocom cryptocurrency_scam
    daedalus_wallet debridge deribit eigen_layer electrumbitcoinwallet ethenafi ethereum etherfi exodus
    fake_crypto_investmet_website fake_crypto_phishing_website fake_investment_platform fraud_investment_platform
    fraudulent_trading_platforms gateio gemini genericcryptophish harambetokenai hop_exchange imtoken itrustcapital
    jupiter_swap keplr kraken kucoin layer3 layerzeronetwork ledger lidofi lobstr_wallet luno metamask multichain
    myetherwallet ndax netcoins nibiru_chain notcoin okex open_sea origin_protocol pancakeswap pepe_unchained phantom
    pi_network playdogeio remix_project renzo_protocol rewallet ripio safepal sebc_sakura_exchange_bitcoin solana
    solaxy_token staking_rewards stonfi sunswap sushiswap swell_network synapsenetwork tangem tether the_dogeverse
    theta_wallet token_pocket ton_cryptocurrency_foundation tonkeeper toobit torus_labs trezor trust_wallet trustwallet
    umami_wallet uniswap uphold vechain walletconnect wero_wallet zksync
    """.split()
)

TERMS = {
    name: re.compile(pattern, re.I)
    for name, pattern in {
        "seed phrase": r"seed phrase",
        "recovery phrase": r"recovery phrase",
        "secret phrase": r"secret phrase",
        "mnemonic": r"mnemonic",
        "private key": r"private key",
        "connect wallet": r"connect wallet",
        "wallet connect": r"wallet connect",
        "walletconnect": r"walletconnect",
        "metamask": r"metamask",
        "trezor": r"trezor",
        "ledger live": r"ledger live",
        "usdt": r"\busdt\b",
        "airdrop": r"airdrop",
        "claim tokens": r"claim (?:your )?(?:tokens?|rewards?)",
        "bitcoin": r"bitcoin",
        "ethereum": r"ethereum",
        "crypto": r"crypto",
        "blockchain": r"blockchain",
        "web3": r"\bweb3\b",
        "defi": r"\bdefi\b",
        "nft": r"\bnfts?\b",
        "btc": r"\bbtc\b",
        "usdc": r"\busdc\b",
        "binance": r"binance",
        "coinbase": r"coinbase",
        "solana": r"solana",
        "stablecoin": r"stablecoin",
        "token swap": r"\btoken swap",
    }.items()
}

WALLET_SECRET = re.compile(r"seed phrase|recovery phrase|secret phrase|mnemonic|private key", re.I)

Ask = Literal["wallet_secret", "password", "neither"]

# As in views.static_view: Lexbor is quadratic in the <option>s of one <select>, so they are renamed before the parse.
_OPTION = re.compile(r"<(/?)(option)\b", re.IGNORECASE)
_FIELD_ATTRS = ("placeholder", "name", "id", "aria-label")


def target_key(target: str | None) -> str:
    return (target or "").strip().lower().replace(" ", "_")


def crypto_terms(s: str) -> frozenset[str]:
    return frozenset(name for name, pattern in TERMS.items() if pattern.search(s))


def is_crypto(y: int, target: str | None, title: str | None, text: str | None) -> bool:
    if y == 1 and target_key(target) in CRYPTO_TARGETS:
        return True
    return len(crypto_terms(f"{title or ''} {text or ''}")) >= 2


def parse_html(html: str) -> LexborHTMLParser:
    """Parse saved HTML, never executing or following it, with each <option> renamed as views.static_view does."""
    return LexborHTMLParser(_OPTION.sub(r"<\1x-\2", html))


def asks_for(html: str) -> Ask:
    """wallet_secret when the visible page names one, else password when the HTML has a password input, else neither.

    The visible page is the title, the text outside script, style, noscript and template, the placeholder, name, id
    and aria-label of each input and textarea, and the text of each label, with whitespace collapsed. Wallet libraries
    such as ethers.js hold "mnemonic" in their code, so script text does not count. The password check counts every
    input, as n_password_inputs in views.static_view does, so one inside noscript counts too. wallet_secret wins over
    password because a private-key field is often type=password.
    """
    tree = parse_html(html)
    has_password = any((i.attributes.get("type") or "").strip().lower() == "password" for i in tree.css("input"))
    tree.strip_tags(["script", "style", "noscript", "template"])
    title, body = tree.css_first("title"), tree.body or tree.root
    view = [title.text() if title else "", body.text(separator=" ") if body else ""]
    view += [node.attributes.get(a) or "" for node in tree.css("input, textarea") for a in _FIELD_ATTRS]
    view += [label.text(separator=" ") for label in tree.css("label")]
    if WALLET_SECRET.search(" ".join(" ".join(view).split())):
        return "wallet_secret"
    return "password" if has_password else "neither"

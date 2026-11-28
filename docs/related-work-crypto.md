# Related work for crypto scams

This doc lists the research and data behind the crypto scam design in [DESIGN.md](DESIGN.md). It covers fake investment and pig-butchering platforms, wallet drainers, and seed-phrase stealers. For each source it asks three questions. Can we train or test on its pages? Can it feed the crawler fresh scam URLs? Can it tell us which crypto services are legitimate?

## How to read the labels

The labels follow [related-work.md](related-work.md).

- `[S]` means read from the source: the paper, the venue page, the authors' repository, the dataset card, the spec, or the regulator's page. The source is linked in the row or listed in [Sources](#sources).
- `[I]` means inferred. I reasoned it from sources, but no source states it.

Two research passes read the sources on 2026-11-25. They opened no scam or phishing URL. A list size that comes from a file size, not a count, is marked `[I]` and shows the arithmetic. When a source could not be checked, the text says so.

Three research threads of 2026-11-24 proposed most of these sources. [Corrections](#corrections-to-the-2026-11-24-threads) lists what they got wrong.

## What our own data holds

These counts read labels and text only, never model scores. `prototypes/crypto-research/crypto_counts.py` and `capture_counts.py` reproduce them. The `prototypes/` folder is not committed.

- **PhreshPhish test.** 12,493 of 76,800 test phish (16.3%) have a crypto-brand target. The largest are Trezor (4,405), Ledger (3,313), Uphold (611), MetaMask (446), and Coinbase (404). Another 16 are `fake_investment_platform`. Robinhood (3,160) is a broker and is not counted.
- **PhreshPhish benchmark lists.** `scripts/evaluate.py` scores `benchmark/phish.txt` and `benchmark/benign.txt`, not the whole test split. On those 28,476 phish, 5,065 have a crypto-brand target. The benchmark dropped most near-duplicates, so Trezor falls from 4,405 to 1,698 and Ledger from 3,313 to 1,455. 255 of the 90,262 benchmark benign pages hold 2 or more crypto terms.
- **PhreshPhish train.** Only 87 train phish have a crypto-brand target, and 3 more name a fraudulent investment platform. Train labels 61% of its phish `other`, so the crypto brands hide there.
- **Crypto words nearly give away the label.** A page counts when its title and text hold 2 or more distinct crypto terms, such as "seed phrase", "connect wallet", "airdrop", or "bitcoin". In train that holds for 4,081 of 39,334 phish (10.4%) and 97 of 48,527 benign pages (0.2%). In test it holds for 10,438 of 76,800 phish and 259 of 91,260 benign pages. PhreshPhish has almost no legitimate crypto pages.
- **The crypto slice is mostly wallet-secret lures.** Of the 12,493 crypto-brand test phish, 55% name a recovery phrase, a mnemonic, or a private key in their text, 5% have a password input, and 83% have no input in the saved HTML. Over 80% of the Trezor and Ledger pages name a recovery phrase.
- **U4 day one.** The local pull of 2026-11-21 holds 1,161 loaded phish captures. 54 have 2 or more crypto terms, and 52 of those came from phishunt. 25 phishunt pages name a recovery phrase, a seed phrase, a mnemonic, or a private key. Only 2 pages requested a wallet library such as WalletConnect, wagmi, or ethers. None of the 76 loaded benign captures has 2 crypto terms. The pull has no CERT Polska captures.

## Fake investment and pig-butchering platforms

| Paper | Venue | What it covers | Data released | Verdict for us |
| --- | --- | --- | --- | --- |
| Crimson, "The Poorest Man in Babylon: A Longitudinal Study of Cryptocurrency Investment Scams" (Muzammil, Pitumpe, Li, Rahmati, Nikiforakis) | WWW 2025 `[S]` | 43,572 fake investment sites on 38,365 registered domains, found in the first 8 months of 2024 `[S]` | [pragseclab/Crimson](https://github.com/pragseclab/Crimson) `data/data.json`, GPL-3.0 `[S]`. Counted on 2026-11-25: 43,572 records with `url`, hosting fields (`isp`, `query`, `countryCode`, `region`), `ioc` (29,211 filled), and `eth` (508) and `btc` (989) addresses. There are no dates and no page content. | URLs too old to crawl. Only 47% of the sites were still live at the end of the study. `[S]` Its pipeline is a recipe for our own certificate-log feed. `[I]` |
| ScamFerret, "Detecting Scam Websites Autonomously with Large Language Models" (Nakano, Koide, Chiba) | DIMVA 2025, LNCS pages 3 to 25. arXiv 2502.10110 is the same paper. `[S]` | Shopping, tech-support, crypto, and investment scams `[S]` | [ScamFerret/artifact](https://github.com/ScamFerret/artifact), GPL-3.0 `[S]`. Per category it holds URL lists and gzipped top-page HTML. Only the eval set has screenshots, 20 per type. The eval set has 200 scam and 200 legitimate sites each for crypto and for investment. The train set has 200 and 200 per English category. The eval set's scam sites were collected from 1 to 7 April 2024. The paper gives no date for the train set and says only that its sites are not in the eval set. `[S]` | A C2 test set. The eval set's legitimate crypto and investment sites come from Curlie and Trustpilot, so they match the scam pages' topic. No other source found has that. `[S]` The paper does not name the train set's sources, and its folders sort those sites by the same topics. C2 hand-labeled all 200 train legitimate crypto sites and found 24 scams with deposit plans and 7 dead pages, so the topic match comes with label noise. |
| ScamWeb, "A Multimodal Benchmark for Grounded Understanding of Cyber-enabled Fraud Webpages" (Wang et al.) | The dataset card says "Anonymous AAAI 2027 submission", so it is not yet accepted `[S]` | 3,416 scam and 2,242 benign pages over 25 scam subtypes. 793 are cryptocurrency investment scams, 330 online investment scams, and 21 romance scams. `[S]` | [kirco567/ScamWeb-Dataset](https://huggingface.co/datasets/kirco567/ScamWeb-Dataset), not gated. Each page has a screenshot, MHTML, and boxes over the deceptive regions, labeled by two experts and a tie-breaker. The project page withholds 176 untrusted archives from model input and keeps all 5,658 records in the evaluation. The annotations are CC BY 4.0, and the page content keeps its owners' rights. Candidate URLs were collected from 2025-11-30 to 2026-02-26. Of the 10,041 pages captured before verification, 4,693 came from the Wayback Machine. How many of the benchmark's pages came from there is not stated. `[S]` | The largest investment test set for C2. Its benign pages come from LegitPhish and mostly do not match the topic. `[S]` C1's rule marks 64 of them as crypto, mostly crypto businesses such as Aave and Ledger. The `scam_type` column has 28 strings for 25 subtypes, so normalize it first. `[S]` C2 found that its MHTML snapshots hold almost no `<script>` elements, and that 71.7% of the scam pages C2 imported and 24.7% of the benign pages came from the Wayback Machine. Those scam captures are old. In C2's development part, 526 of the 788 kept scam pages are Wayback captures, with a median date of 2022-11-27. |
| "Hello, is this Anna?": Unpacking the Lifecycle of Pig-Butchering Scams (Oak, Shafiq) | USENIX SOUPS 2025 `[S]` | Interviews with 26 victims `[S]` | None `[S]` | No data. Its facts about the platforms are below. |
| "An Explorative Study of Pig Butchering Scams" (Acharya, Holz) | arXiv 2412.15423. No venue found. `[S]` | 238 scam URLs from Chainabuse and the California tracker. VirusTotal flagged 66, and 7 were live. `[S]` | URLs by request `[S]` | Not usable. |
| "A Sinister Fattening: Dissecting the Tales of Pig Butchering and other Cryptocurrency Scams" (Ordekian, Papasavva, Mariconti, Vasek) | APWG eCrime 2024 `[S]` | 133 complaint narratives from the California tracker, with 143 incidents. 124 incidents involve a fake trading platform. `[S]` | None `[S]` | Not usable. It shows that the tracker records each scam's website. `[S]` |

**Scam platforms reuse templates.** Crimson grouped 17,285 homepage screenshots into 4,335 clusters of near-identical images. The largest cluster has 347 pages. 88% of sites share an IP address, a design, an indicator, or a JavaScript library set with another site. 35% embed TradingView widgets, and 8% run fake-notification scripts. `[S]` So a random split leaks kits across train and test. `[I]`

**Blocklists barely cover these sites.** VirusTotal knew 20% of Crimson's sites, MetaMask 2%, and Google Safe Browsing 1%. `[S]`

**Small local models judge these pages poorly without training.** On 300 balanced, hand-labeled pages that had all passed Crimson's keyword filter, GPT-4 was right on 90%, Llama3 70B on 87%, Mistral 7B on 67%, and Llama2 13B on 54%. `[S]` That matches U2's finding that a small verifier reads the topic and not the role. `[I]`

**The harm sits behind an account.** Every interviewed victim made an account on a fake platform. The platforms showed real-time prices, and some had help articles or a support chat. 21 of 26 victims had their accounts blocked, and 16 of 26 were asked for withdrawal fees or taxes. All 23 named platforms were offline by the time of the study. `[S]` Crimson automated sign-up to reach the deposit pages. `[S]` Our crawler never submits a form, so it sees the landing and sign-up pages only. `[I]`

**Victims often use a phone.** Sophos found that iPhone victims came mostly through web clips, that fake apps spread through TestFlight, and that Android apps were wrapped web apps. One template served many brands, with only the icon, the URL, and the brand name changed. `[S]` So a URL crawl reaches the same web front end. `[I]` A desktop browser extension does not protect a victim who uses the phone app. `[I]`

**Some investment funnels cloak.** Infoblox reports that the Keitaro traffic system filters visitors by country, network, user agent, and referrer, and shows scanners a benign page. `[S]` A crawl from a datacenter IP will likely see that benign page. `[I]`

**No peer-reviewed measurement of pig-butchering front ends or white-label trading kits from 2024 to 2026 was found.** `[S]`

## Wallet drainers and seed-phrase stealers

| Paper | Venue | What it covers | Data released | Verdict for us |
| --- | --- | --- | --- | --- |
| TxPhishScope (He et al.) | ACM CCS 2023 `[S]` | Sites that get a victim to sign an approval, a permit, a transfer, or an NFT order `[S]` | [blocksecteam/TxPhishScope](https://github.com/blocksecteam/TxPhishScope) holds 26,333 site URLs from 2022-11-25 to 2023-07-31. Screenshots and site files sat on an external OneDrive link. The repo has no license file. `[S]` On 2026-11-27 the link still opened, but SharePoint reported the shared folder with 0 items, last modified on 2026-08-11. | A test set of URLs that are too old to crawl live. C2 could not retrieve its pages, and they are most likely no longer shared. `[I]` |
| PTXPhish, "Dissecting Payload-based Transaction Phishing on Ethereum" (Chen et al.) | NDSS 2025 `[S]` | Approval, permit, NFT-order, and address-poisoning transactions `[S]` | [HypoopyH/PTXPhish](https://github.com/HypoopyH/PTXPhish) holds 5,000 phishing and 13,557 benign transactions in xlsx files, with no license `[S]` | On-chain only. It tells the hook which signing calls matter. `[I]` |
| "Unmasking the Shadow Economy: A Deep Dive into Drainer-as-a-Service Phishing on Ethereum" (He et al.) | ACM IMC 2025 `[S]` | Drainer-as-a-service operators and their affiliates `[S]` | [blocksecteam/DaaS_dataset](https://github.com/blocksecteam/DaaS_dataset) holds operator and affiliate addresses and profit-sharing transactions only. The paper's 867 drainer-kit file fingerprints and 32,819 drainer sites are not released. `[S]` | Not page data. The unreleased fingerprints and sites are the most useful drainer page data found. `[I]` |
| CtPhishCapture, "Uncovering Credential-Theft-Based Phishing Scams Targeting Cryptocurrency Wallets" (Jiang et al.) | NDSS 2026 `[S]` | 5,138 sites and 10,612 apps that steal recovery phrases and private keys, from 2024-06-23 to 2024-12-15. The sites mimic 28 wallet brands. `[S]` | None. The paper has no availability statement, and the NDSS page lists no artifact. `[S]` | Design reference only (below). |
| "Double and Nothing: Understanding and Detecting Cryptocurrency Giveaway Scams" (Li, Yepuri, Nikiforakis) | NDSS 2023 `[S]` | "Send 1, get 2" giveaway pages, found through certificate logs `[S]` | A CSV of 10,079 pages on 3,863 domains from 2022-01-01 to 2022-07-01, with the scam wallet addresses, at [double-and-nothing.github.io](https://double-and-nothing.github.io/). The HTML and screenshots were not released. The repo is MIT. `[S]` | URLs only, and too old to crawl. Giveaway pages belong to the `investment` class in the design. `[I]` |
| "Is Your Wallet Snitching On You?" (Ferreira Torres, Willi, Shinde) | USENIX Security 2023 `[S]` | Wallet-address leaks to third parties, not phishing `[S]` | Not checked | Not data. It describes the only crawler-side wallet simulator found (below). |

**What TxPhishScope's crawler needed.** All of this is `[S]`, from sections 4.2 to 4.4 of the CCS paper.

- Candidates came from certificate-transparency logs. A domain score added points for Let's Encrypt, Punycode, Web3 keywords, and similarity to 243,722 project names.
- The crawler drove Puppeteer with a real MetaMask extension, not a stub. Phase one clicked buttons whose text contains "connect". Phase two clicked "mint" or "claim". It intercepted every MetaMask signing method.
- Kits blocked known crawler IPs, so the crawler rotated 55 proxies every 3 minutes.
- Kits ignored an address they had seen, and looked up its holdings through Moralis, Alchemy, or OpenSea before building the payload. So the crawler rotated a pool of funded accounts.
- The drain request appeared only after the crawler signed harmless `personal_sign` messages such as "Hello".
- Its benign set was 6,437 official dapp sites from CoinMarketCap, DappRadar, and CoinGecko. That set is not in the repo.

**The only crawler stub found does not answer calls.** Wallet Snitching injects `window.ethereum` with `isMetaMask`, `window.solana` with `isPhantom`, and a few other wallet objects before page scripts run. It detects access with Chrome DevTools breakpoints, which pages cannot see. It "does not simulate a full-fledged wallet". `[S]` No source measured whether drainer kits stay dormant when no wallet answers. `[S]`

**Seed-phrase stealers need no wallet.** CtPhishCapture's victims hand over a recovery phrase or a private key. Most of its sites offer a download of a fake wallet app, and the victim types the phrase into the app. `[S]` So the page's sensitive action is often the download, not a keystroke. `[I]` The most mimicked wallets are TokenPocket (2,557 sites), MetaMask (1,024), imToken (454), Trust Wallet (336), and Phantom (232). `[S]` 92.1% of the sites use typosquatting, black-hat SEO, or redirection. Over 90% of the abused URLs sit on high-reputation hosts such as google.com and github.io. `[S]` 22.1% cloak by user agent. They send desktop visitors to the real app store and mobile visitors to the phishing download. `[S]` So a registered-domain feature says little on these pages, and the U4 crawler's desktop user agent misses the mobile-only ones. `[I]`

**No peer-reviewed work detects drainer kits from page JavaScript or from wallet-provider calls.** Kit fingerprints appear only in the unreleased drainer-as-a-service data. No Zenodo, Kaggle, or Hugging Face dataset made of Web3 phishing HTML or screenshots was found. `[S]` PhreshPhish holds such pages without a class. Measured on 2026-11-25 from saved text, 7,022 of its 76,800 test phish name a wallet secret and 670 name connecting a wallet. Whether any are drainers is unchecked (C1 in [PLAN.md](PLAN.md)).

## Page datasets we can import

These are the only public sources of crypto scam page content found. C2 in [PLAN.md](PLAN.md) imports them.

| Dataset | Scam pages | Legitimate pages | Format | License | Use |
| --- | --- | --- | --- | --- | --- |
| ScamFerret, crypto | 200 eval, 200 train | 200 eval, 200 train, same topic | Top-page HTML. 20 eval screenshots per type, none for train. | GPL-3.0 | Test and train |
| ScamFerret, investment | 200 eval, 200 train | 200 eval, 200 train, same topic | Top-page HTML. 20 eval screenshots per type, none for train. | GPL-3.0 | Test and train |
| ScamWeb, crypto investment | 793 | Shared benign set of 2,242, mostly other topics, with 64 pages on crypto by C1's rule | MHTML and screenshot, with 176 archives in the whole set marked untrusted | Annotations CC BY 4.0 | Test |
| ScamWeb, online investment | 330 | Same | Same | Same | Test |
| ScamWeb, romance | 21 | Same | Same | Same | Too small to slice |
| TxPhishScope | Up to 26,333 | None | None now. The OneDrive folder was empty on 2026-11-27. | No license | Ask the authors |
| PhreshPhish, crypto slice | 5,065 benchmark phish with a crypto-brand target | 255 benchmark benign pages with crypto terms | HTML | As U0 | C1 |

No public HTML of drainer pages was found. TxPhishScope's OneDrive folder was empty when C2 checked it on 2026-11-27. So the `drainer` class depends on our own captures (C5). `[I]`

## Live lists for the crawler

| List | What it holds | Size | Freshness | License or terms | Verdict |
| --- | --- | --- | --- | --- | --- |
| [MetaMask eth-phishing-detect](https://github.com/MetaMask/eth-phishing-detect) | Web3 phishing domains in `src/config.json` `[S]` | 120,870 domains in `blacklist`, counted on 2026-11-25 | Dozens of commits per hour on 2026-11-25 `[S]`. From 2026-11-18 to 2026-11-25 it added about 490 domains a day and dropped about 590. | "DON'T BE A DICK PUBLIC LICENSE" v1.2 `[S]` | Live feed. Diff the repo, and take the commit time as the first sighting. `[I]` |
| [SEAL blocklists](https://github.com/security-alliance/blocklists) | Domains, plus `url.txt` with full URLs, mostly wallet-brand pages on sites.google.com `[S]` | 118,527 domains and 1,762 URLs, counted on 2026-11-25 | Many commits a day since 2025-07-11 `[S]` | No license. The README calls it a read-only mirror. `[S]` | Live feed. `url.txt` is the best source of seed-phrase stealer URLs on shared hosts. Ask SEAL before redistributing. `[I]` |
| [PhishDestroy destroylist](https://github.com/phishdestroy/destroylist) | Phishing and scam domains, crypto-heavy `[S]` | 233,707 primary entries `[S]` | Primary list real-time. A content-verified list every 12 hours. A `hotlist.json` of the last 2 days. `[S]` | MIT `[S]` | Live feed. Its content-verified subset has the better labels. It covers more than crypto. `[I]` |
| [ScamSniffer scam-database](https://github.com/scamsniffer/scam-database) | Web3 phishing domains, with a daily archive since 2022-05-31 `[S]` | 363,150 domains, counted on 2026-11-25 | Published with a 7-day delay. The real-time list is by request. `[S]` | GPL-3.0 `[S]` | Dated labels, not a live feed. TxPhishScope measured a mean site life of 113 hours, so most sites are gone before the public copy lists them. `[S]` |
| [Phantom blocklist](https://github.com/phantom/blocklist) | Solana and EVM scam hosts in YAML `[S]` | About 2,000 Solana and 45,000 EVM entries `[I]` | Last push 2026-11-23 `[S]` | No license `[S]` | A second feed, mostly Solana. |
| [polkadot-js/phishing](https://github.com/polkadot-js/phishing) | Polkadot scam sites and addresses `[S]` | `all.json` is 1.37 MB `[S]` | Last push 2026-09-23 `[S]` | Apache-2.0 `[S]` | Small and niche. |
| ChainPatrol | Blocked and allowed URLs and addresses, with `blockedAt` times `[S]` | 26,390 allowed `URL` assets on 2026-11-28 `[S]` | About 120 to 200 `URL` and 220 to 260 `PAGE` assets blocked a day, 2026-11-27 and 2026-11-28 `[S]` | No published terms. API key by email. `[S]` | C5 feed `chainpatrol`. The allowed list mixes generic sites with crypto ones, so it is no benign population (C5 in [PLAN.md](PLAN.md)). `[I]` |
| Chainabuse | Victim reports by address or domain `[S]` | Not measured | Report-driven | Proprietary. The standard key allows 10 calls a month. `[S]` | Lookups only. |
| CryptoScamDB | Historic scam URLs `[S]` | Not measured | Last push 2023-04-29 `[S]` | MIT `[S]` | Dead. Historic test URLs only. |
| [Forta labelled-datasets](https://github.com/forta-network/labelled-datasets) | Malicious Ethereum addresses `[S]` | 3 CSV files `[S]` | Last commit 2023-01-26 `[S]` | MIT `[S]` | Addresses only, no URLs. Not usable. |
| GASO blocklist, through [a third-party mirror](https://github.com/elliotwutingfeng/GlobalAntiScamOrg-blocklist) | Domains and URLs from the Global Anti-Scam Org's case records, many of them fake exchanges `[S]` | 11,221 lines, counted on 2026-11-25 | The scraper runs daily, but the URL list last changed on 2026-03-09. It added 19 URLs in the 77 days before that, and none since. Checked on 2026-11-25 from the file's commit history. | The mirror is BSD-3. GASO states no terms for its data. `[S]` | Not a live feed. Historic pig-butchering and fake-exchange URLs only. No checked live list of pig-butchering platforms remains. `[I]` |
| [Infoblox threat-intelligence](https://github.com/infobloxopen/threat-intelligence) | Indicator CSVs per report, with investment-scam drops: Savvy Seahorse (375 domains, 2024), a 2026 campaign of over 23,000 domains, Keitaro-routed AI-trading scams (about 1,500 rows, 2026), and a pig-butchering drop (2025) `[S]` | Per drop | One drop per report `[S]` | CC BY 4.0 `[S]` | Seeds for a crawl. Mind the Keitaro cloaking above. |
| ESMA interim MiCA register, [`NCASP.csv`](https://www.esma.europa.eu/sites/default/files/2024-12/NCASP.csv) | Crypto-asset service providers that EU authorities found non-compliant, each with a website `[S]` | 217 rows. Italy's CONSOB filed 180. `[S]` | Weekly `[S]` | Reuse terms not checked | A small feed. An unlicensed firm is not always a scam. `[I]` |
| Washington DFI and California DFPI scam trackers | Consumer complaints with the scam's website and type, such as pig butchering or a fraudulent trading platform `[S]` | 133 California entries in January 2024 `[S]`. Current sizes not checked. | Ongoing | Both sites refused the fetcher, so export options and terms are unverified. | A feed candidate if the terms allow scraping. |
| UK FCA Warning List, through [OpenSanctions](https://www.opensanctions.org/datasets/gb_fca_notices/) | Unauthorised and clone firms `[S]` | 18,422 entities `[S]` | Daily `[S]` | OpenSanctions is CC BY-NC 4.0 `[S]` | Mostly investment fraud outside crypto. Whether entries carry a website was not checked. |
| Sophos [IoCs](https://github.com/sophoslabs/IoCs) | CryptoRom fake apps and sites `[S]` | 588 domains, February to March 2023 `[S]` | One-off | No license `[S]` | Historic test domains only. |

Four more sources are not usable as feeds. The CFTC RED list has 284 company names and no websites. IOSCO I-SCAN is an API behind signed terms. The FBI's Funnull alert lists CNAMEs, not scam domains. Chainabuse's free tier is too small. `[S]`

The "allow" lists in these repos are not lists of legitimate dapps. MetaMask's `whitelist` holds 59 exceptions to its fuzzy matcher. Phantom's and Polkadot's hold hosting parents such as `github.io` and `pages.dev`. `[S]` Those hosting parents are a ready list of free hosts that scams abuse. `[I]`

## Legitimate crypto services

| Source | What it gives | Terms | Verdict |
| --- | --- | --- | --- |
| [DefiLlama `/protocols`](https://api.llama.fi/protocols) | A `url`, a category, and chains per DeFi protocol `[S]`. Counted on 2026-11-25: 9,110 protocols, 5,156 with a non-blank `url`, on 3,935 distinct hosts. Decentralized exchanges are the largest category, at 1,016. | Personal, non-commercial use. No republishing "in any form without permission". `[S]` | The best seed for a crawl of legitimate dapp front ends. Do not redistribute the list. `[I]` |
| CoinGecko `/coins/{id}` | `links.homepage` per coin `[S]` | Attribution required. No redistribution. `[S]` | Token-project homepages. One call per coin is slow on the free quota. `[I]` |
| MetaMask `test/resources/` | `coinmarketcap.txt` with about 800 project domains, `dapps.txt` with 76 `[S]` | The repo's license `[S]` | The list MetaMask tests its own false positives against. Small, but free of terms trouble. `[I]` |
| Reown (WalletConnect) explorer | Listings of wallets and dapps `[S]` | Each call needs a free project id. `[S]` | Official wallet sites, which the brand table needs for seed-phrase stealers. `[I]` |
| ESMA interim MiCA register, [`CASPS.csv`](https://www.esma.europa.eu/sites/default/files/2024-12/CASPS.csv) | Authorised crypto-asset service providers, with `ae_website` and `ae_website_platform` columns, including Bitpanda, Bybit EU, eToro, and many German banks `[S]`. Counted on 2026-11-25: 409 rows on 401 hosts, and 291 hosts once names with bank, Sparkasse, Volksbank, or Raiffeisen are dropped. | Not checked | The licensed platforms in the EU. Drop the banks. `[I]` |
| CoinGecko `/exchanges` | 924 exchanges, 922 of them with a `url`, on 612 distinct hosts, each with a trust score. Counted on 2026-11-25. The 1,524 entries of `/exchanges/list` carry only an id and a name. | Attribution required. Storing the data is discouraged, the cache must refresh every 24 hours, and deriving data from it is not allowed. `[S]` | A seed list for crawling real exchanges. The terms make keeping the list a risk. `[I]` |
| ScamFerret legitimate sites | 400 crypto and 400 investment sites over the eval and train sets. The eval set's come from Curlie and Trustpilot, and the paper does not name the train set's sources. `[S]` | GPL-3.0 `[S]` | The only topic-matched legitimate pages with saved HTML. |
| UK FCA cryptoasset register | Registered crypto firms, through the FS Register search or its beta API `[S]` | Not checked | Not checked. |

DefiLlama's 3,935 hosts sit on 3,676 registered domains. Together with CoinGecko's 612 exchange hosts and ESMA's 291 hosts without banks, the lists name about 4,600 sites before overlap. That overlap and the share still live were not measured. `[I]`

## Wallet protocol facts

The hook in [DESIGN.md](DESIGN.md) rests on these specs.

- **EIP-1193** is Final. A provider has `request({method, params})`, which returns a promise, and the events `connect`, `disconnect`, `chainChanged`, `accountsChanged`, and `message`. Error 4001 means the user rejected the request. `window.ethereum` is a convention, not part of the spec. `[S]` [EIP-1193](https://eips.ethereum.org/EIPS/eip-1193)
- **EIP-6963** is Final. A wallet dispatches `eip6963:announceProvider` on `window`, with `{info: {uuid, name, icon, rdns}, provider}` in `detail`. A dapp dispatches `eip6963:requestProvider`, and each wallet must announce again. `[S]` [EIP-6963](https://eips.ethereum.org/EIPS/eip-6963)
- **Wallet Standard.** Wallets register through the `wallet-standard:register-wallet` and `wallet-standard:app-ready` events on `window`. Solana wallets expose features such as `solana:signTransaction`. Phantom also keeps the older `window.phantom.solana`, mirrored at `window.solana`, with `isPhantom`. `[S]`
- **Methods a drainer calls.** `eth_requestAccounts` connects. `eth_sendTransaction` sends transfers and contract calls such as `approve`. `eth_signTypedData_v4` signs EIP-2612 permits, Permit2 permits, and marketplace orders. `personal_sign` signs the warm-up messages. `wallet_switchEthereumChain`, `wallet_watchAsset`, and the batched `wallet_sendCalls` (EIP-5792) also appear. MetaMask has disabled `eth_sign` by default since February 2023. `[S]`
- **Selectors.** `approve` is `0x095ea7b3`, `transfer` is `0xa9059cbb`, `transferFrom` is `0x23b872dd`, `setApprovalForAll` is `0xa22cb465`, `increaseAllowance` is `0x39509351`, and `safeTransferFrom(address,address,uint256)` is `0x42842e0e`. EIP-2612 `permit` is `0xd505accf`. Permit2's `permit` is `0x2b67b570` for one token and `0x2a2d80d1` for a batch. `[S]` [4byte.directory](https://www.4byte.directory/). Several selectors also have junk collision entries there, so the hook matches selectors, not 4byte names. `[S]`
- **Permit2 typed data** uses the domain name `"Permit2"` and the primary types `PermitSingle`, `PermitBatch`, `PermitTransferFrom`, and `PermitBatchTransferFrom`. Its contract is `0x000000000022D473030F116dDEE9F6B43aC78BA3` on most EVM chains. `[S]`

## What wallets already check

MetaMask's [ppom-validator](https://github.com/MetaMask/ppom-validator) repository "has code to integrate Blockaid PPOM with MetaMask", for transaction validation. It was updated on 2026-11-19. `[S]` Press coverage from 2023 says that PPOM validates transactions and signature requests inside the wallet, without sending them to a server. I could not load MetaMask's own announcement, so that claim is `[I]`. A wallet check acts at the signature request. The design's page signals act earlier, from page load. `[I]`

## Corrections to the 2026-11-24 threads

Three research threads ran on 2026-11-24, on Codex, Gemini, and Fable, under the titles "Gambling and Crypto Scam Detection", "Detecting Gambling and Crypto Scam Sites", and "Research Gambling and Crypto Scam Detection". Their gambling sources were not checked, because gambling is postponed.

Corrected:

- **ScamFerret.** The threads disagreed, and both were partly right. It is one paper, at DIMVA 2025. The eval set has 1,200 scam and 1,200 legitimate sites in all, and 200 and 200 for each of crypto and investment. The gambling list is a URL list in the September 2025 extension, with no pages.
- **ScamWeb.** It is an anonymous AAAI 2027 submission, not a published 2026 paper. Its counts and formats are right.
- **Crimson's data.** The JSON holds URLs, hosting fields, indicators, and a few wallet addresses. It has no dates and no page content. The model Crimson used was GPT-4 with Llama3 70B as a fallback, at 88%.
- **"Hello, is this Anna?"** It says nothing about white-label dashboards or web-clip and APK distribution. Sophos's CryptoRom work covers distribution.
- **TxPhishScope.** The repo holds only the URL list. The screenshots and site files sit on an external OneDrive link.
- **The drainer-as-a-service study.** It is a real ACM IMC 2025 paper, not only a BlockSec blog post. Its repo holds addresses and transaction hashes, not the kit fingerprints or the sites.
- **MetaMask eth-phishing-detect.** Its license is the "DON'T BE A DICK PUBLIC LICENSE" v1.2. Its `whitelist` holds 59 fuzzy-match exceptions, so it cannot serve as a table of legitimate Web3 domains.
- **ScamSniffer.** It is not a drop-in live feed, because its public copy lags 7 days.
- **"Phishing in Wonderland".** The full title ends "Evaluating Learning-Based Ethereum Phishing Transaction Detection and Pitfalls". It is an NDSS 2026 critique of on-chain detectors with no new data.
- **PhishEye.** It is arXiv 2605.01207, an on-chain graph detector. Its CCS 2026 venue appears only in the arXiv HTML.

Not found or off-topic:

- **WPWHunter.** Not found.
- **`immu4989/lurebench`.** It exists, but it is a benchmark of AI-written fraud text with no web pages.
- **CryptoScamDB.** Unmaintained since April 2023.
- **Forta labelled-datasets.** Addresses only.

Confirmed as the threads stated:

- Crimson's venue, size, license, and small-model numbers.
- CtPhishCapture's venue, its 5,138 sites over 28 wallet brands, and that it released nothing.
- PTXPhish at NDSS 2025, and Double and Nothing at NDSS 2023.
- Savvy Seahorse as an investment-scam actor.
- PhishDestroy's MIT license and its 233,707 primary entries.

## Sources

Papers and datasets:

- Crimson: [paper](https://securitee.org/files/crimson_www2025.pdf), [repository](https://github.com/pragseclab/Crimson)
- ScamFerret: [arXiv 2502.10110](https://arxiv.org/abs/2502.10110), [DOI 10.1007/978-3-031-97620-9_1](https://doi.org/10.1007/978-3-031-97620-9_1), [artifact](https://github.com/ScamFerret/artifact)
- ScamWeb: [project page](https://kirito14it.github.io/ScamWeb/), [dataset](https://huggingface.co/datasets/kirco567/ScamWeb-Dataset), [code](https://github.com/Kirito14IT/ScamWeb)
- "Hello, is this Anna?": [USENIX SOUPS 2025](https://www.usenix.org/conference/soups2025/presentation/oak-butchering)
- "An Explorative Study of Pig Butchering Scams": [arXiv 2412.15423](https://arxiv.org/abs/2412.15423)
- "A Sinister Fattening": [PDF](https://apwg-craftcms-assets.s3.amazonaws.com/media/A-Sinister-Fattening-Dissecting-the-Tales-of-Pig-Butchering-and-other-Cryptocurrency-Scams.pdf)
- TxPhishScope: [DOI 10.1145/3576915.3623210](https://doi.org/10.1145/3576915.3623210), [repository](https://github.com/blocksecteam/TxPhishScope)
- PTXPhish: [arXiv 2409.02386](https://arxiv.org/abs/2409.02386), [repository](https://github.com/HypoopyH/PTXPhish)
- Drainer-as-a-service study: [DOI 10.1145/3730567.3764476](https://doi.org/10.1145/3730567.3764476), [repository](https://github.com/blocksecteam/DaaS_dataset)
- CtPhishCapture: [NDSS 2026 PDF](https://www.ndss-symposium.org/wp-content/uploads/2026-f2854-paper.pdf)
- Double and Nothing: [dataset page](https://double-and-nothing.github.io/)
- Wallet Snitching: [USENIX Security 2023](https://www.usenix.org/conference/usenixsecurity23/presentation/torres), [arXiv 2306.08170](https://arxiv.org/abs/2306.08170)
- "Phishing in Wonderland": DOI 10.14722/ndss.2026.240694
- PhishEye: [arXiv 2605.01207](https://arxiv.org/abs/2605.01207)

Lists, registers, and specs:

- [MetaMask eth-phishing-detect](https://github.com/MetaMask/eth-phishing-detect), [SEAL blocklists](https://github.com/security-alliance/blocklists), [PhishDestroy destroylist](https://github.com/phishdestroy/destroylist), [ScamSniffer scam-database](https://github.com/scamsniffer/scam-database), [Phantom blocklist](https://github.com/phantom/blocklist), [polkadot-js/phishing](https://github.com/polkadot-js/phishing), [Forta labelled-datasets](https://github.com/forta-network/labelled-datasets)
- [GASO blocklist mirror](https://github.com/elliotwutingfeng/GlobalAntiScamOrg-blocklist), [Infoblox threat-intelligence](https://github.com/infobloxopen/threat-intelligence), [Sophos IoCs](https://github.com/sophoslabs/IoCs)
- ESMA interim MiCA register: [`CASPS.csv`](https://www.esma.europa.eu/sites/default/files/2024-12/CASPS.csv), [`NCASP.csv`](https://www.esma.europa.eu/sites/default/files/2024-12/NCASP.csv)
- [OpenSanctions FCA notices](https://www.opensanctions.org/datasets/gb_fca_notices/), [CFTC RED list](https://www.cftc.gov/LearnAndProtect/Resources/Check/redlist.htm), [Washington DFI scam tracker](https://dfi.wa.gov/scam-tracker), [FBI Funnull alert](https://www.ic3.gov/CSA/2025/250529.pdf), [Chainabuse API](https://chainabuse.readme.io/reference/reports-1.md)
- [DefiLlama protocols API](https://api.llama.fi/protocols), [CoinGecko API terms](https://www.coingecko.com/en/api_terms)
- [EIP-1193](https://eips.ethereum.org/EIPS/eip-1193), [EIP-6963](https://eips.ethereum.org/EIPS/eip-6963), [4byte.directory](https://www.4byte.directory/), [MetaMask ppom-validator](https://github.com/MetaMask/ppom-validator)

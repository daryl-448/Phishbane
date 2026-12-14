# Design

## Research question

How much extra protection against previously unseen phishing pages does a privacy-preserving, event-driven browser extension give over conventional static detection, at a false-positive rate low enough for everyday browsing?

Day 1 does not answer this question. Day 1 builds the static baseline and the evaluation that every later stage is measured against.

## Target pipeline

The extension runs four stages in order. Each stage runs only when the stage before it is unsure, so most page loads cost one cheap model call.

1. Navigation event. The extension sees a URL and, after load, the DOM.
2. Fast local classifier (stage 1). A hashed linear model on the URL, the page text, and DOM path n-grams, with boosted trees stacked on its margin and the DOM counts. It must run in under 10 ms in the browser, so its weights and trees must export to a JSON file that JavaScript can evaluate.
3. Identity verification and live monitoring (stage 2).
   - Brand-domain check. Infer the brand the page claims to be (KnowPhish, PhishLLM, PhishAgent), then check whether the page's registered domain belongs to that brand.
   - Live monitoring. Watch DOM mutations and the page's reaction to interaction after load (PhishTrace).
4. Risk decision. Combine stage outputs into allow, warn, or block.

## What PhreshPhish can and cannot evaluate

PhreshPhish rows hold `url`, `html`, `label`, `target`, `date`, and `lang`. The HTML is one snapshot.

- Stage 1 can be evaluated fully. Its DOM path n-grams carry the page-structure signal that the first design gave to a stage-2 DOM graph model (SpecularNet). [PLAN.md](PLAN.md) U3 records why.
- The brand-domain check can be evaluated with HTML text only. `target` gives the true brand for phish rows. There are no screenshots, so logo-based brand recognition (PhishLLM, PhishAgent visual branch) needs another data source.
- Live monitoring cannot be evaluated on PhreshPhish. It needs pages crawled live, with a headless browser, from a fresh feed.

## Splits

The official split is temporal. Train dates run from 2024-07-02 to 2025-09-08. Test dates run from 2025-09-08 to 2025-12-16. The two splits share only 2025-09-08, so a model trained on train is scored on pages collected after its training data, except for that one day.

- `val` is the last 30 days of the train rows we load. Thresholds are picked on `val` only.
- Test metrics follow the PhreshPhish protocol. Each benchmark is `benchmark/benign.txt` plus one phish list. Report the mean and a 95% bootstrap confidence interval over all benchmarks at a base rate.
- The folder `benchmark-005` holds lists at a 0.05% phish base rate. The folders `benchmark-010`, `-050`, `-100`, and `-500` hold 0.1%, 0.5%, 1%, and 5%. The full benchmark, `benign.txt` plus `phish.txt`, is 24% phish.
- The threshold-free metrics are average precision and P@R=0.90, the best precision at a recall of at least 0.90. Table 4 of the PhreshPhish paper reports the same two. The thresholded metrics are TPR, FPR, and precision at the thresholds picked on `val` at FPR 1e-2 and 1e-3.
- The `unseen-brand` slice holds test phish whose `target` never appears among the loaded train phish. `target == "other"` is reported as its own slice. Train labels 61% of its phish `other`, and the benchmark labels 2.4% `other`. A brand that train labels `other` therefore counts as unseen, so the slice overstates how new its brands are.

## Data shapes

`Page` is one raw parquet row: `sha256, url, html, label, target, date, lang, lang_score`.

`StaticView` is one row of `data/features/{split}-{i:03d}.parquet`. One HTML parse produces it, so models iterate without parsing HTML again.

| Column | Type | Meaning |
| --- | --- | --- |
| `sha256` | str | Row id |
| `y` | int8 | 1 for phish, 0 for benign |
| `target` | str or null | Impersonated brand |
| `date` | date | Collection date |
| `url` | str | Page URL |
| `host`, `reg_domain` | str | URL host and registered domain. The public suffix list includes its private section, so a page on `pages.dev` gets the tenant's domain. |
| `title` | str | `<title>` text |
| `text` | str | Visible text, first 2,000 characters |
| `form_actions`, `link_domains`, `script_domains` | str | Space-joined registered domains |
| `n_forms`, `n_password_inputs`, `n_inputs`, `n_external_form_actions`, `n_links`, `n_scripts`, `n_iframes`, `html_length`, `n_meta_refresh` | int32 | DOM counts. `html_length` is in characters. |
| `external_link_fraction` | float32 | Share of `<a href>` that point to another registered domain |
| `dom_keys`, `dom_counts` | list of uint32 | The page's bag of DOM path n-grams. A key is `murmurhash3_32` of an n-gram, and its count is how often the n-gram occurs. An n-gram is a node's token, `parent>token`, or `grandparent>parent>token`, with `^` for a missing ancestor. An element's token is its tag, a comment's token is `#comment`, and each attribute is a child token `@name`. Text nodes are skipped. |

`Scores` is one file `runs/<model>/scores-{val,test}.parquet` with columns `sha256, score`. `scripts/evaluate.py` reads only `Scores` and labels. Every model, from stage 1 to the full cascade, is compared by writing a `Scores` file.

## Live capture

PhreshPhish cannot show what a page does after load, so U4 crawls live pages. The crawler and the extension inject the same main-world script, `capture/instrument.js`. That script sends each event as a JSON string in the `detail` of a `CustomEvent` named `__antiphish` on `window`. It uses the `dispatchEvent` it saved before page scripts ran. The crawler forwards these events to Python through a `console.debug` call that it saved before page scripts ran. A Playwright binding would not work, because Playwright returns each binding result through the page's global `eval`, which `instrument.js` counts. The extension's content script will listen for the same event.

### Capture protocol

The crawler treats phish and benign tasks the same way, so that its own actions are not a label signal. U4 ran protocol version 1, and its records have `schema` 1. C4 built protocol version 2 for C5, and its records have `schema` 2. The steps below are version 2. Version 1 has no stub wallet in step 1, no `wallet_secret` fields in steps 5 and 6, and no step 7.

1. Open a fresh browser context. The viewport is 1280 by 800, the locale is `en-US`, and the user agent has no `Headless`. Downloads are refused, and permission prompts are denied. The context's init script installs the stub wallet with a fresh key, then `instrument.js` (see "Crawler" under "Crypto scams").
2. Load the URL. Wait for `load` at most 15 s after `DOMContentLoaded`, and then wait 3 s more.
3. Take snapshot `loaded`, with a screenshot.
4. Move the mouse across the page, scroll down 400 px and back, and wait 1 s. If a visible credential field appeared after `loaded`, take snapshot `credential`.
5. Click the first visible credential field. `wallet_secret` fields come first, then identifier fields, then the other kinds. The top document comes before frames. If the field's path no longer matches, use its id and then its name. Wait 1 s. Take snapshot `focus`, with a screenshot.
6. Type a synthetic value of the field's kind, with 60 to 120 ms between keys. A recovery-phrase field gets 12 words, and a private-key field gets 64 hex digits. Wait 2 s. Take snapshot `typed`.
7. If step 5 clicked no field, try a wallet connection. Click the first visible button or link that names connecting a wallet, and wait 2 s. If the stub has not connected, click a visible wallet choice such as MetaMask or Phantom, and wait 2 s. Take snapshot `connect`, with a screenshot. If the stub has connected at any point, click the first visible button or link that names claiming or minting, wait 3 s, and take snapshot `claim`, with a screenshot.
8. Wait 1 s, so that the last `counts` event arrives, and close the context.

The crawler never submits a form, never clicks a submit control inside a form, an element inside one, or a label that clicks one, and never presses Enter. Before it clicks a reported field, it checks that the field's selector still names a text field, because a page that moves nodes can leave the path on a submit input. A space presses a focused button, so typing stops before a space once focus has left the text fields. Navigation stops at 30 s, and a whole capture stops at 90 s. `capture/livecapture/crawl.py` holds the exact button patterns.

A credential field is an `input` of one of five kinds. A `textarea` can be a `wallet_secret` field and no other kind. `instrument.js` holds the exact rule. A field's names are its name, id, placeholder, aria-label, and label text. In version 2 the names are split at camelCase, `_`, `-`, and `.` into lowercase words before any rule reads them, so a few fields change kind between versions. For example, `pinCode` is `otp` in version 2 and no credential field in version 1. The kinds, in order of precedence:

- `wallet_secret` (version 2): the names name a private key or a recovery phrase, or the input belongs to a recovery-phrase grid. "Live monitoring" under "Crypto scams" gives the rule.
- `password`: the type is `password`. In version 2 a text input also counts when its `autocomplete` is `current-password` or `new-password`, or when one of its names names a password with no identifier word after it, and the `otp` rule does not apply. So `loginPassword` is a password, and `password-reset-email` stays an identifier. U4's gate sample found a Telstra clone whose password box is `<input type=text name=Password>`.
- `otp`: the `autocomplete` is `one-time-code`, or the field names a one-time code or PIN.
- `card`: the `autocomplete` starts with `cc-`, or the field names a card number, CVV, or CVC.
- `identifier`: the type is `email` or `tel`, the `autocomplete` names a username, email, or phone, or the names of a text input name a user, login, email, account, or phone.

### Capture shapes

`CaptureTask` is one row of the crawler's task table, `state/tasks.sqlite` on the droplet.

| Column | Type | Meaning |
| --- | --- | --- |
| `task_id` | str | The first 16 hex characters of the SHA-256 of `url` |
| `url` | str | The URL to load |
| `label` | str | `phish` or `benign`. A phish label is the feed's claim, not a checked label. |
| `source` | str | The first source that listed the URL. Phish sources are `openphish`, `phishunt`, and `certpl`, and in version 2 also `metamask`, `seal_domain`, `seal_url`, `phishdestroy`, `esma_ncasp`, and `chainpatrol`. Benign sources are `tranco`, and in version 2 also `defillama`, `coingecko`, and `esma_casps`. A derived benign task keeps its homepage's source. Records from U4's first day can also have `urlscan` or `manual`. |
| `kind` | str | `feed` for phish. `home`, `deep`, `login`, or `notfound` for benign. |
| `listed_at` | float | Epoch ms when a poll first saw the URL, or when the crawler made the task |
| `rank` | int or null | The Tranco rank of the benign site, null for the other lists |
| `parent` | str or null | The `task_id` of the homepage that a benign task came from |
| `tranco_list` | str or null | The Tranco list of a Tranco task, `GQ9JK`, null for the other lists |
| `state` | str | `queued`, `running`, `done`, or `failed` |
| `attempts` | int | How many times the crawler claimed the task |

The table also keeps each task's `outcome`, `started_at`, `finished_at`, and `record` path. A `sightings` table keeps the first time each source listed each URL.

`Capture` is one file `captures/<YYYY-MM-DD>/<task_id>.json.gz`, dated by the UTC start time. Its screenshots sit next to it as `<task_id>-<trigger>.jpg`. The crawler writes the JSON file last and renames it into place, so a capture exists only when its JSON file does. A crash is retried once, and only the last crash writes a record. Before writing, the crawler replaces each value it typed with `[typed]`, everywhere in the record, the HTML and request URLs included. That covers the whole value, its percent-encoding, and each prefix of 6 or more characters of a value that is not all digits. A recovery phrase is scrubbed word by word instead: every occurrence of each word's prefix of 4 or more letters, in any ASCII case. Python's full case folding would also match letters such as İ and ſ to ASCII letters, which the typed value was not chosen to avoid, so the scrubber folds ASCII case only. So a page that echoes or sends the value leaves the marker in the record. In version 2 each typed value is chosen so that the text it scrubs does not occur in the record before typing, so the scrubber never rewrites HTML that the crawler saved before it typed. An identifier, password, or other value gets 20 tries at that, and the last try is typed even if its prefix occurs. "Crawler" under "Crypto scams" explains the phrase rule.

| Field | Meaning |
| --- | --- |
| `schema` | 1 for protocol version 1, 2 for version 2 |
| `task` | The `CaptureTask` columns except `state` and `attempts`, plus `sources`, every source that listed the URL before the capture |
| `crawler` | `code_version` (the git commit of the deployed code), `browser_version`, `user_agent`, and `viewport`. Version 2 adds `wallet`: the stub's `evm` and `solana` addresses and its `fake_holdings` setting, never its key. |
| `started_at`, `finished_at` | Epoch ms |
| `outcome` | `loaded`, `nav_error`, `timeout`, or `crashed` |
| `error` | The error text, or null |
| `response` | The status, URL, and selected headers of the last main-frame document response, or null |
| `navigations` | `{t, url}` for each main-frame navigation |
| `requests` | `{t, url, method, type, status}` for each request, at most 1,000 |
| `events` | Page, stub, and crawler events in arrival order |
| `snapshots` | `{t, trigger, url, html_sha256, screenshot}`, where `trigger` is `loaded`, `credential`, `focus`, `typed`, and in version 2 `connect` or `claim`, and `screenshot` is a file name or null |
| `html` | A map from `html_sha256` to the HTML, so an unchanged page is stored once |

An event is `{t, src, doc, type, ...}`. `t` is epoch ms. `src` is `page`, `stub` (version 2), or `crawler`. `doc` is a random id for each document that `instrument.js` runs in, and it is null for stub and crawler events.

| Page event | Meaning |
| --- | --- |
| `doc_start` | `instrument.js` is installed. Has `url`, `top`, and `referrer`. |
| `dom_ready`, `load`, `pagehide` | Document lifecycle |
| `credential_field` | A credential field is first present, and again when a hidden one first becomes visible. Has `path`, `kind`, `visible`, `via` (`parse` or `mutation`), and the input's `input_type` (`textarea` for a textarea), `name`, `id`, and `autocomplete`. A `wallet_secret` field also has `secret`: `key` when its names name a private key, else `phrase`. |
| `focus` | Focus enters an input, or in version 2 a textarea. Has `path`, `credential`, and `kind`. |
| `input` | An input event on a credential field. Has `path`, `kind`, and `length`, never the value. |
| `submit` | A form submits, by event or by a `submit()` call. Has `action`, `method`, and `via`. |
| `mutations` | Counts of added nodes, removed nodes, attribute changes, and added forms, inputs, iframes, and scripts, over at most 250 ms |
| `api_first` | The first call of a wrapped API in this document. Has `api` and its `category`. |
| `counts` | Cumulative calls of each wrapped API. Sent when the counts changed, at most once per second, and before each `credential_field`, `focus`, `input`, `submit`, `wallet_probe`, and `wallet_request` event. |
| `wallet_probe` | Version 2. Page code first obtains a wallet provider in this document, once per `surface`: `ethereum` (it reads `window.ethereum`), `solana` (`window.solana` or `window.phantom`), `eip6963` (it requests or receives an EIP-6963 announcement), or `wallet_standard` (it sends or receives a Wallet Standard registration event). |
| `wallet_request` | Version 2. Page code calls a wallet through a hooked provider. Has `surface`, `method`, `chain`, `selector`, `to`, `spender`, `primary_type`, `domain_name`, `unlimited`, and `n_calls`, each null when it does not apply. A connected account is `self` in `to` and `spender`. "Live monitoring" under "Crypto scams" defines the fields. |

A stub event is `stub_call`: the stub answered one wallet call. Has `url`, `top`, `method` (named as in `wallet_request`), and `answer`: `result`, `reject` (code 4001), or `unsupported` (code 4200). Listener registration is not a call. A `stub_call` with no `wallet_request` of the same `top` and `method` is a path the hook missed, and `unmatched_stub_calls` in `crawl.py` lists them.

Crawler events are `goto`, `response`, `nav`, `settled`, `mouse`, `click`, `type`, `snapshot`, and `end`. Version 2 adds `download` (`url`, `filename`, and `extension` of a download the page started, which the crawler refused) and `wallet_click` (`step` is `connect`, `wallet`, or `claim`, with the button's `text` and `frame`).

## Crypto scams (measured on captures, not in the extension)

This section extends the design to crypto scams. C1's crypto rule and benchmark slices are built, C2 built the label columns below and the import of two public crypto scam datasets, C3 picked a stage-1 model on a crypto val set, C4 built the capture code of protocol version 2, C5 captured a crypto week with it, and C6 scored an event-driven model on a held-out week of those captures. The extension does not ship any of the crypto models. [PLAN.md](PLAN.md) orders the work as units C1 to C6, and [related-work-crypto.md](related-work-crypto.md) lists the research and datasets behind it. Online gambling is postponed.

### Second research question

For crypto scams, how many more scam pages does the event-driven extension catch than static detection, before the user's first sensitive action, at the same total false-warning rate? The false-warning rate on legitimate crypto services is reported on its own.

**Answer (C6, 2026-12-14).** On a held-out capture week, at a total false-warning rate of 1e-3, the event-driven model flags 0.405 of the hand-labelled crypto scam captures before the first sensitive action. The static pick of C3 flags 0.065, and the shipped stage 1 flags 0.039. The gain over the static pick is +0.340, with a 95% interval of +0.167 to +0.480. At that threshold the event-driven model warns on 0.26% of legitimate crypto list pages, as stage 1 does, and the static pick on 0.49%. One Google Sites kit is about half of the labelled scam captures. Without it the gain is +0.263 [+0.143, +0.370], and on kits that training never saw it is +0.256 [+0.122, +0.362]. No scam capture in the gate's population reached a signing request, so the answer covers warnings at load and around the wallet connect, and not a warning between a connect and a drain. [PLAN.md](PLAN.md), C6, "Run on `test`", holds the numbers and the limits.

The first research question stays as written. U5 answers it, and nothing in this section changes U5.

### Threat classes

A page detector sees the page, not the conversation that sent the user there. So the classes follow what the page asks the user to do.

| Class | What the page asks for | First sensitive action | Claims a known brand | What the crawler can see |
| --- | --- | --- | --- | --- |
| `credential` | A password or an account identifier, on a fake exchange or wallet login | The first keystroke into a credential field | Yes | Everything, with the U4 protocol |
| `wallet_secret` | A recovery phrase or a private key, typed into the page or into a fake wallet app that the page hands out | The first keystroke into a wallet-secret field, or the start of the app download | Usually a wallet vendor | Everything, once `instrument.js` knows the field kind. For an app, only that a download started, because the crawler refuses every file. |
| `drainer` | A wallet connection, then a signature or a transaction | The first signature or transaction request sent to the wallet | Often a real project's airdrop or mint | Only with a stub wallet in the crawler |
| `investment` | An account on a trading or investment platform, then a deposit | The first keystroke into the sign-up or login form | Rarely | The landing and sign-up pages. The deposit page sits behind an account, and the crawler never creates one. |

- **Pig butchering is a subtype of `investment`.** Its fake trading platform looks like other fake platforms. What sets it apart is the weeks of chat before the first visit, and the page does not show that. So pig butchering is a slice, labeled by the source that reported the site. Many victims reach the platform through a phone web clip or app, which wraps the same web front end. A crawl reaches that front end, but a desktop extension does not protect a victim on the phone. No checked live list of these platforms exists (see [related-work-crypto.md](related-work-crypto.md)), so the slice comes from datasets and from what other feeds happen to list.
- **Fake wallet apps are a subtype of `wallet_secret`.** CtPhishCapture found that most seed-phrase sites hand out a fake wallet app, and the victim types the phrase into the app, not the page. On such a page the download is the sensitive action.
- **Giveaway and doubler pages are `investment` pages with no form.** They ask the user to send crypto to an address. No keystroke happens, so they are scored on the `loaded` snapshot alone.

### Label shape

`StaticView` keeps `y`, so every `Scores` file and every comparison in `scripts/evaluate.py` keeps working. Three columns join it.

| Column | Type | Meaning |
| --- | --- | --- |
| `threat` | str | `none`, `credential`, `wallet_secret`, `drainer`, `investment`, or `unknown`. `y` is 0 exactly when `threat` is `none`. `unknown` marks a harmful page whose class nobody checked. Every PhreshPhish phish starts as `unknown`. |
| `crypto` | bool | The page is about crypto, by one frozen rule over the target and the text (C1). Among benign pages it marks pages about crypto, crypto services and finance news alike. |
| `subtype` | str or null | The source's own tag, such as `pig_butchering`, `giveaway`, `fake_exchange`, or `fake_app`. It is used for slices only. |

A feed's or a dataset's label is a claim, as in U4. A unit that adds a source hand-checks a sample of it before any model uses it.

`scripts/evaluate.py` gains slices by `threat`, `subtype`, and `crypto`. It reports the benign FPR over all benign pages and over the `crypto` benign pages. The main metric is the share of crypto scam pages caught at a fixed total benign FPR. A crypto model that catches more scams pays for its false warnings on ordinary pages from the same FPR budget as stage 1.

### What changes in each stage

**Stage 1.** C3 settles on val whether crypto scams get their own model on the same `StaticView` or join the one stage-1 model as more positives. PhreshPhish shows the risk. In train, 4,692 of 39,334 phish pages (11.9%) contain two or more distinct terms of C1's frozen rule, against 172 of 48,527 benign pages (0.35%). The prototype's 17 terms gave 4,081 and 97, the counts that C3 still quotes. A model trained on PhreshPhish can learn that crypto words mean phish and then warn on every exchange. So legitimate crypto services must enter training as benign pages before any stage-1 FPR on crypto pages is trusted.

**Brand and role check.** The brand-domain check covers crypto brands once wallet vendors, exchanges, and DeFi projects have rows in the brand table. Their real domains come from DefiLlama, CoinGecko, ESMA's register of licensed providers, and the official wallet sites ([related-work-crypto.md](related-work-crypto.md)). The allow lists inside the phishing blocklists are fuzzy-match exceptions, not lists of legitimate sites. A fake investment platform claims no brand. It claims a role instead, such as an exchange or a broker. For such a page the check asks whether the domain is in a shipped register of licensed services. U2 found that the verifier reads the topic and not the role, so both checks are features for the event model, not overrides.

**Live monitoring.** C4 added two signals to `instrument.js`. The crawler and the extension share both.

- A `wallet_secret` field kind. A `textarea` or `input` is one when its names name a private key, or a recovery, seed, secret, or backup phrase, a mnemonic, a passphrase, a recovery or wallet seed, seed words, or 12 to 24 words. The names are split at camelCase, `_`, `-`, and `.`, so `seedPhrase` and `private_key` count. A bare "phrase", "seed", "secret", or "key" does not. A field that names a private key gets `secret` `key`, and every other `wallet_secret` field gets `phrase`.
- An input of type text or password is also a `wallet_secret` field when its group holds exactly 12, 18, or 24 text or password inputs, on a page whose title or visible text names a recovery phrase, seed phrase, secret phrase, or mnemonic. The group is the input's form, or for inputs outside a form, all such inputs of the document. The count alone fires on ordinary forms. Measured on the saved HTML of two PhreshPhish shards, 12, 18, or 24 text inputs occur on 10 of 7,503 benign pages, such as a ScotRail form, and on 9 of 6,182 phish. With password inputs counted and the phrase words required, the rule fires on 38 phish and no benign page. The rule reads the page as it is when it first sees an input, and the scan at the end of parsing reads each field again. So a grid that the parser built in parts, or phrase words further down the page, still give the kind, in a second field event for each input. A grid that grows one input at a time after load, or phrase words that appear after load, can leave the first inputs without the kind.
- `wallet_secret` takes precedence over every other kind, `password` included, because a private-key field is often `type=password`.
- A wallet provider hook. A wallet may freeze its provider object, as EIP-6963 recommends, and a Wallet Standard wallet exposes feature methods such as `solana:signTransaction`, not `request`. So `instrument.js` cannot patch providers in place. It hands the page a proxy of each provider at the point where the page obtains it. `window.ethereum`, `window.solana`, and `window.phantom` become accessors whose getters return proxies, also when a wallet or the page sets them later. A page listener for `eip6963:announceProvider` or `wallet-standard:register-wallet` receives the event itself, with a `detail` that hands out proxies, so `currentTarget` and the event's methods behave as they do without the hook. A page dispatch of `wallet-standard:app-ready` is replaced by one whose `register` proxies each wallet, so wallets that listened before `instrument.js` ran also register proxies. Each proxy calls the real provider with the real provider as `this`, so frozen providers and class instances with private fields keep working.
- The proxies record the EIP-1193 `request` and the legacy `enable`, `send`, and `sendAsync`, the method of each Wallet Standard feature except `standard:events`, which the standard names after the feature, such as `signTransaction` for `solana:signTransaction`, and the legacy Solana methods `connect`, `disconnect`, `signTransaction`, `signAllTransactions`, `signAndSendTransaction`, `signMessage`, and `request`. Each call emits one `wallet_request`, and a legacy JSON-RPC batch emits one per payload. A function the page sets on a proxy reads back as the page set it, so a page's own wrapper around `request` records each call once. A page facade that passes the same request object on to a hooked provider also records it once, through the facade. The first time page code obtains a provider on a surface, `instrument.js` emits `wallet_probe`.
- A `wallet_request` has the method and the chain. A transaction (`eth_sendTransaction` or `eth_signTransaction`) gets the 4-byte `selector` of its `data` and its `to` address. A typed-data request gets its `primary_type` and `domain_name`, such as `Permit` or `PermitSingle`. An approval also gets its `spender` and `unlimited`. `unlimited` is true when the approval grants at least 2^128 or grants everything, as `setApprovalForAll` does, and false for a smaller amount. The approvals are `approve`, `increaseAllowance`, `setApprovalForAll`, Permit2's `approve`, and the typed-data permits of EIP-2612, DAI, and Permit2. `wallet_sendCalls` gets `n_calls` and describes its first call, except that `unlimited` is true when any of its calls grants an unlimited approval. The hook learns the connected accounts from the answers to `eth_accounts`, `eth_requestAccounts`, `eth_coinbase`, and `enable`, from the `restrictReturnedAccounts` caveat in the answers to `wallet_getPermissions` and `wallet_requestPermissions`, from `selectedAddress`, which it also reads at each request for a wallet that was connected before the page asked, and from `accountsChanged` events. A wallet sends that event before it answers the request, so the hook listens on each real provider before the page can, and again after the page calls `removeAllListeners`. It reads the answers to a batch by `id`, because JSON-RPC allows them in any order. It learns the chain the same way, from `eth_chainId`, a successful `wallet_switchEthereumChain`, `chainChanged`, and the `connect` event. It writes `self` for any of them in `to` and `spender`, so a self-transfer does not leak the user's address. It knows only what its own window's provider reports, so an address that reaches the page from another frame, from its server, or in a URL stays as it is.
- In the crawler, the stub also logs each call it answers as `stub_call`. A stub call with no matching `wallet_request` is a path the hook missed, so every capture measures the hook's coverage on its main page. The crawler reads events from the main page only, so a popup's wallet calls are in no event. A `stub_call` has no document id and is matched by its top page and method, so a call that the hook missed in one frame can match a request from another frame of the same page. The design claims coverage only for the paths that C4's fixtures test. The hook misses a wallet that later redefines `window.ethereum` with `Object.defineProperty`, and it does not proxy `ethereum.providers` or `window.phantom.ethereum`. Each surface gets its own proxy, so a page that compares `window.ethereum` with the provider of the same wallet's EIP-6963 announcement finds two objects. Because the accessors always exist, `'ethereum' in window` is true on a page with no wallet, which matters for the extension (U6).

**Crawler.** A drainer kit builds its request only after a wallet connects, and TxPhishScope found three more conditions (see [related-work-crypto.md](related-work-crypto.md)). The kit looks up the address's holdings first. It ignores an address it has seen before. It sends the drain only after the wallet signs one or more harmless messages. So protocol version 2 installs a stub wallet in every context, for both classes, before page scripts run. `capture/wallet_stub.js` is the stub, and `capture/livecapture/wallet.py` makes its key.

- The stub announces itself in each way kits probe: `window.ethereum` with `isMetaMask`, an EIP-6963 announcement at install and on each `eip6963:requestProvider`, a Wallet Standard wallet named Phantom, and `window.solana` and `window.phantom.solana` with `isPhantom`. As MetaMask does, it freezes the EIP-6963 detail and its info but not the provider, because old kits set properties on `window.ethereum`, which throws on a frozen object in strict code.
- Each capture gets a fresh key that never holds funds, so no kit sees the same address twice. The crawler makes the key when it opens the capture's browser context and puts it in that context's init script, so every frame and page of the capture sees one address. Its connection lasts one document. After a navigation, and in a frame, `eth_accounts` answers `[]` until the page asks to connect again. A key made inside the page would differ in each frame and after each navigation. The stub answers account, chain, and chain-switch requests with it. A Solana connection answers a random point of the ed25519 curve as its public key, which nothing ever signs with. Kits reject an address off the curve, as `@solana/spl-token` does when it derives a token account. The key object has the `PublicKey` methods that kits call, but it is no instance of the page's `PublicKey` class, so code that passes it to that class's constructor may misread it. Its `toBuffer` gives a `Uint8Array`, not the bundle's `Buffer`.
- The stub also answers the read methods that wallet libraries call before they build a request, such as `eth_blockNumber`, `eth_estimateGas`, `eth_gasPrice`, `eth_getBalance`, `eth_getTransactionCount`, and `eth_call`. It answers them with fixed values and makes no network call. C4 measured which answers a page built on ethers 6.13.5 needs. Its unlimited `approve` reaches the stub only when `eth_blockNumber` and `eth_estimateGas` are answered. Its EIP-2612 permit needs only the account methods.
- The stub runs before `instrument.js` in the init script and keeps its own references to the page APIs it calls, so its listeners and events never enter the page's API counts.
- The stub signs `personal_sign` messages with that key. It records every transaction, typed-data, `eth_sign`, batched-call, and Solana signing request, and it rejects each one with EIP-1193 error 4001, the code a user's refusal returns. Nothing it signs can move funds, and the key holds none.
- `livecapture run --holdings fake` makes the stub report holdings, and `--holdings split` does so for the tasks that a hash of the task id puts in the holdings arm: 10 ETH, and 1,000 × 10^18 base units for every ERC-20 balance it is asked for. That is 1,000 tokens of an 18-decimal token but 10^15 USDC, whose token has 6 decimals, while the REST answers below give 1,000 USDC. The crawler then also answers the balance reads that kits send to known services with holdings: the JSON-RPC balance calls of node providers such as Alchemy, Infura, Ankr, and QuickNode, and the REST balance APIs of Moralis, OpenSea, and Covalent. It sends every other request to those hosts on. While a route is installed, Playwright answers every CORS preflight itself, on every host, so a cross-origin request that the server's preflight would refuse is sent anyway. A route turns off the browser's HTTP cache, so only this mode installs one. The mode is off by default. It is a candidate that no live kit has seen, and the C5 pilot settles whether the stub needs it.
- Step 7 of the protocol clicks the first visible button that names connecting a wallet when step 5 found no credential field, then a wallet choice if the page shows one. Once the stub has connected, by that click or by the page itself at load, it clicks the first button that names claiming or minting. It skips any control that would submit a form, also through a label. A name such as Disconnect, Reconnect, or WalletConnect alone does not name connecting. TxPhishScope used the same two phases.
- Into a `wallet_secret` field whose `secret` is `phrase` the crawler types 12 BIP-39 words of 5 or more letters whose checksum fails, so the phrase opens no wallet. BIP-39 words are common English words that also occur in page HTML. So the crawler picks words whose 4-letter prefix occurs nowhere in the record so far, nor in the text other than error messages that the crawler, the stub, and `instrument.js` can add to it later, and the scrubber replaces every prefix of 4 or more letters of each word, in any case. Without that vocabulary, words such as "focus" and "result" matched the crawler's own event names, and the scrubber rewrote them in about 13% of test runs. No two BIP-39 words share their first 4 letters, and no chosen prefix occurs before typing, so the scrubber cannot change text recorded before typing. On 271 loaded U4 captures from 2026-11-22, at least 333 of the 1,503 long words qualified on every page, and 571 did on a page of 10.9 million characters. When fewer than 12 words qualify, the crawler types nothing.
- Into a private-key field the crawler types 64 random hex digits whose first 6 occur nowhere in the record so far, a key that holds nothing. The scrubber replaces its prefixes of 6 or more digits in any ASCII case, because pages echo hex in capitals.
- The crawler records each download the page starts as a `download` event, with the file name and extension, and still refuses the file. The extension can read the same event from the browser's downloads API.

Protocol version 2 is code and fixture tests so far. Nothing deploys to the U4 droplet before 2026-12-05 08:41:29 UTC, when U5's test window ends. [PLAN.md](PLAN.md) C5 says where it runs.

**Risk decision.** The hook sits between the page and the wallet, so the extension can hold a wallet request until the risk decision returns. That is U6 work and is not planned yet. MetaMask already validates transactions at the same request with Blockaid's PPOM module ([related-work-crypto.md](related-work-crypto.md)). So the drainer gate measures what page signals add before that request. The plan does not measure our warning combined with a wallet's own check.

### Privacy boundary

Nothing new leaves the device. The extension makes no RPC call, no on-chain lookup, and no WHOIS or certificate-log query. Allowlists, registers, and lists of known drainer contracts are built offline from public sources and ship inside the extension. Live lists and certificate logs only find and label crawl targets, on the droplet.

### Splits

Crimson found that 88% of fake investment sites share a design, an IP address, an indicator, or a script set with another site. So a random split puts one kit in both train and test. Crypto units split by time where pages carry dates, as PhreshPhish does, and keep near-duplicate pages in one fold. A dataset without dates, such as ScamFerret, keeps its own split once the hosts and near-duplicates shared across it are removed. C2 set the near-duplicate rule from a hand check of 50 pairs. Two pages are near-duplicates when the cosine of their DOM path n-gram vectors is at least 0.90. C2 removes shared hosts and near-duplicates within each dataset. A unit that trains on one dataset's development part and tests on another's held-out part must also remove those shared across the datasets.

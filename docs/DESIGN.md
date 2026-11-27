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

The crawler treats phish and benign tasks the same way, so that its own actions are not a label signal.

1. Open a fresh browser context. The viewport is 1280 by 800, the locale is `en-US`, and the user agent has no `Headless`. Downloads are refused, and permission prompts are denied.
2. Load the URL. Wait for `load` at most 15 s after `DOMContentLoaded`, and then wait 3 s more.
3. Take snapshot `loaded`, with a screenshot.
4. Move the mouse across the page, scroll down 400 px and back, and wait 1 s. If a visible credential field appeared after `loaded`, take snapshot `credential`.
5. Click the first visible credential field. Identifier fields come before the other kinds, and the top document comes before frames. If the field's path no longer matches, use its id and then its name. Wait 1 s. Take snapshot `focus`, with a screenshot.
6. Type a synthetic value of the field's kind, with 60 to 120 ms between keys. Wait 2 s. Take snapshot `typed`.
7. Wait 1 s, so that the last `counts` event arrives, and close the context.

The crawler never submits a form and never presses Enter. Navigation stops at 30 s, and a whole capture stops at 90 s.

A credential field is an `input` of one of four kinds. `instrument.js` holds the exact rule.

- `password`: the type is `password`.
- `identifier`: the type is `email` or `tel`, the `autocomplete` names a username, email, or phone, or the name, id, placeholder, or label of a text input names a user, login, email, account, or phone.
- `otp`: the `autocomplete` is `one-time-code`, or the field names a one-time code or PIN.
- `card`: the `autocomplete` starts with `cc-`, or the field names a card number, CVV, or CVC.

### Capture shapes

`CaptureTask` is one row of the crawler's task table, `state/tasks.sqlite` on the droplet.

| Column | Type | Meaning |
| --- | --- | --- |
| `task_id` | str | The first 16 hex characters of the SHA-256 of `url` |
| `url` | str | The URL to load |
| `label` | str | `phish` or `benign`. A phish label is the feed's claim, not a checked label. |
| `source` | str | `openphish`, `phishunt`, `certpl`, or `tranco`: the first source that listed the URL. Records from the first day can also have `urlscan` or `manual`. |
| `kind` | str | `feed` for phish. `home`, `deep`, `login`, or `notfound` for benign. |
| `listed_at` | float | Epoch ms when a poll first saw the URL, or when the crawler made the task |
| `rank` | int or null | The Tranco rank of the benign site |
| `parent` | str or null | The `task_id` of the homepage that a benign task came from |
| `tranco_list` | str or null | The Tranco list of a benign task, `GQ9JK` |
| `state` | str | `queued`, `running`, `done`, or `failed` |
| `attempts` | int | How many times the crawler claimed the task |

The table also keeps each task's `outcome`, `started_at`, `finished_at`, and `record` path. A `sightings` table keeps the first time each source listed each URL.

`Capture` is one file `captures/<YYYY-MM-DD>/<task_id>.json.gz`, dated by the UTC start time. Its screenshots sit next to it as `<task_id>-<trigger>.jpg`. The crawler writes the JSON file last and renames it into place, so a capture exists only when its JSON file does. A crash is retried once, and only the last crash writes a record. Before writing, the crawler replaces each value it typed with `[typed]`, everywhere in the record, the HTML and request URLs included. That covers the whole value, its percent-encoding, and each prefix of 6 or more characters of a value that is not all digits. So a page that echoes or sends the value leaves the marker in the record.

| Field | Meaning |
| --- | --- |
| `schema` | 1 |
| `task` | The `CaptureTask` columns except `state` and `attempts`, plus `sources`, every source that listed the URL before the capture |
| `crawler` | `code_version` (the git commit of the deployed code), `browser_version`, `user_agent`, and `viewport` |
| `started_at`, `finished_at` | Epoch ms |
| `outcome` | `loaded`, `nav_error`, `timeout`, or `crashed` |
| `error` | The error text, or null |
| `response` | The status, URL, and selected headers of the last main-frame document response, or null |
| `navigations` | `{t, url}` for each main-frame navigation |
| `requests` | `{t, url, method, type, status}` for each request, at most 1,000 |
| `events` | Page and crawler events in arrival order |
| `snapshots` | `{t, trigger, url, html_sha256, screenshot}`, where `trigger` is `loaded`, `credential`, `focus`, or `typed`, and `screenshot` is a file name or null |
| `html` | A map from `html_sha256` to the HTML, so an unchanged page is stored once |

An event is `{t, src, doc, type, ...}`. `t` is epoch ms. `src` is `page` or `crawler`. `doc` is a random id for each document that `instrument.js` runs in, and it is null for crawler events.

| Page event | Meaning |
| --- | --- |
| `doc_start` | `instrument.js` is installed. Has `url`, `top`, and `referrer`. |
| `dom_ready`, `load`, `pagehide` | Document lifecycle |
| `credential_field` | A credential field is first present, and again when a hidden one first becomes visible. Has `path`, `kind`, `visible`, `via` (`parse` or `mutation`), and the input's `input_type`, `name`, `id`, and `autocomplete`. |
| `focus` | Focus enters an input. Has `path`, `credential`, and `kind`. |
| `input` | An input event on a credential field. Has `path`, `kind`, and `length`, never the value. |
| `submit` | A form submits, by event or by a `submit()` call. Has `action`, `method`, and `via`. |
| `mutations` | Counts of added nodes, removed nodes, attribute changes, and added forms, inputs, iframes, and scripts, over at most 250 ms |
| `api_first` | The first call of a wrapped API in this document. Has `api` and its `category`. |
| `counts` | Cumulative calls of each wrapped API. Sent when the counts changed, at most once per second, and before each `credential_field`, `focus`, `input`, and `submit` event. |

Crawler events are `goto`, `response`, `nav`, `settled`, `mouse`, `click`, `type`, `snapshot`, and `end`.

## Crypto scams (partly built)

This section extends the design to crypto scams. C1's crypto rule and benchmark slices are built, and C2 built the label columns below and the import of two public crypto scam datasets. [PLAN.md](PLAN.md) orders the work as units C1 to C6, and [related-work-crypto.md](related-work-crypto.md) lists the research and datasets behind it. Online gambling is postponed.

### Second research question

For crypto scams, how many more scam pages does the event-driven extension catch than static detection, before the user's first sensitive action, at the same total false-warning rate? The false-warning rate on legitimate crypto services is reported on its own.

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

**Live monitoring.** `instrument.js` gains two signals. The crawler and the extension share both.

- A `wallet_secret` field kind. A `textarea` or `input` is one when its name, id, placeholder, or label names a recovery phrase, seed phrase, secret phrase, mnemonic, or private key. A group of 12, 18, or 24 text or password inputs in one form also counts, but only on a page that names a recovery phrase, seed phrase, secret phrase, or mnemonic. The count alone fires on ordinary forms. Measured on the saved HTML of two PhreshPhish shards, 12, 18, or 24 text inputs occur on 10 of 7,503 benign pages, such as a ScotRail form, and on 9 of 6,182 phish. With password inputs counted and the phrase words required, the rule fires on 38 phish and no benign page. `wallet_secret` takes precedence over every other kind, `password` included, because a private-key field is often `type=password`. Today `kindOf` checks `password` first, and `isInput` accepts only `input` elements, so both change.
- A wallet provider hook. A wallet may freeze its provider object, as EIP-6963 recommends, and a Wallet Standard wallet exposes feature methods such as `solana:signTransaction`, not `request`. So `instrument.js` cannot patch providers in place. It hands the page a proxy of each provider at the point where the page obtains it: the `window.ethereum` getter, the `detail` of each `eip6963:announceProvider` event that reaches a page listener, the wallet passed through `wallet-standard:register-wallet` and `wallet-standard:app-ready`, and `window.solana`. The proxy records `request` calls, each Wallet Standard signing feature, and the legacy `window.solana` methods `connect`, `signTransaction`, `signAllTransactions`, `signAndSendTransaction`, and `signMessage`.
- Each call emits a `wallet_request` event with the method and the chain. A transaction gets the 4-byte selector of its `data` and its `to` address. A typed-data request gets its `primaryType` and `domain.name`, such as `Permit` or `PermitSingle`. Both also record whether they grant an unlimited amount. The hook learns the connected accounts from the answers to `eth_accounts` and `eth_requestAccounts`, and it replaces each of them with `self` in every field it emits, so a self-transfer does not leak the user's address. The first time the page reads a provider, `instrument.js` emits `wallet_probe`.
- In the crawler, the stub also logs each call it answers. A stub call with no matching `wallet_request` is a path the hook missed, so every capture measures the hook's coverage. The design claims coverage only for the paths that C4's fixtures test.

**Crawler.** A drainer kit builds its request only after a wallet connects, and TxPhishScope found three more conditions (see [related-work-crypto.md](related-work-crypto.md)). The kit looks up the address's holdings first. It ignores an address it has seen before. It sends the drain only after the wallet signs one or more harmless messages. So protocol version 2 installs a stub wallet in every context, for both classes, before page scripts run.

- The stub announces itself in each way kits probe: `window.ethereum` with `isMetaMask`, an EIP-6963 announcement at load and on each `eip6963:requestProvider`, a Wallet Standard registration, and `window.solana` with `isPhantom`.
- Each capture gets a fresh key that never holds funds, so no kit sees the same address twice. The crawler makes the key when it opens the capture's browser context and puts it in that context's init script, so every frame and page of the capture sees one address. A key made inside the page would differ in each frame and after each navigation. The stub answers account, chain, and chain-switch requests with it.
- The stub also answers the read methods that wallet libraries call before they build a request, such as `eth_blockNumber`, `eth_estimateGas`, `eth_gasPrice`, `eth_getBalance`, `eth_getTransactionCount`, and `eth_call`. It answers them with fixed values and makes no network call. In a prototype on a local page built with ethers v6, a stub that rejected those methods never received the page's unlimited `approve` or its permit. A stub that answered them received both.
- The stub runs before `instrument.js` in the init script and keeps its own references to the page APIs it calls, so its listeners and events never enter the page's API counts.
- The stub signs `personal_sign` messages with that key. It records every transaction, typed-data, `eth_sign`, batched-call, and Solana signing request, and it rejects each one with EIP-1193 error 4001, the code a user's refusal returns. Nothing it signs can move funds, and the key holds none.
- Whether the stub must also fake holdings is settled by the C5 pilot. The candidate fakes the responses of the balance services that kits query, such as Moralis, Alchemy, and OpenSea.
- A new step clicks the first visible button that names connecting a wallet when no credential field is visible. After a connection, it clicks the first button that names claiming or minting. TxPhishScope used the same two phases.
- Into a `wallet_secret` field the crawler types 12 words from the BIP-39 list whose checksum fails, so the phrase opens no wallet. BIP-39 words are common English words that also occur in page HTML, so C4 decides how the record scrubber removes the phrase without mangling the record. Into a private-key field it types 64 random hex digits, a key that holds nothing.
- The crawler records each download the page starts, with the file's extension, and still refuses the file. The extension can read the same event from the browser's downloads API.

Protocol version 2 changes the capture steps. It never deploys to the U4 crawler while the U4 week runs. [PLAN.md](PLAN.md) C5 says where it runs.

**Risk decision.** The hook sits between the page and the wallet, so the extension can hold a wallet request until the risk decision returns. That is U6 work and is not planned yet. MetaMask already validates transactions at the same request with Blockaid's PPOM module ([related-work-crypto.md](related-work-crypto.md)). So the drainer gate measures what page signals add before that request. The plan does not measure our warning combined with a wallet's own check.

### Privacy boundary

Nothing new leaves the device. The extension makes no RPC call, no on-chain lookup, and no WHOIS or certificate-log query. Allowlists, registers, and lists of known drainer contracts are built offline from public sources and ship inside the extension. Live lists and certificate logs only find and label crawl targets, on the droplet.

### Splits

Crimson found that 88% of fake investment sites share a design, an IP address, an indicator, or a script set with another site. So a random split puts one kit in both train and test. Crypto units split by time where pages carry dates, as PhreshPhish does, and keep near-duplicate pages in one fold. A dataset without dates, such as ScamFerret, keeps its own split once the hosts and near-duplicates shared across it are removed. C2 set the near-duplicate rule from a hand check of 50 pairs. Two pages are near-duplicates when the cosine of their DOM path n-gram vectors is at least 0.90. C2 removes shared hosts and near-duplicates within each dataset. A unit that trains on one dataset's development part and tests on another's held-out part must also remove those shared across the datasets.

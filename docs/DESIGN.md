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

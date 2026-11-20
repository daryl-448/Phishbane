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

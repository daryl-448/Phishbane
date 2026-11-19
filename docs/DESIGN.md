# Design

## Research question

How much extra protection against previously unseen phishing pages does a privacy-preserving, event-driven browser extension give over conventional static detection, at a false-positive rate low enough for everyday browsing?

Day 1 does not answer this question. Day 1 builds the static baseline and the evaluation that every later stage is measured against.

## Target pipeline

The extension runs four stages in order. Each stage runs only when the stage before it is unsure, so most page loads cost one cheap model call.

1. Navigation event. The extension sees a URL and, after load, the DOM.
2. Fast local classifier (stage 1). A linear model on URL and HTML features. It must run in under 10 ms in the browser, so its weights must export to a JSON file that JavaScript can evaluate.
3. Identity verification and live monitoring (stage 2).
   - Brand-domain check. Infer the brand the page claims to be (KnowPhish, PhishLLM, PhishAgent), then check whether the page's registered domain belongs to that brand.
   - DOM graph. A small graph representation of the page structure (SpecularNet).
   - Live monitoring. Watch DOM mutations and the page's reaction to interaction after load (PhishTrace).
4. Risk decision. Combine stage outputs into allow, warn, or block.

## What PhreshPhish can and cannot evaluate

PhreshPhish rows hold `url`, `html`, `label`, `target`, `date`, and `lang`. The HTML is one snapshot.

- Stage 1 and the DOM graph can be evaluated fully.
- The brand-domain check can be evaluated with HTML text only. `target` gives the true brand for phish rows. There are no screenshots, so logo-based brand recognition (PhishLLM, PhishAgent visual branch) needs another data source.
- Live monitoring cannot be evaluated on PhreshPhish. It needs pages crawled live, with a headless browser, from a fresh feed.

## Splits

The official split is temporal. Train dates run from 2024-07-04 to 2025-09-08. Test dates run from 2025-09-08 to 2025-12-16. A model trained on train and scored on test is therefore scored on pages collected after its training data.

- `val` is the last 30 days of the train rows we load. Thresholds are picked on `val` only.
- Test metrics follow the PhreshPhish protocol. Each benchmark is `benchmark/benign.txt` plus one phish list. Report the mean and a 95% bootstrap confidence interval over all benchmarks at a base rate.
- The `unseen-brand` slice holds test phish whose `target` never appears in the loaded train rows. `target == "other"` is reported as its own slice.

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
| `host`, `reg_domain` | str | URL host and registered domain |
| `title` | str | `<title>` text |
| `text` | str | Visible text, first 2,000 characters |
| `form_actions`, `link_domains`, `script_domains` | str | Space-joined registered domains |
| numeric DOM counts | int32 or float32 | Forms, password inputs, inputs, external form actions, links, external link fraction, scripts, iframes, HTML length, meta refresh |

`Scores` is one file `runs/<model>/scores-{val,test}.parquet` with columns `sha256, score`. `scripts/evaluate.py` reads only `Scores` and labels. Every model, from stage 1 to the full cascade, is compared by writing a `Scores` file.

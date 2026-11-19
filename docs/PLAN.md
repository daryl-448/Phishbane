# Plan

This plan orders the work toward the research question in [DESIGN.md](DESIGN.md). Each unit ends in a number we can check. A unit starts only when the units it depends on are verified.

## What changed from day 1

- **Brand recognition uses a small local model, not a hosted LLM.** The papers used GPT-3.5 and similar hosted models. Small open vision-language models such as SmolVLM-256M and LFM2-VL-450M may run inside the extension. Unit U1 tests whether they recognise brands well enough, and how fast.
- **Screenshots are free in the extension, but not in PhreshPhish.** The extension sees the rendered page. PhreshPhish has only HTML, so the offline evaluation renders each snapshot in a browser with the network blocked. Blocking the network for both classes keeps live benign CDNs from becoming a label signal.
- **Live monitoring scores on events, not on a time window.** PhishTrace needs 12 minutes of browser time to reach a low FPR. At 1 minute its FPR is 6.4% (Table VI). A user decides within seconds. So the extension recomputes risk on events: navigation, DOM ready, a credential field appearing, focus on a credential field, and form submit. It must decide before the first keystroke reaches a credential field.
- **The expensive check runs only on credential pages.** The brand check runs when a credential field appears, or when stage 1 is unsure. Most navigations never reach it.

## Units in landing order

| Unit | What it builds | Depends on | Runs in parallel with |
| --- | --- | --- | --- |
| U0 | Stage-1 static baseline and evaluation (done) | none | none |
| U1 | Brand recognizer prototype: alias matching, a small text model, SmolVLM-256M, and LFM2-VL-450M | U0 | U3, U4 |
| U2 | Brand-domain check on PhreshPhish, as a `Scores` file for the stage 1 plus stage 2 cascade | U1 | U3, U4 |
| U3 | SpecularNet DOM graph as an offline comparison | U0 | U1, U2, U4 |
| U4 | Live capture: an instrumentation script, a crawler, and a daily feed | none | U1, U2, U3 |
| U5 | Event-driven risk model on captured timelines | U2, U4 | none |
| U6 | MV3 browser extension built from the same scripts and models | U2, U5 | none |

U4 should start early. Phishing pages go offline within hours, so the live dataset grows only as fast as we collect. A test set that is weeks newer than the training set needs weeks of collection.

## U1. Brand recognizer prototype

- [ ] 300 benchmark pages: 150 phish of the top 30 brands, 75 benign pages on those brands' own domains, and 75 random benign pages.
- [ ] Offline screenshots, with the share of blank screenshots per class.
- [ ] Per candidate: brand accuracy, the false-alarm rate on brand-owned pages, latency on CPU and GPU, a browser build (ONNX or transformers.js), and the license.
- **Verified when** one candidate is picked, with binomial intervals. The pick is a judgment on 300 pages, not a final number.

## U2. Brand-domain check on PhreshPhish

- [ ] A brand table built from Wikidata: names, aliases, and legitimate registered domains. Build it with a script that can be rerun.
- [ ] A credential gate from `StaticView` counts.
- [ ] A cascade that writes `runs/cascade/scores-{val,test}.parquet`. `scripts/evaluate.py` then compares it with stage 1 unchanged.
- [ ] An error breakdown: missing domain variants (KnowPhish's main false-positive cause) and missed brands (its main false-negative cause).
- **Verified when** the cascade is evaluated against `url_html` at the 0.05% and 0.1% base rates, by phish caught at the same test FPR, overall and on the `unseen-brand` slice. This is the static part of the research question.

## U3. SpecularNet comparison

- [ ] Run the released MIT weights zero-shot on the benchmark, then retrain on our train split.
- **Verified when** its average precision at 0.05% sits next to stage 1 in `runs/report.md`. Port it to the extension only if it beats stage 1 by more than the spread across benchmarks.

## U4. Live capture

- [ ] `capture/instrument.js`: one main-world script that wraps the PhishTrace API set, observes DOM mutations, and logs timestamped events. The crawler and the extension inject the same file.
- [ ] A Playwright crawler that loads each URL in a fresh context. It records the event timeline, the HTML at each credential event, and a screenshot. It types synthetic values only.
- [ ] Feeds: phish from a public feed, polled every few minutes. Benign from deep pages of Tranco-ranked sites, so that benign pages are not mostly homepages.
- **Verified when** one week of captures exists and a sample of timelines is checked by hand.

## U5. Event-driven risk model

- [ ] Replay each captured timeline through stage 1, the brand check, and an event model. Record the risk after each event.
- **Verified when** we report phish caught before the first credential keystroke, at a fixed FPR on benign timelines, compared with stage 1 on the first HTML snapshot. This number answers the research question.

## U6. Extension

- [ ] An MV3 extension: a content script injects `instrument.js`, stage 1 runs as exported linear weights in JavaScript, and the chosen brand model runs on ONNX Runtime Web.
- **Verified when** the extension reproduces the offline scores on 100 saved pages, and its per-navigation latency is measured in Chrome.

## Open decisions for the operator

- **Where the crawler runs.** U4 loads live phishing pages. It needs an isolated machine or VM and a network path other than your home IP.
- **Which phish feed to use.** OpenPhish community and PhishTank are free. APWG eCrime eXchange is what PhishTrace used, and it needs membership.
- **How to measure everyday-browsing FPR.** PhreshPhish benign pages are a proxy. A local, opt-in replay of real browsing history would measure it directly, but that data must never leave the machine.

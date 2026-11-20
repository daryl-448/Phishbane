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
| U1 | Brand recognizer prototype (done) | U0 | U3, U4 |
| U2 | Brand-domain check on PhreshPhish, as a `Scores` file for the stage 1 plus stage 2 cascade (stopped on val) | U1 | U3, U4 |
| U3 | SpecularNet DOM graph as an offline comparison | U0 | U1, U2, U4 |
| U4 | Live capture: an instrumentation script, a crawler, and a daily feed | none | U1, U2, U3 |
| U5 | Event-driven risk model on captured timelines | U2, U4 | none |
| U6 | MV3 browser extension built from the same scripts and models | U2, U5 | none |

U4 should start early. Phishing pages go offline within hours, so the live dataset grows only as fast as we collect. A test set that is weeks newer than the training set needs weeks of collection.

## U1. Brand recognizer prototype (done, 2026-11-20)

The prototype lives in `prototypes/brand-id/` and is not committed. `run_all.sh` reproduces it. It scored 300 benchmark pages: 150 phish from 30 brands, 75 benign pages on those brands' own domains, and 75 random benign pages.

| Candidate | Phish brand correct | Benign flagged | CPU median | Browser build | License |
| --- | --- | --- | --- | --- | --- |
| Strict alias match on title, text, form domains | 45% | 5% (8/150) | 6 ms | plain JS | ours |
| LFM2-350M on title and text | 41% | 1% (1/150) | 983 ms | ONNX, transformers.js | LFM Open License v1.0 |
| SmolVLM-256M on screenshot | 31% | 3% (4/150) | 15 s | ONNX | Apache-2.0 |
| LFM2-VL-450M on screenshot and title | 37% | 1% (2/150) | 12.5 s | ONNX | LFM Open License v1.0 |
| Alias match and LFM2-350M agree | 39% | 0% (0/150) | alias plus LFM2 on alias hits | | |

- **Decision, revised 2026-11-20.** Stage 2 uses strict alias matching. A MediaPipe Decision Maker 2-way `ChoiceQuestion` on EmbeddingGemma 2 Text 270M confirms each alias hit: "{brand}" against "a different company or the site's own business", with `normalize_prior=True` and threshold 0.5. On the 300 pages it keeps all 67 right-brand alias hits (45%) and flags 0 of 150 benign pages. It costs 217 ms median on 4 CPU cores and 35 ms on WebGPU over Vulkan. It replaces LFM2-350M, which kept 59 hits (39%) at 983 ms. The model and SDK are Apache-2.0, and the same `.litertlm` file loads in Python and in `@mediapipe/tasks-decision`. `prototypes/brand-id/run_dm.sh` reproduces it.
- **Intent questions are not a gate.** Decision Maker boolean questions such as "asks for a password" or "asks for a recovery phrase" pass 11% of phish at 0.5. Their probabilities shrink as the page text grows, so no single threshold works. They may become features in U5.
- **The 0 of 150 rests on 8 pages.** Alias matching flags only 8 benign pages in the sample, and the verifier rejected all 8. U2 measures the verifier on all 90,262 benign pages, with the threshold fixed on `val`, on the delegate the extension uses. CPU and GPU delegates disagree on 4 of 148 verifier decisions.
- **The snapshot sets the ceiling.** All 11 configurations together name the right brand on 73 of 150 phish. 31 phish have under 20 characters of title and text.
- **Screenshot VLMs are not settled.** Offline rendering strips CDN CSS and images from benign pages, but most phish kits inline their CSS. Retest the VLMs on live screenshots from U4.
- **Many PhreshPhish phish are not credential pages.** Requiring a password input cuts every candidate to about 11% TPR. The contact sheet shows fake "Ledger Start" and "BlockFi login" guide pages and pages that link onward. So the brand check must not require a password field on PhreshPhish.
- **Intervals are wide.** 0/150 benign flagged bounds the FPR only below 2.5%. U2 measures it on all 90,262 benign benchmark pages.

## U2. Brand-domain check on PhreshPhish

- [x] A brand table built from Wikidata: names, aliases, and legitimate registered domains. Build it with a script that can be rerun.
- [x] Alias matching plus the Decision Maker verifier, from U1. No password-field gate, because U1 showed it removes most PhreshPhish phish.
- [ ] A cascade that writes `runs/cascade/scores-{val,test}.parquet`. `scripts/evaluate.py` then compares it with stage 1 unchanged. Only the val selection exists, in `runs/cascade/select.json`. `scripts/cascade.py` writes the `Scores` files once the pick's test claims exist. No pick beat stage 1, so the test claims were never computed.
- [ ] An error breakdown: missing domain variants (KnowPhish's main false-positive cause) and missed brands (its main false-negative cause). Done on val hand samples only.
- **Verified when** the cascade is evaluated against `url_html` at the 0.05% and 0.1% base rates, by phish caught at the same test FPR, overall and on the `unseen-brand` slice. This is the static part of the research question.

### Result (stopped on val, 2026-11-20)

The brand check does not beat stage 1 on PhreshPhish val. No U2 cascade was scored on test. Two choices touch test data. U1 picked the matcher weights and the verifier question on 300 benchmark pages. `scripts/build_brands.py` picked its label languages from the `lang` column of all loaded rows, test included. Unless a line says otherwise, the val numbers below come from the corrected features (see the URL bug below).

- **The table.** `scripts/build_brands.py` seeds from Tranco list `GQ9JK` and reads Wikidata through QLever and WDQS. It writes 170,522 rows. The seed never reads PhreshPhish labels. Of benchmark phish, 48.5% have a target that maps to a row within Tranco rank 10k.
- **Common words in aliases break U1's matcher.** Measured before the URL fix: with zipf as the weak-alias rule, 3,756 of 7,128 val benign pages claim a brand on a domain that is not the brand's. The causes are domain labels ("login", "home"), acronyms ("IN", "WHO"), and countries. `scripts/fit_aliases.py` replaces zipf with counts of each alias on train benign pages. At cap 10 and rank 10k, 999 val benign pages still make such a claim, and 670 of 2,168 val phish claim the right brand. Brand names occur in benign titles as often as place names do (microsoft 112, canada 75), so no cap separates the two groups.
- **The verifier reads the topic, not the role.** At scale it passes pages that are about the brand: Wikipedia articles, resellers, and news. At cap 10 it passes 595 of 999 benign claims at 0.5 and 158 at 0.9. U1's 0 of 8 did not hold. Before the URL fix, we tested three more questions on val: the host added to the context, a 3-way official, about, or unrelated question, and a brand-free sign-in question. None beats `url_html`. The brand-free question separates best, with a claim-level AUC of 0.78. Most of its remaining benign passes are matcher errors such as WA for WhatsApp on wa.gov.
- **The hard override adds nothing measurable on val.** `scripts/cascade.py` picks on val ROC AUC up to FPR 1e-2, the rule stage 1 uses, over 198 configurations. Up to threshold 0.9, the best scores 0.8212, against 0.9028 for `url_html`. The pick, at threshold 0.995, flags 1 val phish and no benign page, and scores 0.90284 against 0.90280. That equals `url_html`. Each flagged benign page uses one of the 7 val benign pages allowed at FPR 1e-3. Before the URL fix, with at most 7 benign pages flagged, every verifier tested added at most 3 of the 290 phish claims that stage 1 misses. A perfect verifier on the same claims would reach 0.9525. The allow rule needs the page's exact domain. A ccTLD variant (amazon.de for amazon.com) only withholds a flag, because the variant rule alone pushed 5 val phish below every page.
- **A URL bug reached stage 1 (fixed).** `antiphish/views.py` gave scheme-less URLs such as `www.imdb.com/...` an empty host and registered domain. That affected 742 train and 1,553 test benign pages, and no phish. Such URLs now get https. After re-extraction and retraining, `url_html` at test FPR 1e-3 (0.05% base rate) moved from 0.5008 to 0.4856, and `url` from 0.4991 to 0.5044. The changed pages do not cause the `url_html` drop: 1 to 3 of them sit above the threshold before and after. So a 1.5-point change at 1e-3 is within what a small change to train moves. The U2 selection before the fix gave 0.821 against 0.903.
- **Open decisions.** Stage 2 feeds the U5 event model as features (see U5). A text-only brand check on PhreshPhish snapshots is not worth more tuning as a hard override.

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
- [ ] Feed the brand check to the event model as features, not as a hard override. In U2 an override added nothing measurable on val: each benign page it flags uses one of the few benign pages allowed at FPR 1e-3. The features are the claim's alias score, whether the page domain belongs to the claimed brand, the verifier probability, and the brand-free sign-in-page probability. The sign-in question separated claims best in U2, with an AUC of 0.78. `scripts/brand_check.py` writes the first three per page. Test first on PhreshPhish val: a logistic model on stage 1 plus these features, fitted on train and compared with `url_html` by val ROC AUC up to FPR 1e-2.
- **Verified when** we report phish caught before the first credential keystroke, at a fixed FPR on benign timelines, compared with stage 1 on the first HTML snapshot. This number answers the research question.

## U6. Extension

- [ ] An MV3 extension: a content script injects `instrument.js`, stage 1 runs as exported linear weights in JavaScript, and the brand verifier runs on `@mediapipe/tasks-decision` over WebGPU. Check that WebGPU is available in the extension context.
- [ ] Prove that no page data leaves the device. `libmediapipe.so` contains clearcut usage-logging strings and the `https://play.googleapis.com/log` endpoint. Bundle the WASM and the model in the extension, set `connect-src 'self'` in the extension CSP, and capture the extension's network traffic during a test run.
- **Verified when** the extension reproduces the offline scores on 100 saved pages, its per-navigation latency is measured in Chrome, and the traffic capture shows no request leaving the device.

## Open decisions for the operator

- **Where the crawler runs.** U4 loads live phishing pages. It needs an isolated machine or VM and a network path other than your home IP.
- **Which phish feed to use.** OpenPhish community and PhishTank are free. APWG eCrime eXchange is what PhishTrace used, and it needs membership.
- **How to measure everyday-browsing FPR.** PhreshPhish benign pages are a proxy. A local, opt-in replay of real browsing history would measure it directly, but that data must never leave the machine.

# Phishbane

Phishbane is a Chrome extension and a research project about detecting phishing and crypto scams on-device. The question behind it: **how much can you learn by watching a page change, rather than just scoring the URL and the first HTML response?**

The detector watches for events such as a login form appearing after load. It scores the page locally and moves a suspicious tab to an extension-owned warning page. Users can leave, allow the exact origin, or pause checks from the toolbar. The extension does not send browsing data to a reputation service.

**Source release.** This repository includes the browser extension, model code, evaluation pipeline, tests and aggregate reports. It does not include private captures, labels, feed snapshots or trained weights. The source tree alone is not a working protection product.

## What the experiment found

The verification model was trained on 100,851 captures and evaluated on two later weeks. At the frozen decision threshold, the cascade flagged **97.1% of 102 credential-phishing captures** and **10 of 15,750 benign captures** in the general evaluation. On the separately labelled crypto scam subset, it flagged **82.9% of 491 captures**, with **8 of 19,970 benign captures** flagged in that evaluation.

Those are offline measurements, not a guarantee about live browsing. The final refit used additional data, and the extension's collection code has since changed. The [verification report](runs/u9/verify/report-verify.md) includes the baselines, confidence intervals, sample definitions and results for previously unseen kits.

## How it works

1. **Observe.** [Content scripts](extension/content/) record form structure, page mutations and API counts. The [service worker](extension/background.js) groups those signals with navigation and request metadata for a visit.
2. **Score on CPU.** The [first tier](extension/src/tier1.js) combines short host fragments and page text with a static classifier and event features. The [scorer](extension/src/scorer.js) uses boosted trees to decide which pages need a second pass.
3. **Escalate selectively.** With WebGPU available, [EmbeddingGemma 2](extension/src/embedder.js) embeds the page and host for a second classifier. The verification model invoked this tier on fewer than 6% of benign captures in each held-out week. Without WebGPU, the CPU model uses its own threshold.
4. **Warn outside the page.** The [warning](extension/warning.js) uses a tab-bound, temporary return address. An exception applies to the exact scheme, host and port. Checks happen after navigation; they do not prevent page loading.

## Explore the code

- [Extension build and controls](extension/README.md) and [privacy policy](extension/PRIVACY.txt)
- [Training and calibration](antiphish/u9.py), [Python-to-JavaScript export](scripts/export_extension.py) and [parity tests](tests/test_u9.py)
- [Original design](docs/DESIGN.md), [experiment log](docs/PLAN.md) and [aggregate reports](runs/)
- [Release checklist](docs/EXTENSION_RELEASE.md) and [model provenance](extension/THIRD_PARTY_NOTICES.txt)

The experiment log records earlier designs, including approaches that were not retained. Some file paths refer to withheld inputs. Sample hosts in the log and feed tests have been replaced with synthetic examples. The public history preserves the development timeline, including commits whose private artifacts were removed.

## Run local checks

With Python 3.12, uv, Node.js and npm, from the project root:

```sh
uv sync --frozen
uv run playwright install chromium
npm ci --ignore-scripts --prefix extension
uv run python extension/build.py --vendor-only extension
uv run pytest tests/test_extension_build.py tests/test_extension_controls.py tests/test_u9.py
```

These checks use synthetic inputs and a local browser fixture. The controls test substitutes a deterministic verdict; it tests the interstitial, not classifier accuracy. Building a model-equipped extension or reproducing the full evaluation requires separately authorized inputs.

## Licensing

The original extension code and artwork are [MIT licensed](extension/LICENSE). This does not grant rights to the research datasets, trained models, third-party dependencies or the rest of the research code. See the [third-party notices](extension/THIRD_PARTY_NOTICES.txt).

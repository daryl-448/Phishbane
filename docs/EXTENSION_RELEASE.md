# Phishbane release checklist

## Public source

This is the sanitized development repository. Publish only these branches,
not a mirror of the private research workspace. For a smaller standalone
extension source archive, run `python3 extension/build.py` from the root.
The archive contains only reviewed extension sources and a model hash
inventory, not trained classifiers, captured pages or feeds. Do not upload
the local candidate or private inputs as part of the source release.

The extension's original source is MIT. This is not a licence for the
research repository, models, vocabulary, captures or feeds. The exact
[EmbeddingGemma 2 file](https://huggingface.co/litert-community/embeddinggemma-2-text-270m-litert-lm/blob/main/embeddinggemma-2-text-270m.litertlm)
matches the published SHA-256 and Apache-2.0 metadata. Recheck terms on
any substitution; do not blindly attach a different Gemma licence.

## Before distributing weights

**Hold public binary releases pending rights review.** Free distribution
and an absence of raw URL lists do not establish permission. Obtain written
clearance or a documented legal review of the actual agreements and uses.
Alternatively replace the affected training inputs, retrain all affected
stages, recalibrate and validate, then regenerate hashes and notices.

- [OpenPhish](https://openphish.com/terms.html): review commercial-use,
  disclosure and derivative-work restrictions, not just republication.
- [ChainPatrol](https://chainpatrol.io/): check the API key agreement and
  obtain express permission where needed. No confirmed public grant here.
- Review the complete training lineage, including the PhreshPhish stage,
  U5 and C6 sources (see PLAN.md), benign lists, other feeds, capture rights
  and licences for the exported classifier artifacts. Inspect the readable
  vocabulary for personal data and site-specific tokens. Do not publish raw
  captures, manifests of visits, labels or feed records.
- Record permissions, versions and hashes privately. Specify approved terms
  for classifier use and redistribution in THIRD_PARTY_NOTICES.txt before
  publication. Recheck LiteRT notices and the PSL snapshot when upgrading.

### Permission request

Send separately to each provider, identifying the feed or API plan and
the collection dates. Keep the response with the release records.

> We used your service to identify websites for independent browser
> captures and trained a phishing classifier on those captures. We would
> like to distribute this classifier worldwide in a free Chrome extension.
> The package includes learned weights, hashed features, word unigrams
> and pairs, and 2-5 character host fragments. We would not distribute the
> feed, a URL blocklist or the captures. The extension runs locally and
> makes no calls to your service. We plan to publish the extension code
> under MIT, separately from the model files.
>
> Can you confirm in writing that our use for collection, training and
> evaluation is permitted and that we may distribute these artifacts to
> end users through the Chrome Web Store, including updates? Please
> specify any conditions, attribution, end-user terms or required licence.

## Local candidate

From the project root, with approved local inputs:

1. `npm ci --ignore-scripts --prefix extension`
2. If models need regeneration, `uv run python scripts/export_extension.py`
   using trusted private training outputs. Never load untrusted pickles.
3. `python3 extension/build.py --candidate`. Extract the candidate into an
   empty folder. Do not upload the working directory or the source ZIP.
4. Run `PHISHBANE_UNPACKED=dist/check-final uv run pytest tests/test_extension*.py tests/test_u9.py`
   with the path set to the extracted directory.
   Load the extracted candidate in a fresh Chrome profile and exercise
   the popup, warning, return, revoked exception and pause after restart.
   Verify CPU and hardware WebGPU, offline behaviour and network logs.
   Revalidate live false positives and recall: the shipping observer is
   not the historical crawler. In particular, it does not wrap direct eval
   or inspect input lengths. Do not advertise historical scores as live rates.

## Chrome Web Store

- Publish extension/PRIVACY.txt at a stable public HTTPS URL (the source
  repository's rendered file is suitable once public). Supply this URL,
  real support contact, listing assets/screenshots and current data-use
  declarations in the dashboard. Disclose local handling of browsing
  activity, website content, user interaction and potentially sensitive
  information in markup and URLs. No sale, tracking, ads or remote inference.
  See [local processing](https://developer.chrome.com/docs/webstore/program-policies/user-data-faq)
  and [minimum permissions](https://developer.chrome.com/docs/webstore/program-policies/permissions).
- **Single purpose:** warn about potential phishing and scam pages using
  local analysis. No login required. Chrome internal pages and incognito
  are out of scope. Do not claim pre-navigation blocking.
- **HTTP/HTTPS host access:** automatic checks on unfamiliar sites and
  embedded frames, not just the site active when the toolbar is clicked.
  No file access. **webNavigation** binds visits and redirects to the
  current document. **webRequest** counts request types, methods and
  first/third-party destinations unavailable from resource timing alone;
  no headers, bodies or blocking. **MAIN** counts API calls used by the
  trained classifier; DOM and credential-field checks are isolated.
- **offscreen:** local DOM parsing and model inference, including packaged
  Wasm and WebGPU where supported. **storage:** device-local switch and
  origin exceptions, plus temporary session-only warning destinations.
  No remotely hosted code. Provide the model inventory, build procedure
  and source link to reviewers. Broad access can still require review.

# Phishbane

A Chrome Manifest V3 extension that checks HTTP and HTTPS pages locally for
phishing and scams. A lightweight CPU classifier runs first. On supported
hardware, a second pass uses WebGPU and the bundled EmbeddingGemma 2 model
for selected pages. No account, remote scoring service or telemetry.

**Source release.** The trained models are not included or licensed here.
Do not load the source tree as protection without the complete, verified
model bundle. The detector can miss scams or warn about legitimate sites.
Checks happen after navigation and cannot prevent a page from loading or
guarantee a warning before you interact.

## Controls

- **Leave site** replaces a warning with a blank page.
- **Continue anyway** reopens the original address and skips future checks
  for that exact origin, including every path. It does not allow other
  subdomains, schemes or ports. A new navigation cannot restore form state.
- Use the toolbar popup to pause or resume all checks, allow the current
  site or remove an exception. Settings are local to this browser profile.

## Build

From the directory containing this README, using Python 3.11 or newer:

1. Run `python3 build.py` for the source archive. No model or npm install is needed.
2. For an authorized local build, supply the files named in
   `model/manifest.json` under `model/`. The manifest pins the exact file hashes.
   There is no automatic model download.
3. Run `npm ci --ignore-scripts`, then `python3 build.py --candidate`.
   The builder verifies model hashes, prepares the local LiteRT modules,
   and writes an extension ZIP under `dist/`.
4. Extract the candidate to an empty folder. In Chrome 124 or newer, open
   `chrome://extensions`, enable Developer mode, and select **Load unpacked**
   on that folder. Reload existing tabs.

## How it works

The isolated content script observes form structure, page changes and
focus. A small main-world script supplies API counts unavailable in the
isolated world. The worker combines those features with navigation and
request metadata. An offscreen document parses the page and runs the
models. A flagged tab navigates to a private extension page, not an
overlay in the site's DOM. The address to reopen is kept in memory and
bound to that tab. Counts supplied by the page world are untrusted; they
cannot add exceptions or choose a return address.

[Privacy policy](PRIVACY.txt) | [MIT licence for original code](LICENSE) |
[Model and dependency notices](THIRD_PARTY_NOTICES.txt)

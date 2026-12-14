"""Assemble source or a local review candidate. No downloads or repository traversal."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parent
COMMON = """
LICENSE THIRD_PARTY_NOTICES.txt PRIVACY.txt licenses/Apache-2.0.txt licenses/MPL-2.0.txt
manifest.json background.js offscreen.html popup.html popup.js warning.html warning.js ui.css
icons/16.png icons/32.png icons/48.png icons/128.png content/collect.js content/counts.js
src/domains.js src/embedder.js src/events.js src/hashing.js src/live.js src/offscreen.js
src/scorer.js src/settings.js src/stage1.js src/tier1.js src/trees.js src/view.js
""".split()
SOURCE = "build.py README.md icons/shield.svg package.json package-lock.json .gitignore".split()
MODELS = """
stage1.json stage1.bin tier1.json tier1.bin eg_mlp.json eg_mlp.bin event_tier1.json
event_tier2.json suffixes.json embedder.litertlm
""".split()
EMBEDDER_SHA256 = "2d079ee2f6f066b1f368e8d7c819f55214eaef1d0513b312321901f30ab286fb"
CORE = "node_modules/@litert-lm/core"
MODULES = """
blob_data_stream_wrapper cleanup conversation_config embedding_engine embedding_engine_settings
engine_creation global_litertlm litertlm_web load load_litertlm model_input mutex
readable_stream_data_stream_wrapper stream_utils url_path_utils wasm_binding_types wasm_feature_detect
wasm_utils model-cache/environment model-cache/hugging_face model-cache/index model-cache/locks
model-cache/model_cache model-cache/model_source
""".split()


def vendor_litertlm(root):
    """Only the pinned embedder's imports. Resolve bare npm specifiers for MV3 without an import map."""
    for package, version in [(CORE, "0.20.1"), ("node_modules/@litertjs/utils", "2.6.0")]:
        if json.loads((root / package / "package.json").read_text())["version"] != version:
            raise SystemExit("Unexpected LiteRT version. Run npm ci in the extension directory.")
    files = []
    for module in [*MODULES, "utils"]:
        src = f"{CORE}/dist/{module}.js" if module != "utils" else "node_modules/@litertjs/utils/dist/index.js"
        name = f"vendor/litertlm/{module}.js"
        text = (root / src).read_text()
        if "@litertjs/utils" in text:
            path = "../utils.js" if "/" in module else "./utils.js"
            text = "// Modified by Phishbane: local utils import.\n" + text.replace("@litertjs/utils", path)
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)
        files.append(name)
    for variant in ("", "_compat", "_asyncify", "_compat_asyncify"):
        for suffix in ("js", "wasm"):
            files.append(f"{CORE}/wasm/litertlm_wasm{variant}_internal.{suffix}")
    return files


def verify_models(root, hashes):
    if set(hashes) != set(MODELS) or hashes["embedder.litertlm"] != EMBEDDER_SHA256:
        raise SystemExit("Model inventory changed. Review licences and release inputs first.")
    for name in MODELS:
        with (root / "model" / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != hashes[name]:
                raise SystemExit(f"Model checksum mismatch: {name}")


def build(root, out, candidate):
    hashes = json.loads((root / "model/manifest.json").read_text())["files"]
    files = COMMON.copy()
    if candidate:
        verify_models(root, hashes)
        files.extend(vendor_litertlm(root))
        files.extend("model/" + name for name in MODELS)
    else:
        files.extend(SOURCE)
    for name in files:
        path = root / name
        if not path.is_file() or path.resolve() != path:
            raise SystemExit(f"Missing or linked release input: {name}")
    out.mkdir(exist_ok=True, parents=True)
    version = json.loads((root / "manifest.json").read_text())["version"]
    kind = "candidate" if candidate else "source"
    output = out / f"phishbane-{version}-{kind}.zip"
    partial = output.with_suffix(".part")
    with ZipFile(partial, "w", compression=ZIP_DEFLATED) as archive:
        for name in sorted(files):
            archive.write(root / name, name)
        archive.writestr("model/manifest.json", json.dumps({"files": hashes}, indent=2) + "\n")
    partial.replace(output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("dist"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--candidate", action="store_true", help="private local build; does not grant distribution rights")
    mode.add_argument("--vendor-only", type=Path, help="prepare an unpacked development extension")
    args = parser.parse_args()
    if args.vendor_only:
        vendor_litertlm(args.vendor_only)
    else:
        print(build(ROOT, args.out, args.candidate))

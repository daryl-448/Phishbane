import json
from zipfile import ZipFile

import pytest

from extension import build


def test_public_snapshot_has_no_weights_or_research_inputs(tmp_path):
    with ZipFile(build.build(build.ROOT, tmp_path, False)) as archive:
        files = set(archive.namelist())
        assert {"LICENSE", "PRIVACY.txt", "THIRD_PARTY_NOTICES.txt", "licenses/Apache-2.0.txt",
                "licenses/MPL-2.0.txt", "build.py", "README.md"} <= files
        assert {name for name in files if name.startswith("model/")} == {"model/manifest.json"}
        assert not any(name.startswith(("node_modules/", "vendor/", "runs/", "data/", ".git/")) for name in files)
        assert set(json.loads(archive.read("model/manifest.json"))) == {"files"}
        manifest = json.loads(archive.read("manifest.json"))
        assert set(manifest["icons"].values()) <= files
        assert all(set(entry["js"]) <= files for entry in manifest["content_scripts"])
        assert manifest["host_permissions"] == ["http://*/*", "https://*/*"]


def test_release_rejects_unreviewed_model_changes(tmp_path):
    hashes = json.loads((build.ROOT / "model/manifest.json").read_text())["files"]
    with pytest.raises(SystemExit, match="inventory"):
        build.verify_models(tmp_path, {**hashes, "embedder.litertlm": "unreviewed"})
    (tmp_path / "model").mkdir()
    (tmp_path / "model/stage1.json").write_text("{}")
    with pytest.raises(SystemExit, match="checksum mismatch"):
        build.verify_models(tmp_path, hashes)

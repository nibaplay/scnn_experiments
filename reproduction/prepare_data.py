"""Download and verify the exact mirrored files used in this reproduction."""
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
manifest = json.loads((ROOT / "reproduction/data_manifest.json").read_text(encoding="utf-8"))
folder = ROOT / "data/uci/datasets/breast-cancer"
folder.mkdir(parents=True, exist_ok=True)
for item in manifest["files"]:
    target = folder / item["name"]
    content = target.read_bytes() if target.exists() else urlopen(item["url"], timeout=60).read()
    if hashlib.sha256(content).hexdigest() != item["sha256"]:
        raise ValueError(f"Checksum mismatch: {target}; existing files are never overwritten silently")
    target.write_bytes(content)
    print(f"Verified: {target.name}")

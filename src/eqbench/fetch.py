"""Download and SHA-256 verify open-licensed public datasets listed in manifests/datasets.json."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "manifests" / "datasets.json"


def default_cache_dir() -> Path:
    env = os.environ.get("EQBENCH_DATA_DIR")
    if env:
        return Path(env).expanduser()
    return Path.home() / ".cache" / "eqbench" / "datasets"


def load_manifest() -> dict:
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_dataset(dataset_id: str, cache_dir: Path | None = None) -> list[Path]:
    manifest = load_manifest()
    if dataset_id not in manifest:
        raise KeyError(f"Unknown dataset {dataset_id!r}. Available: {sorted(manifest)}")
    spec = manifest[dataset_id]
    files = spec.get("files")
    if not files:
        raise ValueError(
            f"Dataset {dataset_id!r} has no direct automated file list in manifests/datasets.json; "
            f"download from {spec['source_page']} under {spec['license']}."
        )
    dest_dir = (cache_dir or default_cache_dir()) / dataset_id
    dest_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for entry in files:
        dest = dest_dir / entry["filename"]
        expected = entry.get("sha256")
        if entry.get("manual"):
            if not dest.exists():
                raise ValueError(
                    f"{entry['filename']} must be downloaded by hand from {spec['source_page']} "
                    f"(license {spec['license']}) and placed at {dest}; "
                    f"expected SHA-256 {expected}"
                )
            if expected and sha256_file(dest) != expected:
                raise ValueError(f"Checksum mismatch on existing {dest}")
            paths.append(dest)
            continue
        if dest.exists():
            if expected and sha256_file(dest) != expected:
                raise ValueError(f"Checksum mismatch on existing {dest}")
            paths.append(dest)
            continue
        tmp = dest.with_suffix(dest.suffix + ".part")
        req = Request(entry["url"], headers={"User-Agent": "equipment-ts-benchmark/0.1"})
        with urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
            while True:
                buf = resp.read(1 << 18)
                if not buf:
                    break
                out.write(buf)
        if expected:
            actual = sha256_file(tmp)
            if actual != expected:
                tmp.unlink(missing_ok=True)
                raise ValueError(f"SHA-256 mismatch for {entry['filename']}: got {actual}, expected {expected}")
        tmp.replace(dest)
        paths.append(dest)
    return paths

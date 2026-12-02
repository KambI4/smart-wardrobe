"""Fetch the pinned public assets and build the Fashion200K index on first use."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from ml.encoders import MODEL_ID, REVISION
from ml.translation import TRANSLATOR_ID, TRANSLATOR_REVISION

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def provision(path, url, digest, verified):
    key = path.relative_to(ROOT).as_posix()
    if path.is_file():
        stat = path.stat()
        stamp = [digest, stat.st_size, stat.st_mtime_ns]
        if verified.get(key) == stamp or sha256(path) == digest:
            verified[key] = stamp
            return
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".part")
    print(f"Downloading {key}", flush=True)
    args = ["curl.exe", "--fail", "--location", "--retry", "3", "--output", str(partial)]
    if partial.exists() and sha256(partial) == digest:
        partial.replace(path)
    else:
        result = subprocess.run([*args, "--continue-at", "-", url])
        if result.returncode in (33, 36, 22) and partial.exists():
            subprocess.run([*args, url], check=True)
        else:
            result.check_returncode()
        if sha256(partial) != digest:
            partial.unlink()
            raise RuntimeError(f"Checksum mismatch: {key}. Run START.cmd again.")
        partial.replace(path)
    stat = path.stat()
    verified[key] = [digest, stat.st_size, stat.st_mtime_ns]


def main():
    manifest = ROOT / "experiments/data-audit/parquet-checksums.json"
    dataset = json.loads(manifest.read_text(encoding="utf-8"))
    cache = ROOT / "runtime/verified-assets.json"
    cache.parent.mkdir(exist_ok=True)
    verified = json.loads(cache.read_text()) if cache.exists() else {}
    base = f"https://huggingface.co/datasets/{dataset['dataset']}/resolve/{dataset['matching_revision']}/data"
    for item in dataset["files"]:
        name = item["file"]
        provision(ROOT / "data/fashion200k" / name, f"{base}/{name}", item["sha256"], verified)
    models = {name.split("/")[-1]: (name, revision) for name, revision in
              [(MODEL_ID, REVISION), (TRANSLATOR_ID, TRANSLATOR_REVISION)]}
    for key, digest in json.loads((ROOT / "configs/model-checksums.json").read_text()).items():
        folder, name = key.split("/")
        repo, revision = models[folder]
        provision(ROOT / "models" / key, f"https://huggingface.co/{repo}/resolve/{revision}/{name}", digest, verified)
    marker = ROOT / "data/derived/.audit-version"
    version = sha256(manifest) + sha256(ROOT / "scripts/audit_data.py")
    outputs = ("manifest.sqlite3", "split.csv", "demo-catalog.json")
    if (not marker.exists() or marker.read_text() != version or
            not all((marker.parent / name).is_file() for name in outputs)):
        subprocess.run([sys.executable, "-m", "scripts.audit_data"], cwd=ROOT, check=True)
        marker.write_text(version)
    tmp = cache.with_suffix(".tmp")
    tmp.write_text(json.dumps(verified))
    tmp.replace(cache)


if __name__ == "__main__":
    main()

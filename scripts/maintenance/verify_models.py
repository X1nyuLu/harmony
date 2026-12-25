"""Verify local HARMONY assets and optionally fetch only the seven Hub weights."""
import argparse
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PINNED = ROOT / "models/release/manifest.json"
TEST_PINNED = ROOT / "models/release/harmospec_test.json"


def split_files():
    """The fixed test split is part of the source checkout."""
    return json.loads(TEST_PINNED.read_text())["files"]


def forward_files():
    """Separate Hub checkpoints from source metadata using the pinned paths."""
    checkpoints, metadata = [], []
    for item in json.loads(PINNED.read_text())["files"]:
        path = Path(item["path"])
        if path.parent == Path("checkpoints") and path.suffix == ".safetensors":
            checkpoints.append(item)
        elif path.parent == Path("metadata") and path.suffix == ".json":
            metadata.append(item)
        else:
            raise ValueError(f"Unknown asset in forward manifest: {path}")
    return checkpoints, metadata


def verify(directory, files):
    """Check every expected file. The manifest always comes from the code checkout."""
    failures = []
    for item in files:
        path = directory / item["path"]
        if not path.is_file():
            failures.append(f"Missing {path}")
            continue
        with path.open("rb") as handle:
            if handle.read(43).startswith(b"version https://git-lfs.github.com/spec/"):
                failures.append(f"{path} is a pointer. Run git lfs pull in its checkout.")
                continue
            if path.stat().st_size != item["size"]:
                failures.append(f"Unexpected file size for {path}")
                continue
            handle.seek(0)
            if hashlib.file_digest(handle, "sha256").hexdigest() != item["sha256"]:
                failures.append(f"SHA-256 mismatch for {path}")
    if failures:
        raise ValueError("\n".join(failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path(
        os.environ.get("HARMONY_MODEL_DIR", ROOT.parent / "harmony-hf")),
        help="Directory containing checkpoints/ (metadata and test data stay in the source checkout)")
    parser.add_argument("--repo-id", help="Optional Hugging Face model ID, e.g. owner/name")
    parser.add_argument("--revision", help="Hub revision or commit for --repo-id")
    parser.add_argument("--with-test", action="store_true",
                        help="Also verify the fixed test files in the source checkout")
    args = parser.parse_args()
    directory = args.model_dir.expanduser().resolve()
    if args.revision and not args.repo_id:
        parser.error("--revision requires --repo-id")
    if args.repo_id and (directory / ".git").exists():
        parser.error("Use git lfs pull in your Git checkout, or select a separate --model-dir.")
    weights, local = forward_files()
    if args.with_test:
        local += split_files()
    try:
        verify(ROOT, local)
        if args.repo_id:
            from huggingface_hub import snapshot_download
            snapshot_download(repo_id=args.repo_id, revision=args.revision,
                              local_dir=str(directory),
                              allow_patterns=[item["path"] for item in weights])
        verify(directory, weights)
    except ValueError as exc:
        parser.error(str(exc))
    print(f"SHA-256 verified for {len(weights)} checkpoints and {len(local)} source files.")


if __name__ == "__main__":
    main()

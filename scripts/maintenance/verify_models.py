"""Check the forward assets against the source checkout, optionally fetching a Hub snapshot."""
import argparse
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PINNED = ROOT / "models/release/manifest.json"


def verify(directory, files):
    """Check every expected file. The manifest always comes from the code checkout."""
    failures = []
    for item in files:
        name = item["path"]
        path = directory / name
        if not path.is_file():
            failures.append(f"Missing {name}")
            continue
        with path.open("rb") as handle:
            if handle.read(43).startswith(b"version https://git-lfs.github.com/spec/"):
                failures.append(f"{name} is a pointer. Run git lfs pull in the model checkout.")
                continue
            if path.stat().st_size != item["size"]:
                failures.append(f"Unexpected file size for {name}")
                continue
            handle.seek(0)
            if hashlib.file_digest(handle, "sha256").hexdigest() != item["sha256"]:
                failures.append(f"SHA-256 mismatch for {name}")
    if failures:
        raise ValueError("\n".join(failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path(
        os.environ.get("HARMONY_MODEL_DIR", ROOT.parent / "harmony-hf")))
    parser.add_argument("--repo-id", help="Optional Hugging Face model ID, e.g. owner/name")
    parser.add_argument("--revision", help="Hub revision or commit for --repo-id")
    args = parser.parse_args()
    directory = args.model_dir.expanduser().resolve()
    files = json.loads(PINNED.read_text())["files"]
    if args.revision and not args.repo_id:
        parser.error("--revision requires --repo-id")
    if args.repo_id:
        if (directory / ".git").exists():
            parser.error("Use git lfs pull in your Git checkout, or select a separate --model-dir.")
        from huggingface_hub import snapshot_download
        snapshot_download(repo_id=args.repo_id, revision=args.revision,
                          local_dir=str(directory),
                          allow_patterns=[item["path"] for item in files] +
                                         ["manifest.json", "SHA256SUMS", "README.md"])
    try:
        verify(directory, files)
    except ValueError as exc:
        parser.error(f"{directory}\n{exc}")
    print(f"SHA-256 verified for {len(files)} forward assets in {directory}")


if __name__ == "__main__":
    main()

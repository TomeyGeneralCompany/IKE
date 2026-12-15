"""Select the latest valid private recovery slot without trusting incomplete uploads.

GitHub release assets are not uploaded as one database transaction. Two private
slots provide a prior validated recovery point if upload to the other slot is
interrupted.
"""
from __future__ import annotations

from hashlib import sha256
import argparse
import json
from pathlib import Path


def _locate_checkpoint_dir(directory: Path) -> Path | None:
    if (directory / "latest.pt").is_file() and (directory / "latest.json").is_file():
        return directory
    nested = directory / "ancestor-trained"
    if (nested / "latest.pt").is_file() and (nested / "latest.json").is_file():
        return nested
    return None


def checkpoint_metadata(
    directory: str | Path,
    *,
    expected_tokenizer_hash: str | None = None,
) -> dict | None:
    base = _locate_checkpoint_dir(Path(directory))
    if base is None:
        return None
    pt = base / "latest.pt"
    manifest = base / "latest.json"
    try:
        data = json.loads(manifest.read_text(encoding="utf-8"))
        if not isinstance(data.get("completed_updates"), int) or data["completed_updates"] < 0:
            return None
        if not isinstance(data.get("sha256"), str):
            return None
        h = sha256()
        with pt.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                h.update(chunk)
        if h.hexdigest() != data["sha256"]:
            return None
        tok_hash = data.get("tokenizer_hash")
        if expected_tokenizer_hash and tok_hash != expected_tokenizer_hash:
            return None
        return {
            "path": str(pt),
            "completed_updates": data["completed_updates"],
            "tokenizer_hash": tok_hash,
        }
    except (ValueError, OSError, KeyError, TypeError):
        return None


def choose_recovery(a: str | Path, b: str | Path) -> dict:
    candidates = []
    for name, path in [("a", a), ("b", b)]:
        valid = checkpoint_metadata(path)
        if valid is not None:
            candidates.append((valid["completed_updates"], name, valid["path"]))
    if not candidates:
        return {"resume": "", "next_slot": "a", "completed_updates": 0}
    _, chosen, path = max(candidates)
    return {
        "resume": path,
        "next_slot": "b" if chosen == "a" else "a",
        "completed_updates": max(candidates)[0],
    }


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--slot-a", required=True)
    parser.add_argument("--slot-b", required=True)
    parser.add_argument("--github-env")
    args = parser.parse_args(argv)
    selection = choose_recovery(args.slot_a, args.slot_b)
    print(json.dumps(selection))
    if args.github_env:
        with Path(args.github_env).open("a", encoding="utf-8") as stream:
            stream.write("ANCESTOR_RESUME=" + selection["resume"] + "\n")
            stream.write("ANCESTOR_NEXT_SLOT=" + selection["next_slot"] + "\n")


if __name__ == "__main__":
    main()

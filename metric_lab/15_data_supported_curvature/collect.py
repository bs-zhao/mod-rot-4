"""Verify a Lab 15 key ZIP and its detached SHA-256."""
import argparse
from pathlib import Path

from dsc.common import DEFAULT_OUT, sha
from dsc.report import verify_zip


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run-id", required=True)
    p.add_argument("--output-root", type=Path, default=DEFAULT_OUT)
    p.add_argument("--verify", action="store_true", required=True)
    args = p.parse_args()
    archive = args.output_root / "archive" / f"{args.run_id}_key.zip"
    verify_zip(archive)
    expected = archive.with_suffix(".zip.sha256").read_text(encoding="ascii").split()[0]
    if sha(archive) != expected:
        raise ValueError("Detached SHA mismatch")
    print("Verified", archive, expected)

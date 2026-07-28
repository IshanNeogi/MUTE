#!/usr/bin/env python3
"""Compute and create a MUTE run directory before any pipeline node starts.

Previously this happened inside v2's ship node (py_ship.py), which meant
nothing else in the pipeline — nor Start_MUTE.sh itself — knew the run
directory until the ship node started (step 5 of 6) and broadcast it over
/run_directory. Everything computed earlier (route optimization output,
node logs) had to land in a scratch temp dir first and get copied in after
the fact. Doing this once, upfront, in bash, lets every node and script read
MUTE_RUN_DIR directly from the environment from the start.

run_id is a deterministic CRC32 of version/source/timestamp — mirrors the
formula the ship node used to compute internally — so no cross-process
coordination is needed to reproduce a given run's ID.

Usage:
    python3 tools/make_run_dir.py <version> <source_mode>
        <version>     v1 or v2
        <source_mode> test or simulator (mapped to 'test'/'sim' in the folder name)

Prints the created run directory's absolute path to stdout, nothing else.
"""
import sys
import zlib
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def compute_run_id(version: str, source: str, timestamp: str) -> str:
    digest = zlib.crc32(f'{version}_{source}_{timestamp}'.encode())
    return f'{digest % 1_000_000:06d}'


def main() -> None:
    if len(sys.argv) != 3:
        print("Usage: python3 tools/make_run_dir.py <version> <source_mode>", file=sys.stderr)
        sys.exit(1)

    version, source_mode = sys.argv[1], sys.argv[2]
    source = 'sim' if source_mode == 'simulator' else 'test'
    timestamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    run_id = compute_run_id(version, source, timestamp)

    runs_base = REPO_ROOT / 'Runs'
    runs_base.mkdir(exist_ok=True)
    run_dir = runs_base / f'Run_{version}_{source}_{timestamp}_{run_id}'
    run_dir.mkdir(exist_ok=True)
    (run_dir / 'logs').mkdir(exist_ok=True)

    print(run_dir)


if __name__ == "__main__":
    main()

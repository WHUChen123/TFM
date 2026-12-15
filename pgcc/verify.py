"""Reconstruct each paper split and verify its original row and column IDs."""

import argparse
import hashlib
import json
from pathlib import Path

from .context import DATASETS, read_context


def index_hash(arrays):
    h = hashlib.sha256()
    for name in sorted(arrays):
        ids = arrays[name]
        h.update(f"{name}:{len(ids)}".encode())
        h.update(ids.astype("<i8").tobytes())
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="*", help="Dataset names, defaults to all")
    parser.add_argument("--data", type=Path, default=Path("data"))
    args = parser.parse_args()
    expected = json.loads(Path(__file__).with_name("indices.json").read_text())
    for name in args.datasets or DATASETS:
        if name not in DATASETS:
            parser.error("Unknown dataset " + name)
        c = read_context(args.data, name, "paper")
        ids = c.indices()
        if index_hash(ids) != expected[name]:
            raise SystemExit(f"{name}: paper split or feature IDs changed")
        print(
            f"{name:14} Full={len(c.full):5} x {len(c.col_ids):4}  U={len(c.U):4}  "
            f"P={len(c.P):3}  A={len(c.A):4}  T={len(c.T):4}  OK",
            flush=True,
        )


if __name__ == "__main__":
    main()

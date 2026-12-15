"""Read the published row table. Use release.json and split_<seed>.npz to map rows."""

import json
from pathlib import Path

import numpy as np


def load(root, slug):
    base = Path(root) / slug
    release = json.loads((base / "release.json").read_text())
    y = np.load(base / "y.npy", mmap_mode="r")
    if release["storage"] == "dense":
        return np.load(base / "X.npy", mmap_mode="r"), y
    from scipy.sparse import csr_matrix

    arrays = [
        np.load(base / f"{name}.npy", mmap_mode="r") for name in ("data", "indices", "indptr")
    ]
    return csr_matrix(tuple(arrays), shape=tuple(release["shape"]), copy=False), y

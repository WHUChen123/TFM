"""Materialize only the rows and features needed by this experiment."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np

from data_prep.fetch import CONFIG, digest
from data_prep.io import load

from .selector import block, rank_features, stratified

CFG = json.loads((Path(__file__).resolve().parents[1] / "protocol.json").read_text())
DATASETS = CONFIG["datasets"]


@dataclass
class Context:
    X: np.ndarray
    y: np.ndarray
    row_ids: np.ndarray
    col_ids: np.ndarray
    full: np.ndarray
    U: np.ndarray
    P: np.ndarray
    T: np.ndarray
    A: np.ndarray
    rank: np.ndarray
    sources: list
    sampling_s: float = 0.0

    def ranked(self):
        return rank_features(
            self.X, self.rank, self.y, CFG, CFG["teacher_width"], np.random.default_rng(CFG["seed"])
        )

    def indices(self):
        arrays = {
            key: self.row_ids[getattr(self, key)] for key in ("full", "U", "P", "T", "A", "rank")
        }
        arrays["features"] = self.col_ids
        return arrays

    def fingerprint(self):
        h = hashlib.sha256(json.dumps(self.sources).encode())
        for name, ids in self.indices().items():
            h.update(f"{name}:{len(ids)}".encode())
            h.update(ids.astype("<i8").tobytes())
        return h.hexdigest()


def construct(X, y, split, sources, mode="paper"):
    seed = CFG["seed"]
    rng = np.random.default_rng(seed)
    full = split["U"]
    features = np.arange(X.shape[1])
    if len(full) > CFG["full_rows"]:
        full = rng.choice(full, CFG["full_rows"], replace=False)
        if len(features) > CFG["full_width"]:
            features = np.sort(rng.choice(features, CFG["full_width"], replace=False))
    rng = np.random.default_rng(seed)
    if mode == "paper":
        P = stratified(full, y, len(split["P"]), rng)
        U = full[~np.isin(full, P)]
    elif mode == "separate":
        P, U = split["P"], full
    else:
        raise ValueError(mode)
    T = split["T"]
    active = np.concatenate((U, P, T))
    ids = np.unique(active)
    if len(ids) != len(active):
        raise ValueError("Candidate, probe and test rows must be disjoint")
    # Shared IDs are computed once, but drawing them is part of each consumer's setup.
    start = perf_counter()
    A = stratified(U, y, CFG["reference_rows"], rng)
    rank = stratified(U, y, CFG["mi_rows"], rng)
    sampling_s = perf_counter() - start
    classes = np.unique(y[T])
    for part in (U, P, A, rank):
        if not np.array_equal(np.unique(y[part]), classes):
            raise ValueError("Missing class in split")
    matrix = block(X, ids, features)
    if not np.isfinite(matrix).all():
        raise ValueError("Nonfinite data in experimental projection")
    return Context(
        matrix,
        y[ids],
        ids,
        features,
        *(np.searchsorted(ids, v) for v in (full, U, P, T, A, rank)),
        sources,
        sampling_s,
    )


def read_context(root, slug, mode):
    folder = Path(root) / slug
    manifest = json.loads((folder / "release.json").read_text())
    if manifest["fingerprint"]["specification"] != DATASETS[slug]:
        raise ValueError("Data configuration changed. Prepare in a fresh data directory.")
    split_path = folder / ("split_%d.npz" % CFG["seed"])
    if digest(split_path) != manifest["splits"][str(CFG["seed"])]["sha256"]:
        raise ValueError("Split checksum mismatch")
    with np.load(split_path) as split:
        return construct(*load(root, slug), split, manifest["fingerprint"]["files"], mode)

"""Deterministic stratification on original record indices."""

import numpy as np


def counts_for_sample(counts, n):
    """Largest remainder allocation with at least one record per class."""
    if n > counts.sum() or n < counts.size or np.any(counts < 1):
        raise ValueError(f"Cannot cover all classes in {n} rows from {counts}")
    expected = n * (counts / counts.sum())
    counts_out = np.clip(np.floor(expected).astype(np.int64), 1, counts)
    while counts_out.sum() < n:
        counts_out[np.argmax(np.where(counts_out < counts, expected - counts_out, -np.inf))] += 1
    while counts_out.sum() > n:
        counts_out[np.argmax(np.where(counts_out > 1, counts_out - expected, -np.inf))] -= 1
    return counts_out


def sample_group(y, offset, requested, rng):
    classes, counts = np.unique(y, return_counts=True)
    allocations = {}
    # Allocate each class before consuming any RNG state. Small, held-out sets
    # get their full class support even when all published rows are assigned.
    for key, size in requested.items():
        allocations[key] = counts_for_sample(counts, size)
        counts -= allocations[key]
    out = {key: [] for key in requested}
    for c_idx, c in enumerate(classes):
        ids = np.flatnonzero(y == c)
        rng.shuffle(ids)
        start = 0
        for key, alloc in allocations.items():
            stop = start + alloc[c_idx]
            out[key].append(ids[start:stop] + offset)
            start = stop
    result = {key: np.concatenate(arrays) for key, arrays in out.items()}
    for arr in result.values():
        rng.shuffle(arr)
    return result


def make_split(y, spec, seed, reference_size, rank_sample_size):
    rng = np.random.default_rng(seed)
    cut = spec["train_end"]
    sizes = spec["sizes"]
    if cut is None:
        ids = sample_group(y, 0, {key: sizes[key] for key in ("P", "V", "T", "U")}, rng)
    else:
        ids = sample_group(y[:cut], 0, {key: sizes[key] for key in ("P", "V", "U")}, rng)
        ids.update(sample_group(y[cut:], cut, {"T": sizes["T"]}, rng))
    u = ids["U"]
    for key, n in (("A", reference_size), ("rank", rank_sample_size)):
        sampled = sample_group(y[u], 0, {key: min(n, u.size)}, rng)
        ids[key] = u[sampled[key]]
    validate(y, ids, spec)
    return ids


def validate(y, ids, spec):
    k = spec["classes"]
    for key, values in ids.items():
        if np.unique(y[values]).size != k or np.unique(values).size != values.size:
            raise ValueError(f"Repeated rows or missing classes in {key}")
        if key in spec["sizes"] and len(values) != spec["sizes"][key]:
            raise ValueError(f"Wrong size for {key}")
    union = np.concatenate([ids[key] for key in ("U", "P", "V", "T")])
    if len(np.unique(union)) != len(union):
        raise ValueError("Split overlap")
    for key in ("A", "rank"):
        if not np.isin(ids[key], ids["U"], assume_unique=True).all():
            raise ValueError(f"{key} falls outside U")
    cut = spec["train_end"]
    if cut is not None and (
        ids["T"].min() < cut or any(ids[s].max() >= cut for s in ("P", "V", "U"))
    ):
        raise ValueError("Crossed official release boundary")

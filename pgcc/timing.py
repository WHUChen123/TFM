"""Charge context construction once, then every request exactly once."""

from math import fsum, isfinite
from statistics import mean

TIMING_VERSION = 2


def summarize(selection_setup_s, fixed_fit_s, requests, batch_size):
    if not requests:
        raise ValueError("At least one request is required")
    if any(not isfinite(v) or v < 0 for v in (selection_setup_s, fixed_fit_s)):
        raise ValueError("Invalid preparation duration")
    warm = []
    for i, entry in enumerate(requests):
        n = len(entry["query"])
        if not 0 < n <= batch_size or (i < len(requests) - 1 and n != batch_size):
            raise ValueError("Invalid request size")
        if not isfinite(entry["ms"]) or not 0 <= entry["selection_ms"] <= entry["ms"]:
            raise ValueError("Invalid request duration")
        eligible = i > 0 and n == batch_size
        if entry["warm"] != eligible:
            raise ValueError("Invalid warm request flag")
        if eligible:
            warm.append(entry["ms"])
    setup_s = selection_setup_s + fixed_fit_s
    online_s = fsum(e["ms"] for e in requests) / 1000
    total_s = setup_s + online_s
    return dict(
        batches=len(requests),
        selection_setup_s=selection_setup_s,
        fixed_fit_s=fixed_fit_s,
        setup_s=setup_s,
        online_selection_s=fsum(e["selection_ms"] for e in requests) / 1000,
        online_s=online_s,
        total_s=total_s,
        amortized_ms=1000 * total_s / len(requests),
        first_ms=1000 * setup_s + requests[0]["ms"],
        warm_batches=len(warm),
        warm_ms=mean(warm) if warm else None,
    )

"""Aggregate only compatible runs. No missing measurements are imputed."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import numpy as np

from .context import CFG, DATASETS
from .models import WEIGHTS
from .run import AXES, MAIN
from .timing import TIMING_VERSION, summarize

LABELS = {"tabpfn35": "TabPFN-3.5", "tabiclv2": "TabICLv2", "tabdpt": "TabDPT-Turbo v1.2"}
EPS = CFG["epsilon"]


def validate(path, row):
    folder = path.parent
    if row.get("timing_version") != TIMING_VERSION:
        raise ValueError(f"Legacy timing in {path}. Rerun with a fresh --output directory.")
    with np.load(folder / "test.npz") as t, np.load(folder / "indices.npz") as idx:
        if not np.array_equal(t["ids"], idx["T"][: row["queries"]]):
            raise ValueError(f"Unexpected test IDs in {path}")
        test_ids = t["ids"].tolist()
        if len(t["truth"]) != row["queries"] or row["errors"] != int(
            (t["truth"] != t["predictions"]).sum()
        ):
            raise ValueError(f"Prediction mismatch in {path}")
        if not row["limit"] and len(t["ids"]) != DATASETS[row["dataset"]]["sizes"]["T"]:
            raise ValueError(f"Test set truncated in {path}")
        if np.intersect1d(idx["U"], idx["P"]).size or not np.isin(idx["A"], idx["U"]).all():
            raise ValueError(f"Invalid probe partition in {path}")
    entries = [json.loads(line) for line in (folder / "requests.jsonl").read_text().splitlines()]
    if [q for entry in entries for q in entry["query"]] != test_ids:
        raise ValueError(f"Incorrect request sequence in {path}")
    if not 0 <= row["sampling_s"] <= row["selection_setup_s"]:
        raise ValueError(f"Sampling duration outside setup in {path}")
    timings = summarize(row["selection_setup_s"], row["fixed_fit_s"], entries, CFG["batch"])
    for key, expected in timings.items():
        actual = row[key]
        if expected is None or actual is None:
            if actual != expected:
                raise ValueError(f"Missing or unexpected {key} in {path}")
        elif not np.isclose(actual, expected, rtol=1e-10, atol=1e-10):
            raise ValueError(f"Timing mismatch for {key} in {path}")
    if not np.allclose(
        np.median([e["shape"] for e in entries], axis=0), [row["median_rows"], row["median_cols"]]
    ):
        raise ValueError(f"Shape mismatch in {path}")


def collect(base):
    records, checks = {}, {}
    for path in sorted(base.glob("*/*/*/metrics.json")):
        row = json.loads(path.read_text())
        validate(path, row)
        m, d, method = row["model"], row["dataset"], row["method"]
        if row["identity"]["protocol"] != CFG or row["split"] != base.name:
            raise ValueError(f"Protocol mismatch in {path}")
        if base.parent.name == "runs" and (
            m not in WEIGHTS or row["identity"]["quick"] or row["limit"]
        ):
            raise ValueError("Debug runs may not enter the paper report")
        keys = [
            (("data", d), row["data_sha256"]),
            (("environment", m), row["identity"]),
            (("limit",), row["limit"]),
        ]
        if row["profile_sha256"]:
            keys.append((("profile", m), row["profile_sha256"]))
        for key, val in keys:
            if checks.setdefault(key, val) != val:
                raise ValueError(f"Incompatible {key} in {path}")
        key = m, d, method, row["epsilon"]
        if key in records:
            raise ValueError(f"Duplicate result {path}")
        records[key] = row
    return records


def write_csv(dest, header, rows):
    with dest.open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def aggregate(records, m, method, eps, datasets, key):
    values = [records.get((m, d, method, eps), {}).get(key) for d in datasets]
    if None in values:
        return None
    return values


def figures(records, dest):
    timed = CFG["timed"]
    grid = CFG["sweep_epsilon"]
    ablation, sweep = {}, {}
    for m in LABELS:
        a = [aggregate(records, m, k, EPS, timed, "errors") for k in AXES]
        if all(a):
            ablation[m] = [sum(v) for v in a]
        e = [aggregate(records, m, "ours", eps, timed, "errors") for eps in grid]
        t = [aggregate(records, m, "ours", eps, timed, "amortized_ms") for eps in grid]
        if all(e) and all(t):
            sweep[m] = [sum(v) for v in e], [mean(v) for v in t]
    if not (ablation or sweep):
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if ablation:
        write_csv(dest / "fig2.csv", ["model", *AXES], ([m, *v] for m, v in ablation.items()))
        fig, axes = plt.subplots(
            1,
            len(ablation),
            figsize=(4.5 * len(ablation), 3.7),
            squeeze=False,
            layout="constrained",
        )
        for ax, (m, values) in zip(axes[0], ablation.items()):
            bars = ax.bar(
                ["KNN\nonly", "Columns\nonly", "Rows\nonly", "Joint"],
                values,
                color=["#aec5df", "#83b5aa", "#fcba72", "#254d81"],
                width=0.72,
            )
            for label, val in zip(ax.bar_label(bars, padding=3), values):
                if val == min(values):
                    label.set_fontweight("bold")
            ax.set(title=LABELS[m], ylabel="Total test errors", ylim=(0, max(values) * 1.15 + 1))
            ax.spines[["top", "right"]].set_visible(False)
        fig.savefig(dest / "fig2.pdf")
        plt.close(fig)
    if sweep:
        write_csv(
            dest / "fig3.csv",
            ["model", "epsilon", "total_errors", "mean_amortized_ms_5"],
            ([m, *v] for m, series in sweep.items() for v in zip(grid, *series)),
        )
        fig, axes = plt.subplots(
            1, len(sweep), figsize=(5.2 * len(sweep), 3.7), squeeze=False, layout="constrained"
        )
        for ax, (m, (errors, latency)) in zip(axes[0], sweep.items()):
            right = ax.twinx()
            ax.plot(grid, errors, "o-", color="#254d81")
            right.plot(grid, latency, "s--", color="#c45619")
            ax.axvline(EPS, color="0.5", ls=":", zorder=0)
            ax.set(title=LABELS[m], xlabel="Tolerance ε (nats)", xticks=grid)
            ax.set_ylabel("Total test errors", color="#254d81")
            right.set_ylabel("Amortized time (ms/batch)", color="#c45619")
        fig.savefig(dest / "fig3.pdf")
        plt.close(fig)


def report(base, strict=False):
    records = collect(base)
    if not records:
        raise SystemExit(f"No completed runs in {base}")
    dest = base / "report"
    dest.mkdir(exist_ok=True)
    fields = (
        "model dataset method epsilon queries errors median_rows median_cols timing_version "
        "batches amortized_ms total_s first_ms setup_s selection_setup_s sampling_s fixed_fit_s "
        "online_s online_selection_s warm_batches warm_ms"
    ).split()
    write_csv(dest / "measurements.csv", fields, ([r[k] for k in fields] for r in records.values()))
    print("Wrote", dest / "measurements.csv", len(records), "runs")
    if base.parent.name == "checks":
        return
    models = [m for m in LABELS if any(k[0] == m for k in records)]
    missing = [
        (m, d, k) for m in LABELS for d in DATASETS for k in MAIN if (m, d, k, EPS) not in records
    ]
    write_csv(dest / "missing.csv", ["model", "dataset", "method"], missing)
    contexts, errors, means = [], [], []
    for d, spec in DATASETS.items():
        sizes, counts = [spec["name"]], [spec["name"]]
        for m in models:
            for method in MAIN:
                val = records.get((m, d, method, EPS))
                sizes.append(f"{val['median_rows']:g} × {val['median_cols']:g}" if val else "")
                counts.append(val["errors"] if val else "")
        contexts.append(sizes)
        errors.append(counts)
    for m in models:
        for method in MAIN:
            e = aggregate(records, m, method, EPS, DATASETS, "errors")
            times = [
                aggregate(records, m, method, EPS, CFG["timed"], key)
                for key in ("amortized_ms", "warm_ms", "setup_s")
            ]
            means.append([m, method, mean(e) if e else "", *(mean(t) if t else "" for t in times)])
    head = ["dataset", *(f"{m}_{k}" for m in models for k in MAIN)]
    write_csv(dest / "table1.csv", head, contexts)
    write_csv(dest / "table2.csv", head, errors)
    write_csv(
        dest / "means.csv",
        [
            "model",
            "method",
            "mean_errors_15",
            "mean_amortized_ms_5",
            "mean_warm_ms_5",
            "mean_setup_s_5",
        ],
        means,
    )
    figures(records, dest)
    print(len(missing), "of 180 main results missing")
    if strict and missing:
        raise SystemExit("Main comparison incomplete. See missing.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--split", choices=["paper", "separate"], default="paper")
    parser.add_argument("--checks", action="store_true")
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    report(args.output / ("checks" if args.checks else "runs") / args.split, args.strict)

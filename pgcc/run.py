"""Run predictions, persist source coordinates and record every measured request."""

import argparse
import gc
import json
import traceback
from pathlib import Path
from time import perf_counter

import numpy as np

from data_prep.fetch import digest

from .context import CFG, DATASETS, read_context
from .models import WEIGHTS, create
from .profile import identity, save, surface
from .selector import Selector, block
from .timing import TIMING_VERSION, summarize

AXES = {"knn": (), "columns": (1,), "rows": (0,), "ours": (0, 1)}
MAIN = ("full", "global", "vip", "ours")


def use_full(data, method):
    return method == "full" or (
        len(data.full) <= CFG["reference_rows"] and data.X.shape[1] <= CFG["teacher_width"]
    )


def fixed(model, data, slug, method, out):
    features = np.arange(data.X.shape[1])
    # Table 1 gives WDBC all 313 rows for all fixed methods.
    if use_full(data, method):
        return data.full, features
    if method == "global":
        return data.A, data.ranked()
    from .vip import select_vip

    width = min(len(features), CFG["vip_widths"].get(slug, CFG["teacher_width"]))
    idx, cols = select_vip(
        model,
        data.X,
        data.y,
        rows=len(data.A),
        cols=width,
        seconds=CFG["vip_seconds"],
        out=out / "vip",
        pool_ids=data.U,
        probe_ids=data.P,
    )
    if len(np.unique(idx)) != len(data.A) or len(np.unique(cols)) != width:
        raise ValueError("VIP-COP did not achieve the requested context shape")
    return data.U[idx], cols


def prepare_selector(model, data):
    cols = data.ranked()
    model.fit(block(data.X, data.A, cols), data.y[data.A], phase="probe")
    targets = model.predict_proba(block(data.X, data.P, cols), phase="probe").astype(float)
    if not np.array_equal(model.classes_, np.arange(targets.shape[1])):
        raise ValueError("Unexpected class order")
    targets /= targets.sum(axis=1, keepdims=True)
    return Selector(data.X, data.y, data.U, data.P, data.A, cols, targets, CFG, CFG["seed"])


def evaluate(args, slug, data, method, epsilon, out, profile, meta):
    model = create(args)
    dynamic = method in AXES
    sampling_s = (
        data.sampling_s if dynamic or (method == "global" and not use_full(data, method)) else 0.0
    )
    model.synchronize()
    start = perf_counter()
    if dynamic:
        selector = prepare_selector(model, data)
    else:
        rows, cols = fixed(model, data, slug, method, out)
    model.synchronize()
    selected = perf_counter()
    selection_setup_s = sampling_s + (selected - start)
    fixed_fit_s = 0.0
    if dynamic:
        np.savez(
            out / "probes.npz",
            ids=data.row_ids[data.P],
            features=data.col_ids[selector.cols],
            probabilities=selector.targets,
        )
    else:
        model.fit(block(data.X, rows, cols), data.y[rows], phase="final", cache=True)
        model.synchronize()
        fixed_fit_s = perf_counter() - selected
        np.savez(out / "fixed.npz", rows=data.row_ids[rows], features=data.col_ids[cols])
    times, shapes, predictions = [], [], []
    size = CFG["batch"]
    test = data.T[: args.limit * size] if args.limit else data.T
    with (out / "requests.jsonl").open("w", encoding="utf8") as stream:
        for offset in range(0, len(test), size):
            ids = test[offset : offset + size]
            model.synchronize()
            start = perf_counter()
            selection_ms = 0.0
            if dynamic:
                batch = selector.initial(block(data.X, ids, selector.cols))
                rows, cols, trace = batch.select(profile, epsilon, AXES[method])
                selection_ms = (perf_counter() - start) * 1000
                model.fit(block(data.X, rows, cols), data.y[rows], phase="final")
            probs = model.predict_proba(block(data.X, ids, cols), phase="final")
            pred = model.classes_[probs.argmax(axis=1)]
            model.synchronize()
            ms = (perf_counter() - start) * 1000
            warm = offset > 0 and len(ids) == size
            predictions.append(pred)
            shapes.append((len(rows), len(cols)))
            entry = dict(
                query=data.row_ids[ids].tolist(),
                shape=shapes[-1],
                ms=ms,
                warm=warm,
                selection_ms=selection_ms,
            )
            # Avoid retaining every search trace in memory.
            times.append(entry.copy())
            if dynamic:
                if not np.isin(rows, data.U).all():
                    raise ValueError("Selected rows outside U")
                first = trace[0]
                first["rows"] = data.row_ids[first["rows"]].tolist()
                first["columns"] = data.col_ids[first["columns"]].tolist()
                first["probe_ids"] = data.row_ids[first["probe_ids"]].tolist()
                entry.update(
                    rows=data.row_ids[rows].tolist(),
                    features=data.col_ids[cols].tolist(),
                    search=trace,
                )
            stream.write(json.dumps(entry, allow_nan=False) + "\n")
    predictions = np.concatenate(predictions)
    truth = data.y[test]
    np.savez(out / "test.npz", ids=data.row_ids[test], truth=truth, predictions=predictions)
    audit = model.audit()
    if "checkpoint" in audit:
        audit["checkpoint"] = {k: v for k, v in audit["checkpoint"].items() if k != "path"}
    save(out / "audit.json", audit)
    result = dict(
        **meta,
        queries=len(test),
        sampling_s=sampling_s,
        errors=int(np.sum(predictions != truth)),
        median_rows=float(np.median(np.array(shapes)[:, 0])),
        median_cols=float(np.median(np.array(shapes)[:, 1])),
        **summarize(selection_setup_s, fixed_fit_s, times, size),
    )
    save(out / "metrics.json", result)
    print(
        slug,
        args.model,
        method,
        epsilon,
        result["errors"],
        "errors /",
        len(test),
        "queries",
        f"{result['amortized_ms']:.2f} ms/batch incl. setup",
        flush=True,
    )


def plan(args):
    for slug in args.datasets:
        methods = list(args.methods)
        if args.figures and slug in CFG["timed"]:
            methods += list(AXES)
        for method in dict.fromkeys(methods):
            grid = (
                CFG["sweep_epsilon"]
                if (args.figures and slug in CFG["timed"] and method == "ours")
                else [CFG["epsilon"]]
            )
            for epsilon in grid:
                yield slug, method, epsilon


def run(args):
    info = identity(args)
    if args.profile_only:
        print(surface(args, info)[1])
        return
    jobs = list(plan(args))
    profile = profile_hash = None
    if any(method in AXES and method != "knn" for _, method, _ in jobs):
        profile, path = surface(args, info)
        profile_hash = digest(path)
    kind = "checks" if args.quick or args.limit or args.model == "demo" else "runs"
    base = args.output / kind / args.split / args.model
    failures = []
    previous = None
    for slug, method, eps in jobs:
        out = base / slug / (f"ours-{eps:.2f}" if method == "ours" else method)
        out.mkdir(parents=True, exist_ok=True)
        try:
            if previous != slug:
                data = read_context(args.data, slug, args.split)
                previous = slug
            meta = dict(
                timing_version=TIMING_VERSION,
                dataset=slug,
                model=args.model,
                method=method,
                epsilon=eps,
                split=args.split,
                identity=info,
                data_sha256=data.fingerprint(),
                sources=data.sources,
                limit=args.limit,
                profile_sha256=profile_hash if AXES.get(method) else None,
            )
            record = out / "metrics.json"
            if record.exists():
                old = json.loads(record.read_text())
                if any(old.get(k) != v for k, v in meta.items()):
                    raise ValueError("Incompatible run. Use a different --output directory.")
                print("Reusing", out)
                continue
            np.savez(out / "indices.npz", **data.indices())
            evaluate(args, slug, data, method, eps, out, profile, meta)
            (out / "failure.txt").unlink(missing_ok=True)
        except Exception:
            error = traceback.format_exc()
            print(error, flush=True)
            if not (out / "metrics.json").exists():
                (out / "failure.txt").write_text(error, encoding="utf8")
            failures.append(str(out))
        finally:
            gc.collect()
    if failures:
        raise SystemExit("Failed jobs: " + ", ".join(failures))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", required=True, choices=[*WEIGHTS, "demo"])
    cli.add_argument("--device", default="cpu")
    cli.add_argument("--checkpoint", type=Path)
    cli.add_argument("--datasets", choices=[*DATASETS, "all", "timed"], nargs="+", default=["wdbc"])
    cli.add_argument(
        "--methods",
        choices=[*MAIN, "knn", "columns", "rows"],
        nargs="+",
        default=["full", "global", "ours"],
    )
    cli.add_argument("--split", choices=["paper", "separate"], default="paper")
    cli.add_argument("--data", type=Path, default=Path("data"))
    cli.add_argument("--output", type=Path, default=Path("results"))
    cli.add_argument("--limit", type=int, help="Debug only, at most N query batches")
    cli.add_argument("--quick", action="store_true", help="WDBC only, use a tiny debug grid")
    cli.add_argument(
        "--figures", action="store_true", help="Add ablations and sweep on timed datasets"
    )
    cli.add_argument("--profile-only", action="store_true")
    args = cli.parse_args()
    if args.datasets == ["all"]:
        args.datasets = list(DATASETS)
    elif args.datasets == ["timed"]:
        args.datasets = CFG["timed"]
    elif "timed" in args.datasets or "all" in args.datasets:
        cli.error("Use all or timed by itself")
    if args.quick and args.datasets != ["wdbc"]:
        cli.error("--quick only covers WDBC")
    if args.limit is not None and args.limit < 1:
        cli.error("--limit must be positive")
    if args.model == "demo" and "vip" in args.methods and args.datasets != ["wdbc"]:
        cli.error("Use a real backbone for VIP-COP optimization")
    run(args)


if __name__ == "__main__":
    main()

"""Device-local fit plus predict timing, measured separately from the test set."""

import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np

from .context import CFG
from .models import WEIGHTS, create
from .selector import Profile


def save(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8")
    tmp.replace(path)


def identity(args):
    info = dict(
        model=args.model,
        device=args.device,
        quick=args.quick,
        protocol=CFG,
        cpu=platform.processor() or platform.machine(),
        python=platform.python_version(),
        packages={k: version(k) for k in ("numpy", "scipy", "scikit-learn", "hnswlib")},
    )
    if args.model != "demo":
        import torch

        package = {"tabiclv2": "tabicl", "tabpfn35": "tabpfn", "tabdpt": "tabdpt"}[args.model]
        info["packages"].update(torch=version("torch"), backbone=version(package))
        info.update(checkpoint=WEIGHTS[args.model][3], cuda=torch.version.cuda)
        if args.device.startswith("cuda"):
            info["gpu"] = torch.cuda.get_device_name(args.device)
    return info


def measure(args, info, dest):
    model = create(args)
    rng = np.random.default_rng(CFG["seed"])
    rows = [32, 256] if args.quick else [2**k for k in range(5, 13)]
    cols = [4, 32] if args.quick else [2**k for k in range(2, 8)]
    repeats = 1 if args.quick else CFG["profile_repetitions"]
    samples, seconds = [], []
    for n in rows:
        series = []
        for d in cols:
            x = rng.standard_normal((n + CFG["batch"], d)).astype("float32")
            y = np.arange(n) % 2
            times = []
            for _ in range(repeats + 1):
                model.synchronize()
                start = perf_counter()
                model.fit(x[:n], y, phase="latency")
                model.predict_proba(x[n:], phase="latency")
                model.synchronize()
                times.append(perf_counter() - start)
            samples.append(dict(rows=n, cols=d, seconds=times))
            series.append(float(np.median(times[1:])))
        seconds.append(series)
        print("Profile", args.model, n, "rows", flush=True)
    save(dest, dict(identity=info, rows=rows, cols=cols, seconds=seconds, samples=samples))


def surface(args, info):
    key = hashlib.sha256(json.dumps(info, sort_keys=True).encode()).hexdigest()[:16]
    dest = args.output / "profiles" / f"{args.model}-{key}.json"
    if not dest.exists():
        measure(args, info, dest)
    table = json.loads(dest.read_text())
    if table["identity"] != info:
        raise ValueError("Incompatible latency profile")
    return Profile(table), dest

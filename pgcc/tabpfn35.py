"""Frozen TabPFN interface with per-phase API and actual architecture counters."""

from __future__ import annotations

import hashlib
import json
import platform
import struct
import time
from collections import Counter
from contextlib import ExitStack, contextmanager
from functools import lru_cache, wraps
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

import numpy as np

PHASES = ("probe", "search", "final", "validation", "diagnostic", "vip_optimization", "latency")
ROOT = Path(__file__).resolve().parents[1]


@lru_cache(maxsize=16)
def _checkpoint(path, size, mtime_ns):
    with open(path, "rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
        stream.seek(0)
        length = struct.unpack("<Q", stream.read(8))[0]
        header = json.loads(stream.read(length))["__metadata__"]
    return {
        "sha256": digest.hexdigest(),
        "bytes": size,
        "path": str(path),
        "architecture": json.loads(header["architecture_name"]),
        "inference_config": json.loads(header["inference_config"]),
    }


def checkpoint_info(path):
    path = Path(path).resolve(strict=True)
    stat = path.stat()
    return _checkpoint(path, stat.st_size, stat.st_mtime_ns)


class FrozenTFM:
    """One instance per serial job. Fitted contexts can serve repeated query batches."""

    def __init__(self, checkpoint, seed, device, precision, threads=None):
        import torch

        protocol = json.loads((ROOT / "protocol.json").read_text(encoding="utf-8-sig"))
        self.info = checkpoint_info(checkpoint)
        if (
            self.info["sha256"] != protocol["checkpoint_sha256"]
            or self.info["architecture"] != "tabpfn_v3_5"
        ):
            raise ValueError("Unexpected checkpoint identity")
        if version("tabpfn") != "10.1.0":
            raise ValueError("This adapter was pinned to tabpfn==10.1.0")
        self.seed, self.device, self.precision = int(seed), str(device), precision
        self.threads = int(threads or protocol["threads"])
        self.members = int(protocol["members"])
        if self.members != 1:
            raise ValueError("Protocol requires exactly one ensemble member")
        torch.set_num_threads(self.threads)
        self.events = []
        self.clf = None
        self.classes_ = None

    def synchronize(self):
        import torch

        if self.device.startswith("cuda"):
            torch.cuda.synchronize(self.device)

    @contextmanager
    def _track(self, phase, api, X):
        from tabpfn.architectures.tabpfn_v3_5 import TabPFNV3p5

        if phase not in PHASES or phase == "search":
            raise ValueError(f"Forbidden model phase {phase!r}")
        counts = Counter()
        shapes = []
        event = {
            "phase": phase,
            "api": api,
            "input_shape": list(X.shape),
            "counts": counts,
            "forward_input_shapes": shapes,
            "fit_mode": self.clf.fit_mode,
            "status": "attempted",
        }

        def observed(method, name):
            @wraps(method)
            def call(instance, *args, **kwargs):
                counts[name] += 1
                if name == "architecture_forward":
                    x = args[0] if args else kwargs.get("x")
                    if isinstance(x, dict):
                        x = x.get("main")
                    shapes.append(list(x.shape) if x is not None else None)
                    if kwargs.get("return_kv_cache", False):
                        counts["cache_build_forward"] += 1
                    if kwargs.get("kv_cache") is not None:
                        counts["cache_use_forward"] += 1
                return method(instance, *args, **kwargs)

            return call

        self.synchronize()
        started = time.perf_counter()
        self.events.append(event)
        with ExitStack() as stack:
            for method, name in (
                ("forward", "architecture_forward"),
                ("_process_col_chunk", "column_encoding_blocks"),
                ("_process_row_chunk", "row_encoding_blocks"),
            ):
                original = getattr(TabPFNV3p5, method)
                stack.enter_context(patch.object(TabPFNV3p5, method, observed(original, name)))
            try:
                yield
                self.synchronize()
                event["status"] = "completed"
            except Exception as exc:
                event.update(status="failed", error=f"{type(exc).__name__}: {exc}")
                raise
            finally:
                event["elapsed_s"] = time.perf_counter() - started

    def fit(self, X, y, *, phase, cache=False):
        import torch
        from tabpfn import TabPFNClassifier

        fit_mode = "fit_with_cache" if cache else "fit_preprocessors"
        if self.clf is None or self.clf.fit_mode != fit_mode:
            self.clf = TabPFNClassifier(
                model_path=Path(self.info["path"]),
                device=self.device,
                random_state=self.seed,
                inference_precision=getattr(torch, self.precision),
                n_estimators=self.members,
                fit_mode=fit_mode,
                ignore_pretraining_limits=False,
                n_preprocessing_jobs=1,
            )
        self.classes_ = None
        with self._track(phase, "fit", X):
            self.clf.fit(X, y)
            self.classes_ = self.clf.classes_.copy()
        return self

    def predict_proba(self, X, *, phase):
        if self.classes_ is None:
            raise ValueError("Fit a complete context before predicting")
        with self._track(phase, "predict_proba", X):
            prob = self.clf.predict_proba(X)
            if (
                prob.shape != (X.shape[0], len(self.classes_))
                or not np.isfinite(prob).all()
                or np.any(prob < 0)
                or np.any(prob > 1 + 1e-6)
                or not np.allclose(prob.sum(axis=1), 1, atol=1e-6, rtol=1e-5)
            ):
                raise ValueError("Invalid class probabilities")
        return prob

    def audit(self):
        import torch

        counts = {
            phase: {
                "fit": 0,
                "predict_proba": 0,
                "architecture_forward": 0,
                "row_encoding_blocks": 0,
                "column_encoding_blocks": 0,
            }
            for phase in PHASES
        }
        for event in self.events:
            current = counts[event["phase"]]
            current[event["api"]] += 1
            for key, n in event["counts"].items():
                current[key] = current.get(key, 0) + n
        return dict(
            checkpoint=self.info,
            device=self.device,
            gpu=(
                torch.cuda.get_device_name(self.device) if self.device.startswith("cuda") else None
            ),
            precision=self.precision,
            threads=self.threads,
            ensemble_members=self.members,
            seed=self.seed,
            python=platform.python_version(),
            cuda_runtime=torch.version.cuda,
            packages={
                name: version(name)
                for name in ("torch", "tabpfn", "numpy", "scipy", "scikit-learn")
            },
            counts=counts,
            events=list(self.events),
        )

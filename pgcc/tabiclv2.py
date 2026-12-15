"""Single-member TabICLv2 classifier for the common experiment interface."""

import hashlib
import platform
import sys
import time
from collections import Counter
from contextlib import ExitStack, contextmanager
from functools import lru_cache, wraps
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from tabicl import TabICLClassifier
from tabicl._model.embedding import ColEmbedding
from tabicl._model.interaction import RowInteraction
from tabicl._model.tabicl import TabICL

FILENAME = "tabicl-classifier-v2-20260212.ckpt"
CHECKSUM = "bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0"
REVISION = "4dcd344ece2c00be9e831fdd35bed57b5ad83e19"
PHASES = ("probe", "search", "final", "validation", "diagnostic", "vip_optimization", "latency")


@lru_cache(maxsize=8)
def _checkpoint(path, size, mtime_ns):
    with path.open("rb") as f:
        actual = hashlib.file_digest(f, "sha256").hexdigest()
    if actual != CHECKSUM:
        raise ValueError(f"Unexpected classifier checkpoint at {path}")
    return dict(
        path=str(path),
        bytes=size,
        sha256=actual,
        architecture="tabicl_v2",
        repo="jingang/TabICL",
        revision=REVISION,
        published_hard_input_limits=dict(rows=None, features=None),
        inference_config={
            "MAX_NUMBER_OF_SAMPLES": sys.maxsize,
            "MAX_NUMBER_OF_FEATURES": sys.maxsize,
        },
    )


def checkpoint_info(checkpoint):
    path = Path(checkpoint).resolve(strict=True)
    stat = path.stat()
    return _checkpoint(path, stat.st_size, stat.st_mtime_ns)


class FrozenTFM:
    def __init__(self, checkpoint, seed, device, precision, threads=4):
        if version("tabicl") != "2.2.0" or precision != "float32":
            raise ValueError("TabICLv2 experiments require tabicl==2.2.0 and float32")
        self.info = checkpoint_info(checkpoint)
        self.seed, self.device, self.precision, self.threads, self.members = (
            int(seed),
            str(device),
            precision,
            int(threads or 4),
            1,
        )
        torch.set_num_threads(self.threads)
        self.events = []
        self.classes_ = None
        self.clf = None

    def synchronize(self):
        if self.device.startswith("cuda"):
            torch.cuda.synchronize(self.device)

    @contextmanager
    def _track(self, phase, api, X):
        if phase not in PHASES or phase == "search":
            raise ValueError(f"Forbidden model phase {phase}")
        counts = Counter()
        shapes = []
        event = dict(
            phase=phase,
            api=api,
            input_shape=list(X.shape),
            counts=counts,
            forward_input_shapes=shapes,
            fit_mode="kv" if self.clf.kv_cache else "uncached",
            status="attempted",
        )

        def track(fn, metric):
            @wraps(fn)
            def observed(instance, *args, **kwargs):
                counts[metric] += 1
                if metric == "architecture_forward":
                    tensors = [v for v in (*args, *kwargs.values()) if torch.is_tensor(v)]
                    shapes.append(list(tensors[0].shape))
                    if fn.__name__ == "forward_with_cache":
                        counts[
                            "cache_use_forward"
                            if kwargs.get("cache") is not None or kwargs.get("use_cache")
                            else "cache_build_forward"
                        ] += 1
                return fn(instance, *args, **kwargs)

            return observed

        self.synchronize()
        start = time.perf_counter()
        self.events.append(event)
        with ExitStack() as hooks:
            for obj, name, metric in [
                (TabICL, "forward", "architecture_forward"),
                (TabICL, "forward_with_cache", "architecture_forward"),
                (ColEmbedding, "_compute_embeddings", "column_encoding_blocks"),
                (ColEmbedding, "_compute_embeddings_with_cache", "column_encoding_blocks"),
                (RowInteraction, "_aggregate_embeddings", "row_encoding_blocks"),
            ]:
                hooks.enter_context(patch.object(obj, name, track(getattr(obj, name), metric)))
            try:
                yield
                self.synchronize()
                event["status"] = "completed"
            except Exception as exc:
                event.update(status="failed", error=f"{type(exc).__name__}: {exc}")
                raise
            finally:
                event["elapsed_s"] = time.perf_counter() - start

    def fit(self, X, y, *, phase, cache=False):
        self.classes_ = None
        self.clf = TabICLClassifier(
            n_estimators=1,
            batch_size=1,
            kv_cache=cache,
            model_path=Path(self.info["path"]),
            allow_auto_download=False,
            checkpoint_version=FILENAME,
            device=self.device,
            use_amp=False,
            use_fa3=False,
            random_state=self.seed,
            n_jobs=self.threads,
        )
        with self._track(phase, "fit", X):
            self.clf.fit(X, y)
            self.classes_ = self.clf.classes_.copy()
        return self

    def predict_proba(self, X, *, phase):
        if self.classes_ is None:
            raise ValueError("Fit a context before prediction")
        with self._track(phase, "predict_proba", X):
            p = self.clf.predict_proba(X)
            if (
                p.shape != (len(X), len(self.classes_))
                or not np.isfinite(p).all()
                or np.any(p < 0)
                or np.any(p > 1 + 1e-6)
                or not np.allclose(p.sum(axis=1), 1, atol=1e-6)
            ):
                raise ValueError("Invalid classifier probabilities")
        return p

    def audit(self):
        counts = {
            phase: dict(
                fit=0,
                predict_proba=0,
                architecture_forward=0,
                row_encoding_blocks=0,
                column_encoding_blocks=0,
            )
            for phase in PHASES
        }
        for event in self.events:
            total = counts[event["phase"]]
            total[event["api"]] += 1
            for name, num in event["counts"].items():
                total[name] = total.get(name, 0) + num
        return dict(
            checkpoint=self.info,
            device=self.device,
            precision=self.precision,
            ensemble_members=self.members,
            seed=self.seed,
            threads=self.threads,
            cuda_runtime=torch.version.cuda,
            python=platform.python_version(),
            gpu=torch.cuda.get_device_name(self.device) if self.device.startswith("cuda") else None,
            packages={
                s: version(s)
                for s in ("tabicl", "torch", "scipy", "numpy", "scikit-learn", "einops")
            },
            counts=counts,
            events=self.events,
        )

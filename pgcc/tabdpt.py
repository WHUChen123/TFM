"""Frozen single-member Layer 6 TabDPT-Turbo v1.2 classifier."""

import hashlib
import json
import platform
import struct
import sys
import time
from collections import Counter
from contextlib import ExitStack, contextmanager
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path

import numpy as np

CHECKPOINT_SHA256 = "06680220fd66c4524051706b98c1c659a674d19d3a766cd0bb276505e99faccd"
PHASES = ("probe", "search", "final", "validation", "diagnostic", "vip_optimization", "latency")
NATIVE_COUNTS = (
    "architecture_forward",
    "column_encoding_blocks",
    "row_encoding_blocks",
    "feature_encoder_calls",
    "label_encoder_calls",
)


@lru_cache(maxsize=4)
def _info(path, size, mtime):
    with open(path, "rb") as stream:
        sha = hashlib.file_digest(stream, "sha256").hexdigest()
        if sha != CHECKPOINT_SHA256:
            raise ValueError("TabDPT checkpoint SHA-256 differs from the pinned release")
        stream.seek(0)
        header = json.loads(stream.read(struct.unpack("<Q", stream.read(8))[0]))
    cfg = json.loads(header["__metadata__"]["cfg"])["model"]
    # The shared scheduler requires numeric bounds. Upstream accepts arbitrary raw
    # width via PCA and unlimited row counts when context_size=None.
    return dict(
        path=str(path),
        bytes=size,
        sha256=sha,
        architecture="tabdpt_v1_2",
        inference_config=dict(
            MAX_NUMBER_OF_SAMPLES=sys.maxsize, MAX_NUMBER_OF_FEATURES=sys.maxsize
        ),
        finite_raw_shape_limit=None,
        model_width=cfg["max_num_features"],
        direct_class_logits=cfg["max_num_classes"],
        layers=cfg["nlayers"],
        attention_scale_saturation_rows=cfg["max_eval_context"],
    )


def checkpoint_info(path):
    path = Path(path).resolve(strict=True)
    st = path.stat()
    return _info(path, st.st_size, st.st_mtime_ns)


class FrozenTFM:
    def __init__(self, checkpoint, seed, device, precision, threads=None):
        import torch

        self.info = checkpoint_info(checkpoint)
        self.seed, self.device, self.precision = int(seed), str(device), precision
        self.threads = int(threads or 4)
        if version("tabdpt") != "1.2.0" or precision != "float32":
            raise ValueError("Expected tabdpt==1.2.0 and float32")
        torch.set_num_threads(self.threads)
        self.members = 1
        self.events = []
        self.clf = None
        self.classes_ = None

    def synchronize(self):
        import torch

        if self.device.startswith("cuda"):
            torch.cuda.synchronize(self.device)

    @contextmanager
    def _rng(self):
        """Isolate randomized PCA and initial parameter allocation from the VIP solver."""
        import torch

        device = torch.device(self.device)
        devices = (
            [device.index if device.index is not None else torch.cuda.current_device()]
            if device.type == "cuda"
            else []
        )
        with torch.random.fork_rng(devices=devices):
            torch.random.default_generator.manual_seed(self.seed)
            for index in devices:
                torch.cuda.default_generators[index].manual_seed(self.seed)
            yield

    @contextmanager
    def _track(self, phase, api, X):
        if phase not in PHASES or phase == "search":
            raise ValueError(f"Forbidden prediction phase {phase!r}")
        counts = Counter()
        event = dict(
            phase=phase,
            api=api,
            input_shape=list(X.shape),
            counts=counts,
            forward_input_shapes=[],
            fit_mode="native_preprocessing",
            status="attempted",
        )
        self.events.append(event)
        self.synchronize()
        start = time.perf_counter()
        try:
            with ExitStack() as stack:
                if api == "predict_proba":
                    model = self.clf.model

                    def forward(_module, args, kwargs):
                        counts["architecture_forward"] += 1
                        event["forward_input_shapes"].append(list(kwargs["x_src"].shape))

                    stack.callback(
                        model.register_forward_pre_hook(forward, with_kwargs=True).remove
                    )

                    def counted(name):
                        def observe(*_):
                            counts[name] += 1

                        return observe

                    stack.callback(
                        model.encoder.register_forward_pre_hook(
                            counted("feature_encoder_calls")
                        ).remove
                    )
                    for layer in model.y_encoders:
                        stack.callback(
                            layer.register_forward_pre_hook(counted("label_encoder_calls")).remove
                        )
                yield event
                self.synchronize()
                event["status"] = "completed"
        except Exception as exc:
            event.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            event["elapsed_s"] = time.perf_counter() - start

    def fit(self, X, y, *, phase, cache=False):
        from tabdpt.classifier import TabDPTClassifier

        self.classes_ = None
        classes, labels = np.unique(y, return_inverse=True)
        with self._rng(), self._track(phase, "fit", X) as event:
            if self.clf is None:
                self.clf = TabDPTClassifier(
                    device=self.device,
                    model_weight_path=self.info["path"],
                    use_flash=False,
                    compile=False,
                    feature_reduction="pca",
                    verbose=False,
                )
                self.clf.model.float().eval()
            self.clf.fit(np.asarray(X, dtype=np.float32), labels)
            event.update(
                cache_requested=bool(cache),
                feature_reduction="pca" if X.shape[1] > self.clf.max_features else None,
            )
            self.classes_ = classes
        return self

    def predict_proba(self, X, *, phase):
        if self.classes_ is None:
            raise ValueError("A fitted context is required")
        with self._rng(), self._track(phase, "predict_proba", X):
            prob = self.clf.predict_proba(
                np.asarray(X, dtype=np.float32), context_size=None, seed=self.seed
            )
            if (
                prob.shape != (len(X), len(self.classes_))
                or not np.isfinite(prob).all()
                or np.any(prob < 0)
                or not np.allclose(prob.sum(axis=1), 1, atol=1e-6)
            ):
                raise ValueError("Invalid TabDPT probability matrix")
        return prob

    def audit(self):
        import torch

        counts = {p: dict.fromkeys(("fit", "predict_proba", *NATIVE_COUNTS), 0) for p in PHASES}
        for event in self.events:
            cur = counts[event["phase"]]
            cur[event["api"]] += 1
            for k, n in event["counts"].items():
                cur[k] += n
        return dict(
            checkpoint=self.info,
            device=self.device,
            gpu=torch.cuda.get_device_name(self.device) if self.device.startswith("cuda") else None,
            precision=self.precision,
            threads=self.threads,
            ensemble_members=1,
            seed=self.seed,
            python=platform.python_version(),
            cuda_runtime=torch.version.cuda,
            packages={
                n: version(n)
                for n in (
                    "torch",
                    "tabdpt",
                    "numpy",
                    "scipy",
                    "scikit-learn",
                    "faiss-cpu",
                    "omegaconf",
                    "safetensors",
                )
            },
            counts=counts,
            events=list(self.events),
            context_size=None,
            feature_reduction="pca",
            cache="fitted preprocessing and model weights; no native encoder KV cache",
            execution="eager float32, one native predict_proba per request",
        )

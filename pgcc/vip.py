"""Run the external VIP-COp optimizer on labeled P with a frozen backbone."""

from __future__ import annotations

import hashlib
import json
import os
import signal
import sys
import threading
import time
import zipfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np

ARCHIVE = Path(os.getenv("VIPCOP_ZIP", "weights/vipcop_author.zip"))
REVISION = "1e0fba5a1a4b283da569a872bebbb7339195c13c596862a41db21123880defc9"
SOURCE = "https://anonymous.4open.science/api/repo/VIP-COp/zip"


class OptimizationTimeout(TimeoutError):
    pass


@contextmanager
def _deadline(seconds, started=None):
    """Arm the earlier budget and restore the outer alarm at its original deadline."""
    end = (time.perf_counter() if started is None else started) + seconds

    def check(*_):
        if time.perf_counter() >= end:
            raise OptimizationTimeout("VIP COP preparation budget exhausted")

    def expire(*_):
        raise OptimizationTimeout("VIP COP preparation budget exhausted")

    check()
    posix = hasattr(signal, "setitimer") and threading.current_thread() is threading.main_thread()
    restore = False
    if posix:
        outer = signal.getitimer(signal.ITIMER_REAL)
        now = time.perf_counter()
        remaining = end - now
        check()
        if outer[0] == 0 or remaining < outer[0]:
            previous = signal.signal(signal.SIGALRM, expire)
            outer = signal.setitimer(signal.ITIMER_REAL, max(1e-6, remaining))
            outer_end = now + outer[0]
            restore = True
    try:
        yield check
        check()
    finally:
        if restore:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous)
            if outer[0]:
                signal.setitimer(
                    signal.ITIMER_REAL, max(1e-6, outer_end - time.perf_counter()), outer[1]
                )


class Wrapper:
    def __init__(self, model, n_classes, check, phase):
        self.model, self.n_classes, self.check, self.phase = model, n_classes, check, phase

    def eval(self):
        return self

    def __call__(self, context_x, y_context, query_x):
        import torch

        x = context_x.detach().cpu().numpy()
        y = (
            y_context.detach().cpu().numpy()
            if torch.is_tensor(y_context)
            else np.asarray(y_context)
        ).reshape(x.shape[:2])
        q = query_x.detach().cpu().numpy()
        p = np.zeros((q.shape[0], x.shape[1], self.n_classes), dtype=np.float32)
        for i in range(x.shape[1]):
            self.check()
            self.model.fit(x[:, i, :], y[:, i], phase=self.phase)
            proba = self.model.predict_proba(q[:, i, :], phase=self.phase)
            p[:, i, :][:, self.model.classes_.astype(int)] = proba
            self.check()
        return torch.as_tensor(p, device=context_x.device)


def _dense(block):
    from scipy import sparse

    if sparse.issparse(block):
        return block.astype(np.float32, copy=False).toarray()
    return np.asarray(block, dtype=np.float32)


def select_vip(
    model,
    X_u,
    y_u,
    X_p=None,
    y_p=None,
    *,
    rows,
    cols,
    seconds,
    out,
    phase="vip_optimization",
    config=None,
    pool_ids=None,
    probe_ids=None,
):
    """Indices address caller's U row order and published column indices.

    config overrides author defaults for debug only. An elapsed budget without
    a complete round raises OptimizationTimeout and persists the evidence.
    """
    start = time.perf_counter()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    old_count = len(model.events)
    if (pool_ids is None) != (probe_ids is None):
        raise ValueError("Pool and probe source row IDs must be supplied together")
    if pool_ids is not None and (X_p is not None or y_p is not None):
        raise ValueError("Source row IDs already identify the probes")
    n, d = (X_u.shape[0] if pool_ids is None else len(pool_ids)), X_u.shape[1]
    n_probes = X_p.shape[0] if probe_ids is None else len(probe_ids)
    rows, cols = min(n, rows), min(d, cols)
    info = dict(
        source=SOURCE,
        archive_sha256=None,
        git_commit=None,
        target=[rows, cols],
        budget_s=seconds,
        budget_scope="VIP imports, source verification, pool selection, dense conversion and author optimization",
        pool_shape=[n, d],
        completed_rounds=0,
        utility="mean true-class probability minus largest rival probability on P",
        importance="author cumulative diagonal ridge and CI pruning",
        seed=model.seed,
        debug_overrides=config,
    )
    selected = None
    status = "failed"
    try:
        with _deadline(seconds, start) as check:
            import torch
            import yaml

            model.synchronize()
            info["archive_sha256"] = hashlib.sha256(ARCHIVE.read_bytes()).hexdigest()
            if info["archive_sha256"] != REVISION:
                raise ValueError("Author source archive hash changed")
            with zipfile.ZipFile(ARCHIVE) as src:
                cfg = yaml.safe_load(src.read("configs/base.yaml"))
            if config:
                if set(config) - set(cfg):
                    raise ValueError("Unknown VIP author config override")
                cfg.update(config)
            info["author_config"] = cfg
            archive_path = str(ARCHIVE.resolve())
            if archive_path not in sys.path:
                sys.path.insert(0, archive_path)
            from VIPCOp.optimizer.core import VIPCOpCls
            from VIPCOp.utils.reproducibility import set_seed

            check()
            set_seed(model.seed)
            limit = cfg["trunc_n_points"]
            rng = np.random.default_rng(model.seed)
            pool = rng.choice(n, limit, replace=False) if limit <= n else np.arange(n)
            np.save(out / "author_pool_indices.npy", pool)
            info["sampled_pool_shape"] = [len(pool), d]
            if rows > len(pool):
                raise ValueError("Target rows exceed author optimization pool")
            if rows == len(pool) and cols == d:
                selected = (pool, np.arange(d))
                status = "unique_feasible_table"
            else:
                # The author holds dense train and P tensors on the solver device.
                bytes_for_matrix = (len(pool) + n_probes) * d * np.dtype("float32").itemsize
                info["dense_input_bytes"] = int(bytes_for_matrix)
                import psutil

                host_free = psutil.virtual_memory().available
                info["host_free_bytes"] = host_free
                if bytes_for_matrix > host_free:
                    raise MemoryError(
                        f"Author dense input requires {bytes_for_matrix} bytes; host has {host_free}"
                    )
                if str(model.device).startswith("cuda"):
                    free, _ = torch.cuda.mem_get_info(model.device)
                    info["gpu_free_bytes"] = free
                    if bytes_for_matrix > free:
                        raise MemoryError(
                            f"Author dense input requires {bytes_for_matrix} bytes; device has {free}"
                        )

                # Local optimizer IDs address the timed draw from U. Map to U once, on output.
                source_rows = pool if pool_ids is None else np.asarray(pool_ids)[pool]
                X = _dense(X_u[source_rows])
                q = _dense(X_p if probe_ids is None else X_u[probe_ids])
                classes = np.unique(y_u if pool_ids is None else y_u[pool_ids])
                y = np.searchsorted(classes, np.asarray(y_u)[source_rows])
                probe_labels = y_p if probe_ids is None else y_u[probe_ids]
                if not np.isin(probe_labels, classes).all():
                    raise ValueError("P contains classes absent from U")
                yp = np.searchsorted(classes, probe_labels)
                check()

                class TimedAuthor(VIPCOpCls):
                    def run_round(self, round_idx, *args, **kwargs):
                        nonlocal selected
                        check()
                        result = super().run_round(round_idx, *args, **kwargs)
                        # Extraction follows Stage 7 of experiments/runner.py.
                        beta = self.beta.detach().cpu().numpy().ravel()[: self.n_points].copy()
                        beta[~self.active_mask.cpu().numpy()] = -np.inf
                        top = np.argsort(-beta)[:rows]
                        features = self._get_topd_features()
                        pair = pool[top], np.arange(d) if features is None else features.copy()
                        model.synchronize()
                        check()
                        selected = pair
                        info["completed_rounds"] = round_idx
                        return result

                wrapper = Wrapper(model, len(classes), check, phase)
                opt = TimedAuthor(
                    n_points=len(pool),
                    top_k=rows,
                    z=cfg["z"],
                    dataset_name="table",
                    train_x=X,
                    train_y=y,
                    query_sample_x=q,
                    query_sample_y=yp,
                    tau=cfg["tau"],
                    n_rows=cfg["n_row_per_round"],
                    nnz_per_row=cfg["nnz_per_row"],
                    device=model.device,
                    seed=model.seed,
                    model=wrapper,
                    save_path=str(out),
                    super_round_n_rows=cfg["super_round_n_rows"],
                    n_super_rounds=cfg["n_super_rounds"],
                    min_rounds_before_pruning=cfg["min_rounds_before_pruning"],
                    coalition_batch_size=1,
                    solver_mode="cumulative_ridge",
                    enable_feature_opt=True,
                    n_features_total=d,
                    top_d=cols,
                    nnz_features_per_row=cfg["nnz_features_per_row"],
                    min_rounds_before_feature_pruning=cfg["min_rounds_before_feature_pruning"],
                )
                opt.global_trunc_full = np.arange(len(pool))
                opt.full_train_x, opt.full_train_y = X, y
                opt.run(max_rounds=cfg["n_round"], max_epoch=cfg["max_epoch"])
                check()
                if selected is None:
                    raise RuntimeError("Author optimizer returned no completed round")
                status = "completed"
    except OptimizationTimeout as exc:
        status = "budget_exhausted"
        if selected is None:
            info["error"] = str(exc)
            raise
        status = "last_completed_round_within_budget"
    except Exception as exc:
        info["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        wall_s = time.perf_counter() - start
        info.update(
            status=status,
            wall_s=wall_s,
            budget_overrun_s=max(0.0, wall_s - seconds),
            physical_coalition_batch=1,
            model_events=model.events[old_count:],
        )
        (out / "vip_runtime.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    np.savez(out / "selected.npz", rows=selected[0], cols=selected[1])
    return selected

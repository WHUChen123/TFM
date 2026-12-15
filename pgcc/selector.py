"""Query inputs are features only. Column IDs refer to the Full projection."""

import numpy as np
from scipy import sparse
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial.distance import cdist
from scipy.special import rel_entr


def block(X, rows, cols):
    if sparse.issparse(X):
        part = X[rows]
        if not isinstance(cols, slice):
            # CSR fancy column indexing allocates an array at the released width.
            # Restrict nonzeros by lookup to avoid a 54M-entry allocation per batch.
            cols = np.asarray(cols)
            order = cols.argsort()
            ordered = cols[order]
            pos = np.searchsorted(ordered, part.indices)
            hit = (pos < len(cols)) & (ordered[np.minimum(pos, len(cols) - 1)] == part.indices)
            out = np.zeros((part.shape[0], len(cols)), dtype=np.float32)
            rr = np.repeat(np.arange(part.shape[0]), np.diff(part.indptr))[hit]
            out[rr, order[pos[hit]]] = part.data[hit]
            return out
        return part.toarray()
    if isinstance(cols, slice):
        return np.asarray(X[rows, cols], dtype=np.float32)
    return np.asarray(X[np.ix_(rows, cols)], dtype=np.float32)


def stratified(rows, labels, size, rng):
    if size >= len(rows):
        return rows.copy()
    classes, counts = np.unique(labels[rows], return_counts=True)
    if size < len(classes):
        raise ValueError("Sample size cannot cover all classes")
    raw = counts * size / counts.sum()
    quotas = np.maximum(1, np.floor(raw).astype(int))
    while quotas.sum() > size:
        quotas[np.argmax(np.where(quotas > 1, quotas - raw, -np.inf))] -= 1
    while quotas.sum() < size:
        quotas[np.argmax(np.where(quotas < counts, raw - quotas, -np.inf))] += 1
    sample = np.concatenate(
        [rng.choice(rows[labels[rows] == c], k, replace=False) for c, k in zip(classes, quotas)]
    )
    return rng.permutation(sample)


def mutual_information(tab):
    nz = np.nonzero(tab)
    return (
        np.sum(
            tab[nz]
            * np.log(tab[nz] * tab.sum() / (tab.sum(axis=1)[nz[0]] * tab.sum(axis=0)[nz[1]]))
        )
        / tab.sum()
    )


def rank_features(X, rows, y, cfg, width, rng):
    rows = stratified(rows, y, min(cfg["mi_rows"], len(rows)), rng)
    labels = y[rows].astype(np.int64)
    totals = np.bincount(labels)
    bins = cfg["bins"]
    if sparse.issparse(X):
        part = X[rows].tocoo()
        order = np.argsort(part.col, kind="stable")
        columns, starts, sizes = np.unique(part.col[order], return_index=True, return_counts=True)
        indices, values = part.row[order], part.data[order]
        scores = np.zeros(len(columns))
        if not np.isfinite(values).all():
            raise ValueError("nonfinite input in numerical release")
        if len(columns):
            # Sparse coordinates may have a single stored value. Compute
            # all two-level contingency tables in one pass over the nonzeros.
            variation = np.minimum.reduceat(values, starts) != np.maximum.reduceat(values, starts)
            offsets = np.repeat(np.arange(len(columns)), sizes) * len(totals)
            present = np.bincount(offsets + labels[indices], minlength=len(columns) * len(totals))
            present = present.reshape(-1, len(totals))
            absent = totals - present
            single = ~variation
            for level in (present[single], absent[single]):
                denom = level.sum(axis=1, keepdims=True) * totals
                ratio = np.divide(
                    level * len(labels), denom, out=np.ones(level.shape), where=level > 0
                )
                scores[single] += np.sum(level * np.log(ratio), axis=1) / len(labels)
            for i in np.flatnonzero(variation):
                sl = slice(starts[i], starts[i] + sizes[i])
                v = values[sl]
                classes = labels[indices[sl]]
                missing = len(rows) - len(v)
                levels, counts = np.unique(v, return_counts=True)
                if missing:
                    zero = np.searchsorted(levels, 0)
                    if zero < len(levels) and levels[zero] == 0:
                        counts[zero] += missing
                    else:
                        levels = np.insert(levels, zero, 0)
                        counts = np.insert(counts, zero, missing)
                if len(levels) <= bins:
                    b = np.searchsorted(levels, v)
                    zero_bin = np.searchsorted(levels, 0)
                    num_bins = len(levels)
                else:
                    # Linear quantiles on the multiset, including implicit zeros.
                    rank = (len(rows) - 1) * (np.arange(1, bins) / bins)
                    stops = counts.cumsum()
                    left = levels[np.searchsorted(stops, np.floor(rank), side="right")].astype(
                        float
                    )
                    right = levels[np.searchsorted(stops, np.ceil(rank), side="right")].astype(
                        float
                    )
                    cuts = np.unique(left + (rank - np.floor(rank)) * (right - left))
                    b = np.searchsorted(cuts, v)
                    zero_bin = np.searchsorted(cuts, 0)
                    num_bins = len(cuts) + 1
                tab = np.bincount(b * len(totals) + classes, minlength=num_bins * len(totals))
                tab = tab.reshape(-1, len(totals))
                if missing:
                    tab[zero_bin] += absent[i]
                scores[i] = mutual_information(tab)
    else:
        columns = np.arange(X.shape[1])
        scores = np.zeros(len(columns))
        for i in columns:
            v = np.asarray(X[rows, i])
            if not np.isfinite(v).all():
                raise ValueError("nonfinite input in numerical release")
            uniq = np.unique(v)
            if len(uniq) <= bins:
                b = np.searchsorted(uniq, v)
            else:
                cuts = np.unique(np.quantile(v, np.arange(1, bins) / bins))
                b = np.searchsorted(cuts, v, side="left")
            tab = np.bincount(b * len(totals) + labels, minlength=(b.max() + 1) * len(totals))
            scores[i] = mutual_information(tab.reshape(-1, len(totals)))
    # Algebraically equal contingency tables can differ by floating summation
    # order. Resolve these numerical ties by the original feature coordinate.
    scores = np.round(scores, decimals=14)
    ranked = columns[np.lexsort((columns, -scores))[0:width]]
    # Implicit constant columns tie at zero in source order.
    positive = scores > 0
    if positive.sum() < width:
        poscols = columns[positive][np.lexsort((columns[positive], -scores[positive]))]
        remaining = np.setdiff1d(np.arange(min(X.shape[1], width + len(poscols))), poscols)
        ranked = np.r_[poscols, remaining[: width - len(poscols)]]
    return ranked


class Profile:
    def __init__(self, table):
        self.interp = RegularGridInterpolator(
            (np.log(table["rows"]), np.log(table["cols"])), np.log(table["seconds"])
        )

    def __call__(self, n, d):
        return float(np.exp(self.interp([[np.log(n), np.log(d)]]))[0])


class Selector:
    def __init__(self, X, y, U, P, A, cols, targets, cfg, seed):
        import hnswlib

        self.X, self.y, self.U, self.P, self.A = X, y, U, P, A
        self.cols, self.targets, self.cfg = cols, targets, cfg
        self.prior = np.bincount(y[U]) / len(U)
        total = np.zeros(len(cols), dtype=np.float64)
        squared = total.copy()
        for start in range(0, len(U), 8192):
            chunk = block(X, U[start : start + 8192], cols).astype("float64")
            total += chunk.sum(0)
            squared += np.einsum("ij,ij->j", chunk, chunk)
        self.mean = total / len(U)
        self.scale = np.sqrt(np.maximum(0, squared / len(U) - self.mean**2))
        self.scale[self.scale == 0] = 1
        r = self.r = min(cfg["retrieval_width"], len(cols))
        self.probes = self.standard(block(X, P, cols))
        idx = self.index = hnswlib.Index(space="l2", dim=r)
        idx.init_index(
            max_elements=len(U),
            ef_construction=cfg["hnsw_construction"],
            M=cfg["hnsw_links"],
            random_seed=seed,
        )
        # Sequential insertion keeps the HNSW graph reproducible.
        for start in range(0, len(U), 8192):
            group = U[start : start + 8192]
            feats = block(X, group, cols[:r])
            idx.add_items(self.standard(feats, r), group, num_threads=1)
        idx.set_ef(cfg["hnsw_search"])

    def standard(self, values, width=None):
        return np.asarray((values - self.mean[:width]) / self.scale[:width], dtype=np.float32)

    def initial(self, Q):
        # Q is already projected on J0 in its ranked order.
        q = self.standard(Q[:, : self.r], self.r)
        distances = cdist(q, self.probes[:, : self.r])
        nn = np.argsort(distances, axis=1, kind="stable")[:, : self.cfg["near_probes"]]
        mass = np.full(nn.shape, 1 / nn.size)
        ids, inverse = np.unique(nn, return_inverse=True)
        w = np.bincount(inverse.ravel(), weights=mass.ravel())
        assert np.allclose(mass.sum(1), 1 / len(Q)) and np.isclose(w.sum(), 1)
        rows = np.unique(
            self.index.knn_query(q, k=min(len(self.U), self.cfg["near_context"]), num_threads=1)[0]
        ).astype(np.int64)
        missing = np.setdiff1d(np.arange(len(self.prior)), self.y[rows])
        extra = [self.A[np.flatnonzero(self.y[self.A] == c)[0]] for c in missing]
        rows = np.r_[rows, np.asarray(extra, dtype="int64")]
        hist = self.standard(block(self.X, rows, self.cols))
        order = np.lexsort((rows, cdist(q, hist[:, : self.r]).min(axis=0)))
        return Batch(self, rows[order], hist[order], ids, w)


class Batch:
    def __init__(self, ctx, rows, values, probes, weights):
        self.ctx, self.rows, self.values, self.probes, self.weights = (
            ctx,
            rows,
            values,
            probes,
            weights,
        )
        self.labels = ctx.y[rows]
        self.all_r, self.all_c = np.arange(len(rows)), np.arange(values.shape[1])

    def score(self, rows, cols, probes, weights, targets):
        s = self.ctx
        dist = cdist(s.probes[np.ix_(probes, cols)], self.values[np.ix_(rows, cols)])
        # Tie break by original row ID, independently of grouping.
        idx = np.argsort(self.rows[rows], kind="stable")
        nn = idx[np.argsort(dist[:, idx], axis=1, kind="stable")[:, : s.cfg["h"]]]
        a = 1 / (1 + np.take_along_axis(dist, nn, axis=1))
        counts = np.broadcast_to(s.cfg["alpha"] * s.prior, (len(probes), len(s.prior))).copy()
        np.add.at(counts, (np.arange(len(probes))[:, None], self.labels[rows][nn]), a)
        pred = counts / counts.sum(axis=1, keepdims=True)
        return float(weights @ rel_entr(targets, pred).sum(1))

    def select(self, profile, epsilon, axes=(0, 1)):
        s = self.ctx
        rows, cols = self.all_r, self.all_c

        def score(r, c):
            return self.score(r, c, self.probes, self.weights, s.targets[self.probes])

        base = score(rows, cols) if axes else None
        log = [
            {
                "rows": self.rows.tolist(),
                "columns": s.cols.tolist(),
                "divergence": base,
                "probe_ids": s.P[self.probes].tolist(),
                "weights": self.weights.tolist(),
            }
        ]
        for level in range(s.cfg["rounds"]):
            candidates = []
            for axis, items in enumerate((rows, cols)):
                if axis not in axes:
                    continue
                for group in np.array_split(items, min(len(items), s.cfg["groups"])):
                    left = items[~np.isin(items, group)]
                    r, c = (rows, left) if axis else (left, cols)
                    if not len(c) or len(np.unique(self.labels[r])) < len(s.prior):
                        continue
                    d = score(r, c)
                    t = profile(len(r), len(c))
                    log.append(
                        dict(
                            round=level,
                            axis=axis,
                            removed=group.tolist(),
                            divergence=d,
                            latency_s=t,
                        )
                    )
                    if t < profile(len(rows), len(cols)) and d <= base + epsilon:
                        candidates.append((t, d, len(log), r, c))
            if not candidates:
                break
            _, _, selected, rows, cols = min(candidates, key=lambda e: e[:3])
            log[selected - 1]["accepted"] = True
        return self.rows[rows], s.cols[cols], log

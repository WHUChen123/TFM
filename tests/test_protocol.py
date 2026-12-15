"""Offline checks with generated data. No checkpoint or external API is needed."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from scipy.sparse import csr_matrix

from data_prep.splits import make_split
from pgcc.context import CFG, DATASETS, construct
from pgcc.models import Demo
from pgcc.report import aggregate, figures, report
from pgcc.run import AXES, main
from pgcc.selector import Selector, block, rank_features


def example():
    rng = np.random.default_rng(53)
    y = np.arange(569) % 2
    X = rng.normal(size=(569, 30)).astype("float32")
    X[:, 12] = y
    split = make_split(y, DATASETS["wdbc"], 11, 1024, 8192)
    return X, y, split


class ProtocolTests(unittest.TestCase):
    def test_manifest_and_split(self):
        self.assertEqual(len(DATASETS), 15)
        self.assertEqual(sum(DATASETS[k]["sizes"]["T"] for k in CFG["timed"]), 5761)
        for slug, spec in DATASETS.items():
            self.assertLessEqual(sum(spec["sizes"].values()), spec["total"])
            self.assertEqual(spec["sizes"]["P"], {"wdbc": 64, "bioresponse": 256}.get(slug, 512))
        X, y, split = example()
        a = construct(X, y, split, [])
        b = construct(X, y, split, [])
        self.assertEqual(a.fingerprint(), b.fingerprint())
        self.assertEqual((len(a.full), len(a.U), len(a.P)), (313, 249, 64))
        self.assertFalse(np.intersect1d(a.P, a.U).size)
        self.assertTrue(np.isin(a.A, a.U).all() and np.isin(a.rank, a.U).all())
        s = construct(X, y, split, [], "separate")
        self.assertEqual(len(s.U), 313)
        self.assertFalse(np.intersect1d(s.P, s.full).size)

    def test_conditional_feature_cap(self):
        y = np.arange(10400) % 2
        X = np.zeros((len(y), 501), dtype="float32")
        split = dict(U=np.arange(10001), P=np.arange(10100, 10164), T=np.arange(10200, 10240))
        self.assertEqual(len(construct(X, y, split, []).col_ids), 500)
        split["U"] = split["U"][:-1]
        self.assertEqual(len(construct(X, y, split, []).col_ids), 501)

    def test_mi_and_sparse_coordinates(self):
        X, y, _ = example()
        X[np.abs(X) < 0.8] = 0
        sparse = csr_matrix(X)
        rows = np.arange(len(y))

        def rank(arr):
            return rank_features(arr, rows, y, CFG, 22, np.random.default_rng(11))

        self.assertEqual(rank(X)[0], 12)
        np.testing.assert_array_equal(rank(X), rank(sparse))
        cols = np.array([12, 6, 2])
        np.testing.assert_equal(block(sparse, rows, cols), X[:, cols])

    def test_probe_labels_never_enter_selector(self):
        c = construct(*example(), [])

        def select():
            cols = c.ranked()
            m = Demo()
            m.fit(block(c.X, c.A, cols), c.y[c.A], phase="probe")
            p = m.predict_proba(block(c.X, c.P, cols), phase="probe")
            selector = Selector(c.X, c.y, c.U, c.P, c.A, cols, p, CFG, 11)
            batch = selector.initial(block(c.X, c.T[:16], cols))
            result = []
            for method, axes in AXES.items():
                r, f, trace = batch.select(lambda n, d: n * d, 0.02, axes)
                self.assertTrue(np.isin(r, c.U).all())
                self.assertAlmostEqual(sum(trace[0]["weights"]), 1)
                self.assertEqual(len(np.unique(c.y[r])), 2)
                self.assertTrue(all(e["axis"] in axes for e in trace[1:]))
                for e in trace[1:]:
                    if e.get("accepted"):
                        self.assertLessEqual(e["divergence"], trace[0]["divergence"] + 0.02)
                if method == "knn":
                    self.assertEqual(len(trace), 1)
                result.append((r.tolist(), f.tolist(), trace))
            self.assertEqual(len(m.events), 2)
            return result

        before = select()
        c.y[c.P] = 1 - c.y[c.P]
        self.assertEqual(before, select())

    def test_incomplete_requests_and_report(self):
        data = construct(*example(), [])
        data.T = data.T[:33]
        with TemporaryDirectory() as folder:
            args = ["pgcc.run", "--model", "demo", "--quick", "--limit", "3", "--output", folder]
            with patch("pgcc.run.read_context", return_value=data), patch("sys.argv", args):
                main()
            base = Path(folder) / "checks" / "paper"
            report(base)
            row = json.loads((base / "demo/wdbc/ours-0.02/metrics.json").read_text())
            self.assertEqual((row["queries"], row["batches"], row["warm_batches"]), (33, 3, 1))
            self.assertIsNone(aggregate({}, "tabdpt", "ours", 0.02, CFG["timed"], "errors"))

    def test_figure_writer(self):
        records = {}
        for d in CFG["timed"]:
            for k in AXES:
                for eps in CFG["sweep_epsilon"]:
                    records["tabdpt", d, k, eps] = dict(errors=10, warm_ms=5.0)
        with TemporaryDirectory() as folder:
            figures(records, Path(folder))
            for name in ("fig2", "fig3"):
                self.assertTrue((Path(folder) / (name + ".pdf")).read_bytes().startswith(b"%PDF"))


if __name__ == "__main__":
    unittest.main()

"""Prepare original releases and their reproducible experimental splits.

python -m data_prep.prepare wdbc --root data
"""

import argparse
import bz2
import csv
import gzip
import io
import itertools
import json
import lzma
import re
import tarfile
import tempfile
import zipfile
from pathlib import Path

import numpy as np

from .fetch import CONFIG, digest, fetch
from .splits import make_split


def mmap(path, dtype, shape):
    return np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=shape)


def blocks(source, n):
    while block := list(itertools.islice(source, n)):
        yield block


def store_wdbc(path, X, y, stage):
    ids, labels = [], []
    with path.open() as src:
        for row, fields in enumerate(csv.reader(src)):
            if len(fields) != X.shape[1] + 2:
                raise ValueError("Incorrect WDBC column count")
            ids.append(fields[0])
            labels.append(fields[1])
            X[row] = fields[2:]
    if len(set(ids)) != len(X):
        raise ValueError("Nonunique WDBC record identifier or incorrect row count")
    values, y[:] = np.unique(labels, return_inverse=True)
    np.save(stage / "source_identifiers.npy", np.array(ids))
    return {"class_order": list(values), "partition_counts": [len(ids)]}


def store_gisette(path, X, y, cut):
    with zipfile.ZipFile(path) as z:
        for prefix, label, lo, hi in (
            ("GISETTE/gisette_train", "GISETTE/gisette_train.labels", 0, cut),
            ("GISETTE/gisette_valid", "gisette_valid.labels", cut, len(y)),
        ):
            with z.open(label) as src:
                y[lo:hi] = np.loadtxt(src, dtype=np.int16, ndmin=1)
            pos = lo
            with z.open(prefix + ".data") as src:
                for lines in blocks(src, 128):
                    block = np.loadtxt(lines, dtype=X.dtype, ndmin=2)
                    X[pos : pos + len(block)] = block
                    pos += len(block)
            if pos != hi:
                raise ValueError("Gisette partition size mismatch")
    return {"partition_counts": [cut, len(y) - cut]}


def store_csv(path, X, y, first, cut):
    i = 0
    with gzip.open(path, "rb") as src:
        for lines in blocks(src, 8192):
            block = np.loadtxt(lines, delimiter=",", dtype=X.dtype, ndmin=2)
            batch = slice(i, i + len(block))
            y[batch] = block[:, 0 if first else -1]
            X[batch] = block[:, 1:] if first else block[:, :-1]
            i += len(block)
    if i != len(y):
        raise ValueError(f"Incorrect number of CSV records {i}")
    return {"partition_counts": [cut, i - cut] if cut else [i]}


def store_epsilon_tsv(path, X, y, cut):
    """CatBoost's format conversion retains the two LIBSVM partitions."""
    expected = {"train.tsv": (0, cut), "test.tsv": (cut, len(y))}
    found = set()
    with tarfile.open(path, mode="r|gz") as archive:
        for member in archive:
            key = Path(member.name).name
            if not member.isfile() or key not in expected:
                continue
            if key in found:
                raise ValueError(f"Duplicate archive member {key}")
            found.add(key)
            pos, end = expected[key]
            for lines in blocks(archive.extractfile(member), 256):
                block = np.loadtxt(lines, delimiter="\t", dtype=np.float32, ndmin=2)
                hi = pos + len(block)
                if block.shape[1] != X.shape[1] + 1 or hi > end:
                    raise ValueError(f"Invalid Epsilon TSV block in {member.name}")
                X[pos:hi], y[pos:hi] = block[:, 1:], block[:, 0]
                pos = hi
            if pos != end:
                raise ValueError(f"Unexpected Epsilon partition size {pos}")
    if found != set(expected):
        raise ValueError(f"Missing Epsilon TSV files {set(expected) - found}")
    return {
        "partition_counts": [cut, len(y) - cut],
        "container": "CatBoost TSV conversion",
        "target": "first TSV field",
        "release_partition_names": list(expected),
    }


def store_arff(raw, path, X, y):
    desc = json.loads((raw / "description.json").read_text())["data_set_description"]
    attrs, labels = [], []
    with path.open(encoding="utf-8") as src:
        for line in src:
            if line.strip().lower() == "@data":
                break
            m = re.match(r"""@attribute\s+(?:'([^']+)'|"([^"]+)"|(\S+))\s+""", line, flags=re.I)
            if m:
                attrs.append(next(s for s in m.groups() if s is not None))
        target = attrs.index(desc["default_target_attribute"])
        if len(attrs) - 1 != X.shape[1]:
            raise ValueError(f"Unexpected ARFF attribute count {len(attrs)}")
        for i, fields in enumerate(
            csv.reader(line for line in src if line.strip() and not line.startswith("%"))
        ):
            labels.append(fields.pop(target).strip("'\" "))
            X[i] = [float(v) if v != "?" else float("nan") for v in fields]
    if len(labels) != len(y):
        raise ValueError(f"Incorrect ARFF row count {len(labels)}")
    values, y[:] = np.unique(labels, return_inverse=True)
    return {
        "class_order": list(values),
        "target": attrs[target],
        "openml_version": desc["version"],
        "openml_file_id": desc["file_id"],
        "partition_counts": [len(labels)],
    }


def save_vector(src, dest, dtype):
    dat = np.memmap(src, dtype=dtype, mode="r")
    out = mmap(dest, dtype, dat.shape)
    for i in range(0, len(dat), 1 << 22):
        out[i : i + (1 << 22)] = dat[i : i + (1 << 22)]
    del dat, out
    src.unlink()


def store_svm(paths, X, y, spec, stage):
    from contextlib import ExitStack

    from sklearn.datasets import load_svmlight_file

    n, width = len(y), spec["width"]
    count, offset, partitions, max_index = 0, 0, [], -1
    if X is None:
        ptr = mmap(stage / "indptr.npy", np.int64, (n + 1,))
        ptr[0] = 0
    with ExitStack() as handles:
        if X is None:
            val = handles.enter_context((stage / "value.tmp").open("wb"))
            idx = handles.enter_context((stage / "index.tmp").open("wb"))
        for path in paths:
            opener = {".bz2": bz2.open, ".xz": lzma.open}.get(path.suffix, open)
            begin = offset
            with opener(path, "rb") as src:
                # Width affects line length. Keep roughly 16 MiB of encoded text per chunk.
                batch_rows = 512 if width == 2000 and X is not None else 16384
                for lines in blocks(src, batch_rows):
                    text = b"".join(lines)
                    if path.name.startswith("protein"):
                        text = re.sub(rb":[ \t]+", b":", text)
                    data, labels = load_svmlight_file(
                        io.BytesIO(text), n_features=width, dtype=np.float32, zero_based=False
                    )
                    data.eliminate_zeros()
                    hi = offset + len(labels)
                    if hi > n or not np.array_equal(labels.astype(y.dtype), labels):
                        raise ValueError("Unexpected row count or nonintegral label")
                    y[offset:hi] = labels
                    if data.nnz:
                        max_index = max(max_index, int(data.indices.max()))
                    if X is None:
                        ptr[offset + 1 : hi + 1] = count + data.indptr[1:].astype(np.int64)
                        data.indices.astype(np.int32, copy=False).tofile(idx)
                        data.data.tofile(val)
                        count += data.nnz
                    else:
                        X[offset:hi] = data.toarray()
                    offset = hi
            partitions.append(offset - begin)
    if offset != n or spec["train_end"] is not None and partitions[0] != spec["train_end"]:
        raise ValueError(f"Partition mismatch {partitions}")
    if X is None:
        save_vector(stage / "value.tmp", stage / "data.npy", np.float32)
        save_vector(stage / "index.tmp", stage / "indices.npy", np.int32)
    return {
        "partition_counts": partitions,
        "max_observed_nonzero_source_column_1based": max_index + 1,
    }


def active_columns(stage, X, width, u):
    used = np.zeros(width, dtype=bool)
    if X is None:
        ptr = np.load(stage / "indptr.npy", mmap_mode="r")
        idx = np.load(stage / "indices.npy", mmap_mode="r")
        # Only rows in the documented context pool contribute.
        sorted_ids = np.sort(u)
        for chunk in np.array_split(sorted_ids, max(1, len(u) // 32768)):
            lengths = ptr[chunk + 1] - ptr[chunk]
            stops = np.cumsum(lengths)
            starts = stops - lengths
            offsets = np.repeat(ptr[chunk] - starts, lengths)
            used[idx[offsets + np.arange(len(offsets))]] = True
    else:
        batch_size = max(1, (16 * 1024 * 1024) // (4 * width))
        for start in range(0, len(u), batch_size):
            used |= np.any(X[u[start : start + batch_size]] != 0, axis=0)
    return int(used.sum())


def prepare(root, slug):
    spec = CONFIG["datasets"][slug]
    base = Path(root) / slug
    base.mkdir(parents=True, exist_ok=True)
    files = fetch(root, slug)
    fingerprint = dict(
        files=[x["sha256"] for x in files],
        specification=spec,
        seeds=CONFIG["seeds"],
        reference_size=CONFIG["reference_size"],
        rank_sample_size=CONFIG["rank_sample_size"],
        algorithm_version=1,
    )
    record = base / "release.json"
    if record.exists():
        previous = json.loads(record.read_text())
        prior = previous["fingerprint"]
        same_release = {k: v for k, v in prior.items() if k != "seeds"} == {
            k: v for k, v in fingerprint.items() if k != "seeds"
        }
        if not same_release or not set(CONFIG["seeds"]).issubset(prior["seeds"]):
            raise ValueError(f"Changed release inputs. Specify a fresh --root for {slug}")
        for seed in CONFIG["seeds"]:
            if digest(base / f"split_{seed}.npz") != previous["splits"][str(seed)]["sha256"]:
                raise ValueError(f"Split checksum mismatch for {slug}, seed {seed}")
        if prior["seeds"] == CONFIG["seeds"] and previous["files"] != files:
            previous["files"] = files
            tmp = record.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(previous, indent=2) + "\n")
            tmp.replace(record)
        return previous
    raw = base / "raw"
    paths = [raw / f["filename"] for f in files]
    shape = (spec["total"], spec["width"])
    with tempfile.TemporaryDirectory(prefix="prepare-", dir=base) as temp:
        stage = Path(temp)
        X = mmap(stage / "X.npy", np.float32, shape) if spec["storage"] == "dense" else None
        y = mmap(stage / "y.npy", np.int16, (shape[0],))
        fmt = spec["format"]
        if fmt == "uci_wdbc":
            details = store_wdbc(paths[0], X, y, stage)
        elif fmt == "uci_gisette":
            details = store_gisette(paths[0], X, y, spec["train_end"])
        elif fmt == "uci_csv":
            details = store_csv(paths[0], X, y, slug != "covertype", spec["train_end"])
        elif fmt == "openml":
            details = store_arff(raw, paths[1], X, y)
        elif slug == "epsilon" and paths[0].name == "epsilon.tar.gz":
            details = store_epsilon_tsv(paths[0], X, y, spec["train_end"])
        else:
            details = store_svm(paths, X, y, spec, stage)
        if "class_order" not in details:
            labels = np.unique(y)
            details["class_order"] = labels.tolist()
            for i in range(0, len(y), 1 << 20):
                y[i : i + (1 << 20)] = np.searchsorted(labels, y[i : i + (1 << 20)])
        if len(details["class_order"]) != spec["classes"]:
            raise ValueError(f"Unexpected classes {details['class_order']}")
        release = dict(
            fingerprint=fingerprint,
            shape=shape,
            storage=spec["storage"],
            target=spec["target"],
            source_row_index="zero-based input file line among labeled records; training precedes evaluation",
            files=files,
            full_U_dense_float32_bytes=spec["sizes"]["U"] * shape[1] * 4,
            **{k: v for k, v in details.items() if k != "target"},
        )
        release.update(details)
        release["splits"] = {}
        for seed in CONFIG["seeds"]:
            ids = make_split(y, spec, seed, CONFIG["reference_size"], CONFIG["rank_sample_size"])
            outfile = stage / f"split_{seed}.npz"
            np.savez(outfile, **ids)
            release["splits"][seed] = dict(
                sha256=digest(outfile),
                active_U_columns=active_columns(stage, X, shape[1], ids["U"]),
                sizes={k: len(v) for k, v in ids.items()},
                class_histograms={k: np.bincount(y[v]).tolist() for k, v in ids.items()},
            )
        del y, X
        for p in stage.iterdir():
            p.replace(base / p.name)
        manifest = stage / "release.json"
        manifest.write_text(json.dumps(release, indent=2) + "\n")
        manifest.replace(record)
    return release


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", choices=[*CONFIG["datasets"], "all"], nargs="+")
    parser.add_argument("--root", default="data")
    args = parser.parse_args()
    if args.datasets == ["all"]:
        args.datasets = list(CONFIG["datasets"])
    elif "all" in args.datasets:
        parser.error("Use all by itself")
    errors = []
    for slug in args.datasets:
        try:
            r = prepare(args.root, slug)
            print(slug, r["shape"], r["class_order"], flush=True)
        except Exception as ex:
            import traceback

            traceback.print_exc()
            errors.append((slug, str(ex)))
    if errors:
        raise SystemExit(str(errors))


if __name__ == "__main__":
    main()

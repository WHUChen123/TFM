# Probe Guided Context Compression for Efficient Inference in Tabular Foundation Models

[中文复现指南](README.zh-CN.md) · [Experimental protocol](docs/protocol.md) · [Data sources](data_prep/datasets.json) · [Model versions](pgcc/models.py)

This repository implements probe-guided selection of a shared context for a batch of tabular classification queries. It includes Full, Global, VIP-COP and the proposed method, three frozen backbones, the 15-dataset benchmark, pruning ablations and a tolerance sweep.

**Reproduction status.** This is a reconstruction based on the manuscript and the research code. All 15 input projections and splits have been checked. The three real backbones passed CPU checks on WDBC. The complete GPU benchmark has not been rerun. The code generates new measurements. See [protocol decisions](docs/protocol.md) for the split, timing, VIP-COP budget and dataset assumptions before comparing with published numbers.

## Quick start

Run commands from this directory. Use Python 3.13, pip, curl and a C++ compiler for hnswlib. On Windows, use the MSVC C++ build tools. The core test suite uses generated inputs and runs offline after installation.

~~~bash
python -m venv .venv
source .venv/bin/activate
# Windows PowerShell activation
# .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m data_prep.prepare wdbc
python -m pgcc.verify wdbc
python -m pgcc.run --model demo --quick --figures --methods full global vip ours
python -m pgcc.report --checks
~~~

The CPU demo uses Gaussian naive Bayes. WDBC has only one feasible fixed table under Table 1, so VIP-COP needs no external solver for this dataset. Inspect `results/checks/paper/report/measurements.csv`. All `demo`, `--quick` and `--limit` runs are isolated under `checks`.

## Run a frozen model

Use a separate environment per model. Install a compatible PyTorch 2.11.0 build for the device, then the corresponding requirements file. The manuscript used CUDA 13.0. Choose the same identifier for installation, checkpoint retrieval and execution.

| Identifier | Distribution | Checkpoint repository |
|---|---|---|
| `tabpfn35` | tabpfn 10.1.0 | [Prior-Labs/tabpfn_3_5](https://huggingface.co/Prior-Labs/tabpfn_3_5) |
| `tabiclv2` | tabicl 2.2.0 | [jingang/TabICL](https://huggingface.co/jingang/TabICL) |
| `tabdpt` | tabdpt 1.2.0 | [Layer6/TabDPT](https://huggingface.co/Layer6/TabDPT) |

~~~bash
python -m pip install -r requirements/tabdpt.txt
python -m pgcc.models tabdpt
python -m pgcc.run --model tabdpt --device cpu --datasets wdbc --quick --methods full global vip ours
python -m pgcc.report --checks
~~~

Obtain model access under the provider's terms first. For gated models, authenticate locally with `hf auth login`. Keep credentials outside the repository. `python -m pgcc.models` downloads a pinned revision into `weights/`. Alternatively pass `--checkpoint PATH` to the runner. Each adapter checks SHA-256 and the installed backbone version. One member and float32 are used throughout.

## Reproduce the comparison

1. Prepare data once for all environments. Each release has its own source URLs, shape, class count and split sizes. Budget tens of GB of storage for raw and processed data. Large downloads and conversion may take hours. Interrupted downloads can resume, and unchanged completed datasets are reused.

~~~bash
python -m data_prep.prepare all
python -m pgcc.verify
~~~

2. To run VIP-COP beyond WDBC, obtain the [upstream author archive](https://anonymous.4open.science/api/repo/VIP-COp/zip) under its terms. Place the unmodified archive at `weights/vipcop_author.zip` or set `VIPCOP_ZIP`. This archive contains executable Python. Review it before use. The adapter enforces SHA-256 `1e0fba5a1a4b283da569a872bebbb7339195c13c596862a41db21123880defc9`. A different archive or an exhausted optimization budget without a completed round produces a failed job. To run independently of this dependency, omit `vip` from `--methods`.

3. Run each command in the matching model environment after retrieving its checkpoint. Share the same data and results directories. Use one process at a time on an idle device for comparable latency. Each command profiles synthetic inputs on first use.

~~~bash
python -m pgcc.run --model tabpfn35 --device cuda:0 --datasets all --methods full global vip ours --figures
python -m pgcc.run --model tabiclv2 --device cuda:0 --datasets all --methods full global vip ours --figures
python -m pgcc.run --model tabdpt --device cuda:0 --datasets all --methods full global vip ours --figures
python -m pgcc.report --strict
~~~

`--datasets timed` runs WDBC, Bioresponse, Satimage, Gisette and USPS. `--figures` adds the three ablations and five extra tolerance values for these datasets. `--profile-only` measures just the latency grid. `--data PATH` and `--output PATH` select custom directories. Use a fresh output directory after editing code or changing settings. Rerunning a command reuses compatible completed jobs and retries failures. Model limits, out-of-memory errors and solver timeouts are recorded. The runner never reduces a failed target shape automatically.

## Read results

`python -m pgcc.report` verifies recorded predictions, shapes and timings. Missing results stay blank. `--strict` exits with a failure when any of the 180 main comparisons is absent.

| Under `results/runs/paper/report/` | Contents |
|---|---|
| `table1.csv` | Median context rows × median retained columns for every method and model |
| `table2.csv` | Misclassified test examples |
| `means.csv` | Equal-weight mean errors over 15 datasets and warm batch latency over five |
| `fig2.csv` and `fig2.pdf` | Total errors for KNN only, columns only, rows only and joint pruning |
| `fig3.csv` and `fig3.pdf` | Tolerance versus total errors and mean warm latency |
| `measurements.csv` and `missing.csv` | Run details and outstanding main comparisons |

Each plot requires all five timed datasets for a given backbone. Per-job files include `indices.npz`, `test.npz`, `metrics.json`, `audit.json` and `requests.jsonl`. Dynamic jobs save `probes.npz`, fixed jobs save `fixed.npz`. Search traces identify original row and feature IDs. `removed` contains positional indices into the initial ranked rows or columns. Test labels and row IDs are local artifacts. Review redistribution terms before sharing any results.

## Repository layout

- [data_prep](data_prep) downloads, verifies, parses and partitions source releases.
- [context.py](pgcc/context.py) constructs Full, U, P, A and the ranking sample.
- [selector.py](pgcc/selector.py) implements MI ranking, retrieval, probe scoring and pruning.
- [profile.py](pgcc/profile.py) measures device-specific inference costs.
- [run.py](pgcc/run.py) runs fixed baselines, adaptive selection and ablations.
- [report.py](pgcc/report.py) aggregates measured jobs and generates tables and figures.
- [tests](tests) checks split integrity, label isolation, sparse MI, selection and reporting.

## Distribution

This source tree contains no model weights, third-party VIP-COP archive, datasets, paper PDF or historical result files. The data and model providers and the optimizer authors retain their respective rights. A license for the project code has not yet been selected.

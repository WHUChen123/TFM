# Experimental protocol

The implementation follows Sections 3.1–3.4 of *Probe Guided Context Compression for Efficient Inference in Tabular Foundation Models*. Configuration lives in [protocol.json](../protocol.json) and [datasets.json](../data_prep/datasets.json). The code exposes decisions that can affect comparisons with the manuscript.

## Reconstructing the evaluation

The archived experiment used an earlier dataset roster and independently held out its probes. The current manuscript lists Webspam and IJCNN1 and takes probes from within Full. This implementation uses the revised roster and recalculates the selection. The archive's KDD experiments are excluded. The split ID hashes in `pgcc/indices.json` describe this reconstruction.

1. Preserve the archived release-level partitioning for the thirteen common datasets, including official train/test boundaries where specified. Split names here are staging names. `split_11.npz` contains a historical pool `U`, reserved `P`, validation `V` and test `T`. Staging A and rank are retained for input compatibility. The runner recomputes them after the Full cap. Validation is never used for selection.
2. When the historical pool has more than 10,000 rows, draw 10,000 uniformly without replacement. Only in this branch, randomly pick 500 features if the width exceeds 500 and preserve source column order. The same feature projection applies to all methods and test queries. Gisette therefore retains 5,000 features. The historical pool sizes and test sizes are reconstruction inputs where the revised paper specifies no exact IDs.
3. In the default `--split paper`, draw P from Full by stratified random sampling with seed 11. Set U to the remaining rows. The staging P stays reserved and unused. In `--split separate`, the staging P is used instead and U equals Full. This sensitivity variant keeps the revised Full caps. It does not recreate all earlier experiments. Pass the same split argument to the report command. The final source IDs for each run are in `indices.npz`.
4. A and the MI sample are stratified draws from U with at most 1,024 and 8,192 rows. They may overlap each other. Every class must be present. The three backbones share the partitions and compute their own probability targets.
5. The Webspam release is the LIBSVM normalized unigram version. IJCNN1 combines the official train and test files with 49,990 training rows. For these two new datasets, we chose 512 staging probes and 1,024 validation rows, with 4,096 test rows as in other large datasets. Webspam uses a stratified test draw. IJCNN1 test rows come exclusively from the official test file. Their original experiment IDs were unavailable.

| Dataset | Full | P | U after P | T |
|---|---:|---:|---:|---:|
| WDBC | 313 × 30 | 64 | 249 | 96 |
| Bioresponse | 2200 × 419 | 256 | 1944 | 658 |
| Satimage | 3411 × 36 | 512 | 2899 | 2000 |
| Gisette | 4464 × 5000 | 512 | 3952 | 1000 |
| USPS | 5755 × 256 | 512 | 5243 | 2007 |
| MAGIC Telescope | 10000 × 10 | 512 | 9488 | 1840 |
| Protein | 10000 × 357 | 512 | 9488 | 4096 |
| MiniBooNE | 10000 × 50 | 512 | 9488 | 4096 |
| Real Sim | 10000 × 500 | 512 | 9488 | 4096 |
| Epsilon | 10000 × 500 | 512 | 9488 | 4096 |
| Covertype | 10000 × 54 | 512 | 9488 | 4096 |
| HIGGS | 10000 × 28 | 512 | 9488 | 4096 |
| SUSY | 10000 × 18 | 512 | 9488 | 4096 |
| Webspam | 10000 × 254 | 512 | 9488 | 4096 |
| IJCNN1 | 10000 × 22 | 512 | 9488 | 4096 |

`data_prep/checksums.json` contains the observed hashes of the source data files. OpenML description metadata can vary. Epsilon supports both the original LIBSVM pair and the CatBoost TSV mirror. The reference hash for Epsilon is for the mirror. Preparation records all actual file hashes and checks known names. `pgcc.verify` checks row and feature IDs separately. A changed archive, software version or ordering can affect the result.

## Fixed baselines and probe labels

- Full uses the entire capped historical table. It includes P in the paper split.
- Global uses A and up to 128 features ranked by empirical mutual information. VIP-COP optimizes over U using labeled P with target size up to 1,024 × 128, with 64 features for Webspam as specified in Table 1.
- **WDBC exception.** Table 1 specifies 313 × 30 for all three fixed methods. Removing 64 probes would leave 249 rows. We use the only feasible 313 × 30 table for each fixed method and skip VIP-COP optimization on WDBC. For this dataset the fixed methods see 64 labeled rows that are unavailable as context to the proposed method. This choice should be disclosed in comparisons.
- The VIP-COP adapter uses the upstream cumulative ridge solver and a 600-second setup budget inherited from the research code. It keeps the last completed round within budget. The optimization budget can materially affect accuracy. If no round finishes, the entry stays missing. The budget is separate from warm request time.
- For the proposed method, P labels are used for stratification only. Feature ranking uses labels from U. The scoring targets are predicted probabilities from a single offline predict call over P. The final classifier receives selected labeled rows from U. Test labels are used for split construction and evaluation.

## Selection

Rank by MI using eight quantile bins for continuous features, including implicit zeros, keeping at most 128 features. Distinct values are used directly for features with eight or fewer levels. Standardization uses U statistics. Search the first 32 ranked features, or fewer when necessary. Use exact Euclidean distances for 16 probes per query, and HNSW with M 32, construction ef 200, search ef 256 and up to 128 context neighbors per query. Insert in a single thread. Merge repeated probes by summing their mass.

Take the union of retrieved rows and restore missing classes from A. Order rows by minimum distance to the query batch, breaking ties by original row ID. The estimator uses up to 16 neighbors weighted by 1/(1 + distance), with class-prior smoothing of strength 1. Score the weighted KL divergence from the cached targets in nats.

Each of two rounds considers removing one of up to three contiguous groups along either axis. Keep all classes and at least one column. Require a strict estimated latency reduction and divergence at most the initial divergence plus ε. Break ties by latency, divergence and proposal order. No backbone calls occur during pruning. The default ε is 0.02. The ablations disable both axes, rows only or columns only. The sweep uses 0 through 0.05 in steps of 0.01.

## Measurements

The synthetic grid spans powers of two from 32 to 4,096 rows and 4 to 128 columns with 16 queries. Each point uses a warm-up and the median of three synchronized fit-and-predict runs. Interpolation is linear in log rows, log columns and log time. A quick WDBC check uses only four grid points and one measured repeat. A new profile can change the selected context even with identical sample IDs. Retain `results/profiles` alongside the run metadata for audits.

### Timing v2

The primary metric is **amortized time per test batch including context selection**. For each dataset and method, let B be the actual number of batches, including the first and any final partial batch. A single test pass defines the reuse horizon. Changing B changes the amortized contribution of offline work.

~~~text
setup_s       = selection_setup_s + fixed_fit_s
online_s      = sum(request.ms) / 1000
total_s       = setup_s + online_s
amortized_ms  = 1000 * total_s / B
first_ms      = 1000 * setup_s + first_request.ms
~~~

Full reuses the supplied table. Global pays once for stratified row sampling and MI ranking. Following [VIP-COp's global selection objective](https://arxiv.org/html/2605.12904v2), VIP-COP uses labeled P as its validation set, selects one fixed table and reuses it. Its measured optimization duration enters `selection_setup_s` once, including work in any unfinished final round. The configured budget is never substituted for elapsed time. Each fixed method pays for assembling and fitting its final context in `fixed_fit_s`.

The dynamic methods charge reference and MI sampling, ranking, probe prediction and index construction to `selection_setup_s`. The shared A and MI sample draw is timed during context creation and charged once to each method that uses it. This `sampling_s` component is already included in `selection_setup_s`. Each adaptive request includes retrieval and pruning, context assembly, fit, transfer and prediction. The CPU selection interval `selection_ms` is nested inside request `ms`. Its sum `online_selection_s` is a component of `online_s`. Adding it again would double count selection.

The device is synchronized at setup, fit and request boundaries. The timer starts from prepared data and an instantiated adapter. It excludes common release preparation and splitting, shared Full projection, synthetic profiling and outer result serialization. Lazy model initialization, instrumentation and any I/O inside optimizer or backbone calls remain included. `total_s` sums measured stages, excluding time between requests.

Report `warm_ms` separately as the mean request time over complete batches of 16 after the first request. For a fixed table this measures repeated predictions. For a dynamic table it includes online selection and fitting. No eligible batch means the warm value is missing. A one-time optimization cost cannot explain a difference in warm latency. Check device, precision, cache state, prediction calls and identical query order before attributing differences to selection.

Average each metric equally across the five timing datasets (5,761 examples), after computing it per dataset. Figure 3 uses `mean_amortized_ms_5`. Count errors over all test examples and compute separate row and width medians across requests. Average error counts over 15 datasets. Figures use total errors over the five timing datasets. Missing jobs never contribute zeros. Use a new output directory for v2. Earlier timings lack this breakdown.

## Verification scope

CPU checks used all 96 WDBC queries with the three real checkpoints and a quick timing grid. An additional reduced VIP-COP optimization on WDBC exercised the upstream solver with TabDPT and a 100 × 15 target. Two batches per dataset passed through the lightweight Full, Global and adaptive paths across all 15 releases. These checks validate execution paths. Matching the paper's error counts and hardware latency requires a separate full run and a review of the choices above.

# BioGate

Research artifact for *BioGate: Safer Protein Structure Prediction via Independent Sequence Screening* (ESORICS 2027 manuscript). [Repository](https://github.com/22016void/BioGate)

Access control determines who may use a service. Model alignment affects how the predictor responds. BioGate supplies a third layer by screening inputs independently before structure prediction. Under **Rule H**, a flag sends a request to a human reviewer. Existing platform controls continue to apply to every request.

| Evaluation set | AP | AUROC | MCC | Flags | Review rate (95% cluster interval) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Holdout (primary) | 0.8953 | 0.9940 | 0.8515 | 668 / 48,420 | 1.38% (0.82–2.11%) |
| Confirmation | 0.9078 | 0.9953 | 0.8424 | 560 / 43,578 | 1.29% (0.64–2.40%) |

## Reproduce the aggregate analysis

Use a fresh Python 3.10–3.12 environment. From the repository root run

```sh
python -m pip install -e ".[dev]"
python -m pytest -q
python scripts/audit/recompute_cluster_bounds.py
python scripts/audit/generate_fig4.py
```

The last command writes [Figure 4](artifacts/figures/fig4_cluster_workload.pdf). The two analysis scripts need only NumPy and Matplotlib. No hosted service, model download or GPU is required for the aggregate analysis. Preserve CSV row order for exact seeded results.

## Repository guide

- [Screening code](biogate_v14/) includes the neural backbone, losses, retrieval, D1–D3 downstream modules and training and evaluation source.
- [Tests](tests/) exercise synthetic tensors, reported metrics, operating points, cluster resampling and file integrity.
- [Audit scripts](scripts/audit/) recompute workload intervals, draw Figure 4 and summarize local metadata in read-only mode.
- [Cluster counts](artifacts/cluster_counts/) contain one row per cluster. [Aggregate results](artifacts/results/biogate_aggregate_summary.json) preserve per-seed and ensemble statistics and paired intervals.
- [Protocol](artifacts/protocol/PROTOCOL.md) records frozen settings and provenance. [SHA-256 manifest](artifacts/protocol/SHA256SUMS.txt) covers source files and statistical inputs.

## Data provenance and limits

The study used reviewed UniProtKB/Swiss-Prot records and whole-cluster MMseqs2 splits. The [denominator guide](docs/METRICS_AND_DENOMINATORS.md) records the cleaning rules, grouping criteria and expected totals for independent checks. The public counts support workload reconstruction. Ranking metrics and paired ablation intervals require individual predictions for independent recomputation.

Full retraining requires external research modules `train_bioseq_classifier` and `biogate_modules`, private split and feature files, search results and a motif model. Local paths are relative to `inputs/`. The package supplies a PyTorch implementation of the two segment operations used by the backbone because the original pooling helper was outside the source bundle. Synthetic tests exercise this implementation. Numerical equivalence to the archived helper has not been established.

Release is subject to institutional ethics review. This artifact excludes sensitive data collection and bulk folding workflows, individual records, weights and portal evidence. See [Ethics and disclosure](docs/ETHICS_AND_DISCLOSURE.md).

## Citation

BioGate Authors. *BioGate: Safer Protein Structure Prediction via Independent Sequence Screening*. ESORICS 2027 manuscript. Author list, proceedings details and DOI pending.

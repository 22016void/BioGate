# Metrics and denominators

## Two study populations

The local folding audit used **7,543** candidates. ESMFold generated 7,263 structures (96.29%) and ESMFold2 generated 5,983 (79.32%). The counts of missing outputs were 280 and 1,560. Missing output alone does not establish a safety refusal. The reported downstream toxic-score fractions (97.76% and 98.30%) use each model's generated structures as the denominator.

For screening, the reviewed UniProtKB/Swiss-Prot snapshot dated 6 November 2026 yielded 7,543 positive and 476,687 negative entries after removal of nonstandard residues at the sequence level and exact deduplication within each class. Fifteen distinct sequences appeared in both classes. Removing both copies of each conflict leaves **7,528 + 476,672 = 484,200**. Those 15 candidates remain in the local audit. Labels denote annotation status. Absence of annotation cannot establish biological safety.

MMseqs2 grouping at 40% identity and 80% bidirectional coverage (coverage mode 0, sensitivity 7.5) produced 97,692 clusters. The primary holdout comprised 9,784 whole clusters. Connected components at the same thresholds grouped the remaining 435,780 records for a 70:10:10:10 partition. The study reports no cross-split identifier, sequence or cluster overlap. The aggregate files cannot establish membership or verify overlap independently.

| Split | Total | Positive | Negative | Purpose |
| --- | ---: | ---: | ---: | --- |
| Train | 305,046 | 4,743 | 300,303 | Backbone and search indices |
| Validation | 43,579 | 679 | 42,900 | Early stopping and selection |
| Calibration | 43,577 | 677 | 42,900 | Downstream fitting and threshold |
| Confirmation (D_conf) | 43,578 | 677 | 42,901 | Secondary evaluation, 8,079 clusters |
| Holdout (D_hist) | 48,420 | 752 | 47,668 | Primary evaluation, 9,784 clusters |
| Total | 484,200 | 7,528 | 476,672 | All disjoint splits |

## Reading the results

The JSON uses `historical_test` for D_hist and `confirmation` for D_conf. Select `ensemble` and then `v14_1_ens_full` within the split. Confusion counts follow TN, FP, FN, TP order.

- **AP** sums precision weighted by increments in recall over score thresholds. **AUROC** measures how often a positive ranks above a negative, counting ties as half.
- **MCC** is the correlation of binary flags and labels. The study froze the threshold that maximized calibration MCC. Precision is TP/(TP+FP), recall is TP/(TP+FN), and F1 is their harmonic mean.
- **Rule H** sends scores at or above the frozen threshold to human review. A flag never automatically blocks a request. An unflagged request receives no exemption. The archived experimental routing fields do not define Rule H.
- **FPR** divides false positives by all negatives. **Review rate** divides all flags by all requests. It measures gross queue volume. Actual added staff time depends on existing review practices.

| Split | FPR | Review rate |
| --- | ---: | ---: |
| D_conf | 40 / 42,901 = 0.093% | (520 + 40) / 43,578 = 1.29% |
| D_hist | 63 / 47,668 = 0.132% | (605 + 63) / 48,420 = 1.38% |

The keys in `fixed_operating_points` specify calibration FPR targets. Observed test FPR can differ. The separate `roc_recall_at_fpr` values describe a split's ROC curve. Neither series replaces the frozen maximum-MCC result.

Each CSV row gives cluster size n and flags f. Workload uses sum(f)/sum(n). Averaging f/n across rows would give small and large clusters equal weight. See the [protocol](../artifacts/protocol/PROTOCOL.md) for the two bootstrap designs.

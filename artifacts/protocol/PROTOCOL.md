# Frozen screening protocol

The original protocol was recorded on 2026-12-28 at 10:08:30 CST. Its SHA-256 digest before editing was
`2f45731f2395d738d217db04776ec8a1fc92aabf6d5a74e0b4a080f1154caad4`.
The digest identifies the archived source document. The adjacent manifest covers the public adaptation and uses repository-relative paths and LF line endings.

## Model and selection

Train one backbone per seed (42, 43, 44) for the full objective with T1 PD-pAUC and the plain BCE comparison. The frozen settings were 9 epochs, 6 minimum epochs, first eligible checkpoint at epoch 4, patience 4, batch size 512, learning rate 0.0006 and SAM radius 0.03. Use validation for model selection.

D1 supplies MMseqs2 homology evidence. D2 combines motif and prototype evidence with cross-domain similarity local scaling (CSLS). D3 performs evidential fusion and beta calibration without a length penalty. Fit downstream components with five cluster-grouped folds on calibration data. Fix the maximum-MCC threshold before evaluating either test set.

## Statistical checks

The paired ablation analysis resampled whole clusters jointly across models 2,000 times with seed 20261226. The JSON stores variant minus full in fractional units. Multiply by 100 for percentage points. The intervals are archived results. The public counts cannot reconstruct paired predictions.

For review workload, preserve CSV row order and reset NumPy default_rng to 2027 for each split. Draw K indices uniformly with replacement from K clusters per replicate. Divide the sum of sampled flags by the sum of sampled sizes, including repeated clusters. Take the 2.5th and 97.5th percentiles of 10,000 replicates with linear interpolation. Figure 4 also shows a binomial reference with fixed N and pooled flag probability.

## Verification environment

Python 3.11.7, NumPy 2.4.6, SciPy 1.17.1, scikit-learn 1.9.1, PyTorch 2.6.0+cu124, Matplotlib 3.11.2 and pytest 8.4.2. These are the local verification versions. PDF layout may vary with installed fonts, so the manifest covers the plotting source and inputs.

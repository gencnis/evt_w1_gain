# Missingness Experiments

This phase compares imputation methods under MCAR, MAR and MNAR missingness on UCI Spambase.

The dataset is split into 80% training and 20% test data. For each mechanism, 20% of feature cells are hidden using five random seeds (0-4).

The `capital_run_length_average` feature stays observed in all experiments. Normalization uses observed training values only.

## Methods

- Median imputation
- KNN (k=5)
- MICE-style IterativeImputer (max_iter=10)
- GAIN (10000 training iterations)

All methods use the same missingness masks within each mechanism and seed. RMSE is calculated on artificially hidden test values.

## Results

Mean RMSE and standard deviation across five seeds:

| Method | MCAR | MAR | MNAR |
|---|---|---|---|
| Median | 0.066137 ± 0.001562 | 0.066521 ± 0.002526 | 0.080935 ± 0.002645 |
| KNN | 0.061177 ± 0.001083 | 0.059529 ± 0.002008 | 0.069256 ± 0.002454 |
| MICE-style | 0.059023 ± 0.002305 | 0.060800 ± 0.006994 | 0.070729 ± 0.005517 |
| GAIN | 0.060959 ± 0.002221 | 0.061361 ± 0.002298 | 0.073182 ± 0.002825 |

MICE-style had the lowest average RMSE under MCAR. KNN performed best under MAR and MNAR.

All 15 MICE runs produced convergence warnings. No non-finite RMSE values were observed in the GAIN runs.

These results are limited to five seeds, one dataset and the selected model settings. Different missingness mechanisms also hide different values, which affects direct comparisons between mechanisms.

## Files

- `01_prepare_data.py` - Train/test split
- `02_generate_masks.py` - Missingness masks
- `03_prepare_inputs.py` - Normalization
- `04_baselines.py` - Median and KNN
- `05_mice_baseline.py` - MICE-style imputation
- `06_gain_baseline.py` - GAIN
- `07_run_multiseed.py` - Experiment runner
- `08_summarize_results.py` - Result summary

The individual runs and summary tables are in `results/`.

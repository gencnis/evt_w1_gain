# Experiment Protocol

## Research questions

1. How does GAIN perform under MCAR, MAR and MNAR missingness?
2. Does lower imputation RMSE lead to better classification performance?

## Dataset

UCI Spambase will be used for the experiments.

- 4601 samples
- 57 numerical features
- Binary spam classification target

The data will be split into 80% training and 20% test data using a fixed split (`random_state=42`).

The class label will not be used during imputation.

## Missingness

Three missingness mechanisms will be compared:

- **MCAR:** Feature values are hidden randomly.
- **MAR:** Missingness depends on another observed feature.
- **MNAR:** Missingness depends on the value being hidden.

The target missing rate is 20%.

Each method will receive the same missingness mask for a given mechanism and seed. The original hidden values will only be used to generate the synthetic masks where necessary and to evaluate the results.

## Methods

- Median imputation
- KNN imputation
- MICE-style IterativeImputer
- GAIN

Existing implementations from Assignment 01 will be reused where appropriate.

## Evaluation

Imputation performance will be measured using RMSE on artificially hidden values.

Classification performance will be evaluated using Logistic Regression and ROC-AUC.

Imputation models and preprocessing will be fitted using training data only. The test set will remain separate.

Runtime, convergence warnings and failed runs will also be recorded.

## Experimental runs

The initial experiments will use five fixed random seeds (0-4).

If the pipeline works correctly, the comparison will be extended to ten seeds.

Methods will be compared under the same data split, missingness masks and evaluation procedure.

The experiment configuration will be recorded before running the final comparisons.

## Mask generation

Training and test masks will be generated separately for each seed.

The target missing rate is 20% of all feature cells.

- MCAR: Values are hidden uniformly across the 56 eligible features.
- MAR: `capital_run_length_average` stays observed. Missingness in other features depends on this column.
- MNAR: Missingness depends on the value of the feature itself.

For MAR and MNAR, sampling weights will be calculated as:

`weight = 0.5 + percentile_rank`

Percentile ranks are calculated separately for each feature, except in MAR where the same observed reference feature determines the weights.

Missing cells will be sampled without replacement using these weights. The number of hidden cells will be fixed at 20% of the total feature cells, rounded to the nearest integer.

Seeds 0-4 will be used initially. The test mask will use `seed + 10000` to keep it independent from the training mask.

All methods will receive identical masks for each mechanism and seed.

The generated masks will be checked for missing rates, fully missing columns and the observed MAR reference feature.

Hidden values will not be available to the imputation models. They will only be used to generate synthetic missingness and calculate evaluation metrics.

The MAR reference feature stays observed in all three mechanisms to keep the available information consistent.

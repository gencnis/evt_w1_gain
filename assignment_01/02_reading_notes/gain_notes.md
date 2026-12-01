# GAIN Paper Notes

Yoon, Jordon and van der Schaar (2018), ICML.

## Main idea

GAIN uses adversarial training to fill missing values.

The generator uses observed values, a missingness mask and random noise to produce a completed sample. The discriminator tries to identify which values were originally observed.

The hint mechanism reveals part of the mask to the discriminator. This helps guide the training process.

The generator is trained with both an adversarial loss and a reconstruction loss.

## Experiments

The paper evaluates GAIN on five UCI datasets: Breast, Spam, Letter, Credit and News.

The main comparison uses 20% MCAR missingness. The baselines include MICE, MissForest, matrix completion, autoencoder and EM.

GAIN achieves an RMSE of 0.0513 ± 0.0016 on the Spam dataset.

The paper also examines how imputation affects prediction performance.

## Limitations and questions

- The theoretical results rely mainly on the MCAR assumption.
- The paper and official implementation differ in their hint and loss formulations.
- RMSE depends on the normalization and evaluation procedure.
- Lower imputation error does not automatically mean better prediction performance.
- Training stability and random seeds matter when reproducing the results.

Our implementation checks and experimental results are documented in `../03_experiments/`.

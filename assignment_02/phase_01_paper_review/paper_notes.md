# GAIN Paper Review

Yoon, Jordon and van der Schaar (2018), ICML.

## Research problem

The paper investigates how to estimate missing values while preserving relationships between features.

GAIN adapts adversarial training to the imputation problem. Unlike a standard GAN, the generator works with partially observed samples.

The main contribution is the hint mechanism, which provides partial information about the observation mask to the discriminator.

## Method

- The generator fills missing entries using observed values, a mask and random noise.
- The discriminator predicts which entries were originally observed.
- The hint vector reveals part of the mask.
- The generator combines adversarial and reconstruction losses.

The theoretical analysis is mainly developed under the MCAR assumption.

## Experiments

The paper uses five UCI datasets: Breast, Spam, Letter, Credit and News.

The main experiments use 20% MCAR missingness and compare GAIN with MICE, MissForest, matrix completion, autoencoder and EM.

Imputation accuracy is evaluated using RMSE. The paper also investigates prediction performance using AUROC.

For the Spam dataset, Table 2 reports an RMSE of 0.0513 ± 0.0016 for GAIN.

## Results to examine

- Figure 1: GAIN architecture and data flow.
- Table 1: Ablation study, including the hint mechanism.
- Table 2: Imputation performance against the baselines.
- Figure 2: Performance under different experimental settings.
- Table 3: Prediction performance after imputation.

## Points to investigate

- How well do the results extend beyond MCAR?
- Are the baseline configurations and evaluation procedures comparable?
- Does lower RMSE consistently improve prediction performance?
- How sensitive is GAIN to random initialization?
- Can the reported results be reproduced using the released code?

## Connection to our experiments

In the first assignment, MICE-style imputation achieved a lower average RMSE than GAIN under our controlled MCAR setup.

The official GAIN implementation also produced NaN results in two of ten runs.

These results do not directly contradict the paper because implementation and evaluation details differ. They do, however, motivate further testing.

For the second assignment, we will examine different missingness mechanisms and compare imputation accuracy with downstream classification performance.

## Strengths and limitations

GAIN's main strength is its ability to use relationships between observed features when filling missing values. The hint mechanism is also an important contribution because it helps the discriminator learn which entries were imputed.

The paper compares several methods across multiple datasets rather than relying on a single example.

However, the main experiments focus on artificially generated MCAR missingness. This makes the comparisons controlled, but real-world missingness can be more complicated.

Another limitation is that imputation quality is mainly measured using RMSE. A low RMSE does not necessarily mean that the completed data will perform better in a prediction task.

## Our observations

Our previous experiments raised two issues worth examining further.

First, the evaluation procedure affected the reported RMSE even when the imputed values stayed the same.

Second, the official GAIN code produced two NaN results across ten seeded runs in our test environment. This does not establish that GAIN is generally unstable, but it shows why reporting only successful runs can be misleading.

For the second assignment, we will test how the methods behave under MCAR, MAR and MNAR missingness. We will also compare RMSE with classification performance.

# Week 2 — Study-time Statistics

This folder contains a runnable, dependency-free mini-lab for descriptive
statistics, paired observations, and gradient descent.

## Files

- `study_statistics.py` — calculations, gradient-descent comparison, and plot generation
- `test_study_statistics.py` — focused checks for the statistics and edge cases
- `output.txt` — actual output from running the script
- `loss_comparison.svg` — loss versus iteration for learning rates 0.01 and 0.1

## Run

Requires Python 3.10 or later; there are no third-party dependencies.

```bash
cd week2
python study_statistics.py
python -m unittest -v
```

Running the script prints the calculations and refreshes `output.txt` and
`loss_comparison.svg` in this folder.

## Data and method

The eight study-hour/quiz-mark pairs use the realistic example supplied in the
assignment clarification:

```text
study_hours = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0]
quiz_marks  = [42, 48, 55, 62, 68, 74, 81, 88]
```

The values are synthetic and were entered directly from the assignment; no
external data file or dataset is used. The repository did not include separate
Sheet 3 or Sheet 5 files, so the walkthrough is reproduced with these supplied
inputs and the specified calculations.

Variance is reported both as population variance (divide by `n`) and sample
variance (divide by `n - 1`). Both corresponding standard deviations are shown.
The paired-data covariance is reported using both conventions; Pearson
correlation is unitless and is undefined for a constant-valued list. The
gradient-descent demo fits a line to standardized study hours and marks, using
mean squared error and the same initialization and 200 iterations for each
learning rate.

## Calculation steps

For the study-hour list, the values sum to `22.5`, so the mean is
`22.5 / 8 = 2.8125`. After sorting, the middle pair is `2.5` and `3.0`, giving
median `(2.5 + 3.0) / 2 = 2.75`. The squared deviations from the mean sum to
`12.46875`; population variance is `12.46875 / 8 = 1.55859375`, while sample
variance is `12.46875 / 7 = 1.78125`. Standard deviation is the square root of
the corresponding variance.

For paired study hours `x` and quiz marks `y`, covariance is calculated from
`sum((x - mean(x)) * (y - mean(y)))`; the sum of cross-deviations is `149.125`.
Divide by 8 for population covariance (`18.640625`) or by 7 for sample
covariance (`21.303571...`). Pearson correlation is sample covariance divided
by the product of the sample standard deviations. The separate vector dot
product is `1*4 + 2*5 + 3*6 = 32`.

For gradient descent, each input column is standardized, coefficients start at
zero, and each step updates intercept and slope by subtracting the learning
rate times the mean-squared-error gradient. Both rates use the same 200 steps;
the initial and final losses are recorded in `output.txt` and plotted in
`loss_comparison.svg`.

## Observations

- The study-hour mean exceeds its median because the largest value (5 hours)
  pulls the mean upward.
- Replacing that 5 with 25 substantially increases the mean and variance,
  while the median changes much less.
- The 0.1 learning rate reduces the loss faster than 0.01 in this standardized
  setup. Correlation describes association in this synthetic sample; it does
  not establish that study time causes a higher quiz mark.
- The constant-vector check reports correlation as undefined rather than
  dividing by a zero standard deviation.

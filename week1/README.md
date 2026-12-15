# Expense Data Cleaning and Exploratory Analysis

## Overview

This project cleans a fictional expense dataset and produces:

- `expenses.csv`: original dataset with 18 records
- `clean.csv`: cleaned dataset
- `category_totals.csv`: category-wise expense totals
- `category_expenses.png`: labelled category bar chart
- `expense_analysis.py`: data cleaning and analysis source code
- `test_expense_analysis.py`: normal and boundary-case tests

## Requirements

- Python 3.10 or later
- NumPy
- Pandas
- Matplotlib

## Setup and Execution

```bash
cd week1
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python expense_analysis.py
```

On Windows, activate the environment with `.venv\Scripts\activate`.

## Run Tests

```bash
python -m unittest -v test_expense_analysis.py
```

The tests cover duplicate removal and invalid dates, median filling for a missing
amount, category normalization, zero and upper-bound amount handling, and
category aggregation.

## Cleaning Rules

1. Strip whitespace from text fields and normalize column names.
2. Parse dates and amounts; invalid values become missing.
3. Normalize known category labels (for example, "fuel" becomes "Transport").
4. Fill unknown or missing categories with "Other".
5. Fill missing amounts with the median of valid amounts between 0 and 100,000.
6. Drop rows with invalid/missing dates, negative amounts, or amounts above 100,000.
7. Remove exact duplicate rows.
8. Sort and export the cleaned records.

## Observations

The original dataset contains missing values, a negative amount, an invalid
date, and an exact duplicate row. It has 18 records, while cleaning retains
valid expense records and combines repeated observations. The category totals
show Rent as the largest expense category in this fictional sample.

## Limitations

- The data is fictional and does not represent real people or financial activity.
- Median imputation is a reasonable practical default, but it may not match
  domain-specific billing patterns.
- Invalid dates and out-of-range amounts are removed rather than inferred.
- Duplicate detection only removes exact duplicate rows.
- The bar chart is exploratory and should not be used for formal financial
  forecasting.

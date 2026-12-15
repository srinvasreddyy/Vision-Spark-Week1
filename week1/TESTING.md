# Testing Evidence

Environment:

- Python 3.12
- pandas 2.3.3
- NumPy 2.2.6
- Matplotlib 3.10.8

Command:

```text
cd week1
.venv/bin/python -m unittest -v test_expense_analysis.py
```

Expected and observed result:

```text
test_category_boundary_and_zero_amount ... ok
test_category_totals_are_grouped ... ok
test_missing_amount_is_filled_with_median ... ok
test_normal_cleaning_removes_duplicates_and_invalid_rows ... ok

Ran 4 tests in 0.026s

OK
```

Normal cases are represented by duplicate removal, valid row cleaning, category
grouping, and standard aggregation. Boundary cases include a zero amount,
the inclusive 100,000 limit, an amount above the limit, an unknown category,
and median filling for a missing amount.

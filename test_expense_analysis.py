import unittest

import pandas as pd

from expense_analysis import clean_expenses, category_totals, normalize_category


class ExpenseCleaningTests(unittest.TestCase):
    def test_normal_cleaning_removes_duplicates_and_invalid_rows(self):
        source = pd.DataFrame({
            "date": ["2026-01-01", "2026-01-01", "2026-01-02", "invalid"],
            "category": ["groceries", "groceries", "transport", "rent"],
            "description": ["Milk", "Milk", "Bus", "Invalid date"],
            "amount": [10.0, 10.0, 20.0, -5.0],
        })

        cleaned = clean_expenses(source)

        self.assertEqual(len(cleaned), 2)
        self.assertEqual(cleaned["category"].tolist(), ["Groceries", "Transport"])
        self.assertEqual(cleaned["amount"].tolist(), [10.0, 20.0])

    def test_missing_amount_is_filled_with_median(self):
        source = pd.DataFrame({
            "date": ["2026-01-01", "2026-01-02", "2026-01-03"],
            "category": ["Other", "Other", "Other"],
            "description": ["A", "B", "C"],
            "amount": [10.0, 30.0, None],
        })

        cleaned = clean_expenses(source)

        amounts_by_description = dict(zip(cleaned["description"], cleaned["amount"]))
        self.assertEqual(amounts_by_description["A"], 10.0)
        self.assertEqual(amounts_by_description["B"], 30.0)
        self.assertEqual(amounts_by_description["C"], 20.0)

    def test_category_boundary_and_zero_amount(self):
        source = pd.DataFrame({
            "date": ["2026-01-01", "2026-01-02", "2026-01-03"],
            "category": [None, "fuel", "Unknown"],
            "description": ["Free", "Gas", "Misc"],
            "amount": [0.0, 100000.0, 100000.01],
        })

        cleaned = clean_expenses(source)

        self.assertEqual(len(cleaned), 2)
        self.assertEqual(cleaned["amount"].tolist(), [0.0, 100000.0])
        self.assertEqual(normalize_category(None), "Other")
        self.assertEqual(normalize_category(" fuel "), "Transport")

    def test_category_totals_are_grouped(self):
        cleaned = pd.DataFrame({
            "date": pd.to_datetime(["2026-01-01", "2026-01-02"]),
            "category": ["Groceries", "Groceries"],
            "description": ["A", "B"],
            "amount": [10.25, 4.75],
        })

        totals = category_totals(cleaned)

        self.assertEqual(totals.to_dict("records"), [
            {"category": "Groceries", "amount": 15.0}
        ])


if __name__ == "__main__":
    unittest.main()

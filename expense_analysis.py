"""Clean fictional expense data and create exploratory analysis outputs."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


CATEGORY_ALIASES = {
    "grocer": "Groceries",
    "grocery": "Groceries",
    "groceries": "Groceries",
    "transport": "Transport",
    "rent": "Rent",
    "dining": "Dining",
    "utilities": "Utilities",
    "entertainment": "Entertainment",
    "fuel": "Transport",
}


def normalize_category(value):
    if pd.isna(value) or not str(value).strip():
        return "Other"
    key = str(value).strip().lower()
    return CATEGORY_ALIASES.get(key, str(value).strip().title())


def clean_expenses(df):
    """Return a cleaned copy of an expense DataFrame."""
    cleaned = df.copy()
    cleaned.columns = [str(column).strip().lower() for column in cleaned.columns]

    required = {"date", "category", "description", "amount"}
    missing_columns = required.difference(cleaned.columns)
    if missing_columns:
        raise ValueError("Missing required columns: " + ", ".join(sorted(missing_columns)))

    for column in ("category", "description"):
        cleaned[column] = cleaned[column].astype("string").str.strip()

    cleaned["date"] = pd.to_datetime(cleaned["date"], errors="coerce")
    cleaned["amount"] = pd.to_numeric(cleaned["amount"], errors="coerce")
    cleaned["category"] = cleaned["category"].map(normalize_category)

    # Use the median of valid positive/non-negative amounts for missing amounts.
    valid_amounts = cleaned.loc[
        cleaned["amount"].between(0, 100000), "amount"
    ]
    median_amount = valid_amounts.median()
    cleaned["amount"] = cleaned["amount"].fillna(median_amount)

    cleaned = cleaned.loc[
        cleaned["date"].notna()
        & cleaned["amount"].between(0, 100000)
    ].copy()
    cleaned = cleaned.drop_duplicates()
    cleaned["amount"] = cleaned["amount"].astype(float)

    if cleaned.empty:
        raise ValueError("No valid expense records remain after cleaning.")

    cleaned = cleaned.sort_values(["date", "category", "description"]).reset_index(drop=True)
    return cleaned


def category_totals(cleaned):
    totals = (
        cleaned.groupby("category", as_index=False)["amount"]
        .sum()
        .sort_values("amount", ascending=False)
        .reset_index(drop=True)
    )
    totals["amount"] = totals["amount"].round(2)
    return totals


def make_bar_chart(totals, output_path):
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.bar(totals["category"], totals["amount"], color="#4472C4")
    ax.set_title("Total Expenses by Category")
    ax.set_xlabel("Category")
    ax.set_ylabel("Amount")
    ax.tick_params(axis="x", rotation=30)

    for index, amount in enumerate(totals["amount"]):
        ax.text(index, amount, f"{amount:.2f}", ha="center", va="bottom")

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Clean and analyze expense data.")
    parser.add_argument("--input", default="expenses.csv", type=Path)
    parser.add_argument("--clean", default="clean.csv", type=Path)
    parser.add_argument("--chart", default="category_expenses.png", type=Path)
    parser.add_argument("--totals", default="category_totals.csv", type=Path)
    args = parser.parse_args()

    original = pd.read_csv(args.input)
    print(f"Original records: {len(original)}")
    print(f"Missing values before cleaning:\n{original.isna().sum().to_string()}")
    print(f"Duplicate rows before cleaning: {original.duplicated().sum()}")

    cleaned = clean_expenses(original)
    totals = category_totals(cleaned)

    args.clean.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(args.clean, index=False, date_format="%Y-%m-%d")
    totals.to_csv(args.totals, index=False)
    make_bar_chart(totals, args.chart)

    print(f"Clean records: {len(cleaned)}")
    print(f"Category totals:\n{totals.to_string(index=False)}")
    print(f"Saved: {args.clean}, {args.totals}, {args.chart}")


if __name__ == "__main__":
    main()

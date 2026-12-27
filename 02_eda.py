"""
Task 2: Exploratory Data Analysis (EDA)
---------------------------------------
Loads the raw dataset from data/books.csv, cleans missing values and duplicates,
converts prices and ratings into numeric columns, summarizes the dataset, and
analyzes:
  1. Price distribution
  2. Star rating distribution
  3. Relationship between book price and star rating

Saves:
  - outputs/books_clean.csv   (cleaned dataset ready for visualization)
  - outputs/eda_findings.txt  (human-readable summary of actual findings)
"""

from pathlib import Path
import pandas as pd

INPUT_FILE = Path("data/books.csv")
CLEAN_CSV = Path("outputs/books_clean.csv")
FINDINGS_FILE = Path("outputs/eda_findings.txt")

# Mapping from scraped word ratings to numeric values (1 to 5)
RATING_MAP = {
    "One": 1,
    "Two": 2,
    "Three": 3,
    "Four": 4,
    "Five": 5,
}


def interpret_correlation(r: float) -> str:
    """Turn a Pearson/Spearman correlation value into plain English."""
    if pd.isna(r):
        return "undefined (not enough variation in the data)"
    abs_r = abs(r)
    if abs_r < 0.1:
        strength = "negligible (virtually no)"
    elif abs_r < 0.3:
        strength = "weak"
    elif abs_r < 0.5:
        strength = "moderate"
    elif abs_r < 0.7:
        strength = "moderately strong"
    else:
        strength = "strong"
    direction = "positive" if r > 0 else "negative" if r < 0 else "zero"
    if abs_r < 0.1:
        return f"{strength} linear/monotonic relationship"
    return f"{strength} {direction} relationship"


def main() -> None:
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}. Run 01_scrape.py first."
        )

    # 1. Load raw scraped data
    raw_df = pd.read_csv(INPUT_FILE, encoding="utf-8-sig")
    raw_rows, raw_cols = raw_df.shape

    # 2. Check missing values and duplicates BEFORE cleaning
    missing_before = raw_df.isna().sum()
    exact_duplicates = int(raw_df.duplicated().sum())
    url_duplicates = int(raw_df.duplicated(subset=["url"]).sum()) if "url" in raw_df.columns else 0

    # 3. Clean the data
    df = raw_df.copy()

    # Strip leading/trailing whitespace from text columns and convert blank strings to NaN
    text_columns = ["title", "price", "rating", "availability", "url"]
    for col in text_columns:
        if col in df.columns:
            df[col] = df[col].astype("string").str.strip()
            df.loc[df[col] == "", col] = pd.NA

    # Drop duplicate rows based on product URL (each book has a unique product page)
    rows_before_dedup = len(df)
    df = df.drop_duplicates(subset=["url"], keep="first")
    duplicates_removed = rows_before_dedup - len(df)

    # Convert raw price strings like "£51.77" to numeric float values
    if "price" in df.columns:
        extracted_price = df["price"].str.extract(r"(\d+(?:\.\d+)?)", expand=False)
        df["price_gbp"] = pd.to_numeric(extracted_price, errors="coerce")
    elif "price_gbp" in df.columns:
        # Fallback if using an older CSV where price_gbp already existed
        df["price_gbp"] = pd.to_numeric(df["price_gbp"], errors="coerce")
    else:
        raise KeyError("Expected a 'price' or 'price_gbp' column in data/books.csv")

    # Convert raw star ratings ("One".."Five") to numeric values (1..5)
    mapped_rating = df["rating"].map(RATING_MAP)
    numeric_fallback = pd.to_numeric(df["rating"], errors="coerce")
    df["rating_num"] = mapped_rating.fillna(numeric_fallback).astype("Int64")

    # Helper feature columns for analysis
    df["in_stock"] = df["availability"].str.contains("in stock", case=False, na=False)
    df["title_length"] = df["title"].str.len()

    # Drop rows missing any required analytical field
    rows_before_dropna = len(df)
    df = df.dropna(subset=["title", "price_gbp", "rating_num", "url"]).copy()
    missing_rows_removed = rows_before_dropna - len(df)

    # Convert rating_num from nullable Int64 to regular int64 after dropping NaNs
    df["rating_num"] = df["rating_num"].astype(int)
    df["price_gbp"] = df["price_gbp"].astype(float)
    df = df.reset_index(drop=True)

    # 4. Statistical summaries
    price = df["price_gbp"]
    q1 = price.quantile(0.25)
    q3 = price.quantile(0.75)
    iqr = q3 - q1
    skewness = price.skew()

    cheapest = df.loc[price.idxmin()]
    most_expensive = df.loc[price.idxmax()]

    # Price distribution buckets (£0-20, £20-30, £30-40, £40-50, £50+)
    bins = [0, 20, 30, 40, 50, float("inf")]
    labels = ["£0–£20", "£20–£30", "£30–£40", "£40–£50", "£50+"]
    price_buckets = (
        pd.cut(price, bins=bins, labels=labels, right=False)
        .value_counts()
        .reindex(labels, fill_value=0)
    )

    # Rating counts and percentages (always ordered 1 to 5 stars)
    rating_counts = df["rating_num"].value_counts().reindex([1, 2, 3, 4, 5], fill_value=0)
    rating_pct = (rating_counts / len(df) * 100).round(2)

    # Availability counts
    availability_counts = df["availability"].value_counts(dropna=False)

    # Price vs. Rating grouped summary
    price_by_rating = (
        df.groupby("rating_num")["price_gbp"]
        .agg(count="count", mean="mean", median="median", std="std", min="min", max="max")
        .reindex([1, 2, 3, 4, 5])
    )

    # Correlation between price and rating
    pearson_r = df["price_gbp"].corr(df["rating_num"], method="pearson")
    # Spearman rank correlation = Pearson correlation of the ranked values (avoids needing scipy)
    spearman_r = df["price_gbp"].rank().corr(df["rating_num"].rank(), method="pearson")

    # Identify highest and lowest average-priced rating tiers
    highest_avg_rating = int(price_by_rating["mean"].idxmax())
    lowest_avg_rating = int(price_by_rating["mean"].idxmin())

    # 5. Build a clear findings report
    lines = [
        "============================================================",
        "  CodeAlpha Data Analytics - EDA Findings (Books to Scrape) ",
        "============================================================",
        "",
        "1. DATASET OVERVIEW & DATA CLEANING",
        "-----------------------------------",
        f"Raw rows x columns        : {raw_rows} x {raw_cols}",
        f"Columns in raw file       : {', '.join(raw_df.columns)}",
        f"Exact duplicate rows      : {exact_duplicates}",
        f"Duplicate URLs            : {url_duplicates}",
        f"Duplicates removed (URL)  : {duplicates_removed}",
        f"Rows dropped (missing req): {missing_rows_removed}",
        f"Clean rows x columns      : {df.shape[0]} x {df.shape[1]}",
        f"Missing values (clean)    : {int(df[['title', 'price_gbp', 'rating_num', 'url']].isna().sum().sum())}",
        "",
        "Missing values BEFORE cleaning:",
    ]
    for col, count in missing_before.items():
        lines.append(f"  - {col}: {int(count)}")

    lines.extend(
        [
            "",
            "2. PRICE DISTRIBUTION (GBP)",
            "---------------------------",
            f"Mean price      : £{price.mean():.2f}",
            f"Median price    : £{price.median():.2f}",
            f"Std. deviation  : £{price.std():.2f}",
            f"Minimum price   : £{price.min():.2f}",
            f"25th pct (Q1)   : £{q1:.2f}",
            f"75th pct (Q3)   : £{q3:.2f}",
            f"IQR (Q3 - Q1)   : £{iqr:.2f}",
            f"Maximum price   : £{price.max():.2f}",
            f"Skewness        : {skewness:.4f}",
            "",
            f"Cheapest book       : {cheapest['title']} (£{cheapest['price_gbp']:.2f}, {cheapest['rating_num']}★)",
            f"Most expensive book : {most_expensive['title']} (£{most_expensive['price_gbp']:.2f}, {most_expensive['rating_num']}★)",
            "",
            "Price Range Breakdown:",
        ]
    )
    for label, count in price_buckets.items():
        pct = count / len(df) * 100
        lines.append(f"  - {label:<8}: {int(count):>4} books ({pct:>5.2f}%)")

    lines.extend(
        [
            "",
            "3. STAR RATING DISTRIBUTION",
            "---------------------------",
        ]
    )
    for stars in [1, 2, 3, 4, 5]:
        lines.append(
            f"  - {stars} star(s): {int(rating_counts[stars]):>4} books ({rating_pct[stars]:>5.2f}%)"
        )
    most_common_rating = int(rating_counts.idxmax())
    least_common_rating = int(rating_counts.idxmin())
    lines.append(
        f"Most common rating  : {most_common_rating} star(s) ({int(rating_counts[most_common_rating])} books)"
    )
    lines.append(
        f"Least common rating : {least_common_rating} star(s) ({int(rating_counts[least_common_rating])} books)"
    )

    lines.extend(
        [
            "",
            "4. AVAILABILITY BREAKDOWN",
            "-------------------------",
        ]
    )
    for status, count in availability_counts.items():
        pct = count / len(df) * 100
        lines.append(f"  - {status}: {int(count)} books ({pct:.2f}%)")

    lines.extend(
        [
            "",
            "5. PRICE VS. STAR RATING RELATIONSHIP",
            "-------------------------------------",
            "Average / Median Price by Star Rating:",
            price_by_rating.round(2).to_string(),
            "",
            f"Highest avg price tier : {highest_avg_rating} star(s) (£{price_by_rating.loc[highest_avg_rating, 'mean']:.2f})",
            f"Lowest avg price tier  : {lowest_avg_rating} star(s) (£{price_by_rating.loc[lowest_avg_rating, 'mean']:.2f})",
            f"Pearson correlation    : {pearson_r:.4f} ({interpret_correlation(pearson_r)})",
            f"Spearman correlation   : {spearman_r:.4f} ({interpret_correlation(spearman_r)})",
            "",
            "6. KEY TAKEAWAYS & LIMITATIONS",
            "------------------------------",
            "- Books to Scrape is a synthetic sandbox site designed for learning web scraping,",
            "  so prices and ratings should be treated as practice data rather than real retail trends.",
            "- All prices are listed in British Pounds (GBP) without tax or discount adjustments.",
            "- Book categories, descriptions, and customer review counts were not collected in this pass.",
        ]
    )

    # 6. Save cleaned dataset and findings report
    CLEAN_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CLEAN_CSV, index=False, encoding="utf-8-sig")

    report_text = "\n".join(lines) + "\n"
    FINDINGS_FILE.write_text(report_text, encoding="utf-8")

    print(report_text)
    print(f"Saved cleaned dataset : {CLEAN_CSV}")
    print(f"Saved findings report : {FINDINGS_FILE}")


if __name__ == "__main__":
    main()

# CodeAlpha Data Analytics — Task 2: Exploratory Data Analysis (EDA)

Data cleaning and Exploratory Data Analysis (EDA) on **1,000 books** scraped from [Books to Scrape](https://books.toscrape.com/) using **Python & Pandas**.

## Project Contents

```text
CodeAlpha_EDA/
├── .gitignore
├── 02_eda.py                 # Cleaning, statistical summary & correlation script
├── requirements.txt          # pandas
├── README.md
├── data/
│   └── books.csv             # Raw input dataset (from Task 1)
└── outputs/
    ├── books_clean.csv       # Cleaned dataset (1,000 rows × 10 columns)
    └── eda_findings.txt      # Full plain-text findings report
```

## Actual Findings (Verified Run)

- **Data Quality:** `0` missing values, `0` exact duplicates, `0` duplicate URLs
- **Cleaning & Features:** Converted raw prices (e.g., `£51.77`) to float `price_gbp`, mapped star ratings (`One`–`Five`) to integer `rating_num` (1–5), added `in_stock` and `title_length`
- **Availability:** `1,000 / 1,000` books (**100%**) listed as `In stock`
- **Price Distribution (GBP):**
  - Mean: **£35.07** | Median: **£35.98** | Std. Dev: **£14.45**
  - Min: **£10.00** (*An Abundance of Katherines*, 5★) | Max: **£59.99** (*The Perfect Play (Play by Play #1)*, 3★)
  - Q1: **£22.11** | Q3: **£47.46** | IQR: **£25.35** | Skewness: **-0.0375** (nearly symmetric)
- **Star Rating Counts:** 1★ `226` (22.6%), 2★ `196` (19.6%), 3★ `203` (20.3%), 4★ `179` (17.9%), 5★ `196` (19.6%)
- **Price vs. Rating:** Pearson **r = 0.0282**, Spearman **r = 0.0292** (negligible relationship; highest avg is 4★ at £36.09, lowest is 1★ at £34.56)

## How to Run (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe 02_eda.py
```

*(Note: Books to Scrape is a synthetic sandbox website, so these patterns reflect practice data rather than real retail pricing.)*

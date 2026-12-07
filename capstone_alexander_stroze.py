"""ISM2411 Capstone — Small-Business Loan Portfolio
Author: Alexander Stroze
Questions: How does default vary by score? Which industries generated profit?
Does higher pricing coincide with positive realized profit for lower-score loans?
"""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parent
CHARTS = ROOT / "charts"
CHARTS.mkdir(exist_ok=True)

# 1. LOAD
df = pd.read_csv(ROOT / "data/capstone_finance.csv")
print(df.shape, df.head(), df.isna().sum(), df.describe(), sep="\n")
df.info()

# 2. CLEAN
# Inspection: duplicated rows, mixed or missing dates, text currency, inconsistent
# industry labels, missing region/score and 9999 employees. Losses are meaningful.
df.columns = df.columns.str.lower().str.replace(" ", "_")
df = df.drop_duplicates().copy()
assert df.loan_id.is_unique
# Recover valid alternate formats. There are still good useable outcomes with undated loans.
raw_date = df.application_date
dates = pd.to_datetime(raw_date, format="%Y-%m-%d", errors="coerce")
for fmt in ["%m/%d/%Y", "%B %d %Y"]:
    dates = dates.fillna(pd.to_datetime(raw_date, format=fmt, errors="coerce"))
df["application_date"] = dates
for col in ["profit", "loan_amount"]:
    df[col] = pd.to_numeric(df[col].str.replace(r"[$,]", "", regex=True))
df["industry"] = df.industry.str.strip().str.title().replace(
    {"Resturants": "Restaurants", "Constrction": "Construction"})
# Keep unknown geography explicit and avoid assigning borrowers invented scores.
df["region"] = df.region.fillna("Unknown")
df.loc[df.employees == 9999, "employees"] = pd.NA

# 3. DERIVED COLUMNS
df["defaulted"] = df.loan_status.eq("Default")
df["score_band"] = pd.cut(df.credit_score, [0, 619, 679, 739, float("inf")],
                          labels=["Below 620", "620–679", "680–739", "740+"])

# 4. DESCRIPTIVE SUMMARY
print(df.describe(), df.loan_status.value_counts(), sep="\n")
bands = df.groupby("score_band", observed=True).agg(
    loans=("loan_id", "size"), defaults=("defaulted", "sum"),
    rate=("interest_rate", "mean"), profit=("profit", "sum"), principal=("loan_amount", "sum"))
bands["default_pct"] = 100 * bands.defaults / bands.loans
bands["profit_pct"] = 100 * bands.profit / bands.principal

def finish(fig, name):
    fig.tight_layout()
    fig.savefig(CHARTS / name, dpi=180, bbox_inches="tight")
    plt.close(fig)

# 5. BUSINESS QUESTION 1 — What share of loans are currently in default by score?
fig, ax = plt.subplots(figsize=(6, 3))
ax.bar(bands.index.astype(str), bands.default_pct, color="#236779")
ax.set(title="Observed defaults by credit score", xlabel="Borrower credit score", ylabel="Loans in default (%)")
ax.yaxis.set_major_formatter(PercentFormatter(100))
finish(fig, "defaults.png")
# The lowest score band is the band with the highest actual percentage in default.

# 6. BUSINESS QUESTION 2 — Which industries generated the most and least profit?
industry = df.groupby("industry").profit.sum().sort_values()
fig, ax = plt.subplots(figsize=(6, 3.1))
ax.barh(industry.index, industry / 1e6, color=["#b3553e" if v < 0 else "#236779" for v in industry])
ax.axvline(0, color="black", linewidth=.7)
ax.set(title="Profit to date by industry", xlabel="Total profit ($ millions)", ylabel="Industry")
finish(fig, "industry.png")
# Rankings reflect both loan volume and realized gains or losses.

# 7. BUSINESS QUESTION 3 — Do higher rates coincide with positive profit to date?
fig, ax = plt.subplots(figsize=(6, 3))
bands[["rate", "profit_pct"]].rename(columns={"rate":"Average annual interest rate",
    "profit_pct":"Profit to date / principal"}).plot.bar(ax=ax, rot=0, color=["#236779", "#cc8250"])
ax.axhline(0, color="black", linewidth=.7)
ax.set(title="Loan pricing and realized portfolio results", xlabel="Borrower credit score", ylabel="Percent (%)")
ax.legend(fontsize=8)
finish(fig, "pricing.png")
# The annual rate is used to refer to pricing. The profit ratio is a reflection of the results that have accumulated.
print(bands.to_string(), industry, sep="\n")

# 8. SAVE CLEAN DATA
df.to_csv(ROOT / "data/clean_data.csv", index=False)

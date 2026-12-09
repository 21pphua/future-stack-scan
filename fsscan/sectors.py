"""SIC codes -> industries -> themes, and a state label for each industry.

SIC codes are coarse (an AI chip maker and a power-chip maker share 3674), so
the industry is a starting point for research, not a verdict.
"""

from __future__ import annotations

import pandas as pd

# (first SIC, last SIC, industry, theme). First match wins.
SIC_MAP = [
    (3674, 3674, "Semiconductors", "AI & semiconductors"),
    (3559, 3559, "Chip equipment", "AI & semiconductors"),
    (3670, 3679, "Electronic components", "AI & semiconductors"),
    (3570, 3579, "Computers & networking gear", "AI & semiconductors"),
    (3661, 3669, "Communications equipment", "AI & semiconductors"),
    (7370, 7379, "Software & IT services", "Software & internet"),
    (7389, 7389, "Business services", "Industrials"),
    (4813, 4899, "Telecom & media", "Communications"),
    (2833, 2836, "Pharma & biotech", "Healthcare"),
    (3841, 3851, "Medical devices", "Healthcare"),
    (8000, 8099, "Health services", "Healthcare"),
    (8731, 8734, "Research & testing labs", "Healthcare"),
    (5047, 5047, "Medical distribution", "Healthcare"),
    (3810, 3812, "Defense electronics", "Aerospace & defense"),
    (3720, 3729, "Aerospace", "Aerospace & defense"),
    (3760, 3769, "Missiles & space", "Aerospace & defense"),
    (3600, 3629, "Electrical equipment", "Power & electrification"),
    (3690, 3699, "Electrical equipment", "Power & electrification"),
    (4900, 4991, "Utilities", "Power & electrification"),
    (1600, 1799, "Construction & engineering", "Power & electrification"),
    (1300, 1389, "Oil & gas", "Materials & energy"),
    (1000, 1499, "Mining", "Materials & energy"),
    (2900, 2999, "Refining", "Materials & energy"),
    (2800, 2899, "Chemicals", "Materials & energy"),
    (3300, 3399, "Metals", "Materials & energy"),
    (3500, 3569, "Machinery", "Industrials"),
    (3580, 3599, "Machinery", "Industrials"),
    (3820, 3829, "Instruments", "Industrials"),
    (3700, 3719, "Autos & parts", "Consumer"),
    (4000, 4799, "Transport & logistics", "Industrials"),
    (5000, 5199, "Wholesale", "Industrials"),
    (5800, 5899, "Restaurants", "Consumer"),
    (5200, 5999, "Retail", "Consumer"),
    (2000, 2199, "Food & beverage", "Consumer"),
    (2300, 2399, "Apparel", "Consumer"),
    (7000, 7099, "Hotels & leisure", "Consumer"),
    (7800, 7999, "Entertainment", "Consumer"),
    (6200, 6299, "Asset managers & brokers", "Financials"),
    (6500, 6599, "Real estate services", "Financials"),
    (6400, 6499, "Insurance brokers", "Financials"),
    (6700, 6799, "Holding companies", "Financials"),
    (8700, 8799, "Professional services", "Industrials"),
    (2400, 2799, "Paper, packaging & print", "Materials & energy"),
    (3000, 3299, "Plastics, glass & building products", "Industrials"),
    (3400, 3499, "Metal products", "Industrials"),
    (3900, 3999, "Other manufacturing", "Consumer"),
]

AI_BUILDOUT = {"Semiconductors", "Chip equipment", "Electronic components", "Computers & networking gear",
               "Communications equipment", "Electrical equipment", "Utilities", "Construction & engineering"}


def classify(sic: int | None) -> tuple[str, str]:
    if sic is None:
        return "Unclassified", "Other"
    for lo, hi, ind, theme in SIC_MAP:
        if lo <= sic <= hi:
            return ind, theme
    return "Other", "Other"


def industry_states(rows: pd.DataFrame, min_names: int = 8) -> pd.DataFrame:
    """One row per industry with medians and a state label.

    Booming: growth speeding up, 5+ pts above the market, price strength in the top 30%.
    Growing: revenue growth 10%+ and 3+ pts above the market.
    Cooling: growth slowed 3+ pts from the prior quarter, or strength in the bottom 30% while slowing.
    Cheap: median FCF yield in the top 30% of industries.
    Steady: none of these.
    """
    d = rows.copy()
    mkt_growth = d["rev_q_yoy"].median()
    g = d.groupby("industry").agg(
        theme=("theme", "first"), names=("ticker", "count"),
        rev_growth=("rev_q_yoy", "median"), rev_growth_prev=("rev_q_yoy_prev", "median"),
        ret_6m=("ret_6m_pct", "median"), off_high=("off_high_pct", "median"),
        fcf_yield=("fcf_yield_pct", "median"), data_score=("data_score", "median"),
        radar=("in_band", "sum"), ready=("status", lambda s: int((s == "Ready for research").sum())),
    ).reset_index()
    g = g[g["names"] >= min_names].copy()
    g["strength_pctile"] = g["ret_6m"].rank(pct=True) * 100
    g["cheap_pctile"] = g["fcf_yield"].rank(pct=True) * 100
    accel = g["rev_growth"] - g["rev_growth_prev"]

    def state(i):
        a, gr, st, ch = accel[i], g.at[i, "rev_growth"], g.at[i, "strength_pctile"], g.at[i, "cheap_pctile"]
        if pd.notna(a) and a > 0 and gr >= mkt_growth + 5 and st >= 70:
            return "Booming"
        if pd.notna(a) and (a <= -3 or (st <= 30 and a < 0)):
            return "Cooling"
        if gr >= 10 and gr >= mkt_growth + 3:
            return "Growing"
        if ch >= 70:
            return "Cheap"
        return "Steady"

    g["state"] = [state(i) for i in g.index]
    g["ai_buildout"] = g["industry"].isin(AI_BUILDOUT)
    for c in ("rev_growth", "rev_growth_prev", "ret_6m", "off_high", "fcf_yield", "data_score", "strength_pctile", "cheap_pctile"):
        g[c] = g[c].round(1)
    return g.sort_values(["state", "rev_growth"], ascending=[True, False])

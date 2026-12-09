"""Yahoo industries -> themes, and a state label for each industry.

Industries are Yahoo Finance's (about 145). They are a starting point for
research, not a verdict.
"""

from __future__ import annotations

import pandas as pd

THEME_BY_INDUSTRY = {
    "Semiconductors": "AI & semiconductors", "Semiconductor Equipment & Materials": "AI & semiconductors",
    "Computer Hardware": "AI & semiconductors", "Communication Equipment": "AI & semiconductors",
    "Electronic Components": "AI & semiconductors",
    "Software - Application": "Software & internet", "Software - Infrastructure": "Software & internet",
    "Information Technology Services": "Software & internet", "Internet Content & Information": "Software & internet",
    "Electronic Gaming & Multimedia": "Software & internet",
    "Utilities - Regulated Electric": "Power & electrification", "Utilities - Independent Power Producers": "Power & electrification",
    "Utilities - Renewable": "Power & electrification", "Utilities - Diversified": "Power & electrification",
    "Electrical Equipment & Parts": "Power & electrification", "Engineering & Construction": "Power & electrification",
    "Solar": "Power & electrification", "Uranium": "Power & electrification",
    "Aerospace & Defense": "Aerospace & defense",
}
THEME_BY_SECTOR = {
    "Technology": "Technology", "Communication Services": "Communications", "Consumer Cyclical": "Consumer",
    "Consumer Defensive": "Consumer", "Industrials": "Industrials", "Basic Materials": "Materials & energy",
    "Energy": "Materials & energy", "Utilities": "Power & electrification", "Financial Services": "Financials",
    "Real Estate": "Real estate", "Healthcare": "Healthcare",
}
AI_BUILDOUT = {"Semiconductors", "Semiconductor Equipment & Materials", "Computer Hardware", "Communication Equipment",
               "Electronic Components", "Electrical Equipment & Parts", "Utilities - Regulated Electric",
               "Utilities - Independent Power Producers", "Engineering & Construction"}
EXCLUDED_INDUSTRIES = {"Banks - Diversified", "Banks - Regional", "Insurance - Life", "Insurance - Property & Casualty",
                       "Insurance - Diversified", "Insurance - Reinsurance", "Insurance - Specialty", "Shell Companies",
                       "Mortgage Finance"}


def classify(industry: str | None, sector: str | None) -> tuple[str, str]:
    if not industry:
        return "Unclassified", THEME_BY_SECTOR.get(sector or "", "Other")
    return industry, THEME_BY_INDUSTRY.get(industry) or THEME_BY_SECTOR.get(sector or "", "Other")


def excluded(industry: str | None) -> bool:
    """Banks, insurance carriers, REITs, mortgage lenders and SPACs."""
    return bool(industry) and (industry in EXCLUDED_INDUSTRIES or industry.startswith("REIT"))


def industry_states(rows: pd.DataFrame, min_names: int = 8) -> pd.DataFrame:
    """One row per industry with medians and a state label.

    Growth is compared with the prior quarter's when known, else last fiscal year's.
    Booming: growth speeding up, 5+ pts above the market, price strength in the top 30%.
    Growing: revenue growth 10%+ and 3+ pts above the market.
    Cooling: growth slowed 3+ pts, or strength in the bottom 30% while slowing.
    Cheap: median FCF yield in the top 30% of industries.
    Steady: none of these.
    """
    d = rows.copy()
    ref = d["rev_q_yoy_prev"] if "rev_q_yoy_prev" in d else pd.Series(index=d.index, dtype=float)
    if "rev_fy_growth" in d:
        ref = pd.to_numeric(ref, errors="coerce").fillna(pd.to_numeric(d["rev_fy_growth"], errors="coerce"))
    d["rev_ref"] = ref          # prior quarter's growth if known, else last fiscal year's
    mkt_growth = d["rev_q_yoy"].median()
    g = d.groupby("industry").agg(
        theme=("theme", "first"), names=("ticker", "count"),
        rev_growth=("rev_q_yoy", "median"), rev_growth_prev=("rev_ref", "median"),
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

"""SEC data: the listed-company universe, XBRL frames and company submissions.

Frames return one value per company for a calendar period, so a few dozen calls
cover every US filer. Everything is free; the SEC only asks for a User-Agent
with contact details and no more than 10 requests a second.
"""

from __future__ import annotations

import json
import os
import time
from datetime import date
from pathlib import Path

import pandas as pd

TICKERS_URL = "https://www.sec.gov/files/company_tickers_exchange.json"
FRAMES_URL = "https://data.sec.gov/api/xbrl/frames/{tax}/{concept}/{unit}/{period}.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"

REVENUE = ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax",
           "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueNet"]
COST_OF_REVENUE = ["CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfGoodsSold"]
DEBT = ["LongTermDebt", "LongTermDebtNoncurrent", "LongTermDebtCurrent", "DebtCurrent",
        "ShortTermBorrowings", "LongTermDebtAndCapitalLeaseObligations"]
CASH = ["CashAndCashEquivalentsAtCarryingValue",
        "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents"]
DNA = ["DepreciationDepletionAndAmortization", "DepreciationAndAmortization", "DepreciationAmortizationAndAccretionNet"]


class Sec:
    def __init__(self, user_agent: str | None = None, pause: float = 0.12, cache: Path | None = None):
        self.ua = os.environ.get("SEC_USER_AGENT") or user_agent
        self.pause = pause
        self.cache = cache
        self.calls = 0

    def get(self, url: str, tries: int = 6) -> dict | None:
        import requests

        key = None
        if self.cache is not None:
            key = self.cache / (url.split("//", 1)[1].replace("/", "_"))
            if key.exists():
                return json.loads(key.read_text())
        for i in range(tries):
            time.sleep(self.pause)
            self.calls += 1
            r = requests.get(url, headers={"User-Agent": self.ua, "Accept-Encoding": "gzip, deflate"}, timeout=60)
            if r.status_code == 404:
                return None
            if r.status_code in (429, 500, 502, 503):
                time.sleep(2 * (i + 1))
                continue
            if r.status_code == 403:
                title = r.text.split("<title>")[-1].split("</title>")[0].strip() if "<title>" in r.text else r.text[:120]
                if i < tries - 1:
                    print(f"  SEC said '{title}' (403); waiting 70 s before retry {i + 1}")
                    time.sleep(70)          # the SEC's short blocks last minutes; hammering makes them longer
                    continue
                raise PermissionError(f"SEC refused {url} (403) with User-Agent {self.ua!r}: {title}")
            r.raise_for_status()
            js = r.json()
            if key is not None:
                key.parent.mkdir(parents=True, exist_ok=True)
                key.write_text(json.dumps(js))
            return js
        raise RuntimeError(f"SEC request kept failing: {url}")

    # ----- universe -----
    def universe(self, exchanges: list[str], fallback: Path | None = None) -> pd.DataFrame:
        try:
            js = self.get(TICKERS_URL)
        except PermissionError:
            if fallback is None or not fallback.exists():
                raise
            print(f"  SEC ticker list refused; using the saved copy {fallback.name}")
            js = json.loads(fallback.read_text())
        df = pd.DataFrame(js["data"], columns=js["fields"])
        df = df[df["exchange"].isin(exchanges)].copy()
        df["ticker"] = df["ticker"].str.upper().str.replace(".", "-", regex=False)
        return df.drop_duplicates("ticker").reset_index(drop=True)

    # ----- frames -----
    def frame(self, concept: str, period: str, unit: str = "USD", tax: str = "us-gaap") -> pd.Series:
        js = self.get(FRAMES_URL.format(tax=tax, concept=concept, unit=unit, period=period))
        if not js or not js.get("data"):
            return pd.Series(dtype=float)
        d = pd.DataFrame(js["data"])
        return d.drop_duplicates("cik", keep="last").set_index("cik")["val"].astype(float)

    def first_available(self, concepts: list[str], period: str, unit: str = "USD", tax: str = "us-gaap") -> pd.Series:
        """Per company, the first concept in the list that has a value for this period."""
        out = pd.Series(dtype=float)
        for c in concepts:
            s = self.frame(c, period, unit, tax)
            out = out.combine_first(s) if len(out) else s
        return out

    def submissions(self, cik: int) -> dict | None:
        return self.get(SUBMISSIONS_URL.format(cik=int(cik)))


# ----- calendar helpers -----

def latest_complete_quarter(today: date, lag_days: int = 50) -> tuple[int, int]:
    """Most recent calendar quarter whose end was at least `lag_days` ago."""
    y, q = today.year, (today.month - 1) // 3 + 1
    while True:
        q -= 1
        if q == 0:
            y, q = y - 1, 4
        end = pd.Timestamp(year=y, month=3 * q, day=1) + pd.offsets.MonthEnd(0)
        if (pd.Timestamp(today) - end).days >= lag_days:
            return y, q


def quarters_back(y: int, q: int, n: int) -> list[str]:
    """['CY2026Q3', 'CY2026Q2', ...] newest first."""
    out = []
    for _ in range(n):
        out.append(f"CY{y}Q{q}")
        q -= 1
        if q == 0:
            y, q = y - 1, 4
    return out


def filing_info(sub: dict | None) -> dict:
    """SIC, country and the last periodic filing date from a submissions record."""
    if not sub:
        return {}
    biz = (sub.get("addresses") or {}).get("business") or {}
    rec = (sub.get("filings") or {}).get("recent") or {}
    last = None
    for form, filed in zip(rec.get("form", []), rec.get("filingDate", [])):
        if form in ("10-Q", "10-K"):
            last = filed
            break
    sic = sub.get("sic")
    return {
        "sic": int(sic) if sic not in (None, "") else None,
        "sic_desc": sub.get("sicDescription") or "",
        "country": (biz.get("stateOrCountryDescription") or "").upper(),
        "last_periodic_filing": last,
    }

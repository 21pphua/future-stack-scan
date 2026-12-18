"""Recent SEC filings for the scanned universe, with 8-K item codes in plain English.

    python -m fsscan.filings                   # after a scan, reads results/latest/stocks.json
    python -m fsscan.filings --days 180
    python -m fsscan.filings --limit 50        # quick test

Writes results/latest/filings.json: one row per filing, newest first. The
dashboard turns it into scan_filings.json.

Why this exists: most thesis breakers are numbers that only become knowable when
a company files. A headline feed is noise; a filing is the company on the record,
dated. This closes the loop between "we feared X" and "X was reported".

Scope is market data only: the names in the Rebounder band, plus every company
above a market-cap floor. No portfolio, watchlist or holding is read or written
here, by design -- this repository is public.
"""

from __future__ import annotations

import argparse
import json
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import yaml

from .sec import Sec

ROOT = Path(__file__).resolve().parent.parent
ARCHIVE = "https://www.sec.gov/Archives/edgar/data/{cik}/{acc}/{doc}"

# 8-K items, as the SEC numbers them.
ITEMS = {
    "1.01": "Entered a material agreement",
    "1.02": "Ended a material agreement",
    "1.03": "Bankruptcy or receivership",
    "1.05": "Material cybersecurity incident",
    "2.01": "Completed an acquisition or disposal",
    "2.02": "Reported results",
    "2.03": "Took on a financial obligation",
    "2.04": "Debt acceleration triggered",
    "2.05": "Exit or disposal costs",
    "2.06": "Material impairment",
    "3.01": "Listing standard notice",
    "3.02": "Sold unregistered shares",
    "3.03": "Changed shareholder rights",
    "4.01": "Changed auditor",
    "4.02": "Prior financials not reliable",
    "5.01": "Change of control",
    "5.02": "Officer or director change",
    "5.03": "Amended charter or bylaws",
    "5.07": "Shareholder vote results",
    "7.01": "Regulation FD announcement",
    "8.01": "Company announcement",
}

# Items that break a thesis on their own, whatever else the filing says.
HARD = {"1.03", "2.04", "2.06", "3.01", "4.01", "4.02", "5.01"}

FORMS = {
    "10-Q": "Quarterly report filed",
    "10-K": "Annual report filed",
    "20-F": "Annual report filed",
    "40-F": "Annual report filed",
    "6-K": "Foreign issuer report",
    "DEFA14A": "Proxy material",
    "425": "Merger communication",
}
# 9.01 is the exhibit index. It rides along with almost every 8-K and says nothing.
NOISE_ITEMS = {"9.01"}
WANTED = set(FORMS) | {"8-K", "8-K/A"}


def label_for(form: str, items: list[str]) -> str:
    """Plain English for one filing: its real 8-K items, else the form itself."""
    if items:
        return "; ".join(ITEMS.get(i, f"Item {i}") for i in items)
    return FORMS.get(form, f"{form} filed")


def parse_items(raw: str) -> list[str]:
    return [i.strip() for i in str(raw or "").split(",") if i.strip() and i.strip() not in NOISE_ITEMS]


def recent_filings(sub: dict, cik: int, ticker: str, since: str) -> list[dict]:
    """Rows for one company's submissions record, newest first."""
    rec = (sub.get("filings") or {}).get("recent") or {}
    forms, dates = rec.get("form", []), rec.get("filingDate", [])
    items, accs = rec.get("items", []), rec.get("accessionNumber", [])
    docs = rec.get("primaryDocument", [])
    at = lambda xs, i: xs[i] if i < len(xs) else ""
    out = []
    for i, form in enumerate(forms):
        filed = at(dates, i)
        if not filed or filed < since or form not in WANTED:
            continue
        codes = parse_items(at(items, i))
        acc = str(at(accs, i)).replace("-", "")
        out.append({
            "ticker": ticker,
            "cik": int(cik),
            "report_date": filed,
            "report_form": form,
            "items": ",".join(codes),
            "label": label_for(form, codes),
            "hard": any(c in HARD for c in codes),
            "url": ARCHIVE.format(cik=int(cik), acc=acc, doc=at(docs, i)) if acc else "",
        })
    out.sort(key=lambda r: r["report_date"], reverse=True)
    return out


def scope(stocks: list[dict], min_mcap_b: float) -> list[str]:
    """Market data only: the Rebounder band, plus everything above the cap floor."""
    picked = {r["ticker"] for r in stocks
              if r.get("in_band") or (r.get("mcap_b") or 0) >= min_mcap_b}
    return sorted(picked)


def run(days: int = 120, limit: int | None = None, out: Path = ROOT / "results",
        today: date | None = None, log=print) -> dict:
    cfg = yaml.safe_load((ROOT / "config" / "scanner.yaml").read_text())
    fcfg = cfg.get("filings") or {}
    days = days or int(fcfg.get("lookback_days", 120))
    min_mcap_b = float(fcfg.get("min_market_cap_b", 10))
    today = today or pd.Timestamp.now(tz="America/New_York").date()
    since = (today - timedelta(days=days)).isoformat()

    stocks = json.loads((out / "latest" / "stocks.json").read_text())["rows"]
    tickers = scope(stocks, min_mcap_b)
    if limit:
        tickers = tickers[:limit]
    log(f"Filings since {since} for {len(tickers)} of {len(stocks)} scanned stocks")

    sec = Sec()
    ciks = sec.universe(cfg["universe"]["exchanges"]).set_index("ticker")["cik"].to_dict()
    rows, missing, failed = [], [], []
    for n, t in enumerate(tickers, 1):
        cik = ciks.get(t)
        if cik is None:
            missing.append(t)
            continue
        try:
            sub = sec.submissions(int(cik))
        except Exception as e:                      # one bad company must not lose the run
            failed.append(f"{t}: {type(e).__name__}")
            continue
        if sub:
            rows.extend(recent_filings(sub, int(cik), t, since))
        if n % 250 == 0:
            log(f"  {n}/{len(tickers)} ... {len(rows)} filings so far")

    rows.sort(key=lambda r: (r["report_date"], r["ticker"]), reverse=True)
    summary = {
        "generated": today.isoformat(), "since": since, "lookback_days": days,
        "in_scope": len(tickers), "companies_with_filings": len({r["ticker"] for r in rows}),
        "filings": len(rows), "hard_events": sum(1 for r in rows if r["hard"]),
        "no_cik": missing[:50], "no_cik_count": len(missing),
        "failed": failed[:50], "failed_count": len(failed),
        "source": "SEC EDGAR submissions API (data.sec.gov)",
    }
    latest = out / "latest"
    latest.mkdir(parents=True, exist_ok=True)
    (latest / "filings.json").write_text(json.dumps({"rows": rows, "summary": summary}, separators=(",", ":")))
    log(f"Done: {len(rows)} filings, {summary['companies_with_filings']} companies, "
        f"{summary['hard_events']} hard events, {len(failed)} failed, {len(missing)} without a CIK")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=0, help="lookback window (default: config, 120)")
    ap.add_argument("--limit", type=int, default=None, help="quick test: only this many companies")
    ap.add_argument("--out", type=Path, default=ROOT / "results")
    args = ap.parse_args()
    run(days=args.days, limit=args.limit, out=args.out)


if __name__ == "__main__":
    main()

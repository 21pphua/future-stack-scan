"""Company numbers from Yahoo Finance (yfinance), cached in the repo.

Five requests per company: profile and key stats, quarterly and annual income
statements, annual cash flow, and the EPS estimate trend. Numbers change at most quarterly,
so each company is refreshed about weekly and the cache carries the rest.
The SEC's API would be better (point-in-time), but it refuses GitHub's machines.
"""

from __future__ import annotations

import json
import time
from datetime import date
from pathlib import Path

import pandas as pd

SCHEMA = 2          # bump when fetch_one gains fields, so old cache entries are fetched again
INFO_KEYS = ["sector", "industry", "country", "quoteType", "longName", "currency", "financialCurrency",
             "sharesOutstanding", "impliedSharesOutstanding", "beta", "totalRevenue", "revenueGrowth",
             "grossMargins", "operatingMargins", "freeCashflow", "operatingCashflow", "totalCash", "totalDebt",
             "ebitda", "netIncomeToCommon", "targetMeanPrice", "numberOfAnalystOpinions",
             "earningsTimestamp", "earningsTimestampStart", "mostRecentQuarter"]


def _row(df: pd.DataFrame | None, names: list[str], n: int) -> list:
    if df is None or getattr(df, "empty", True):
        return []
    for name in names:
        if name in df.index:
            vals = df.loc[name].iloc[:n]
            return [None if pd.isna(v) else float(v) for v in vals]
    return []


def _dates(df: pd.DataFrame | None, n: int) -> list[str]:
    if df is None or getattr(df, "empty", True):
        return []
    return [pd.Timestamp(c).date().isoformat() for c in list(df.columns)[:n]]


def fetch_one(ticker: str) -> dict:
    import yfinance as yf

    t = yf.Ticker(ticker)
    info = t.info or {}
    rec = {k: info.get(k) for k in INFO_KEYS}
    q = t.quarterly_income_stmt
    rec["q"] = {"dates": _dates(q, 8), "rev": _row(q, ["Total Revenue", "Operating Revenue"], 8),
                "gp": _row(q, ["Gross Profit"], 8), "opinc": _row(q, ["Operating Income", "Total Operating Income As Reported"], 8),
                "dil": _row(q, ["Diluted Average Shares"], 8), "interest": _row(q, ["Interest Expense", "Interest Expense Non Operating"], 8)}
    ai = t.income_stmt
    rec["ai"] = {"dates": _dates(ai, 3), "rev": _row(ai, ["Total Revenue", "Operating Revenue"], 3)}
    a = t.cash_flow
    rec["a"] = {"dates": _dates(a, 3), "fcf": _row(a, ["Free Cash Flow"], 3), "ocf": _row(a, ["Operating Cash Flow"], 3),
                "capex": _row(a, ["Capital Expenditure"], 3),
                "ni": _row(a, ["Net Income From Continuing Operations", "Net Income"], 3)}
    try:
        e = t.eps_trend
        if e is not None and not e.empty:
            row = e.loc["0y"] if "0y" in e.index else e.iloc[0]
            rec["eps"] = {"current": None if pd.isna(row.get("current")) else float(row["current"]),
                          "d90": None if pd.isna(row.get("90daysAgo")) else float(row["90daysAgo"])}
    except Exception:
        rec["eps"] = None
    rec["v"] = SCHEMA
    return rec


class EmptyQuote(RuntimeError):
    """Yahoo answered, but with nothing in it."""


def is_usable(rec: dict | None) -> bool:
    """True when a cached record carries enough to size a company.

    yfinance returns an empty dict from `.info` when it is rate limited, rather than raising.
    Without this check `fetch_one` turns that into a complete-looking record, `refresh` caches
    it with today's date, and it then looks fresh for `refresh_days`. On 2026-12-17 all 896
    companies fetched in one run came back this way; every one of them, including Apple,
    Microsoft and Nvidia, silently dropped out of the scan at the market-value step and was
    not retried for a week.

    The share count is the test because it is what the scan needs: `mcap_b` is price x shares,
    and without it a company cannot clear the market-value gate however much else it carries.
    When `.info` fails the statement calls often still succeed, so 1,153 of the 1,244 poisoned
    records on 2026-12-18 still held revenue history while being useless to the scan.
    """
    if not rec:
        return False
    return bool(rec.get("sharesOutstanding") or rec.get("impliedSharesOutstanding"))


def refresh(cache_path: Path, tickers: list[str], today: date, refresh_days: int, budget: int,
            pause: float = 0.4, log=print) -> dict:
    """Fetch missing or stale companies, up to `budget`, in the order given."""
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    stale_cut = (pd.Timestamp(today) - pd.Timedelta(days=refresh_days)).date().isoformat()
    todo = [t for t in tickers if t not in cache] + \
           sorted([t for t in tickers if t in cache
                   and (cache[t].get("fetched", "") < stale_cut or cache[t].get("v") != SCHEMA
                        or not is_usable(cache[t]))],
                  key=lambda t: (is_usable(cache[t]), cache[t].get("fetched", "")))
    todo = todo[:budget]
    log(f"  company numbers: {len(todo)} to fetch ({sum(t not in cache for t in tickers)} new), budget {budget}")
    misses = 0
    for i, tk in enumerate(todo):
        try:
            rec = fetch_one(tk)
            if not is_usable(rec):
                raise EmptyQuote(tk)        # keep whatever we already had; do not cache the blank
            rec["fetched"] = today.isoformat()
            cache[tk] = rec
            misses = 0
        except Exception as e:  # rate limit or a missing quote
            name = type(e).__name__
            misses += 1
            if name == "EmptyQuote" or "RateLimit" in name or "429" in str(e):
                log(f"  Yahoo rate limit at {i}/{len(todo)}; pausing 60 s")
                time.sleep(60)
            if misses >= 8:
                log(f"  {misses} failures in a row; stopping fetches for this run ({name}: {str(e)[:120]})")
                break
        if i and i % 200 == 0:
            log(f"  company numbers: {i}/{len(todo)}")
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(cache, separators=(",", ":")))
        time.sleep(pause)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(cache, separators=(",", ":")))
    return cache


def _pct(a, b):
    if a is None or b is None or b == 0:
        return None
    return (a / b - 1) * 100


def _ratio_pct(a, b):
    if a is None or b is None or b == 0:
        return None
    return a / b * 100


def metrics(rec: dict) -> dict:
    """Same keys the SEC version produced, so scoring and gates don't change."""
    q, a = rec.get("q") or {}, rec.get("a") or {}
    rev = q.get("rev") or []
    n = len(rev)

    def at(lst, i):
        return lst[i] if lst and i < len(lst) else None

    yoys = [_pct(at(rev, k), at(rev, k + 4)) for k in range(4)]
    yq = yoys[0] if yoys[0] is not None else (None if rec.get("revenueGrowth") is None else rec["revenueGrowth"] * 100)
    ttm = ttm_prev = None
    if n >= 8 and None not in rev[:8]:
        ttm, ttm_prev = sum(rev[:4]), sum(rev[4:8])
    gp, op = q.get("gp") or [], q.get("opinc") or []
    gm = _ratio_pct(at(gp, 0), at(rev, 0))
    gm_prev = _ratio_pct(at(gp, 4), at(rev, 4))
    om = _ratio_pct(at(op, 0), at(rev, 0))
    om_prev = _ratio_pct(at(op, 4), at(rev, 4))
    if gm is None and rec.get("grossMargins") is not None:
        gm = rec["grossMargins"] * 100
    if om is None and rec.get("operatingMargins") is not None:
        om = rec["operatingMargins"] * 100

    fcf_a = at(a.get("fcf"), 0)
    if fcf_a is None and at(a.get("ocf"), 0) is not None:
        fcf_a = at(a.get("ocf"), 0) + (at(a.get("capex"), 0) or 0.0)      # capex is negative in Yahoo
    fcf = fcf_a if fcf_a is not None else rec.get("freeCashflow")
    rev_ttm = rec.get("totalRevenue") or (sum(rev[:4]) if n >= 4 and None not in rev[:4] else None)
    conv = None if at(a.get("ni"), 0) in (None, 0) or fcf_a is None else fcf_a / at(a.get("ni"), 0)
    fcf_p = at(a.get("fcf"), 1)
    conv_prev = None if at(a.get("ni"), 1) in (None, 0) or fcf_p is None else fcf_p / at(a.get("ni"), 1)

    cash, debt, ebitda = rec.get("totalCash"), rec.get("totalDebt"), rec.get("ebitda")
    if debt is None and cash is not None:
        debt = 0.0
    net_debt = None if debt is None or cash is None else debt - cash
    nd = None
    if net_debt is not None and ebitda is not None:
        nd = net_debt / ebitda if ebitda > 0 else (float("inf") if net_debt > 0 else None)
    dil = q.get("dil") or []
    interest = sum(x for x in (q.get("interest") or [])[:4] if x is not None) or None
    op4 = sum(op[:4]) if len(op) >= 4 and None not in op[:4] else None
    ai = (rec.get("ai") or {}).get("rev") or []
    fy_growth = _pct(at(ai, 0), at(ai, 1))
    eps = rec.get("eps") or {}
    rev90 = _pct(eps.get("current"), eps.get("d90")) if (eps.get("d90") or 0) > 0 else None
    return {
        "latest_quarter": at(q.get("dates"), 0),
        "rev_q": at(rev, 0), "rev_q_yoy": yq, "rev_q_yoy_prev": yoys[1], "rev_yoy_4q": yoys,
        "rev_ttm": rev_ttm, "rev_ttm_growth": _pct(ttm, ttm_prev), "rev_fy_growth": fy_growth,
        "gm": gm, "gm_prev": gm_prev, "om": om, "om_prev": om_prev,
        "fcf": fcf, "fcf_margin": _ratio_pct(fcf, rev_ttm),
        "fcf_conversion": conv, "fcf_conversion_prev": conv_prev,
        "ebitda": ebitda, "cash": cash, "debt": debt, "net_debt": net_debt, "nd_ebitda": nd,
        "interest": None if interest is None else abs(interest), "opinc_annual": op4,
        "shares": rec.get("sharesOutstanding") or rec.get("impliedSharesOutstanding"),
        "share_growth": _pct(at(dil, 0), at(dil, 4)),
        "eps_rev_90d": rev90, "target_mean": rec.get("targetMeanPrice"), "n_analysts": rec.get("numberOfAnalystOpinions"),
        "sector": rec.get("sector"), "yahoo_industry": rec.get("industry"), "country": (rec.get("country") or "").upper(),
        "long_name": rec.get("longName"), "quote_type": rec.get("quoteType"), "same_currency": (rec.get("financialCurrency") or "USD") == (rec.get("currency") or "USD"),
        "earnings_ts": rec.get("earningsTimestamp") or rec.get("earningsTimestampStart"),
        "fetched": rec.get("fetched"),
    }

"""Per-company fundamentals from SEC frames: growth, margins, cash flow, leverage.

Quarter-over-year-ago comparisons avoid seasonality. Annual cash-flow figures use
the last full calendar year, because 10-Q cash flows are year-to-date.
A missing value stays missing (None); nothing is filled in.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from .sec import CASH, COST_OF_REVENUE, DEBT, DNA, REVENUE, Sec, quarters_back


def _num(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else float(x)


def _ratio(a, b):
    a, b = _num(a), _num(b)
    if a is None or b is None or b == 0:
        return None
    return a / b


def pull_frames(sec: Sec, y: int, q: int, n_quarters: int, annual_year: int, log=print) -> dict:
    P = quarters_back(y, q, n_quarters)
    f: dict[str, dict[str, pd.Series]] = {}

    def put(name, period, s):
        f.setdefault(name, {})[period] = s

    for p in P:
        put("rev", p, sec.first_available(REVENUE, p))
    log(f"  revenue frames: {len(P)} quarters")
    for p in P[:6]:
        put("gp", p, sec.frame("GrossProfit", p))
        put("cost", p, sec.first_available(COST_OF_REVENUE, p))
        put("opinc", p, sec.frame("OperatingIncomeLoss", p))
        put("wdil", p, sec.frame("WeightedAverageNumberOfDilutedSharesOutstanding", p, unit="shares"))
    log("  margin and share-count frames done")
    for yr in (annual_year, annual_year - 1):
        a = f"CY{yr}"
        put("rev_a", a, sec.first_available(REVENUE, a))
        put("ocf_a", a, sec.frame("NetCashProvidedByUsedInOperatingActivities", a))
        put("capex_a", a, sec.frame("PaymentsToAcquirePropertyPlantAndEquipment", a))
        put("ni_a", a, sec.frame("NetIncomeLoss", a))
        put("opinc_a", a, sec.frame("OperatingIncomeLoss", a))
        put("dna_a", a, sec.first_available(DNA, a))
        put("int_a", a, sec.first_available(["InterestExpense", "InterestExpenseNonoperating", "InterestExpenseDebt"], a))
    log("  annual cash-flow frames done")
    inst = f"CY{y}Q{q}I"
    nq, ny = (q % 4) + 1, y + (q == 4)
    put("cash", inst, sec.first_available(CASH, inst))
    total = sec.first_available(["LongTermDebt", "LongTermDebtAndCapitalLeaseObligations"], inst)
    parts = (sec.frame("LongTermDebtNoncurrent", inst)
             .add(sec.first_available(["LongTermDebtCurrent", "DebtCurrent"], inst), fill_value=0))
    total = total.combine_first(parts) if len(total) else parts
    total = total.add(sec.frame("ShortTermBorrowings", inst), fill_value=0)
    put("debt", inst, total)
    put("any_debt_tag", inst, pd.concat([sec.frame(c, inst) for c in DEBT]).groupby(level=0).size())
    put("shares", inst, sec.first_available(["EntityCommonStockSharesOutstanding"], f"CY{ny}Q{nq}I", unit="shares", tax="dei")
        .combine_first(sec.first_available(["EntityCommonStockSharesOutstanding"], inst, unit="shares", tax="dei"))
        .combine_first(sec.frame("CommonStockSharesOutstanding", inst, unit="shares")))
    log(f"  balance-sheet frames done ({sec.calls} SEC calls so far)")
    return {"P": P, "annual": [f"CY{annual_year}", f"CY{annual_year - 1}"], "inst": inst, "f": f}


def company_metrics(cik: int, fr: dict) -> dict | None:
    f, P = fr["f"], fr["P"]
    A0, A1 = fr["annual"]
    inst = fr["inst"]

    def g(name, period):
        s = f.get(name, {}).get(period)
        return None if s is None else _num(s.get(cik))

    rev = [g("rev", p) for p in P]
    L = 0 if rev[0] is not None else (1 if rev[1] is not None else None)
    if L is None:
        return None

    def yoy(k):
        i, j = L + k, L + k + 4
        if j >= len(P) or rev[i] is None or rev[j] is None or rev[j] <= 0:
            return None
        return (rev[i] / rev[j] - 1) * 100

    yoys = [yoy(k) for k in range(4)]
    ttm = rev[L:L + 4]
    ttm_prev = rev[L + 4:L + 8]
    ttm_growth = None
    if None not in ttm and None not in ttm_prev and sum(ttm_prev) > 0:
        ttm_growth = (sum(ttm) / sum(ttm_prev) - 1) * 100

    def gross(i):
        gp = g("gp", P[i])
        if gp is None:
            cost = g("cost", P[i])
            gp = None if cost is None or rev[i] is None else rev[i] - cost
        r = _ratio(gp, rev[i])
        return None if r is None else r * 100

    def opm(i):
        r = _ratio(g("opinc", P[i]), rev[i])
        return None if r is None else r * 100

    gm, gm_prev = gross(L), gross(L + 4) if L + 4 < 6 else None
    om, om_prev = opm(L), opm(L + 4) if L + 4 < 6 else None

    rev_a, ocf, capex, ni = g("rev_a", A0), g("ocf_a", A0), g("capex_a", A0), g("ni_a", A0)
    fcf = None if ocf is None else ocf - (capex or 0.0)
    fcf_prev = None if g("ocf_a", A1) is None else g("ocf_a", A1) - (g("capex_a", A1) or 0.0)
    conv, conv_prev = _ratio(fcf, ni), _ratio(fcf_prev, g("ni_a", A1))
    opinc_a, dna = g("opinc_a", A0), g("dna_a", A0)
    ebitda = None if opinc_a is None else opinc_a + (dna or 0.0)
    cash = g("cash", inst)
    debt = g("debt", inst)
    debt_reported = g("any_debt_tag", inst) is not None
    if debt is None and cash is not None:
        debt = 0.0                         # no debt line reported: treated as none
    net_debt = None if debt is None or cash is None else debt - cash
    nd_ebitda = None
    if net_debt is not None and ebitda is not None:
        nd_ebitda = net_debt / ebitda if ebitda > 0 else (float("inf") if net_debt > 0 else None)
    wd_now, wd_then = g("wdil", P[L]), g("wdil", P[L + 4]) if L + 4 < 6 else None
    share_growth = None if not wd_now or not wd_then else (wd_now / wd_then - 1) * 100
    interest = g("int_a", A0)

    return {
        "latest_quarter": P[L],
        "rev_q": rev[L], "rev_q_yoy": yoys[0], "rev_q_yoy_prev": yoys[1], "rev_yoy_4q": yoys,
        "rev_ttm": None if None in ttm else sum(ttm), "rev_ttm_growth": ttm_growth,
        "gm": gm, "gm_prev": gm_prev, "om": om, "om_prev": om_prev,
        "rev_annual": rev_a, "fcf": fcf, "fcf_margin": None if _ratio(fcf, rev_a) is None else _ratio(fcf, rev_a) * 100,
        "fcf_conversion": conv, "fcf_conversion_prev": conv_prev,
        "ebitda": ebitda, "cash": cash, "debt": debt, "debt_reported": debt_reported,
        "net_debt": net_debt, "nd_ebitda": nd_ebitda,
        "interest": interest, "opinc_annual": opinc_a,
        "shares": g("shares", inst) or wd_now, "share_growth": share_growth,
    }


def annual_year_for(today: date) -> int:
    """Last calendar year whose annual reports are mostly filed (10-Ks by early April)."""
    return today.year - 1 if today.month >= 4 else today.year - 2

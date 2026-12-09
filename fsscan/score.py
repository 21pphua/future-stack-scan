"""Data half of the Future-Stack score (47 points, v4 rubric rows).

  Revenue quality and growth   12
  Margin path                  10
  FCF and balance sheet        12
  Valuation and sentiment       8
  Macro and rate sensitivity    5

The judgment half (53: sector future 10, role 8, moat 14, management 7, proof 14)
comes from research and the pressure test. Missing data scores 0, and says so.
"""

from __future__ import annotations

DATA_MAX = 47
REACHABLE_MAX = 47


def _band(v, steps):
    if v is None:
        return 0
    for t, p in steps:
        if v >= t:
            return p
    return 0


def _f(v, spec="+.0f", suffix="%"):
    return "n/a" if v is None else format(v, spec) + suffix


def data_score(c: dict) -> tuple[int, dict]:
    rows = {}

    g, qs = c.get("rev_ttm_growth"), [x for x in (c.get("rev_yoy_4q") or []) if x is not None]
    label = "over 12 months"
    if g is None and c.get("rev_fy_growth") is not None:
        g, label = c["rev_fy_growth"], "last fiscal year"
    if g is None:
        g, label = c.get("rev_q_yoy"), "y/y last quarter"
    p = _band(g, [(30, 7), (20, 6), (15, 5), (10, 4), (5, 3), (0.0001, 1)])
    why = [f"revenue {_f(g)} {label}"]
    if len(qs) >= 2:
        if all(x > 0 for x in qs):
            p += 2
            why.append("up y/y in each of the last 4 quarters")
        spread = max(qs) - min(qs)
        p += 2 if spread <= 10 else 1 if spread <= 20 else 0
        why.append("steady" if spread <= 10 else "fairly steady" if spread <= 20 else "lumpy")
        if len(qs) >= 3 and qs[0] > qs[1] > qs[2]:
            p += 1
            why.append("speeding up")
    else:
        why.append("too few quarters to judge steadiness")
    rows["revenue"] = (min(p, 12), "; ".join(why))

    gm, gmp, om, omp = c.get("gm"), c.get("gm_prev"), c.get("om"), c.get("om_prev")
    p = _band(gm, [(60, 3), (40, 2), (25, 1)])
    why = [f"gross margin {_f(gm, '.0f')}"]
    if gm is not None and gmp is not None:
        d = gm - gmp
        p += 2 if d >= 1 else 1 if d > -1 else 0
        why.append(f"{_f(d, '+.1f', ' pts')} y/y")
    if om is not None and omp is not None:
        d = om - omp
        p += 3 if d >= 2 else 2 if d > 0 else 1 if d > -1 else 0
        why.append(f"operating margin {_f(om, '.1f')} ({_f(d, '+.1f', ' pts')})")
    if om is not None and om > 0:
        p += 2
    rows["margin"] = (min(p, 10), "; ".join(why))

    fm, nd, lev, sg = c.get("fcf_margin"), c.get("net_debt"), c.get("nd_ebitda"), c.get("share_growth")
    p = _band(fm, [(25, 5), (20, 4), (10, 3), (5, 2), (0.0001, 1)])
    why = [f"FCF margin {_f(fm, '.0f')}"]
    if nd is not None and nd <= 0:
        p += 4
        why.append("net cash")
    elif lev is not None and lev != float("inf"):
        p += 3 if lev <= 1 else 1 if lev <= 3 else 0
        why.append(f"net debt {lev:.1f}x EBITDA")
    else:
        why.append("leverage n/a" if lev is None else "net debt with negative EBITDA")
    p += _band(None if sg is None else -sg, [(-1, 3), (-3, 2), (-5, 1)])
    why.append(f"shares {_f(sg, '+.1f')} y/y")
    rows["fcf"] = (min(p, 12), "; ".join(why))

    drop, fy_pct, up, rv = c.get("off_high_pct"), c.get("fcf_yield_pctile"), c.get("upside_pct"), c.get("eps_rev_90d")
    p = 0
    if drop is not None:
        p += 2 if 20 <= drop <= 50 else 1 if 10 <= drop < 20 or drop > 50 else 0
    p += 0 if fy_pct is None else 3 if fy_pct >= 70 else 1 if fy_pct >= 40 else 0
    p += _band(up, [(30, 2), (15, 1)])
    p += 1 if rv is not None and rv > 1 else 0
    why = [f"{_f(drop, '.0f')} off high", f"FCF yield beats {_f(fy_pct, '.0f')} of scanned stocks",
           f"analyst upside {_f(up)}", f"EPS estimates {_f(rv, '+.1f')} in 90 days"]
    rows["valuation"] = (min(p, 8), "; ".join(why))

    beta, it, op, debt = c.get("beta"), c.get("interest"), c.get("opinc_annual"), c.get("debt")
    p = 0 if beta is None else 2 if beta <= 1.0 else 1 if beta <= 1.5 else 0
    burden = it / op if it is not None and op and op > 0 else None
    if debt == 0 or (burden is not None and burden <= 0.10):
        p += 2
    elif burden is not None and burden <= 0.25:
        p += 1
    if nd is not None and nd <= 0:
        p += 1
    why = [f"beta {_f(beta, '.2f', '')}",
           "no debt" if debt == 0 else f"interest {_f(None if burden is None else burden * 100, '.0f')} of operating profit"]
    rows["macro"] = (min(p, 5), "; ".join(why))

    total = sum(v[0] for v in rows.values())
    return total, rows

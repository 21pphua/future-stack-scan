"""v7 gates on the data side, each PASS / FAIL / UNKNOWN, and the radar status.

Missing data is UNKNOWN, never PASS. The feared-metric gate and the judgment
half need research, so the scanner can't clear a name to buy on its own:
the best it says is "ready for research".
"""

from __future__ import annotations

from datetime import date

import pandas as pd

from .status import GateResult, Status, combine


def fundamentals_gate(c: dict, need: int) -> GateResult:
    yq, yp = c.get("rev_q_yoy"), c.get("rev_q_yoy_prev")
    if yp is None:
        yp = c.get("rev_fy_growth")            # last fiscal year's growth when the prior quarter isn't available
    om, omp = c.get("om"), c.get("om_prev")
    cv, cvp = c.get("fcf_conversion"), c.get("fcf_conversion_prev")
    checks = {
        "revenue growth steady or faster": None if yq is None or yp is None else yq >= yp - 1,
        "operating margin up y/y": None if om is None or omp is None else om > omp,
        "FCF conversion up": None if cv is None or cvp is None else cv > cvp,
        "guidance held or raised": None,                       # not in free data
    }
    yes = sum(v is True for v in checks.values())
    unk = sum(v is None for v in checks.values())
    detail = "; ".join(f"{k}: {'yes' if v else 'no' if v is False else 'n/a'}" for k, v in checks.items())
    if yes >= need:
        return GateResult("fundamentals", Status.PASS, f"{yes} of 4 improving", {"detail": detail})
    if yes + unk >= need:
        return GateResult("fundamentals", Status.UNKNOWN, f"{yes} of 4 known improving; research can settle it", {"detail": detail})
    return GateResult("fundamentals", Status.FAIL, f"{yes} of 4 improving (need {need})", {"detail": detail})


def survival_gate(c: dict, max_lev: float, sector: str | None) -> GateResult:
    if sector in ("Financial Services", "Real Estate"):
        return GateResult("survival", Status.UNKNOWN, "Financial company: its survival test isn't defined yet")
    fcf, lev = c.get("fcf"), c.get("nd_ebitda")
    if fcf is None:
        return GateResult("survival", Status.UNKNOWN, "Free cash flow n/a")
    if fcf <= 0:
        return GateResult("survival", Status.FAIL, "Free cash flow not positive")
    nd = c.get("net_debt")
    if nd is not None and nd <= 0:
        return GateResult("survival", Status.PASS, "Positive FCF, net cash")
    if lev is None:
        return GateResult("survival", Status.UNKNOWN, "Leverage n/a")
    if lev >= max_lev:
        return GateResult("survival", Status.FAIL, "Net debt with negative EBITDA" if lev == float("inf") else f"Net debt {lev:.1f}x EBITDA")
    return GateResult("survival", Status.PASS, f"Positive FCF, net debt {lev:.1f}x EBITDA")


def next_report_estimate(last_report: str | None, today: date) -> date | None:
    """Next report date: Yahoo's date if it is still ahead, else that date plus 91 days, rolled forward."""
    if not last_report:
        return None
    d = pd.Timestamp(last_report)
    while d.date() < today:
        d += pd.Timedelta(days=91)
    return d.date()


def timing_gate(c: dict, cfg: dict, today: date) -> GateResult:
    r = cfg["radar"]
    if c.get("stabilized") is None:
        return GateResult("timing", Status.UNKNOWN, "Under 6 months of prices")
    if c.get("ret_1m_pct") is not None and c["ret_1m_pct"] >= r["max_one_month_gain_pct"]:
        return GateResult("timing", Status.FAIL, f"Up {c['ret_1m_pct']:.0f}% in a month (chase block)")
    nxt = c.get("next_report_est")
    if nxt and 0 <= (pd.Timestamp(nxt).date() - today).days <= r["earnings_blackout_days"]:
        return GateResult("timing", Status.FAIL, f"Report expected about {nxt} (blackout)")
    if not c["stabilized"]:
        return GateResult("timing", Status.FAIL, "Not stabilized: new 52-week low lately and under its 20-day average")
    if nxt is None:
        return GateResult("timing", Status.UNKNOWN, "Next report date unknown")
    return GateResult("timing", Status.PASS, "Stabilized, no report within 14 days")


def fear_low_gate(c: dict, min_atr: float) -> GateResult:
    if c.get("fear_low") is None:
        return GateResult("fear_low", Status.UNKNOWN, "No fear event yet (never 20% under its high)")
    d = c.get("fear_low_dist_atr")
    if d is None:
        return GateResult("fear_low", Status.UNKNOWN, "ATR n/a")
    if d < min_atr:
        return GateResult("fear_low", Status.FAIL, f"Within {d:.1f}x ATR of the fear low: wait")
    return GateResult("fear_low", Status.PASS, f"{d:.1f}x ATR above the proposed fear low")


def radar_status(c: dict, gates: list[GateResult], cfg: dict) -> tuple[str, str]:
    lo, hi = cfg["radar"]["off_high_band_pct"]
    off = c.get("off_high_pct")
    by = {g.name: g for g in gates}
    if off is None or off < lo:
        return "Near high", f"{off:.0f}% off its high: outside the {lo}-{hi}% Rebounder band" if off is not None else "No price history"
    if off > hi:
        return "Too far down", f"{off:.0f}% off its high: past the {hi}% band"
    hard = [g for g in (by["fundamentals"], by["survival"]) if g.status == Status.FAIL]
    if hard:
        return "Fails data gates", "; ".join(g.reason for g in hard)
    wait = [g for g in (by["timing"], by["fear_low"]) if g.status == Status.FAIL]
    if wait:
        return "Wait for price", "; ".join(g.reason for g in wait)
    if combine([by["fundamentals"], by["survival"], by["timing"], by["fear_low"]]) == Status.PASS:
        return "Ready for research", "Data gates pass; needs the feared metric and the judgment half"
    unk = [g.reason for g in gates if g.status == Status.UNKNOWN and g.name != "feared_metric"]
    return "Ready for research", "Some data unknown: " + "; ".join(unk)

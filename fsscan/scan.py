"""Run the v7 market scan.

    python -m fsscan.scan                 # full scan
    python -m fsscan.scan --limit 300     # quick test on the 300 largest filers

Writes results/latest/{stocks,sectors,summary,forward}.json, a dated CSV in
results/history/, and (full scans only) the forward-test picks log.
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import date
from pathlib import Path

import pandas as pd
import yaml

from . import __version__
from .forward import evaluate, log_picks
from .fundamentals import annual_year_for, company_metrics, pull_frames
from .gates import fear_low_gate, fundamentals_gate, next_report_estimate, radar_status, survival_gate, timing_gate
from .prices import download, drop_unfinished_today
from .score import DATA_MAX, REACHABLE_MAX, data_score
from .sec import Sec, filing_info, latest_complete_quarter
from .sectors import AI_BUILDOUT, classify, industry_states
from .status import Status

ROOT = Path(__file__).resolve().parent.parent


def _clean(v):
    if isinstance(v, float):
        return None if math.isnan(v) or math.isinf(v) else round(v, 2)
    if hasattr(v, "item"):
        return _clean(v.item())
    return v


def _excluded_sic(sic, ranges):
    return sic is not None and any(lo <= sic <= hi for lo, hi in ranges)


def run(limit: int | None = None, out: Path = ROOT / "results", today: date | None = None,
        cache: Path | None = None, log=print) -> dict:
    cfg = yaml.safe_load((ROOT / "config" / "scanner.yaml").read_text())
    today = today or pd.Timestamp.now(tz="America/New_York").date()
    sec = Sec(cfg["sec"]["user_agent"], cfg["sec"]["pause_seconds"], cache)
    u = cfg["universe"]
    funnel = []

    uni = sec.universe(u["exchanges"], ROOT / "config" / "company_tickers_exchange.json").drop_duplicates("cik")
    funnel.append(("Listed on Nasdaq or NYSE (SEC list)", len(uni)))
    if limit:
        uni = uni.head(limit)
        funnel.append((f"Quick test: first {limit}", len(uni)))

    y, q = latest_complete_quarter(today)
    log(f"Quarter CY{y}Q{q}; pulling SEC frames")
    fr = pull_frames(sec, y, q, cfg["sec"]["quarters_back"], annual_year_for(today), log)
    fund = {int(c): m for c in uni["cik"] if (m := company_metrics(int(c), fr)) is not None}
    uni = uni[uni["cik"].isin(fund)]
    funnel.append(("US GAAP quarterly revenue on file", len(uni)))

    log(f"Downloading prices for {len(uni)} stocks")
    px = download(list(uni["ticker"]) + ["SPY"], log=log)
    px = {t: drop_unfinished_today(d) for t, d in px.items()}
    spy = px.get("SPY")
    if spy is None or len(spy) < 200:
        raise RuntimeError("SPY prices missing; stopping so a bad scan isn't saved.")
    spy_ret = spy["close"].pct_change().iloc[-252:]
    from .technicals import price_facts

    rows = []
    for _, s in uni.iterrows():
        d = px.get(s["ticker"])
        if d is None or len(d) < 60:
            continue
        c = {"ticker": s["ticker"], "name": s["name"], "exchange": s["exchange"], "cik": int(s["cik"])}
        c.update(fund[int(s["cik"])])
        c.update(price_facts(d, cfg, spy_ret))
        c["mcap_b"] = None if not c.get("shares") else c["price"] * c["shares"] / 1e9
        rows.append(c)
    funnel.append(("Prices found", len(rows)))
    rows = [c for c in rows if c["price"] >= u["min_price"]]
    funnel.append((f"Price ${u['min_price']:.0f}+", len(rows)))
    rows = [c for c in rows if (c["adv_m"] or 0) >= u["min_dollar_volume_m"]]
    funnel.append((f"Trades ${u['min_dollar_volume_m']:.0f}M+ a day", len(rows)))
    rows = [c for c in rows if c["mcap_b"] is not None and c["mcap_b"] >= u["min_market_cap_b"]]
    funnel.append((f"Market cap ${u['min_market_cap_b'] * 1000:.0f}M+", len(rows)))

    log(f"Reading SEC company records for {len(rows)} stocks")
    kept = []
    for i, c in enumerate(rows):
        info = filing_info(sec.submissions(c["cik"]))
        c.update(info)
        if _excluded_sic(c.get("sic"), u["exclude_sic"]):
            continue
        if any(x in (c.get("country") or "") for x in u["exclude_countries"]):
            continue
        kept.append(c)
        if i % 500 == 0:
            log(f"  {i}/{len(rows)} records")
    rows = kept
    funnel.append(("Not a bank, insurer, REIT, SPAC or China/HK company", len(rows)))

    fy = [c["fcf"] / (c["mcap_b"] * 1e9) * 100 if c.get("fcf") is not None and c["mcap_b"] else None for c in rows]
    ranks = pd.Series(fy, dtype=float).rank(pct=True) * 100
    out_rows = []
    for c, y_, r in zip(rows, fy, ranks):
        c["fcf_yield_pct"] = y_
        c["fcf_yield_pctile"] = None if pd.isna(r) else float(r)
        c["industry"], c["theme"] = classify(c.get("sic"))
        c["ai_buildout"] = c["industry"] in AI_BUILDOUT
        nxt = next_report_estimate(c.get("last_periodic_filing"), today)
        c["next_report_est"] = None if nxt is None else nxt.isoformat()
        score, parts = data_score(c)
        gates = [fundamentals_gate(c, cfg["gates"]["fundamentals_improving_min"]),
                 survival_gate(c, cfg["gates"]["survival_max_net_debt_ebitda"], c.get("sic")),
                 timing_gate(c, cfg, today),
                 fear_low_gate(c, cfg["radar"]["fear_low_min_atr"])]
        status, why = radar_status(c, gates, cfg)
        lo, hi = cfg["radar"]["off_high_band_pct"]
        lev = c.get("nd_ebitda")
        row = {
            "ticker": c["ticker"], "name": c["name"], "exchange": c["exchange"], "industry": c["industry"],
            "theme": c["theme"], "ai_buildout": c["ai_buildout"], "sic": c.get("sic"),
            "price": c["price"], "price_date": c["price_date"], "mcap_b": c["mcap_b"], "adv_m": c["adv_m"],
            "off_high_pct": c["off_high_pct"], "high_52w": c["high_52w"],
            "ret_1m_pct": c["ret_1m_pct"], "ret_6m_pct": c["ret_6m_pct"], "ret_12m_pct": c["ret_12m_pct"],
            "in_band": c["off_high_pct"] is not None and lo <= c["off_high_pct"] <= hi,
            "stabilized": c["stabilized"], "fear_start": c["fear_start"], "fear_low": c["fear_low"],
            "fear_low_date": c["fear_low_date"], "fear_low_dist_atr": c["fear_low_dist_atr"], "beta": c["beta"],
            "latest_quarter": c["latest_quarter"], "rev_q_yoy": c["rev_q_yoy"], "rev_q_yoy_prev": c["rev_q_yoy_prev"],
            "rev_ttm_growth": c["rev_ttm_growth"], "rev_ttm_b": None if c["rev_ttm"] is None else c["rev_ttm"] / 1e9,
            "gm": c["gm"], "gm_delta": None if c["gm"] is None or c["gm_prev"] is None else c["gm"] - c["gm_prev"],
            "om": c["om"], "om_delta": None if c["om"] is None or c["om_prev"] is None else c["om"] - c["om_prev"],
            "fcf_margin": c["fcf_margin"], "fcf_yield_pct": y_, "net_cash": c["net_debt"] is not None and c["net_debt"] <= 0,
            "nd_ebitda": None if lev is None or lev == float("inf") else lev, "share_growth": c["share_growth"],
            "next_report_est": c["next_report_est"],
            "data_score": score, **{f"s_{k}": v[0] for k, v in parts.items()},
            "score_why": " | ".join(f"{k}: {v[1]}" for k, v in parts.items()),
            **{f"gate_{g.name}": g.status.value for g in gates},
            **{f"gate_{g.name}_why": g.reason for g in gates},
            "gate_feared_metric": Status.UNKNOWN.value, "gate_feared_metric_why": "Needs research: name the feared metric",
            "status": status, "status_why": why,
        }
        out_rows.append({k: _clean(v) for k, v in row.items()})

    df = pd.DataFrame(out_rows).sort_values(["data_score", "mcap_b"], ascending=False)
    sectors = industry_states(df)
    ready = df[df["status"] == "Ready for research"]
    summary = {
        "generated": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
        "scan_date": today.isoformat(), "price_date": max(df["price_date"]), "quarter": f"CY{y}Q{q}",
        "version": __version__, "quick_test": bool(limit), "sec_calls": sec.calls,
        "data_max": DATA_MAX, "data_reachable_max": REACHABLE_MAX,
        "funnel": [{"step": s, "stocks": n} for s, n in funnel],
        "counts": df["status"].value_counts().to_dict(),
        "spy_price": float(spy["close"].iloc[-1]),
    }

    latest = out / "latest"
    latest.mkdir(parents=True, exist_ok=True)
    note = f"Future-Stack v7 scan {today} (prices {summary['price_date']}, fundamentals through {summary['quarter']})"
    (latest / "stocks.json").write_text(json.dumps({"rows": df.to_dict("records"), "meta": [{"label": "Source", "value": note}]}))
    srows = [{k: _clean(v) for k, v in r.items()} for r in sectors.to_dict("records")]
    (latest / "sectors.json").write_text(json.dumps({"rows": srows, "meta": [{"label": "Source", "value": note}]}))
    (latest / "summary.json").write_text(json.dumps(summary, indent=1))
    hist = out / "history" / today.isoformat()
    hist.mkdir(parents=True, exist_ok=True)
    df.drop(columns=["score_why"] + [c for c in df if c.endswith("_why")]).to_csv(hist / "stocks.csv", index=False)

    picks = out / "forward" / "picks.csv"
    if not limit:
        summary["new_picks"] = log_picks(picks, df, summary["spy_price"], today)
    fwd = evaluate(picks, px, spy, today)
    (latest / "forward.json").write_text(json.dumps(fwd))
    (latest / "summary.json").write_text(json.dumps(summary, indent=1))
    log(f"Done: {len(df)} stocks, {len(ready)} ready for research, {sec.calls} SEC calls")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", type=Path, default=ROOT / "results")
    args = ap.parse_args()
    run(limit=args.limit, out=args.out)


if __name__ == "__main__":
    main()

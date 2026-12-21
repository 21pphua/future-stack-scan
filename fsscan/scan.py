"""Run the v7 market scan.

    python -m fsscan.scan                      # full scan
    python -m fsscan.scan --limit 150          # quick test on 150 of the most traded stocks
    python -m fsscan.scan --budget 1500        # fetch more company numbers this run

Writes results/latest/{stocks,sectors,summary,forward,prices}.json, a dated CSV in
results/history/, the company-numbers cache, and (full scans only) the
forward-test picks log.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from datetime import date
from pathlib import Path

import pandas as pd
import yaml

from . import __version__, universe, yahoo
from .forward import evaluate, log_picks, backfill
from .gates import fear_low_gate, fundamentals_gate, next_report_estimate, radar_status, survival_gate, timing_gate
from .prices import download, drop_unfinished_today, weekly_closes
from .score import DATA_MAX, REACHABLE_MAX, data_score
from .sectors import AI_BUILDOUT, classify, excluded, industry_states
from .status import Status

ROOT = Path(__file__).resolve().parent.parent


def _price_dates(dates) -> dict:
    """The date most of the scan is actually on, plus how ragged the rest is.

    Taking the maximum lets a handful of early-updating symbols set the headline date for
    the whole scan. On 2026-12-16, six of 2,334 rows had the newest close and 2,328 were a
    day older, yet the scan reported the newer date. The median is what the book is on.
    """
    ds = sorted(d for d in dates if isinstance(d, str))
    if not ds:
        return {"price_date": None, "price_date_newest": None, "price_date_oldest": None, "price_rows_behind": 0}
    mid = ds[len(ds) // 2]
    return {
        "price_date": mid,
        "price_date_newest": ds[-1],
        "price_date_oldest": ds[0],
        "price_rows_behind": sum(1 for d in ds if d < mid),
    }


def _clean(v):
    if isinstance(v, float):
        return None if math.isnan(v) or math.isinf(v) else round(v, 2)
    if hasattr(v, "item"):
        return _clean(v.item())
    return v


def run(limit: int | None = None, budget: int | None = None, out: Path = ROOT / "results",
        today: date | None = None, log=print) -> dict:
    cfg = yaml.safe_load((ROOT / "config" / "scanner.yaml").read_text())
    today = today or pd.Timestamp.now(tz="America/New_York").date()
    u, ycfg = cfg["universe"], cfg["yahoo"]
    budget = budget or int(os.environ.get("BUDGET") or ycfg["budget_per_run"])
    funnel = []

    uni = universe.download(u["exchanges"])
    funnel.append(("Common stocks listed on Nasdaq or NYSE", len(uni)))
    if limit:
        uni = uni.sample(n=min(len(uni), limit * 6), random_state=7)
        funnel.append((f"Quick test: random {len(uni)} for prices", len(uni)))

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
        c = {"ticker": s["ticker"], "name": s["name"], "exchange": s["exchange"]}
        c.update(price_facts(d, cfg, spy_ret))
        rows.append(c)
    funnel.append(("Prices found (60+ trading days)", len(rows)))
    rows = [c for c in rows if c["price"] >= u["min_price"]]
    funnel.append((f"Price ${u['min_price']:.0f}+", len(rows)))
    rows = [c for c in rows if (c["adv_m"] or 0) >= u["min_dollar_volume_m"]]
    funnel.append((f"Trades ${u['min_dollar_volume_m']:.0f}M+ a day", len(rows)))
    rows.sort(key=lambda c: -(c["adv_m"] or 0))
    if limit:
        rows = rows[:limit]
        funnel.append((f"Quick test: {limit} most traded", len(rows)))

    cache_path = out / "cache" / "fundamentals.json"
    cache = yahoo.refresh(cache_path, [c["ticker"] for c in rows], today, ycfg["refresh_days"], budget, ycfg["pause_seconds"], log)
    have = [c for c in rows if c["ticker"] in cache]
    missing = len(rows) - len(have)
    funnel.append(("Company numbers on hand" + (f" ({missing} still to fetch)" if missing else ""), len(have)))

    kept = []
    for c in have:
        m = yahoo.metrics(cache[c["ticker"]])
        if m.get("quote_type") not in (None, "EQUITY"):
            continue
        c.update(m)
        if m.get("long_name"):
            c["name"] = m["long_name"]
        c["mcap_b"] = None if not c.get("shares") else c["price"] * c["shares"] / 1e9
        kept.append(c)
    sized = [c for c in kept if c["mcap_b"] is not None]
    blank = len(kept) - len(sized)
    funnel.append(("Share count on hand" + (f" ({blank} companies had none)" if blank else ""), len(sized)))
    rows = [c for c in sized if c["mcap_b"] >= u["min_market_cap_b"]]
    funnel.append((f"Market value ${u['min_market_cap_b'] * 1000:.0f}M+", len(rows)))
    rows = [c for c in rows if not excluded(c.get("yahoo_industry"))
            and not any(x in (c.get("country") or "") for x in u["exclude_countries"])]
    funnel.append(("Not a bank, insurance carrier, REIT, SPAC or China/HK company", len(rows)))

    fy = [c["fcf"] / (c["mcap_b"] * 1e9) * 100 if c.get("fcf") is not None and c["mcap_b"] and c.get("same_currency") else None
          for c in rows]
    ranks = pd.Series(fy, dtype=float).rank(pct=True) * 100
    lo, hi = cfg["radar"]["off_high_band_pct"]
    out_rows = []
    for c, y_, r in zip(rows, fy, ranks):
        c["fcf_yield_pct"] = y_
        c["fcf_yield_pctile"] = None if pd.isna(r) else float(r)
        c["industry"], c["theme"] = classify(c.get("yahoo_industry"), c.get("sector"))
        c["ai_buildout"] = c["industry"] in AI_BUILDOUT
        if c.get("target_mean") and (c.get("n_analysts") or 0) >= 3:
            c["upside_pct"] = (c["target_mean"] / c["price"] - 1) * 100
        last = None
        if c.get("earnings_ts"):
            last = pd.Timestamp(int(c["earnings_ts"]), unit="s").date().isoformat()
        nxt = next_report_estimate(last, today)
        c["next_report_est"] = None if nxt is None else nxt.isoformat()
        score, parts = data_score(c)
        gates = [fundamentals_gate(c, cfg["gates"]["fundamentals_improving_min"]),
                 survival_gate(c, cfg["gates"]["survival_max_net_debt_ebitda"], c.get("sector")),
                 timing_gate(c, cfg, today),
                 fear_low_gate(c, cfg["radar"]["fear_low_min_atr"])]
        status, why = radar_status(c, gates, cfg)
        lev = c.get("nd_ebitda")
        row = {
            "ticker": c["ticker"], "name": c["name"], "exchange": c["exchange"], "sector": c.get("sector"),
            "industry": c["industry"], "theme": c["theme"], "ai_buildout": c["ai_buildout"],
            "price": c["price"], "price_date": c["price_date"], "mcap_b": c["mcap_b"], "adv_m": c["adv_m"],
            "off_high_pct": c["off_high_pct"], "high_52w": c["high_52w"],
            "ret_1m_pct": c["ret_1m_pct"], "ret_6m_pct": c["ret_6m_pct"], "ret_12m_pct": c["ret_12m_pct"],
            "in_band": c["off_high_pct"] is not None and lo <= c["off_high_pct"] <= hi,
            "stabilized": c["stabilized"], "fear_start": c["fear_start"], "fear_low": c["fear_low"],
            "fear_low_date": c["fear_low_date"], "fear_low_dist_atr": c["fear_low_dist_atr"], "beta": c["beta"],
            "latest_quarter": c["latest_quarter"], "rev_q_yoy": c["rev_q_yoy"], "rev_q_yoy_prev": c["rev_q_yoy_prev"],
            "rev_ttm_growth": c["rev_ttm_growth"], "rev_fy_growth": c.get("rev_fy_growth"), "rev_ttm_b": None if not c.get("rev_ttm") else c["rev_ttm"] / 1e9,
            "gm": c["gm"], "gm_delta": None if c["gm"] is None or c["gm_prev"] is None else c["gm"] - c["gm_prev"],
            "om": c["om"], "om_delta": None if c["om"] is None or c["om_prev"] is None else c["om"] - c["om_prev"],
            "fcf_margin": c["fcf_margin"], "fcf_yield_pct": y_, "net_cash": c["net_debt"] is not None and c["net_debt"] <= 0,
            "nd_ebitda": None if lev is None or lev == float("inf") else lev, "share_growth": c["share_growth"],
            "upside_pct": c.get("upside_pct"), "eps_rev_90d": c.get("eps_rev_90d"),
            "next_report_est": c["next_report_est"], "numbers_fetched": c.get("fetched"),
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
    quarters = [x for x in df["latest_quarter"] if isinstance(x, str)]
    summary = {
        "generated": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
        "scan_date": today.isoformat(), **_price_dates(df["price_date"]),
        "quarter": pd.Series(quarters).mode().iloc[0] if quarters else None,
        "version": __version__, "quick_test": bool(limit), "still_to_fetch": missing,
        "data_max": DATA_MAX, "data_reachable_max": REACHABLE_MAX,
        "funnel": [{"step": s, "stocks": n} for s, n in funnel],
        "counts": df["status"].value_counts().to_dict(),
        "spy_price": float(spy["close"].iloc[-1]),
    }

    latest = out / "latest"
    latest.mkdir(parents=True, exist_ok=True)
    note = f"Future-Stack v7 scan {today} (prices {summary['price_date']})"
    records = [{k: _clean(v) for k, v in r.items()} for r in df.to_dict("records")]     # NaN -> null
    (latest / "stocks.json").write_text(json.dumps({"rows": records, "meta": [{"label": "Source", "value": note}]}, allow_nan=False))
    srows = [{k: _clean(v) for k, v in r.items()} for r in sectors.to_dict("records")]
    (latest / "sectors.json").write_text(json.dumps({"rows": srows, "meta": [{"label": "Source", "value": note}]}, allow_nan=False))
    (latest / "prices.json").write_text(json.dumps(weekly_closes(px, list(df["ticker"])), allow_nan=False))
    hist = out / "history" / today.isoformat()
    hist.mkdir(parents=True, exist_ok=True)
    df.drop(columns=[c for c in df if c.endswith("_why")]).to_csv(hist / "stocks.csv", index=False)

    picks = out / "forward" / "picks.csv"
    backfill(picks, out / "history")
    if not limit:
        summary["new_picks"] = log_picks(picks, df, summary["spy_price"], today)
    fwd = evaluate(picks, px, spy, today)
    (latest / "forward.json").write_text(json.dumps(fwd))
    (latest / "summary.json").write_text(json.dumps(summary, indent=1))
    ready = int((df["status"] == "Ready for research").sum())
    log(f"Done: {len(df)} stocks, {ready} ready for research, {missing} still waiting for company numbers")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--budget", type=int, default=None)
    ap.add_argument("--out", type=Path, default=ROOT / "results")
    args = ap.parse_args()
    run(limit=args.limit, budget=args.budget, out=args.out)


if __name__ == "__main__":
    main()

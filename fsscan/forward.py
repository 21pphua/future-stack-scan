"""Forward test: log each new 'Ready for research' name with its price and SPY's,
then measure it against SPY at 1, 3, 6 and 12 months as the dates arrive.

This is an honest record that starts now. It can't be back-filled, because the
fundamentals the scanner sees are the latest filings, not what was known then.

Each pick also records two facts as of the pick date, so two v7 experiments that
can't be backtested build evidence going forward: whether analysts' earnings
estimates were rising or falling (eps_rev_90d), and whether the stock was in the
weakest fifth of scanned stocks on 6-month return (rs_weak). Neither affects a pick.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd

HORIZONS = {"1m": 30, "3m": 91, "6m": 182, "12m": 365}
COLS = ["date", "ticker", "status", "data_score", "price", "spy_price", "eps_rev_90d", "ret_6m_pct", "rs_weak"]
EXTRA = ["eps_rev_90d", "ret_6m_pct", "rs_weak"]
WEAK_SHARE = 0.20


def _weak(ret_6m: pd.Series) -> pd.Series:
    """True for the weakest fifth of the scanned stocks on 6-month return."""
    r = pd.to_numeric(ret_6m, errors="coerce")
    return (r <= r.quantile(WEAK_SHARE)) & r.notna()


def _read(path: Path) -> pd.DataFrame:
    old = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=COLS)
    for c in EXTRA:
        if c not in old:
            old[c] = pd.NA
    return old


def backfill(path: Path, history_dir: Path) -> int:
    """Fill the extra facts for picks logged before they were recorded, from that
    day's saved scan snapshot (results/history/<date>/stocks.csv)."""
    if not path.exists():
        return 0
    picks = _read(path)
    filled = 0
    for day, grp in picks.groupby("date"):
        snap = history_dir / str(day) / "stocks.csv"
        if not grp["ret_6m_pct"].isna().all() or not snap.exists():
            continue
        s = pd.read_csv(snap, usecols=lambda c: c in ("ticker", "eps_rev_90d", "ret_6m_pct"))
        if "ret_6m_pct" not in s:
            continue
        s["rs_weak"] = _weak(s["ret_6m_pct"])
        s = s.drop_duplicates("ticker").set_index("ticker")
        for c in EXTRA:
            if c in s:
                picks.loc[grp.index, c] = picks.loc[grp.index, "ticker"].map(s[c]).to_numpy()
        filled += len(grp)
    if filled:
        picks.to_csv(path, index=False)
    return filled


def log_picks(path: Path, rows: pd.DataFrame, spy_price: float, today: date, cooldown_days: int = 30) -> int:
    old = _read(path)
    recent = set()
    if len(old):
        d = pd.to_datetime(old["date"])
        recent = set(old.loc[d >= pd.Timestamp(today) - pd.Timedelta(days=cooldown_days), "ticker"])
    rows = rows.assign(rs_weak=_weak(rows["ret_6m_pct"]) if "ret_6m_pct" in rows else pd.NA)
    new = rows[(rows["status"] == "Ready for research") & ~rows["ticker"].isin(recent)]
    add = pd.DataFrame({"date": today.isoformat(), "ticker": new["ticker"], "status": new["status"],
                        "data_score": new["data_score"], "price": new["price"], "spy_price": spy_price,
                        "eps_rev_90d": new["eps_rev_90d"] if "eps_rev_90d" in new else pd.NA,
                        "ret_6m_pct": new["ret_6m_pct"] if "ret_6m_pct" in new else pd.NA,
                        "rs_weak": new["rs_weak"]})
    out = pd.concat([old, add], ignore_index=True) if len(old) else add
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    return len(add)


def _price_on_or_after(px: pd.Series, d: pd.Timestamp):
    s = px[px.index >= d]
    return None if s.empty else float(s.iloc[0])


def evaluate(path: Path, prices: dict[str, pd.DataFrame], spy: pd.DataFrame, today: date) -> dict:
    if not path.exists():
        return {"rows": [], "summary": []}
    picks = _read(path)
    rows = []
    for _, p in picks.iterrows():
        d0 = pd.Timestamp(p["date"])
        px = prices.get(p["ticker"])
        rec = {"date": p["date"], "ticker": p["ticker"], "data_score": p["data_score"], "entry": p["price"]}
        rev = pd.to_numeric(pd.Series([p["eps_rev_90d"]]), errors="coerce").iloc[0]
        weak = str(p["rs_weak"]).strip().lower() == "true"
        rec["estimates"] = "unknown" if pd.isna(rev) or rev == 0 else ("rising" if rev > 0 else "falling")
        rec["v7_veto"] = bool(weak and rec["estimates"] == "falling")
        for h, days in HORIZONS.items():
            d1 = d0 + pd.Timedelta(days=days)
            if px is None or d1 > pd.Timestamp(today):
                rec[f"vs_spy_{h}"] = None
                continue
            a = _price_on_or_after(px["adj_close"] if "adj_close" in px else px["close"], d1)
            s = _price_on_or_after(spy["adj_close"], d1)
            a0 = _price_on_or_after(px["adj_close"] if "adj_close" in px else px["close"], d0)
            s0 = _price_on_or_after(spy["adj_close"], d0)
            rec[f"vs_spy_{h}"] = None if None in (a, s, a0, s0) else round(((a / a0) - (s / s0)) * 100, 1)
        if px is not None:
            a0 = _price_on_or_after(px["close"], d0)
            s0 = _price_on_or_after(spy["close"], d0)
            if a0 and s0:
                rec["vs_spy_to_date"] = round(((float(px["close"].iloc[-1]) / a0) - (float(spy["close"].iloc[-1]) / s0)) * 100, 1)
        rows.append(rec)
    df = pd.DataFrame(rows)
    summary = []
    groups = [("All picks", df)]
    if len(df):
        groups += [("Estimates rising", df[df["estimates"] == "rising"]),
                   ("Estimates falling", df[df["estimates"] == "falling"]),
                   ("v7 veto: weak 6-month price and falling estimates", df[df["v7_veto"]]),
                   ("Everything the v7 veto would keep", df[~df["v7_veto"]])]
    for name, part in groups:
        for h in list(HORIZONS) + ["to_date"]:
            col = f"vs_spy_{h}"
            v = part[col].dropna() if col in part else pd.Series(dtype=float)
            summary.append({"group": name, "horizon": h, "logged": int(len(part)), "picks": int(len(v)),
                            "avg_vs_spy_pts": None if v.empty else round(float(v.mean()), 1),
                            "beat_spy_pct": None if v.empty else round(float((v > 0).mean() * 100), 0)})
    recs = [{k: (None if isinstance(v, float) and v != v else v) for k, v in r.items()} for r in df.to_dict("records")]
    return {"rows": recs, "summary": summary}

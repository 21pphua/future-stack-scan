"""Forward test: log each new 'Ready for research' name with its price and SPY's,
then measure it against SPY at 1, 3, 6 and 12 months as the dates arrive.

This is an honest record that starts now. It can't be back-filled, because the
fundamentals the scanner sees are the latest filings, not what was known then.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd

HORIZONS = {"1m": 30, "3m": 91, "6m": 182, "12m": 365}
COLS = ["date", "ticker", "status", "data_score", "price", "spy_price"]


def log_picks(path: Path, rows: pd.DataFrame, spy_price: float, today: date, cooldown_days: int = 30) -> int:
    old = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=COLS)
    recent = set()
    if len(old):
        d = pd.to_datetime(old["date"])
        recent = set(old.loc[d >= pd.Timestamp(today) - pd.Timedelta(days=cooldown_days), "ticker"])
    new = rows[(rows["status"] == "Ready for research") & ~rows["ticker"].isin(recent)]
    add = pd.DataFrame({"date": today.isoformat(), "ticker": new["ticker"], "status": new["status"],
                        "data_score": new["data_score"], "price": new["price"], "spy_price": spy_price})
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
    picks = pd.read_csv(path)
    rows = []
    for _, p in picks.iterrows():
        d0 = pd.Timestamp(p["date"])
        px = prices.get(p["ticker"])
        rec = {"date": p["date"], "ticker": p["ticker"], "data_score": p["data_score"], "entry": p["price"]}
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
    for h in list(HORIZONS) + ["to_date"]:
        col = f"vs_spy_{h}"
        v = df[col].dropna() if col in df else pd.Series(dtype=float)
        summary.append({"horizon": h, "picks": int(len(v)),
                        "avg_vs_spy_pts": None if v.empty else round(float(v.mean()), 1),
                        "beat_spy_pct": None if v.empty else round(float((v > 0).mean() * 100), 0)})
    recs = [{k: (None if isinstance(v, float) and v != v else v) for k, v in r.items()} for r in df.to_dict("records")]
    return {"rows": recs, "summary": summary}

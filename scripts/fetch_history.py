"""Download long daily price history for the scan universe, for backtests.

Writes four wide tables (dates down, tickers across) plus SPY and a small summary:
  close.parquet      split-adjusted close (levels: highs, fear lows)
  adj_close.parquet  dividend-adjusted close (returns)
  atr14.parquet      14-day average true range
  adv20.parquet      20-day average dollar volume, in $ millions
  spy.csv            SPY close and adj_close from 2000
  meta.json

Only stocks listed today are included, so delisted stocks are missing
(survivorship bias). Run by .github/workflows/history.yml.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fsscan import universe  # noqa: E402
from fsscan.prices import _split  # noqa: E402


def fetch(tickers: list[str], start: str, chunk: int = 100) -> dict[str, pd.DataFrame]:
    import yfinance as yf

    out: dict[str, pd.DataFrame] = {}
    for i in range(0, len(tickers), chunk):
        part = tickers[i:i + chunk]
        for attempt in range(3):
            try:
                raw = yf.download(part, start=start, interval="1d", auto_adjust=False, actions=False,
                                  group_by="ticker", threads=True, progress=False)
                out.update(_split(raw, part))
                break
            except Exception as e:
                print(f"  batch {i // chunk + 1}: {type(e).__name__}, retrying", flush=True)
                time.sleep(15 * (attempt + 1))
        print(f"  {min(i + chunk, len(tickers))}/{len(tickers)} requested, {len(out)} received", flush=True)
        time.sleep(1.5)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2014-06-01")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default="history")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    cfg = yaml.safe_load((ROOT / "config" / "scanner.yaml").read_text())
    uni = universe.download(cfg["universe"]["exchanges"])
    tickers = sorted(uni["ticker"].tolist())
    if a.limit:
        tickers = tickers[:: max(1, len(tickers) // a.limit)][: a.limit]
    print(f"{len(tickers)} tickers from {a.start}", flush=True)

    spy = fetch(["SPY"], "2000-01-01")["SPY"]
    spy[["close", "adj_close"]].to_csv(out / "spy.csv")
    cal = spy.index[spy.index >= pd.Timestamp(a.start)]

    px = fetch(tickers, a.start)
    fields: dict[str, dict[str, pd.Series]] = {"close": {}, "adj_close": {}, "atr14": {}, "adv20": {}}
    kept = 0
    for t, df in px.items():
        if len(df) < 300 or not {"high", "low", "volume", "adj_close"} <= set(df):
            continue
        df = df[~df.index.duplicated()].reindex(cal)
        close = df["close"]
        adv = (close * df["volume"]).rolling(20, min_periods=15).mean() / 1e6
        if not ((adv >= 2).any() and (close >= 3).any()):
            continue
        prev = close.shift(1)
        tr = pd.concat([df["high"] - df["low"], (df["high"] - prev).abs(), (df["low"] - prev).abs()], axis=1).max(axis=1)
        fields["close"][t] = close
        fields["adj_close"][t] = df["adj_close"]
        fields["atr14"][t] = tr.rolling(14).mean()
        fields["adv20"][t] = adv
        kept += 1
    for name, cols in fields.items():
        wide = pd.DataFrame(cols, index=cal).astype("float32")
        wide.to_parquet(out / f"{name}.parquet", compression="zstd")
        print(f"{name}: {wide.shape}", flush=True)
    meta = {"start": str(cal[0].date()), "end": str(cal[-1].date()), "days": int(len(cal)),
            "listed": len(tickers), "received": len(px), "kept": kept,
            "note": "Stocks listed today only; delisted stocks are missing (survivorship bias)."}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()

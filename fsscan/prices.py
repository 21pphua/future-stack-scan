"""Daily prices from Yahoo Finance (yfinance), downloaded in batches.

`close` is split-adjusted but not dividend-adjusted (fear lows, exits).
`adj_close` includes dividends (total-return comparisons only).
"""

from __future__ import annotations

import time

import pandas as pd

COLS = {"Open": "open", "High": "high", "Low": "low", "Close": "close", "Adj Close": "adj_close", "Volume": "volume"}


def _split(raw: pd.DataFrame, tickers: list[str]) -> dict[str, pd.DataFrame]:
    out = {}
    if raw is None or raw.empty:
        return out
    if not isinstance(raw.columns, pd.MultiIndex):
        raw = pd.concat({tickers[0]: raw}, axis=1)
    level = 0 if set(tickers) & set(raw.columns.get_level_values(0)) else 1
    for t in tickers:
        try:
            df = raw.xs(t, axis=1, level=level)
        except KeyError:
            continue
        df = df.rename(columns=COLS)
        keep = [c for c in COLS.values() if c in df]
        df = df[keep].dropna(subset=["close"])
        if len(df):
            df.index = pd.to_datetime(df.index).tz_localize(None)
            out[t] = df
    return out


def download(tickers: list[str], period: str = "14mo", chunk: int = 150, log=print) -> dict[str, pd.DataFrame]:
    import yfinance as yf

    out: dict[str, pd.DataFrame] = {}
    for i in range(0, len(tickers), chunk):
        part = tickers[i:i + chunk]
        for attempt in range(3):
            try:
                raw = yf.download(part, period=period, interval="1d", auto_adjust=False, actions=False,
                                  group_by="ticker", threads=True, progress=False)
                got = _split(raw, part)
                out.update(got)
                break
            except Exception as e:  # rate limits and network hiccups
                log(f"  prices batch {i // chunk + 1}: {type(e).__name__}, retrying")
                time.sleep(10 * (attempt + 1))
        if (i // chunk) % 5 == 0:
            log(f"  prices: {min(i + chunk, len(tickers))}/{len(tickers)} requested, {len(out)} received")
        time.sleep(1.0)
    return out


def drop_unfinished_today(df: pd.DataFrame, now: pd.Timestamp | None = None) -> pd.DataFrame:
    now = now or pd.Timestamp.now(tz="America/New_York")
    if len(df) and df.index[-1].date() == now.date() and (now.hour, now.minute) < (16, 0):
        return df.iloc[:-1]
    return df


def weekly_closes(px: dict[str, pd.DataFrame], tickers: list[str], weeks: int = 53, ref: str = "SPY") -> dict:
    """Week-ending closes for a 12-month price line: one shared list of dates, one list of closes per ticker.

    The dates are the last trading day of each week on the reference ticker's calendar, so the
    final one is the latest close. A ticker with no close on or before a date gets None there.
    """
    cal = px[ref]["close"]
    ends = cal.groupby(cal.index.to_period("W-FRI")).tail(1).index[-weeks:]
    out = {}
    for t in tickers:
        d = px.get(t)
        if d is None or not len(d):
            continue
        s = d["close"].reindex(d.index.union(ends)).ffill().reindex(ends)
        out[t] = [None if pd.isna(v) else round(float(v), 2) for v in s]
    return {"dates": [x.date().isoformat() for x in ends], "closes": out}

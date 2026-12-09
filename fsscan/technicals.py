"""Price-based facts: distance from the high, returns, stabilization, ATR, beta,
and the v6.1 fear low proposed from price history.

The proposed fear event is the first close at least `fear_start_drop_pct` below
the 52-week high, after that high. Research can replace it with the dated news
event; until then the fear low is labelled "proposed".
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def atr(df: pd.DataFrame, days: int = 14) -> float | None:
    if len(df) < days + 1 or not {"high", "low"} <= set(df):
        return None
    prev = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - prev).abs(), (df["low"] - prev).abs()], axis=1).max(axis=1)
    v = tr.rolling(days).mean().iloc[-1]
    return None if pd.isna(v) else float(v)


def _ret(close: pd.Series, days: int) -> float | None:
    if len(close) <= days:
        return None
    return float((close.iloc[-1] / close.iloc[-1 - days] - 1) * 100)


def price_facts(df: pd.DataFrame, cfg: dict, spy_returns: pd.Series | None = None) -> dict:
    r = cfg["radar"]
    close = df["close"]
    last = float(close.iloc[-1])
    year = close.iloc[-252:]
    high = float(year.max())
    high_date = year.idxmax()
    off_high = (1 - last / high) * 100 if high > 0 else None
    vol = df["volume"] if "volume" in df else pd.Series(dtype=float)
    adv = float((close.iloc[-20:] * vol.iloc[-20:]).mean() / 1e6) if len(vol) >= 20 else None

    # stabilization (v6 timing gate)
    low_252 = close.rolling(252, min_periods=120).min()
    recent = close.iloc[-r["stabilized_no_new_low_days"]:]
    new_low = bool((recent <= low_252.loc[recent.index]).any()) if len(close) >= 120 else None
    sma = float(close.iloc[-r["stabilized_above_sma_days"]:].mean())
    stabilized = None if new_low is None else (not new_low) or last > sma

    # proposed fear event and v6.1 fear low
    after = close.loc[high_date:]
    hit = after[after <= high * (1 - r["fear_start_drop_pct"] / 100)]
    fear_start = hit.index[0] if len(hit) else None
    fear_low = fear_low_date = dist_atr = None
    a = atr(df)
    if fear_start is not None:
        window = close.loc[fear_start:]
        fear_low = float(window.min())
        fear_low_date = window.idxmin()
        if a:
            dist_atr = (last - fear_low) / a

    beta = None
    if spy_returns is not None:
        rets = close.pct_change().iloc[-252:]
        j = pd.concat([rets, spy_returns], axis=1, join="inner").dropna()
        if len(j) >= 120 and j.iloc[:, 1].var() > 0:
            beta = float(np.cov(j.iloc[:, 0], j.iloc[:, 1])[0, 1] / j.iloc[:, 1].var())

    return {
        "price": round(last, 2), "price_date": close.index[-1].date().isoformat(),
        "adv_m": None if adv is None else round(adv, 1),
        "high_52w": round(high, 2), "off_high_pct": None if off_high is None else round(off_high, 1),
        "ret_1m_pct": _ret(close, 21), "ret_6m_pct": _ret(close, 126), "ret_12m_pct": _ret(close, 252),
        "new_52w_low_recently": new_low, "sma20": round(sma, 2), "stabilized": stabilized,
        "fear_start": None if fear_start is None else fear_start.date().isoformat(),
        "fear_low": None if fear_low is None else round(fear_low, 2),
        "fear_low_date": None if fear_low_date is None else fear_low_date.date().isoformat(),
        "atr14": None if a is None else round(a, 2),
        "fear_low_dist_atr": None if dist_atr is None else round(dist_atr, 2),
        "beta": None if beta is None else round(beta, 2),
        "history_days": int(len(close)),
    }

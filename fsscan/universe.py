"""Every listed US common stock, from Nasdaq Trader's public symbol directory.

nasdaqlisted.txt covers Nasdaq; otherlisted.txt covers NYSE, NYSE American and
others. ETFs, test issues, warrants, rights, units and preferreds are dropped.
"""

from __future__ import annotations

import io

import pandas as pd

NASDAQ_URL = "https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt"
OTHER_URL = "https://www.nasdaqtrader.com/dynamic/SymDir/otherlisted.txt"
EXCHANGE = {"N": "NYSE", "A": "NYSE American", "P": "NYSE Arca", "Z": "Cboe BZX", "V": "IEX"}
NOT_COMMON = (r"\bwarrants?\b|\brights?\b|\bunits?\b|preferred|depositary shares? representing|"
              r"\bnotes due\b|debentures?|\d%|subordinated")


def _read(text: str) -> pd.DataFrame:
    lines = [ln for ln in text.splitlines() if ln and not ln.startswith("File Creation Time")]
    return pd.read_csv(io.StringIO("\n".join(lines)), sep="|", dtype=str).fillna("")


def parse(nasdaq_txt: str, other_txt: str, exchanges: list[str]) -> pd.DataFrame:
    n = _read(nasdaq_txt)
    n = n[(n["Test Issue"] != "Y") & (n["ETF"] != "Y")]
    a = pd.DataFrame({"ticker": n["Symbol"], "name": n["Security Name"], "exchange": "Nasdaq"})
    o = _read(other_txt)
    o = o[(o["Test Issue"] != "Y") & (o["ETF"] != "Y")]
    b = pd.DataFrame({"ticker": o["ACT Symbol"], "name": o["Security Name"], "exchange": o["Exchange"].map(EXCHANGE)})
    df = pd.concat([a, b], ignore_index=True)
    df = df[df["exchange"].isin(exchanges)]
    df = df[~df["ticker"].str.contains(r"[\$\^=]", regex=True)]
    df = df[~df["name"].str.lower().str.contains(NOT_COMMON, regex=True)]
    df["ticker"] = df["ticker"].str.replace(".", "-", regex=False).str.strip()
    df = df[df["ticker"] != ""]
    df["name"] = (df["name"].str.replace(r"\s+(American Depositary|Common Stock|Ordinary Shares|Class [A-Z] (Common|Ordinary)).*$", "", regex=True)
                  .str.replace(r"\s*-\s*$", "", regex=True).str.strip())
    return df.drop_duplicates("ticker").reset_index(drop=True)


def download(exchanges: list[str]) -> pd.DataFrame:
    import requests

    hdr = {"User-Agent": "Mozilla/5.0 (Future-Stack scan; github.com/21pphua/future-stack-scan)"}
    t1 = requests.get(NASDAQ_URL, headers=hdr, timeout=60)
    t2 = requests.get(OTHER_URL, headers=hdr, timeout=60)
    t1.raise_for_status()
    t2.raise_for_status()
    return parse(t1.text, t2.text, exchanges)

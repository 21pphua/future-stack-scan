"""An empty Yahoo answer must not be cached as if it were data.

yfinance hands back {} from .info when it is rate limited instead of raising. Before this
guard, fetch_one turned that into a full-looking record, refresh stamped it with today's date,
and it looked fresh for refresh_days. On 2026-12-17 that silently removed 896 companies from
the scan, Apple, Microsoft and Nvidia among them.
"""

from __future__ import annotations

import json
from datetime import date

from fsscan import yahoo

GOOD = {"sharesOutstanding": 1_000_000, "quoteType": "EQUITY", "v": yahoo.SCHEMA, "fetched": "2026-12-01"}
BLANK = {k: None for k in ("sharesOutstanding", "impliedSharesOutstanding", "quoteType", "marketCap")}


def test_is_usable_separates_a_blank_from_a_real_record():
    assert yahoo.is_usable(GOOD)
    assert not yahoo.is_usable(BLANK)
    assert not yahoo.is_usable({})
    assert not yahoo.is_usable(None)
    # revenue history is not a substitute: without a share count the scan cannot size the company,
    # and this is the exact shape the 2026-12-17 batch left behind
    assert not yahoo.is_usable({**BLANK, "q": {"rev": [100, 90]}})
    assert yahoo.is_usable({**BLANK, "impliedSharesOutstanding": 5})


def test_a_blank_answer_never_overwrites_a_good_cached_record(tmp_path, monkeypatch):
    path = tmp_path / "f.json"
    path.write_text(json.dumps({"AAPL": GOOD}))
    monkeypatch.setattr(yahoo, "fetch_one", lambda tk: dict(BLANK, v=yahoo.SCHEMA))
    out = yahoo.refresh(path, ["AAPL"], date(2026, 12, 17), 7, 50, pause=0, log=lambda *a: None)
    assert out["AAPL"]["sharesOutstanding"] == 1_000_000      # the good one survived
    assert out["AAPL"]["fetched"] == "2026-12-01"             # and was not restamped as fresh


def test_an_unusable_cached_record_is_retried_even_when_its_date_looks_fresh(tmp_path, monkeypatch):
    path = tmp_path / "f.json"
    # exactly the poisoned shape: blank, but stamped today
    path.write_text(json.dumps({"AAPL": dict(BLANK, v=yahoo.SCHEMA, fetched="2026-12-17")}))
    tried: list[str] = []

    def fake(tk):
        tried.append(tk)
        return dict(GOOD)

    monkeypatch.setattr(yahoo, "fetch_one", fake)
    out = yahoo.refresh(path, ["AAPL"], date(2026, 12, 17), 7, 50, pause=0, log=lambda *a: None)
    assert tried == ["AAPL"]                                  # not treated as fresh
    assert out["AAPL"]["sharesOutstanding"] == 1_000_000       # and repaired


def test_a_fresh_good_record_is_left_alone(tmp_path, monkeypatch):
    path = tmp_path / "f.json"
    path.write_text(json.dumps({"AAPL": dict(GOOD, fetched="2026-12-17")}))
    monkeypatch.setattr(yahoo, "fetch_one", lambda tk: (_ for _ in ()).throw(AssertionError("should not fetch")))
    out = yahoo.refresh(path, ["AAPL"], date(2026, 12, 17), 7, 50, pause=0, log=lambda *a: None)
    assert out["AAPL"]["fetched"] == "2026-12-17"

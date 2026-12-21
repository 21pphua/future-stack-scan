"""Filings module: item translation, scope and the submissions parser.

No network. The fixture is the shape data.sec.gov actually returns:
parallel lists under filings.recent, items as a comma-separated string.
"""

from __future__ import annotations

from fsscan.filings import HARD, ITEMS, label_for, parse_items, recent_filings, scope

SUB = {"filings": {"recent": {
    "form":           ["8-K",        "10-Q",       "8-K",        "4",          "8-K",        "8-K"],
    "filingDate":     ["2026-12-09", "2026-12-09", "2026-11-23", "2026-11-20", "2026-08-01", "2026-11-17"],
    "items":          ["5.02",       "",           "5.02,9.01",  "",           "4.02",       "2.02,9.01"],
    "accessionNumber": ["0001-26-1", "0001-26-2",  "0001-26-3",  "0001-26-4",  "0001-26-5",  "0001-26-6"],
    "primaryDocument": ["a.htm",     "b.htm",      "c.htm",      "d.htm",      "e.htm",      "f.htm"],
}}}


def test_items_translate_and_9_01_is_dropped():
    assert parse_items("5.02,9.01") == ["5.02"]
    assert parse_items("") == []
    assert parse_items(None) == []
    assert label_for("8-K", ["2.02"]) == "Reported results"
    assert label_for("8-K", ["5.02", "7.01"]) == "Officer or director change; Regulation FD announcement"
    assert label_for("10-Q", []) == "Quarterly report filed"
    assert label_for("NT 10-K", []) == "NT 10-K filed"          # unknown form, still readable
    assert label_for("8-K", ["9.99"]) == "Item 9.99"            # unknown item, never silently dropped


def test_hard_items_are_the_six_that_break_a_thesis_alone():
    assert HARD == {"1.03", "2.04", "2.06", "3.01", "4.01", "4.02", "5.01"}
    assert all(i in ITEMS for i in HARD)


def test_recent_filings_filters_by_date_and_form_and_sorts_newest_first():
    rows = recent_filings(SUB, 1045810, "NVDA", "2026-09-18")
    assert [r["report_date"] for r in rows] == ["2026-12-09", "2026-12-09", "2026-11-23", "2026-11-17"]
    assert all(r["ticker"] == "NVDA" and r["cik"] == 1045810 for r in rows)
    forms = {r["report_form"] for r in rows}
    assert "4" not in forms          # insider form: not a company disclosure
    assert "8-K" in forms and "10-Q" in forms
    assert all(r["report_date"] >= "2026-09-18" for r in rows)   # the 4.02 from August is out of window


def test_hard_flag_and_url():
    rows = recent_filings(SUB, 320193, "X", "2020-01-01")
    by_date = {(r["report_date"], r["report_form"], r["items"]): r for r in rows}
    aug = by_date[("2026-08-01", "8-K", "4.02")]
    assert aug["hard"] is True and aug["label"] == "Prior financials not reliable"
    assert aug["url"] == "https://www.sec.gov/Archives/edgar/data/320193/0001265/e.htm"
    assert by_date[("2026-11-17", "8-K", "2.02")]["hard"] is False


def test_missing_parallel_fields_do_not_raise():
    thin = {"filings": {"recent": {"form": ["8-K"], "filingDate": ["2026-12-01"]}}}
    rows = recent_filings(thin, 1, "T", "2026-01-01")
    assert len(rows) == 1 and rows[0]["items"] == "" and rows[0]["url"] == ""
    assert recent_filings({}, 1, "T", "2026-01-01") == []


def test_scope_is_band_or_large_cap_and_never_reads_holdings():
    stocks = [
        {"ticker": "AAA", "in_band": True, "mcap_b": 0.5},
        {"ticker": "BBB", "in_band": False, "mcap_b": 42},
        {"ticker": "CCC", "in_band": False, "mcap_b": 1.2},
        {"ticker": "DDD", "in_band": False, "mcap_b": None},
    ]
    assert scope(stocks, 10) == ["AAA", "BBB"]
    assert scope(stocks, 1) == ["AAA", "BBB", "CCC"]

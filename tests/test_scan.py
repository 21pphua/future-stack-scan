"""Offline tests: synthetic SEC frames and prices, no network."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from fsscan import gates, scan, score, sectors, technicals
from fsscan.prices import weekly_closes
from fsscan.sec import latest_complete_quarter, quarters_back
from fsscan.status import Status

TODAY = date(2026, 12, 9)
CFG = {"radar": {"off_high_band_pct": [20, 50], "fear_start_drop_pct": 20, "stabilized_no_new_low_days": 10,
                 "stabilized_above_sma_days": 20, "fear_low_min_atr": 1.0, "max_one_month_gain_pct": 30,
                 "earnings_blackout_days": 14}}


def prices(path, start="2025-10-01"):
    idx = pd.bdate_range(start, periods=len(path))
    close = pd.Series(path, index=idx, dtype=float)
    return pd.DataFrame({"open": close, "high": close * 1.01, "low": close * 0.99, "close": close,
                         "adj_close": close, "volume": 1e6})


def test_quarter_helpers():
    assert latest_complete_quarter(TODAY) == (2026, 3)
    assert latest_complete_quarter(date(2026, 5, 25)) == (2026, 1)
    assert latest_complete_quarter(date(2026, 5, 10)) == (2025, 4)   # Q1 filings not all in yet
    assert quarters_back(2026, 1, 3) == ["CY2026Q1", "CY2025Q4", "CY2025Q3"]


def test_fear_low_and_stabilization():
    path = list(np.linspace(100, 120, 150)) + list(np.linspace(120, 80, 60)) + list(np.linspace(80, 92, 60))
    f = technicals.price_facts(prices(path), CFG)
    assert f["high_52w"] == pytest.approx(120, rel=1e-3)
    assert f["fear_low"] == pytest.approx(80, rel=1e-3)
    assert f["fear_start"] is not None and f["fear_start"] < f["fear_low_date"]
    assert f["stabilized"] is True
    assert 20 <= f["off_high_pct"] <= 25


def test_no_fear_event_near_high():
    f = technicals.price_facts(prices(list(np.linspace(100, 130, 260))), CFG)
    assert f["fear_low"] is None
    assert gates.fear_low_gate(f, 1.0).status == Status.UNKNOWN


def test_gates_unknown_not_pass():
    c = {"rev_q_yoy": 10, "rev_q_yoy_prev": 8, "om": None, "om_prev": None, "fcf_conversion": None}
    g = gates.fundamentals_gate(c, 2)
    assert g.status == Status.UNKNOWN           # 1 yes, 2 unknown: research could still pass it
    c.update(om=12, om_prev=14, fcf_conversion=0.8, fcf_conversion_prev=0.9)
    assert gates.fundamentals_gate(c, 2).status == Status.UNKNOWN   # guidance could still make it 2
    c.update(rev_q_yoy=5)
    assert gates.fundamentals_gate(c, 2).status == Status.FAIL
    assert gates.survival_gate({"fcf": -5}, 3, 3674).status == Status.FAIL
    assert gates.survival_gate({"fcf": 5, "net_debt": -1}, 3, 3674).status == Status.PASS
    assert gates.survival_gate({"fcf": 5, "net_debt": 10, "nd_ebitda": 4.0}, 3, 3674).status == Status.FAIL
    assert gates.survival_gate({"fcf": 5}, 3, 6282).status == Status.UNKNOWN


def test_timing_chase_and_blackout():
    base = {"stabilized": True, "ret_1m_pct": 5, "next_report_est": "2026-12-15"}
    assert gates.timing_gate(base, CFG, TODAY).status == Status.FAIL          # 6 days out
    assert gates.timing_gate({**base, "next_report_est": "2027-02-10"}, CFG, TODAY).status == Status.PASS
    assert gates.timing_gate({**base, "ret_1m_pct": 35, "next_report_est": "2027-02-10"}, CFG, TODAY).status == Status.FAIL


def test_data_score_bounds():
    rich = {"rev_ttm_growth": 35, "rev_yoy_4q": [36, 34, 33, 35], "gm": 70, "gm_prev": 65, "om": 30, "om_prev": 25,
            "fcf_margin": 30, "net_debt": -5, "share_growth": -2, "off_high_pct": 30, "fcf_yield_pctile": 90,
            "beta": 0.9, "debt": 0}
    total, rows = score.data_score(rich)
    assert total == score.REACHABLE_MAX - 3   # no analyst upside or revisions given
    assert all(v[0] >= 0 for v in rows.values())
    assert score.data_score({})[0] == 0


def test_industry_states():
    rows = pd.DataFrame({
        "ticker": [f"T{i}" for i in range(20)], "industry": ["Semiconductors"] * 10 + ["Retail"] * 10,
        "theme": ["AI & semiconductors"] * 10 + ["Consumer"] * 10,
        "rev_q_yoy": [40] * 10 + [2] * 10, "rev_q_yoy_prev": [30] * 10 + [6] * 10,
        "ret_6m_pct": [50] * 10 + [-10] * 10, "off_high_pct": [10] * 20, "fcf_yield_pct": [1] * 10 + [6] * 10,
        "data_score": [30] * 20, "in_band": [False] * 20, "status": ["Near high"] * 20})
    s = sectors.industry_states(rows).set_index("industry")["state"]
    assert s["Semiconductors"] == "Booming" and s["Retail"] == "Cooling"


def fake_rec(growth, fcf_sign=1, industry="Semiconductors", sector="Technology"):
    rev = [1e9 * (1 + growth) ** (-k) for k in range(8)]          # newest first
    return {"fetched": "2026-12-08", "quoteType": "EQUITY", "sector": sector, "industry": industry, "country": "United States",
            "currency": "USD", "financialCurrency": "USD", "sharesOutstanding": 1e8, "beta": 1.1,
            "totalRevenue": sum(rev[:4]), "totalCash": 2e9, "totalDebt": 1e9, "ebitda": 9e8,
            "targetMeanPrice": 95.0, "numberOfAnalystOpinions": 10, "earningsTimestamp": 1770000000,
            "q": {"dates": [f"2026-0{9 - k}-30" for k in range(8)], "rev": rev, "gp": [r * 0.6 for r in rev],
                  "opinc": [r * (0.25 - 0.01 * k) for k, r in enumerate(rev)], "dil": [1e8] * 8, "interest": [1e6] * 8},
            "a": {"dates": ["2025-12-31", "2024-12-31"], "fcf": [8e8 * fcf_sign, 6e8], "ni": [6e8, 6e8]},
            "eps": {"current": 5.0, "d90": 4.5}}


def test_yahoo_metrics():
    from fsscan import yahoo
    m = yahoo.metrics(fake_rec(0.08))
    assert m["rev_q_yoy"] == pytest.approx(((1.08) ** 4 - 1) * 100, rel=1e-6)
    assert m["om"] > m["om_prev"] and m["fcf_conversion"] > m["fcf_conversion_prev"]
    assert m["eps_rev_90d"] == pytest.approx(11.11, rel=1e-3)
    assert m["net_debt"] < 0 and m["share_growth"] == 0


def test_universe_parse():
    from fsscan.universe import parse
    n = "Symbol|Security Name|Market Category|Test Issue|Financial Status|Round Lot Size|ETF|NextShares\nAAA|Aaa Inc - Common Stock|Q|N|N|100|N|N\nQQQ|Fund|G|N|N|100|Y|N\nAAAW|Aaa Inc - Warrant|G|N|N|100|N|N\nFile Creation Time: x|||||||"
    o = "ACT Symbol|Security Name|Exchange|CQS Symbol|ETF|Round Lot Size|Test Issue|NASDAQ Symbol\nBRK.B|Berkshire Class B Common Stock|N|BRK.B|N|100|N|BRK=B\nUNIT|United Corp Common Stock|N|UNIT|N|100|N|UNIT\nFile Creation Time: x|||||||"
    df = parse(n, o, ["Nasdaq", "NYSE"])
    assert list(df["ticker"]) == ["AAA", "BRK-B", "UNIT"]


def test_full_pipeline_offline(tmp_path, monkeypatch):
    up = list(np.linspace(50, 100, 160)) + list(np.linspace(100, 65, 60)) + list(np.linspace(65, 72, 70))
    fake = {"GRW": prices(up), "SHR": prices(list(np.linspace(40, 30, 290))), "BNK": prices([20] * 290),
            "SPY": prices(list(np.linspace(500, 600, 290)))}
    uni = pd.DataFrame({"ticker": ["GRW", "SHR", "BNK"], "name": ["Grow", "Shrink", "Bank"], "exchange": ["Nasdaq", "NYSE", "NYSE"]})
    recs = {"GRW": fake_rec(0.08), "SHR": fake_rec(-0.03, fcf_sign=-1, industry="Specialty Retail", sector="Consumer Cyclical"),
            "BNK": fake_rec(0.01, industry="Banks - Regional", sector="Financial Services")}
    monkeypatch.setattr(scan.universe, "download", lambda ex: uni)
    monkeypatch.setattr(scan, "download", lambda tickers, log=print: {t: fake[t] for t in tickers if t in fake})
    monkeypatch.setattr(scan, "drop_unfinished_today", lambda d: d)
    monkeypatch.setattr(scan.yahoo, "refresh", lambda path, tickers, *a, **k: {t: recs[t] for t in tickers})
    s = scan.run(out=tmp_path, today=TODAY, log=lambda *a: None)
    import json
    rows = {r["ticker"]: r for r in json.loads((tmp_path / "latest" / "stocks.json").read_text())["rows"]}
    assert "BNK" not in rows                          # bank excluded
    assert rows["GRW"]["in_band"] and rows["GRW"]["rev_q_yoy"] > 30
    assert rows["SHR"]["gate_survival"] == "fail"     # negative FCF
    assert rows["GRW"]["gate_feared_metric"] == "unknown"
    assert rows["GRW"]["upside_pct"] is not None
    assert (tmp_path / "forward" / "picks.csv").exists()
    assert s["counts"]
    ph = json.loads((tmp_path / "latest" / "prices.json").read_text())
    assert len(ph["dates"]) == 53 and set(ph["closes"]) == set(rows)
    assert ph["closes"]["GRW"][-1] == round(rows["GRW"]["price"], 2)      # the line ends on the scan's own price


def test_weekly_closes():
    idx = pd.bdate_range("2026-01-05", periods=30)                         # six full weeks, Monday Jan 5 to Friday Feb 13
    spy = pd.DataFrame({"close": np.arange(100.0, 130.0)}, index=idx)
    new = pd.DataFrame({"close": [5.0, 6.0]}, index=idx[-2:])              # listed in the final week
    out = weekly_closes({"SPY": spy, "NEW": new}, ["SPY", "NEW", "GONE"], weeks=4)
    assert out["dates"] == ["2026-01-23", "2026-01-30", "2026-02-06", "2026-02-13"]
    assert out["closes"]["SPY"] == [114.0, 119.0, 124.0, 129.0]
    assert out["closes"]["NEW"] == [None, None, None, 6.0]
    assert "GONE" not in out["closes"]


def test_forward_extras_backfill_and_groups(tmp_path):
    from fsscan.forward import backfill, evaluate, log_picks
    picks = tmp_path / "forward" / "picks.csv"
    picks.parent.mkdir(parents=True)
    # an old-format log, written before the extra facts existed
    pd.DataFrame({"date": ["2026-01-05"] * 2, "ticker": ["AAA", "BBB"], "status": ["Ready for research"] * 2,
                  "data_score": [30, 31], "price": [10.0, 20.0], "spy_price": [500.0, 500.0]}).to_csv(picks, index=False)
    snap = tmp_path / "history" / "2026-01-05"
    snap.mkdir(parents=True)
    pd.DataFrame({"ticker": ["AAA", "BBB", "CCC", "DDD", "EEE"], "eps_rev_90d": [-5.0, 4.0, 1.0, None, 2.0],
                  "ret_6m_pct": [-40.0, 10.0, 5.0, 20.0, 30.0]}).to_csv(snap / "stocks.csv", index=False)
    assert backfill(picks, tmp_path / "history") == 2
    assert backfill(picks, tmp_path / "history") == 0            # second pass changes nothing
    got = pd.read_csv(picks).set_index("ticker")
    assert got.loc["AAA", "eps_rev_90d"] == -5.0 and str(got.loc["AAA", "rs_weak"]) == "True"
    assert str(got.loc["BBB", "rs_weak"]) == "False"
    # a new scan day appends with the extras already filled
    rows = pd.DataFrame({"ticker": ["FFF", "GGG"], "status": ["Ready for research", "Near high"], "data_score": [33, 20],
                         "price": [5.0, 6.0], "eps_rev_90d": [2.5, -1.0], "ret_6m_pct": [-30.0, 15.0]})
    assert log_picks(picks, rows, 510.0, date(2026, 3, 2)) == 1
    idx = pd.bdate_range("2026-01-01", periods=120)
    def px(a, b):
        v = np.linspace(a, b, len(idx))
        return pd.DataFrame({"close": v, "adj_close": v}, index=idx)
    out = evaluate(picks, {"AAA": px(10, 8), "BBB": px(20, 26), "FFF": px(5, 5)}, px(500, 520), date(2026, 4, 20))
    by = {r["ticker"]: r for r in out["rows"]}
    assert by["AAA"]["estimates"] == "falling" and by["AAA"]["v7_veto"] is True
    assert by["BBB"]["estimates"] == "rising" and by["BBB"]["v7_veto"] is False
    s = {(r["group"], r["horizon"]): r for r in out["summary"]}
    assert s[("All picks", "1m")]["picks"] == 3 and s[("Estimates rising", "1m")]["picks"] == 2
    assert s[("v7 veto: weak 6-month price and falling estimates", "1m")]["picks"] == 1
    assert s[("Estimates falling", "3m")]["avg_vs_spy_pts"] < 0 < s[("Estimates rising", "3m")]["avg_vs_spy_pts"]

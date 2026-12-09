"""Offline tests: synthetic SEC frames and prices, no network."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from fsscan import gates, scan, score, sectors, technicals
from fsscan.sec import Sec, latest_complete_quarter, quarters_back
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
    assert total == score.REACHABLE_MAX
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


class FakeSec(Sec):
    """Serves synthetic frames: company 1 grows fast, company 2 shrinks."""

    def __init__(self):
        super().__init__("test", 0)

    def get(self, url, tries=4):
        self.calls += 1
        if url.endswith("company_tickers_exchange.json"):
            return {"fields": ["cik", "name", "ticker", "exchange"],
                    "data": [[1, "Grow Co", "GRW", "Nasdaq"], [2, "Shrink Co", "SHR", "NYSE"], [3, "Bank", "BNK", "NYSE"]]}
        if "/submissions/" in url:
            cik = int(url.split("CIK")[1][:10])
            sic = {1: 3674, 2: 5311, 3: 6021}[cik]
            return {"sic": str(sic), "sicDescription": "x", "addresses": {"business": {"stateOrCountryDescription": "CA"}},
                    "filings": {"recent": {"form": ["10-Q"], "filingDate": ["2026-11-05"]}}}
        if "/frames/" in url:
            concept, period = url.split("/")[-3], url.split("/")[-1][:-5]
            data = []
            for cik, g in ((1, 0.08), (2, -0.03), (3, 0.01)):
                if period.startswith("CY") and "Q" in period and not period.endswith("I"):
                    yy, qq = int(period[2:6]), int(period[7])
                    k = (2026 - yy) * 4 + (3 - qq)
                    rev = 1e9 * (1 + g) ** (-k)
                    vals = {"Revenues": rev, "GrossProfit": rev * 0.6, "OperatingIncomeLoss": rev * (0.2 + 0.01 * g * 10 * -k / 4),
                            "WeightedAverageNumberOfDilutedSharesOutstanding": 1e8}
                elif period.endswith("I"):
                    vals = {"CashAndCashEquivalentsAtCarryingValue": 2e9, "LongTermDebt": 1e9, "EntityCommonStockSharesOutstanding": 1e8}
                else:
                    vals = {"Revenues": 4e9, "NetCashProvidedByUsedInOperatingActivities": 8e8 if cik != 2 else -1e8,
                            "PaymentsToAcquirePropertyPlantAndEquipment": 1e8, "NetIncomeLoss": 6e8, "OperatingIncomeLoss": 8e8,
                            "DepreciationDepletionAndAmortization": 1e8}
                if concept in vals:
                    data.append({"cik": cik, "val": vals[concept]})
            return {"data": data}
        return None


def test_full_pipeline_offline(tmp_path, monkeypatch):
    up = list(np.linspace(50, 100, 160)) + list(np.linspace(100, 65, 60)) + list(np.linspace(65, 72, 70))
    fake = {"GRW": prices(up), "SHR": prices(list(np.linspace(40, 30, 290))), "BNK": prices([20] * 290),
            "SPY": prices(list(np.linspace(500, 600, 290)))}
    monkeypatch.setattr(scan, "Sec", lambda *a, **k: FakeSec())
    monkeypatch.setattr(scan, "download", lambda tickers, log=print: {t: fake[t] for t in tickers if t in fake})
    monkeypatch.setattr(scan, "drop_unfinished_today", lambda d: d)
    s = scan.run(out=tmp_path, today=TODAY, log=lambda *a: None)
    assert s["quarter"] == "CY2026Q3"
    import json
    rows = {r["ticker"]: r for r in json.loads((tmp_path / "latest" / "stocks.json").read_text())["rows"]}
    assert "BNK" not in rows                          # bank excluded
    assert rows["GRW"]["in_band"] and rows["GRW"]["rev_q_yoy"] > 30
    assert rows["SHR"]["gate_survival"] == "fail"     # negative FCF
    assert rows["GRW"]["gate_feared_metric"] == "unknown"
    assert (tmp_path / "forward" / "picks.csv").exists()

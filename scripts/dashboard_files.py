"""Turn results/latest into the dashboard's data files, each {rows, meta}.

    python scripts/dashboard_files.py [results_dir] [out_dir]

Writes scan_stocks, scan_sectors, scan_funnel, scan_meta, forward_summary,
forward_picks and price_history .json. meta carries this script's code so every number can be traced.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

CODE = Path(__file__).read_text(encoding="utf-8")


def write(out: Path, name: str, rows: list, note: str) -> None:
    payload = {"rows": rows, "meta": [
        {"label": "dashboard_files.py", "value": CODE, "type": "code", "lang": "python"},
        {"label": "Input", "value": note},
    ]}
    (out / f"{name}.json").write_text(json.dumps(payload, separators=(",", ":")))
    print(f"{name}.json: {len(rows)} rows")


def main(results: Path, out: Path) -> None:
    latest = results / "latest"
    out.mkdir(parents=True, exist_ok=True)
    summary = json.loads((latest / "summary.json").read_text())
    src = (f"github.com/21pphua/future-stack-scan results/latest, scan {summary['scan_date']}, "
           f"prices {summary['price_date']}, fundamentals {summary['quarter']}")

    stocks = json.loads((latest / "stocks.json").read_text())["rows"]
    write(out, "scan_stocks", stocks, src + " (stocks.json)")
    write(out, "scan_sectors", json.loads((latest / "sectors.json").read_text())["rows"], src + " (sectors.json)")
    write(out, "scan_funnel", [{"step_no": i + 1, **f} for i, f in enumerate(summary["funnel"])], src + " (summary.json funnel)")

    counts = summary.get("counts", {})
    meta_row = {
        "scan_date": summary["scan_date"], "price_date": summary["price_date"],
        "price_date_newest": summary.get("price_date_newest"), "price_date_oldest": summary.get("price_date_oldest"),
        "price_rows_behind": summary.get("price_rows_behind", 0), "quarter": summary["quarter"],
        "quick_test": summary["quick_test"], "scanned": len(stocks),
        "ready": counts.get("Ready for research", 0), "wait": counts.get("Wait for price", 0),
        "fails": counts.get("Fails data gates", 0), "near_high": counts.get("Near high", 0),
        "too_far": counts.get("Too far down", 0),
        "in_band": sum(1 for r in stocks if r.get("in_band")),
        "spy_price": summary.get("spy_price"), "data_max": summary.get("data_max", 47),
        "data_reachable_max": summary.get("data_reachable_max", 44),
    }
    write(out, "scan_meta", [meta_row], src + " (summary.json)")

    fwd = json.loads((latest / "forward.json").read_text()) if (latest / "forward.json").exists() else {}
    write(out, "forward_summary", fwd.get("summary", []), src + " (forward.json, picks logged from full scans)")
    write(out, "forward_picks", fwd.get("rows", []), src + " (forward.json)")

    if (latest / "filings.json").exists():
        f = json.loads((latest / "filings.json").read_text())
        fs = f.get("summary", {})
        write(out, "scan_filings", f["rows"],
              f"{src} (filings.json: SEC EDGAR, filed on or after {fs.get('since')}, "
              f"{fs.get('in_scope')} companies in scope)")
    else:
        print("scan_filings.json: skipped, no results/latest/filings.json")

    if (latest / "prices.json").exists():
        ph = json.loads((latest / "prices.json").read_text())
        join = lambda xs: ",".join("" if v is None else str(v) for v in xs)
        # One row per stock, its closes as comma-separated text; the first row ("_dates") holds the shared dates.
        rows = [{"ticker": "_dates", "closes": ",".join(ph["dates"])}]
        rows += [{"ticker": t, "closes": join(c)} for t, c in sorted(ph["closes"].items())]
        write(out, "price_history", rows, src + " (prices.json: week-ending closes for 12 months; the last one is the latest close)")


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else root / "results",
         Path(sys.argv[2]) if len(sys.argv) > 2 else root / "dashboard")

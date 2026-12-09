# Future-Stack v7 scanner

A nightly scan of US stocks for the Future-Stack model. It holds market data and the
scanner's rules only: no holdings, trades or account details live here.

## What it does

1. Lists every common stock on Nasdaq and NYSE from Nasdaq Trader's symbol directory.
2. Downloads a year of daily prices (Yahoo Finance) and drops stocks under $3 or
   trading under $2M a day.
3. Reads each company's numbers from Yahoo Finance: quarterly revenue, margins and
   share count, annual cash flow, cash, debt, analyst targets and the EPS estimate
   trend. These are cached and refreshed about weekly, 900 companies a run.
4. Drops companies under $300M in market value, and banks, insurance carriers, REITs,
   SPACs and China/Hong Kong companies.
5. Scores the data half of the v4 rubric (47 points).
6. Checks the v7 gates. Each is pass, fail or unknown, and unknown never counts as pass:
   - fundamentals improving (2 of 4; guidance is always unknown here)
   - survival (positive free cash flow, net debt under 3x EBITDA)
   - timing (stabilized, not up 30% in a month, no report expected within 14 days)
   - fear low (v6.1: lowest close since the proposed fear event; wait within 1x ATR)
7. Labels each stock: Ready for research, Wait for price, Fails data gates, Near high
   (under 20% off its high) or Too far down (over 50%).
8. Groups stocks into Yahoo's industries and labels each one Booming, Growing,
   Cooling, Cheap or Steady.
9. Logs every new "Ready for research" name for a forward test against SPY.

The feared metric and the judgment half (sector, role, moat, management, proof) need
research, so the scanner never says "buy" on its own.

## Output

- `results/latest/stocks.json`, `sectors.json`, `summary.json`, `forward.json`
- `results/history/<date>/stocks.csv`
- `results/forward/picks.csv`
- `results/cache/fundamentals.json` (company numbers, refreshed about weekly)
- `dashboard/*.json` (the same results shaped for the Future-Stack dashboard)

## Running

It runs every weekday after the close. To run it by hand: Actions → Scan the market →
Run workflow. Type a number such as `150` for a quick test on that many of the most traded stocks.

Settings live in `config/scanner.yaml`.

## Limits of free data

Guidance isn't available, so that part of the fundamentals gate is always unknown.
Yahoo's numbers aren't point-in-time and usually cover 5 to 6 quarters. The fear event
is proposed from price; research should replace it with the dated news event.
`fsscan/sec.py` reads the SEC's own data, which is better, but the SEC refuses
GitHub's machines, so the nightly scan doesn't use it.

Educational tool, not financial advice.

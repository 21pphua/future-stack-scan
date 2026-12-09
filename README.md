# Future-Stack v7 scanner

A nightly scan of US stocks for the Future-Stack model. It holds market data and the
scanner's rules only: no holdings, trades or account details live here.

## What it does

1. Lists every stock on Nasdaq and NYSE from the SEC's company list.
2. Reads each company's reported numbers from SEC XBRL frames: revenue for 9 quarters,
   margins, last year's cash flow, cash, debt and share count.
3. Downloads a year of daily prices (Yahoo Finance).
4. Drops stocks under $3, trading under $2M a day, under $300M in market value, and
   banks, insurance carriers, REITs, SPACs and China/Hong Kong companies.
5. Scores the data half of the v4 rubric (47 points; 44 reachable from free data).
6. Checks the v7 gates. Each is pass, fail or unknown, and unknown never counts as pass:
   - fundamentals improving (2 of 4; guidance is always unknown here)
   - survival (positive free cash flow, net debt under 3x EBITDA)
   - timing (stabilized, not up 30% in a month, no report expected within 14 days)
   - fear low (v6.1: lowest close since the proposed fear event; wait within 1x ATR)
7. Labels each stock: Ready for research, Wait for price, Fails data gates, Near high
   (under 20% off its high) or Too far down (over 50%).
8. Groups stocks into industries (SIC codes) and labels each industry Booming, Growing,
   Cooling, Cheap or Steady.
9. Logs every new "Ready for research" name for a forward test against SPY.

The feared metric and the judgment half (sector, role, moat, management, proof) need
research, so the scanner never says "buy" on its own.

## Output

- `results/latest/stocks.json`, `sectors.json`, `summary.json`, `forward.json`
- `results/history/<date>/stocks.csv`
- `results/forward/picks.csv`

## Running

It runs every weekday after the close. To run it by hand: Actions → Scan the market →
Run workflow. Type a number such as `300` for a quick test on the largest companies.

Settings live in `config/scanner.yaml`.

## Limits of free data

Guidance, analyst targets and estimate revisions aren't available. Companies reporting
under IFRS are skipped. SIC industries are coarse. The fear event is proposed from
price; research should replace it with the dated news event.

Educational tool, not financial advice.

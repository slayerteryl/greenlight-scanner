# Greenlight Quant Research Engine

## What this first release does
- Downloads historical daily or hourly data for a basket of regular FX pairs and major cryptocurrencies.
- Tests seven strategy families and a small, explicit parameter grid.
- Uses a chronological 70% development / 30% untouched test split.
- Generates signals from completed bars and enters on the next bar's open.
- Models stop-loss, take-profit, maximum holding period, and configurable round-trip costs.
- Ranks candidates using out-of-sample return, drawdown, and profit factor; win rate is shown but is not the sole selection metric.
- Exports `strategy_leaderboard.csv` and `run_metadata.json`.

## Important limitations
This is a research prototype, not a profit guarantee or a live trading system. Data comes from Yahoo Finance through yfinance, not QuantConnect's institutional dataset feed or your broker's executable bid/ask prices. The default cost assumption is only a placeholder and must be replaced with realistic instrument-specific spreads, commissions, and slippage. Hourly Yahoo history is limited; daily data is the safer initial run. Results can be distorted by survivorship, data errors, parameter search, and changing market regimes. Do not trade real money based on this report.

## Run
1. Install Python 3.10+.
2. In a terminal, run:
   `pip install -r requirements.txt`
3. Run daily five-year research:
   `python research_engine.py --period 5y --interval 1d --cost-bps 5`
4. Open `results/strategy_leaderboard.csv`.

Hourly example:
`python research_engine.py --period 730d --interval 1h --cost-bps 8`

## Assets included
FX: EUR/USD, GBP/USD, USD/JPY, AUD/USD, USD/CAD, USD/CHF, NZD/USD.
Crypto: BTC, ETH, SOL, XRP, BNB, ADA versus USD.

## Next integration step
This prototype is deliberately kept separate from Greenlight's signal scanner. After the data feed, realistic costs, and out-of-sample methodology are verified, the winning candidate can be ported into a QuantConnect LEAN algorithm and then into Greenlight. QuantConnect's official docs describe historical requests and its research environment:
- https://www.quantconnect.com/docs/v2/research-environment/key-concepts/research-engine
- https://www.quantconnect.com/docs/v2/research-environment/datasets/key-concepts
- https://www.quantconnect.com/docs/v2/writing-algorithms/historical-data/getting-started

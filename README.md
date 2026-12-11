REENLIGHT — THREE STRATEGY RELEASE

Included strategies:
1. Bollinger Bands 30 periods / 2 standard deviations + RSI 13 (25/75 extremes), with a narrow-band squeeze avoidance filter.
2. MACD 12/26/9 + EMA200 + 20-bar support/resistance retest confirmation.
3. Combined confirmation: only signals when strategies 1 and 2 agree on the same completed candle.

Instruments: existing 7 FX pairs and 4 crypto pairs (11 total).
Data: Yahoo Finance regular-market data; this is not Pocket Option OTC data.
Backtest: next-candle open to next-candle close, less user-entered estimated costs. This is a simplified one-candle test and does not model broker fills, variable spread, slippage, latency, or payout mechanics.

DEPLOY
1. Download the ZIP and extract it.
2. In GitHub, open slayerteryl/greenlight-scanner, branch main.
3. Replace app.py with this package's app.py.
4. Ensure requirements.txt matches this package.
5. Commit changes to main. Streamlit Community Cloud should redeploy.

No win rate is promised. The 70% target is a test goal, not an achieved result. Verify out-of-sample trade count, win rate, profit factor and drawdown before risking money.

"""
Greenlight Quant Research Engine
Research-only. No live orders. Historical results are not predictions.
"""
from __future__ import annotations
import argparse, itertools, json, math, warnings
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd

try:
    import yfinance as yf
except ImportError:
    yf = None

FX = {
    "EURUSD=X":"EUR/USD", "GBPUSD=X":"GBP/USD", "USDJPY=X":"USD/JPY",
    "AUDUSD=X":"AUD/USD", "USDCAD=X":"USD/CAD", "USDCHF=X":"USD/CHF",
    "NZDUSD=X":"NZD/USD"
}
CRYPTO = {
    "BTC-USD":"BTC/USD", "ETH-USD":"ETH/USD", "SOL-USD":"SOL/USD",
    "XRP-USD":"XRP/USD", "BNB-USD":"BNB/USD", "ADA-USD":"ADA/USD"
}
STRATEGIES = ["ema_trend", "ema_pullback", "donchian_breakout",
              "rsi_reversion", "bollinger_reversion", "macd_momentum",
              "atr_breakout"]

def fetch_data(tickers, period="5y", interval="1d"):
    if yf is None:
        raise RuntimeError("Install requirements.txt first (pip install -r requirements.txt).")
    raw = yf.download(tickers, period=period, interval=interval,
                      auto_adjust=True, group_by="ticker", progress=False,
                      threads=True)
    out = {}
    for ticker in tickers:
        try:
            df = raw[ticker].copy() if isinstance(raw.columns, pd.MultiIndex) else raw.copy()
            df.columns = [str(c).lower().replace(" ", "_") for c in df.columns]
            need = {"open","high","low","close"}
            if not need.issubset(df.columns): 
                continue
            df = df[list(need)].apply(pd.to_numeric, errors="coerce").dropna()
            df = df[~df.index.duplicated(keep="last")].sort_index()
            if len(df) >= 250:
                out[ticker] = df
        except Exception as e:
            print(f"Data skipped for {ticker}: {e}")
    return out

def indicators(df):
    x = df.copy()
    c, h, l = x.close, x.high, x.low
    for n in [10, 20, 30, 50, 100, 200]:
        x[f"ema{n}"] = c.ewm(span=n, adjust=False).mean()
    delta = c.diff()
    gain, loss = delta.clip(lower=0), -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    avg_loss = loss.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    x["rsi"] = 100 - 100/(1+rs)
    mid = c.rolling(20).mean()
    sd = c.rolling(20).std(ddof=0)
    x["bb_mid"], x["bb_up"], x["bb_low"] = mid, mid+2*sd, mid-2*sd
    x["don_hi"] = h.shift(1).rolling(20).max()
    x["don_lo"] = l.shift(1).rolling(20).min()
    prev = c.shift(1)
    tr = pd.concat([(h-l), (h-prev).abs(), (l-prev).abs()], axis=1).max(axis=1)
    x["atr"] = tr.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    x["atr_pct"] = x.atr / c
    x["macd"] = c.ewm(span=12, adjust=False).mean()-c.ewm(span=26, adjust=False).mean()
    x["macd_sig"] = x.macd.ewm(span=9, adjust=False).mean()
    return x

def signal_frame(x, strategy, p):
    c = x.close
    sig = pd.Series(0, index=x.index, dtype=int)
    if strategy == "ema_trend":
        fast, slow = p
        sig[(x[f"ema{fast}"] > x[f"ema{slow}"]) & (c > x.ema200)] = 1
        sig[(x[f"ema{fast}"] < x[f"ema{slow}"]) & (c < x.ema200)] = -1
    elif strategy == "ema_pullback":
        fast, slow, rsi_buy, rsi_sell = p
        long = (c > x.ema200) & (x[f"ema{fast}"] > x[f"ema{slow}"]) & (x.low <= x[f"ema{fast}"]) & (c > x[f"ema{fast}"]) & (x.rsi > rsi_buy)
        short = (c < x.ema200) & (x[f"ema{fast}"] < x[f"ema{slow}"]) & (x.high >= x[f"ema{fast}"]) & (c < x[f"ema{fast}"]) & (x.rsi < rsi_sell)
        sig[long], sig[short] = 1, -1
    elif strategy == "donchian_breakout":
        n, filter_n = p
        hi = x.high.shift(1).rolling(n).max()
        lo = x.low.shift(1).rolling(n).min()
        sig[(c > hi) & (c > x[f"ema{filter_n}"])] = 1
        sig[(c < lo) & (c < x[f"ema{filter_n}"])] = -1
    elif strategy == "rsi_reversion":
        low, high = p
        sig[(x.rsi < low) & (c > x.ema200)] = 1
        sig[(x.rsi > high) & (c < x.ema200)] = -1
    elif strategy == "bollinger_reversion":
        rsi_low, rsi_high = p
        sig[(c < x.bb_low) & (x.rsi < rsi_low)] = 1
        sig[(c > x.bb_up) & (x.rsi > rsi_high)] = -1
    elif strategy == "macd_momentum":
        filt = p[0]
        sig[(x.macd > x.macd_sig) & (c > x[f"ema{filt}"])] = 1
        sig[(x.macd < x.macd_sig) & (c < x[f"ema{filt}"])] = -1
    elif strategy == "atr_breakout":
        n, mult = p
        upper = x.close.shift(1) + mult*x.atr.shift(1)
        lower = x.close.shift(1) - mult*x.atr.shift(1)
        prior_hi = x.high.shift(1).rolling(n).max()
        prior_lo = x.low.shift(1).rolling(n).min()
        sig[(c > prior_hi) & (c > upper)] = 1
        sig[(c < prior_lo) & (c < lower)] = -1
    return sig.fillna(0)

PARAMS = {
 "ema_trend": [(10,50),(20,50),(20,100),(30,100),(50,200)],
 "ema_pullback": [(20,50,50,50),(10,30,52,48),(20,50,55,45)],
 "donchian_breakout": [(20,200),(30,200),(55,200),(20,100)],
 "rsi_reversion": [(25,75),(30,70),(35,65)],
 "bollinger_reversion": [(25,75),(30,70),(35,65)],
 "macd_momentum": [(50,),(100,),(200,)],
 "atr_breakout": [(20,1.0),(20,1.5),(30,1.0),(55,1.5)]
}

@dataclass
class Result:
    strategy: str
    params: tuple
    trades: int
    wins: int
    losses: int
    win_rate: float
    net_return_pct: float
    profit_factor: float
    max_drawdown_pct: float
    test_trades: int
    test_win_rate: float
    test_return_pct: float
    score: float

def backtest(x, sig, start, end, cost_bps=5, hold_bars=10, stop_atr=2.0, take_atr=3.0):
    """Signal at completed bar; entry at next bar open. One position at a time."""
    d = x.loc[(x.index >= start) & (x.index <= end)].copy()
    if len(d) < 5: return []
    signals = sig.reindex(d.index).fillna(0).to_numpy()
    rows = []
    i, n = 0, len(d)
    while i < n-1:
        side = int(signals[i])
        if side == 0 or not np.isfinite(d.atr.iloc[i]) or d.atr.iloc[i] <= 0:
            i += 1; continue
        entry_i = i+1
        entry = float(d.open.iloc[entry_i])
        atr = float(d.atr.iloc[i])
        if not np.isfinite(entry) or entry <= 0:
            i += 1; continue
        stop = entry - side*stop_atr*atr
        take = entry + side*take_atr*atr
        exit_i = min(entry_i+hold_bars-1, n-1)
        exit_price, reason = float(d.close.iloc[exit_i]), "time"
        for j in range(entry_i, exit_i+1):
            hi, lo = float(d.high.iloc[j]), float(d.low.iloc[j])
            # Conservative if both stop and target occur in same bar: stop wins.
            stop_hit = lo <= stop if side == 1 else hi >= stop
            take_hit = hi >= take if side == 1 else lo <= take
            if stop_hit:
                exit_i, exit_price, reason = j, stop, "stop"; break
            if take_hit:
                exit_i, exit_price, reason = j, take, "target"; break
        gross = side*(exit_price-entry)/entry
        net = gross - 2*cost_bps/10000
        rows.append({"entry_time":d.index[entry_i], "exit_time":d.index[exit_i],
                     "side":side, "entry":entry, "exit":exit_price,
                     "net_return":net, "win":net>0, "reason":reason})
        i = exit_i+1
    return rows

def summarize(rows):
    if not rows: return dict(trades=0,wins=0,losses=0,win_rate=0,ret=0,pf=0,dd=0)
    r = np.array([z["net_return"] for z in rows], dtype=float)
    wins, losses = r[r>0], r[r<0]
    equity = np.cumprod(1+r)
    peak = np.maximum.accumulate(np.r_[1.0,equity])[1:]
    dd = np.min(equity/peak-1) if len(equity) else 0
    pf = wins.sum()/abs(losses.sum()) if len(losses) and abs(losses.sum())>0 else (99.0 if len(wins) else 0)
    return dict(trades=len(r),wins=int((r>0).sum()),losses=int((r<0).sum()),
                win_rate=float((r>0).mean()*100),ret=float((equity[-1]-1)*100),
                pf=float(pf),dd=float(dd*100))

def evaluate_asset(ticker, raw, cost_bps, min_train_trades, min_test_trades):
    x = indicators(raw).dropna()
    if len(x) < 300: return []
    split = int(len(x)*0.70)
    train_end, test_start = x.index[split-1], x.index[split]
    out=[]
    for strat, combos in PARAMS.items():
        for params in combos:
            sig = signal_frame(x, strat, params)
            train = backtest(x, sig, x.index[0], train_end, cost_bps)
            test = backtest(x, sig, test_start, x.index[-1], cost_bps)
            a,b=summarize(train),summarize(test)
            if a["trades"] < min_train_trades or b["trades"] < min_test_trades: continue
            # Score emphasizes test profitability and drawdown, not win rate alone.
            score = b["ret"] - 0.50*abs(b["dd"]) + min(b["pf"],3)*2
            out.append(Result(strat,params,a["trades"],a["wins"],a["losses"],a["win_rate"],
                              a["ret"],a["pf"],a["dd"],b["trades"],b["win_rate"],
                              b["ret"],score).__dict__ | {"ticker":ticker,"name":FX.get(ticker,CRYPTO.get(ticker,ticker))})
    return out

def main():
    ap=argparse.ArgumentParser(description="Greenlight historical strategy research")
    ap.add_argument("--period",default="5y")
    ap.add_argument("--interval",default="1d",choices=["1d","1h"])
    ap.add_argument("--cost-bps",type=float,default=5.0,help="Round-trip cost in basis points; adjust per instrument/broker.")
    ap.add_argument("--min-train-trades",type=int,default=30)
    ap.add_argument("--min-test-trades",type=int,default=15)
    ap.add_argument("--output",default="results")
    args=ap.parse_args()
    tickers=list(FX)+list(CRYPTO)
    data=fetch_data(tickers,args.period,args.interval)
    if not data: raise SystemExit("No usable historical data returned. Check internet/data access and interval limits.")
    all_results=[]
    for ticker,df in data.items():
        print(f"Testing {FX.get(ticker,CRYPTO.get(ticker,ticker))}: {len(df)} bars")
        all_results += evaluate_asset(ticker,df,args.cost_bps,args.min_train_trades,args.min_test_trades)
    out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    result=pd.DataFrame(all_results)
    if result.empty:
        print("No candidates passed minimum trade-count requirements. Try a longer period or daily interval.")
        return
    result=result.sort_values(["score","test_return_pct"],ascending=False)
    result.to_csv(out/"strategy_leaderboard.csv",index=False)
    # Full result metadata
    metadata={"data_source":"Yahoo Finance via yfinance (not broker execution prices)",
              "period":args.period,"interval":args.interval,"cost_bps_round_trip":args.cost_bps,
              "split":"chronological 70% train / 30% untouched test",
              "strategies":STRATEGIES,
              "warning":"Exploratory research. Multiple testing, data quality, spreads, slippage and regime changes can invalidate apparent edges."}
    (out/"run_metadata.json").write_text(json.dumps(metadata,indent=2))
    print("\nTOP OUT-OF-SAMPLE CANDIDATES")
    print(result[["name","strategy","params","test_trades","test_win_rate","test_return_pct","profit_factor","max_drawdown_pct","score"]].head(20).to_string(index=False))
    print(f"\nSaved: {out/'strategy_leaderboard.csv'}")

if __name__=="__main__":
    main()

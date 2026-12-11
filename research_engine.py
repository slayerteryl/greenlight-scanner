"""
Greenlight Quant Research Engine v2
Research only. No live orders. Backtests are estimates, not predictions.
"""
from __future__ import annotations
import argparse, json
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
STRATEGIES = [
    "ema_trend", "ema_pullback", "donchian_breakout",
    "rsi_reversion", "bollinger_reversion", "macd_momentum",
    "atr_channel_breakout"
]
PARAMS = {
    "ema_trend": [(10,50),(20,50),(20,100),(30,100),(50,200)],
    "ema_pullback": [(20,50,50,50),(10,30,52,48),(20,50,55,45)],
    "donchian_breakout": [(20,200),(30,200),(55,200),(20,100)],
    "rsi_reversion": [(25,75),(30,70),(35,65)],
    "bollinger_reversion": [(25,75),(30,70),(35,65)],
    "macd_momentum": [(50,),(100,),(200,)],
    "atr_channel_breakout": [(20,1.0),(20,1.5),(30,1.0),(55,1.5)]
}

def fetch_data(tickers, period="5y", interval="1d"):
    if yf is None:
        raise RuntimeError("Missing yfinance. Install packages from requirements.txt.")
    raw = yf.download(
        tickers, period=period, interval=interval, auto_adjust=True,
        group_by="ticker", progress=False, threads=True
    )
    out = {}
    for ticker in tickers:
        try:
            frame = raw[ticker].copy() if isinstance(raw.columns, pd.MultiIndex) else raw.copy()
            frame.columns = [str(c).lower().replace(" ", "_") for c in frame.columns]
            if not {"open","high","low","close"}.issubset(frame.columns):
                continue
            frame = frame[["open","high","low","close"]].apply(pd.to_numeric, errors="coerce")
            frame = frame.replace([np.inf,-np.inf],np.nan).dropna()
            frame = frame[~frame.index.duplicated(keep="last")].sort_index()
            if len(frame) >= 300:
                out[ticker] = frame
        except Exception as exc:
            print(f"Skipping {ticker}: {exc}")
    return out

def indicators(df):
    x = df.copy()
    c, h, l = x.close, x.high, x.low
    for n in [10,20,30,50,100,200]:
        x[f"ema{n}"] = c.ewm(span=n, adjust=False, min_periods=n).mean()
    delta = c.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    ag = gain.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    al = loss.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    rs = ag / al.replace(0,np.nan)
    x["rsi"] = 100 - 100/(1+rs)
    mid = c.rolling(20,min_periods=20).mean()
    sd = c.rolling(20,min_periods=20).std(ddof=0)
    x["bb_mid"],x["bb_up"],x["bb_low"] = mid,mid+2*sd,mid-2*sd
    prev = c.shift(1)
    tr = pd.concat([(h-l),(h-prev).abs(),(l-prev).abs()],axis=1).max(axis=1)
    x["atr"] = tr.ewm(alpha=1/14,adjust=False,min_periods=14).mean()
    x["macd"] = c.ewm(span=12,adjust=False,min_periods=26).mean()-c.ewm(span=26,adjust=False,min_periods=26).mean()
    x["macd_sig"] = x.macd.ewm(span=9,adjust=False,min_periods=9).mean()
    return x

def signal_frame(x, strategy, p):
    c=x.close
    s=pd.Series(0,index=x.index,dtype=int)
    if strategy=="ema_trend":
        fast,slow=p
        s[(x[f"ema{fast}"]>x[f"ema{slow}"])&(c>x.ema200)]=1
        s[(x[f"ema{fast}"]<x[f"ema{slow}"])&(c<x.ema200)]=-1
    elif strategy=="ema_pullback":
        fast,slow,rb,rs=p
        long=(c>x.ema200)&(x[f"ema{fast}"]>x[f"ema{slow}"])&(x.low<=x[f"ema{fast}"])&(c>x[f"ema{fast}"])&(x.rsi>rb)
        short=(c<x.ema200)&(x[f"ema{fast}"]<x[f"ema{slow}"])&(x.high>=x[f"ema{fast}"])&(c<x[f"ema{fast}"])&(x.rsi<rs)
        s[long],s[short]=1,-1
    elif strategy=="donchian_breakout":
        n,filt=p
        hi=x.high.shift(1).rolling(n,min_periods=n).max()
        lo=x.low.shift(1).rolling(n,min_periods=n).min()
        s[(c>hi)&(c>x[f"ema{filt}"])]=1
        s[(c<lo)&(c<x[f"ema{filt}"])]=-1
    elif strategy=="rsi_reversion":
        low,high=p
        s[(x.rsi<low)&(c>x.ema200)]=1
        s[(x.rsi>high)&(c<x.ema200)]=-1
    elif strategy=="bollinger_reversion":
        low,high=p
        s[(c<x.bb_low)&(x.rsi<low)]=1
        s[(c>x.bb_up)&(x.rsi>high)]=-1
    elif strategy=="macd_momentum":
        filt=p[0]
        s[(x.macd>x.macd_sig)&(c>x[f"ema{filt}"])]=1
        s[(x.macd<x.macd_sig)&(c<x[f"ema{filt}"])]=-1
    elif strategy=="atr_channel_breakout":
        n,mult=p
        hi=x.high.shift(1).rolling(n,min_periods=n).max()
        lo=x.low.shift(1).rolling(n,min_periods=n).min()
        atr=x.atr.shift(1)
        # Require a close outside the prior channel and a minimum ATR-scaled move.
        s[(c>hi)&((c-hi.shift(1))>=mult*atr*0.05)]=1
        s[(c<lo)&((lo.shift(1)-c)>=mult*atr*0.05)]=-1
    return s.fillna(0).astype(int)

def backtest(x, signals, start, end, cost_bps=5.0, hold_bars=10,
             stop_atr=2.0, take_atr=3.0, risk_pct=1.0):
    """
    Completed-bar signal -> next-bar open entry.
    Risk-based equity accounting: each trade risks risk_pct of current equity
    at the initial ATR stop. Costs are charged on notional and converted to R.
    If stop and target both trade in one OHLC bar, assume stop first.
    Gap-through stops fill at the worse opening price.
    """
    d=x.loc[(x.index>=start)&(x.index<=end)].copy()
    if len(d)<5: return []
    sig=signals.reindex(d.index).fillna(0).to_numpy()
    rows=[]
    i,n=0,len(d)
    while i<n-1:
        side=int(sig[i])
        atr=float(d.atr.iloc[i]) if pd.notna(d.atr.iloc[i]) else np.nan
        if side==0 or not np.isfinite(atr) or atr<=0:
            i+=1; continue
        ei=i+1
        entry=float(d.open.iloc[ei])
        if not np.isfinite(entry) or entry<=0:
            i+=1; continue
        stop_dist=stop_atr*atr
        if stop_dist<=0:
            i+=1; continue
        stop=entry-side*stop_dist
        target=entry+side*take_atr*atr
        last=min(ei+hold_bars-1,n-1)
        exit_i=last
        exit_price=float(d.close.iloc[last])
        reason="time"
        for j in range(ei,last+1):
            op=float(d.open.iloc[j]); hi=float(d.high.iloc[j]); lo=float(d.low.iloc[j])
            stop_hit=(lo<=stop) if side==1 else (hi>=stop)
            target_hit=(hi>=target) if side==1 else (lo<=target)
            if stop_hit:
                # Gap-through stop is filled at open if the open is worse than stop.
                if side==1 and op<stop: exit_price=op
                elif side==-1 and op>stop: exit_price=op
                else: exit_price=stop
                exit_i=j; reason="stop"; break
            if target_hit:
                exit_price=target; exit_i=j; reason="target"; break
        gross_r=side*(exit_price-entry)/stop_dist
        cost_r=(2.0*cost_bps/10000.0*entry)/stop_dist
        net_r=gross_r-cost_r
        rows.append({
            "entry_time":d.index[ei],"exit_time":d.index[exit_i],"side":side,
            "entry":entry,"exit":exit_price,"gross_r":gross_r,"cost_r":cost_r,
            "net_r":net_r,"reason":reason
        })
        i=exit_i+1
    return rows

def summarize(rows,risk_pct=1.0):
    if not rows:
        return {"trades":0,"wins":0,"losses":0,"ties":0,"win_rate_pct":np.nan,
                "return_pct":0.0,"profit_factor":np.nan,"max_drawdown_pct":0.0,
                "avg_r":np.nan,"expectancy_r":np.nan}
    r=np.array([z["net_r"] for z in rows],dtype=float)
    wins=r[r>0]; losses=r[r<0]
    eq=np.cumprod(1+(risk_pct/100.0)*r)
    peaks=np.maximum.accumulate(np.r_[1.0,eq])[1:]
    dd=(eq/peaks)-1.0
    pf=float(wins.sum()/abs(losses.sum())) if len(losses) and abs(losses.sum())>1e-12 else (float("inf") if len(wins) else np.nan)
    return {
        "trades":len(r),"wins":int((r>0).sum()),"losses":int((r<0).sum()),
        "ties":int((r==0).sum()),
        "win_rate_pct":float((r>0).sum()/len(r)*100),
        "return_pct":float((eq[-1]-1)*100),
        "profit_factor":pf,"max_drawdown_pct":float(dd.min()*100),
        "avg_r":float(np.mean(r)),"expectancy_r":float(np.mean(r))
    }

def _segment_rows(x,sig,lo,hi,cost_bps,risk_pct):
    return backtest(x,sig,lo,hi,cost_bps=cost_bps,risk_pct=risk_pct)

def evaluate_asset(ticker, raw, cost_bps=5.0, min_train_trades=30,
                   min_validation_trades=15, min_holdout_trades=15,
                   risk_pct=1.0):
    x=indicators(raw)
    # Preserve warm-up rows for indicator calculations; only require key indicators at signal time.
    x=x.replace([np.inf,-np.inf],np.nan)
    x=x.dropna(subset=["open","high","low","close","atr","ema200","rsi","bb_up","bb_low","macd_sig"])
    if len(x)<450: return []
    n=len(x)
    a=int(n*0.50); b=int(n*0.75)
    if a<200 or b-a<75 or n-b<75: return []
    # Strict chronological partitions: final 25% is never used for ranking.
    train_start,train_end=x.index[0],x.index[a-1]
    val_start,val_end=x.index[a],x.index[b-1]
    hold_start,hold_end=x.index[b],x.index[-1]
    results=[]
    for strategy,combos in PARAMS.items():
        for params in combos:
            sig=signal_frame(x,strategy,params)
            tr=_segment_rows(x,sig,train_start,train_end,cost_bps,risk_pct)
            va=_segment_rows(x,sig,val_start,val_end,cost_bps,risk_pct)
            ho=_segment_rows(x,sig,hold_start,hold_end,cost_bps,risk_pct)
            mt,mv,mh=(summarize(z,risk_pct) for z in (tr,va,ho))
            if mt["trades"]<min_train_trades or mv["trades"]<min_validation_trades or mh["trades"]<min_holdout_trades:
                continue
            # Rank on validation only. Holdout metrics are reported, never used in score.
            pf=mv["profit_factor"]
            pf_component=min(pf,3.0) if np.isfinite(pf) else 3.0
            score=mv["return_pct"] - 0.5*abs(mv["max_drawdown_pct"]) + 2*pf_component + 0.25*mv["expectancy_r"]
            row={"ticker":ticker,"name":FX.get(ticker,CRYPTO.get(ticker,ticker)),
                 "strategy":strategy,"params":str(params),"validation_score":score}
            for prefix,m in [("train",mt),("validation",mv),("holdout",mh)]:
                for k,v in m.items(): row[f"{prefix}_{k}"]=v
            results.append(row)
    return results

def run_research(period="5y",interval="1d",cost_bps=5.0,risk_pct=1.0,
                 min_train_trades=30,min_validation_trades=15,min_holdout_trades=15,
                 tickers=None,progress_callback=None):
    tickers=tickers or list(FX)+list(CRYPTO)
    data=fetch_data(tickers,period,interval)
    if not data: raise RuntimeError("No usable historical data downloaded. Try daily candles or check data access.")
    rows=[]
    for i,(ticker,frame) in enumerate(data.items()):
        if progress_callback: progress_callback(i+1,len(data),ticker,len(frame))
        rows.extend(evaluate_asset(ticker,frame,cost_bps,min_train_trades,
                                   min_validation_trades,min_holdout_trades,risk_pct))
    if not rows:
        return pd.DataFrame(),data
    result=pd.DataFrame(rows).sort_values(["validation_score","validation_return_pct"],ascending=False).reset_index(drop=True)
    return result,data

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--period",default="5y")
    ap.add_argument("--interval",default="1d",choices=["1d","1h"])
    ap.add_argument("--cost-bps",type=float,default=5.0)
    ap.add_argument("--risk-pct",type=float,default=1.0)
    ap.add_argument("--output",default="results")
    args=ap.parse_args()
    results,data=run_research(args.period,args.interval,args.cost_bps,args.risk_pct)
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    if results.empty:
        print("No candidates met the minimum trade counts in all three periods.")
        return
    results.to_csv(out/"strategy_leaderboard_v2.csv",index=False)
    metadata={
        "data_source":"Yahoo Finance via yfinance; not broker executable bid/ask data",
        "period":args.period,"interval":args.interval,"round_trip_cost_bps":args.cost_bps,
        "risk_per_trade_pct":args.risk_pct,
        "chronological_splits":"50% development / 25% validation / 25% final holdout",
        "ranking":"validation period only; final holdout metrics do not affect ranking",
        "execution":"signal on completed candle; entry next candle open; stop-first if both stop and target touched; gap-through stop fills at open",
        "warning":"Exploratory. Multiple testing and market regime changes can invalidate apparent edges. Validate with broker-specific data and walk-forward testing."
    }
    (out/"run_metadata_v2.json").write_text(json.dumps(metadata,indent=2))
    cols=["name","strategy","params","validation_trades","validation_win_rate_pct",
          "validation_return_pct","validation_profit_factor","validation_max_drawdown_pct",
          "holdout_trades","holdout_win_rate_pct","holdout_return_pct",
          "holdout_profit_factor","holdout_max_drawdown_pct","validation_score"]
    print(results[cols].head(25).to_string(index=False))
    print(f"Saved leaderboard to {out/'strategy_leaderboard_v2.csv'}")

if __name__=="__main__":
    main()

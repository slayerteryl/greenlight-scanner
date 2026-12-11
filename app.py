import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timezone

st.set_page_config(page_title="Greenlight Scanner", page_icon="🟢", layout="wide")

FX = {
    "EUR/USD": "EURUSD=X", "GBP/USD": "GBPUSD=X", "USD/JPY": "JPY=X",
    "AUD/USD": "AUDUSD=X", "USD/CAD": "CAD=X", "USD/CHF": "CHF=X",
    "NZD/USD": "NZDUSD=X",
}
CRYPTO = {
    "BTC/USD": "BTC-USD", "ETH/USD": "ETH-USD",
    "SOL/USD": "SOL-USD", "XRP/USD": "XRP-USD",
}
ALL_SYMBOLS = {**FX, **CRYPTO}

STRATEGIES = [
    "MACD 12/26/9 + 200 EMA",
    "Chris Kmer market structure (OHLCV proxy)",
    "JJ Simon fair-price / structure (adapted)",
    "Price action: break-and-retest",
]

st.title("🟢 Greenlight — 11-Instrument / 4-Strategy Scanner")
st.caption("Four strategies scan all 11 instruments together. Regular-market Yahoo data only; research/backtesting only; no orders are placed.")

with st.sidebar:
    st.header("Scan settings")
    interval_label = st.selectbox("Candle timeframe", ["1 minute", "5 minutes", "15 minutes", "1 hour", "1 day"], index=1)
    interval_map = {"1 minute": "1m", "5 minutes": "5m", "15 minutes": "15m", "1 hour": "60m", "1 day": "1d"}
    interval = interval_map[interval_label]
    if interval == "1m":
        period_options = ["7 days"]
    elif interval in ("5m", "15m"):
        period_options = ["60 days"]
    elif interval == "60m":
        period_options = ["60 days", "1 year", "2 years"]
    else:
        period_options = ["1 year", "2 years", "5 years", "10 years"]
    period_label = st.selectbox("Historical data window", period_options, index=len(period_options) - 1)
    period_map = {"7 days": "7d", "60 days": "60d", "1 year": "1y", "2 years": "2y", "5 years": "5y", "10 years": "10y"}
    period = period_map[period_label]
    cost_bps = st.number_input("Estimated round-trip trading cost (basis points)", min_value=0.0, max_value=100.0, value=3.0, step=0.5)
    run_scan = st.button("RUN FULL 11 × 4 SCAN", type="primary", use_container_width=True)
    st.caption("Typical Yahoo Finance history limits: 1m about 7 days, 5m/15m about 60 days, hourly up to about 2 years, daily up to 10 years.")

def flatten_yahoo(raw, tickers):
    result = {}
    if raw is None or raw.empty:
        return result
    if isinstance(raw.columns, pd.MultiIndex):
        lvl0 = set(map(str, raw.columns.get_level_values(0)))
        ohlc = {"Open", "High", "Low", "Close", "Adj Close", "Volume"}
        if lvl0 & ohlc:
            for ticker in tickers:
                cols = [c for c in raw.columns if str(c[1]) == ticker]
                if cols:
                    frame = raw.loc[:, cols].copy()
                    frame.columns = [str(c[0]) for c in cols]
                    result[ticker] = frame
        else:
            for ticker in tickers:
                cols = [c for c in raw.columns if str(c[0]) == ticker]
                if cols:
                    frame = raw.loc[:, cols].copy()
                    frame.columns = [str(c[1]) for c in cols]
                    result[ticker] = frame
    else:
        result[tickers[0]] = raw.copy()
    for ticker, frame in list(result.items()):
        frame = frame.rename(columns=lambda x: str(x).title())
        needed = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in frame.columns]
        if "Close" not in needed or "Open" not in needed:
            result.pop(ticker, None)
            continue
        frame = frame[needed].copy()
        for col in needed:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
        if "High" not in frame: frame["High"] = frame["Close"]
        if "Low" not in frame: frame["Low"] = frame["Close"]
        if "Volume" not in frame: frame["Volume"] = 0.0
        frame = frame.dropna(subset=["Open", "High", "Low", "Close"])
        frame = frame[~frame.index.duplicated(keep="last")].sort_index()
        result[ticker] = frame
    return result

def approximate_volume_profile(frame, lookback=50, bins=24, value_fraction=0.70):
    """
    Approximate a rolling volume profile by assigning each candle's volume
    to its typical price (H+L+C)/3. OHLCV cannot reproduce true bid/ask
    volume-at-price or order-flow delta.
    """
    n = len(frame)
    poc = np.full(n, np.nan)
    val = np.full(n, np.nan)
    vah = np.full(n, np.nan)
    typical = ((frame["High"] + frame["Low"] + frame["Close"]) / 3).to_numpy(float)
    volume = frame["Volume"].fillna(0).to_numpy(float)

    for i in range(lookback - 1, n):
        lo = i - lookback + 1
        prices = typical[lo:i+1]
        vols = volume[lo:i+1]
        valid = np.isfinite(prices) & np.isfinite(vols) & (vols >= 0)
        prices, vols = prices[valid], vols[valid]
        if len(prices) < max(10, lookback // 2):
            continue
        pmin, pmax = float(np.min(prices)), float(np.max(prices))
        if pmax <= pmin:
            poc[i] = val[i] = vah[i] = pmin
            continue
        hist, edges = np.histogram(prices, bins=bins, range=(pmin, pmax), weights=vols)
        if not np.isfinite(hist).all() or hist.sum() <= 0:
            # Volume unavailable (common with some FX feeds): use a price-only
            # distribution and explicitly label it as a fallback proxy.
            hist, _ = np.histogram(prices, bins=bins, range=(pmin, pmax))
        if hist.sum() <= 0:
            continue
        center = (edges[:-1] + edges[1:]) / 2
        p = int(np.argmax(hist))
        included = {p}
        total = hist[p]
        left, right = p - 1, p + 1
        target = hist.sum() * value_fraction
        while total < target and (left >= 0 or right < bins):
            lv = hist[left] if left >= 0 else -1
            rv = hist[right] if right < bins else -1
            if rv > lv:
                included.add(right); total += hist[right]; right += 1
            elif left >= 0:
                included.add(left); total += hist[left]; left -= 1
            else:
                break
        idx = sorted(included)
        poc[i] = center[p]
        val[i] = edges[idx[0]]
        vah[i] = edges[idx[-1] + 1]
    return pd.DataFrame({"VP_POC": poc, "VP_VAL": val, "VP_VAH": vah}, index=frame.index)

def add_indicators(frame):
    d = frame.copy()
    c = d["Close"]
    d["EMA200"] = c.ewm(span=200, adjust=False).mean()
    m = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    d["MACD"] = m
    d["MACD_SIGNAL"] = m.ewm(span=9, adjust=False).mean()
    d["VOL_MED20"] = d["Volume"].rolling(20).median()
    d["VOL_RATIO"] = d["Volume"] / d["VOL_MED20"].replace(0, np.nan)
    d["RANGE"] = (d["High"] - d["Low"]).replace(0, np.nan)
    d["ATR14"] = d["RANGE"].rolling(14).mean()
    d["SWING_HIGH"] = d["High"].shift(1).rolling(5).max()
    d["SWING_LOW"] = d["Low"].shift(1).rolling(5).min()
    d["LOWER_WICK"] = (np.minimum(d["Open"], d["Close"]) - d["Low"]) / d["RANGE"]
    d["UPPER_WICK"] = (d["High"] - np.maximum(d["Open"], d["Close"])) / d["RANGE"]
    d = d.join(approximate_volume_profile(d))
    # Higher-timeframe context: hourly structure for intraday charts;
    # weekly structure for daily charts. This is a price-only proxy, not GEX.
    rule = None
    if isinstance(d.index, pd.DatetimeIndex) and len(d.index) > 2:
        median_step = pd.Series(d.index).diff().median()
        rule = "1W" if pd.notna(median_step) and median_step >= pd.Timedelta(hours=20) else "1h"
    if rule:
        try:
            htf = d[["Open", "High", "Low", "Close", "Volume"]].resample(rule).agg(
                {"Open":"first", "High":"max", "Low":"min", "Close":"last", "Volume":"sum"}
            ).dropna(subset=["Close"])
            htf["HTF_EMA20"] = htf["Close"].ewm(span=20, adjust=False).mean()
            htf["HTF_EMA50"] = htf["Close"].ewm(span=50, adjust=False).mean()
            # Require higher-timeframe alignment and rising/falling structure.
            htf["STRUCTURE"] = np.select(
                [(htf["HTF_EMA20"] > htf["HTF_EMA50"]) & (htf["Close"] > htf["HTF_EMA20"]),
                 (htf["HTF_EMA20"] < htf["HTF_EMA50"]) & (htf["Close"] < htf["HTF_EMA20"])],
                [1, -1], default=0
            )
            d["HTF_STRUCTURE"] = htf["STRUCTURE"].reindex(d.index, method="ffill")
        except Exception:
            d["HTF_STRUCTURE"] = 0
    else:
        d["HTF_STRUCTURE"] = 0
    d["HTF_STRUCTURE"] = d["HTF_STRUCTURE"].fillna(0)
    return d

def macd_200_signals(d):
    m, s = d["MACD"], d["MACD_SIGNAL"]
    cross_up = (m.shift(1) <= s.shift(1)) & (m > s)
    cross_down = (m.shift(1) >= s.shift(1)) & (m < s)
    # The requested rule: CALL cross with both lines below zero and price > EMA200;
    # PUT cross with both lines above zero and price < EMA200.
    call = cross_up & (m < 0) & (s < 0) & (d["Close"] > d["EMA200"])
    put = cross_down & (m > 0) & (s > 0) & (d["Close"] < d["EMA200"])
    return pd.Series(np.select([call, put], [1, -1], default=0), index=d.index, dtype=int)

def kmer_market_structure_signals(d):
    """
    Mechanical OHLCV approximation of the transcript's environment/location/
    confirmation process. It does NOT have options GEX, bid/ask delta,
    footprint candles, order book, or true volume-at-price data.
    """
    out = np.zeros(len(d), dtype=int)
    stop = np.full(len(d), np.nan)
    target = np.full(len(d), np.nan)

    o = d["Open"].to_numpy(float)
    h = d["High"].to_numpy(float)
    l = d["Low"].to_numpy(float)
    c = d["Close"].to_numpy(float)
    structure = d["HTF_STRUCTURE"].to_numpy(float)
    val = d["VP_VAL"].to_numpy(float)
    vah = d["VP_VAH"].to_numpy(float)
    vol_ratio = d["VOL_RATIO"].to_numpy(float)
    lower_wick = d["LOWER_WICK"].to_numpy(float)
    upper_wick = d["UPPER_WICK"].to_numpy(float)

    # Pattern uses three completed candles:
    # (1) aggressive move into discount/premium with wick + elevated volume,
    # (2) first reversal candle, (3) retest fails to extend and closes back
    # with the reversal. This is a candle/volume proxy for absorption + shift.
    for i in range(2, len(d)):
        j = i - 2
        vol_ok = (not np.isfinite(vol_ratio[j])) or vol_ratio[j] >= 1.20
        # Bullish idea: higher-timeframe value-up, test below value area,
        # bearish effort with a lower wick, then bullish shift and failed retest.
        bull_absorb = (
            structure[j] == 1 and np.isfinite(val[j]) and c[j] < val[j]
            and c[j] < o[j] and lower_wick[j] >= 0.30 and vol_ok
        )
        bull_shift = c[i-1] > o[i-1] and c[i-1] > (o[j] + c[j]) / 2
        bull_retest_fail = (
            l[i] > l[j] and l[i] <= max(c[i-1], o[i-1])
            and c[i] > o[i] and c[i] > c[i-1]
        )
        if bull_absorb and bull_shift and bull_retest_fail:
            out[i] = 1
            stop[i] = min(l[j], l[i-1], l[i])
            risk = max(o[i] - stop[i], 0)
            if risk > 0:
                target[i] = o[i] + 1.5 * risk

        # Bearish mirror: value-down, premium test, buying effort rejected,
        # then bearish dominance shift and failed retest.
        bear_absorb = (
            structure[j] == -1 and np.isfinite(vah[j]) and c[j] > vah[j]
            and c[j] > o[j] and upper_wick[j] >= 0.30 and vol_ok
        )
        bear_shift = c[i-1] < o[i-1] and c[i-1] < (o[j] + c[j]) / 2
        bear_retest_fail = (
            h[i] < h[j] and h[i] >= min(c[i-1], o[i-1])
            and c[i] < o[i] and c[i] < c[i-1]
        )
        if bear_absorb and bear_shift and bear_retest_fail:
            out[i] = -1
            stop[i] = max(h[j], h[i-1], h[i])
            risk = max(stop[i] - o[i], 0)
            if risk > 0:
                target[i] = o[i] - 1.5 * risk

    result = pd.Series(out, index=d.index, dtype=int)
    return result, pd.Series(stop, index=d.index), pd.Series(target, index=d.index)

def jj_simon_signals(d):
    """Adapted fair-price strategy. Session open is 09:30 New York; intraday only.
    The source is NQ futures-specific. This price/ATR adaptation is not an exact NQ clone.
    """
    out = pd.Series(0, index=d.index, dtype=int)
    if not isinstance(d.index, pd.DatetimeIndex) or len(d) < 30:
        return out
    try:
        idx = d.index
        if idx.tz is None:
            local = idx.tz_localize("UTC").tz_convert("America/New_York")
        else:
            local = idx.tz_convert("America/New_York")
        if pd.Series(local.hour).max() >= 24:
            return out
        x = d.copy()
        x["_local_date"] = local.date
        x["_local_minute"] = local.hour * 60 + local.minute
        # The session opening print is the first available bar at/after 09:30 ET.
        for day, positions in x.groupby("_local_date", sort=False).groups.items():
            pos = d.index.get_indexer(list(positions))
            day_rows = x.loc[positions]
            opening = day_rows[day_rows["_local_minute"] >= 570]
            if opening.empty:
                continue
            open_idx = opening.index[0]
            fair = float(d.loc[open_idx, "Open"])
            open_pos = d.index.get_loc(open_idx)
            for i in range(open_pos + 2, min(len(d), open_pos + 20)):
                if i >= len(d): break
                local_min = int(x["_local_minute"].iloc[i])
                if local_min > 660: break  # first 90 minutes only
                atr = float(d["ATR14"].iloc[i]) if pd.notna(d["ATR14"].iloc[i]) else np.nan
                if not np.isfinite(atr) or atr <= 0: continue
                # Reversion toward session fair price after a meaningful displacement,
                # confirmed by a completed close through the prior 3-bar structure.
                prior_high = float(d["High"].iloc[i-3:i].max())
                prior_low = float(d["Low"].iloc[i-3:i].min())
                close = float(d["Close"].iloc[i])
                prev_close = float(d["Close"].iloc[i-1])
                if close < fair - 0.75*atr and close > prior_high and close > prev_close:
                    out.iloc[i] = 1
                elif close > fair + 0.75*atr and close < prior_low and close < prev_close:
                    out.iloc[i] = -1
                # Opening-direction continuation after a close beyond recent structure.
                elif i == open_pos + 2:
                    opening_bar_dir = 1 if d["Close"].iloc[open_pos] > d["Open"].iloc[open_pos] else -1
                    if opening_bar_dir == 1 and close > prior_high and close > fair:
                        out.iloc[i] = 1
                    elif opening_bar_dir == -1 and close < prior_low and close < fair:
                        out.iloc[i] = -1
    except Exception:
        return pd.Series(0, index=d.index, dtype=int)
    return out

def price_action_signals(d):
    """Five-bar swing break, pullback/retest, then confirming close; no indicator dependency."""
    out = np.zeros(len(d), dtype=int)
    c, o = d["Close"].to_numpy(float), d["Open"].to_numpy(float)
    h, l = d["High"].to_numpy(float), d["Low"].to_numpy(float)
    sh, sl = d["SWING_HIGH"].to_numpy(float), d["SWING_LOW"].to_numpy(float)
    ema = d["EMA200"].to_numpy(float)
    for i in range(7, len(d)):
        level_hi, level_lo = sh[i-2], sl[i-2]
        if not np.isfinite(level_hi) or not np.isfinite(level_lo): continue
        # Breakout happened on the previous candle; current candle retests level
        # and closes back in breakout direction.
        bull_break = c[i-2] > level_hi
        bear_break = c[i-2] < level_lo
        if bull_break and l[i] <= level_hi and c[i] > level_hi and c[i] > o[i] and c[i] > ema[i]:
            out[i] = 1
        elif bear_break and h[i] >= level_lo and c[i] < level_lo and c[i] < o[i] and c[i] < ema[i]:
            out[i] = -1
    return pd.Series(out, index=d.index, dtype=int)

def make_signals(data):
    enriched = {name: add_indicators(frame) for name, frame in data.items()}
    rows = []
    for name, d in enriched.items():
        x = pd.DataFrame(index=d.index)
        x["instrument"] = name
        x["close"] = d["Close"]
        x[STRATEGIES[0]] = macd_200_signals(d)
        kmer, stops, targets = kmer_market_structure_signals(d)
        x[STRATEGIES[1]] = kmer
        x["Kmer stop"] = stops
        x["Kmer target (1.5R)"] = targets
        x[STRATEGIES[2]] = jj_simon_signals(d)
        x[STRATEGIES[3]] = price_action_signals(d)
        rows.append(x.reset_index(names="timestamp"))
    return pd.concat(rows, ignore_index=True), enriched

def backtest_macd(frame, signal, cost):
    d = frame
    sig = pd.Series(signal, index=d.index).fillna(0).astype(int)
    entry = d["Open"].shift(-1)
    exit_ = d["Close"].shift(-1)
    gross = ((exit_ / entry) - 1) * sig
    net = gross - cost
    trades = pd.DataFrame({"timestamp":d.index, "direction":sig, "entry":entry, "exit":exit_,
                           "gross_return":gross, "net_return":net})
    trades = trades[(trades.direction != 0) & trades.entry.notna() & trades.exit.notna()].copy()
    trades["result"] = np.where(trades.net_return > 0, "Win", "Loss")
    return trades

def backtest_kmer(frame, signal, stops, targets, cost, max_hold=50):
    """Stop beyond failed-auction extreme; 1.5R target; conservative stop-first tie handling."""
    d = frame
    sig = pd.Series(signal, index=d.index).fillna(0).astype(int)
    stops = pd.Series(stops, index=d.index)
    targets = pd.Series(targets, index=d.index)
    rows = []
    for i in np.where(sig.to_numpy() != 0)[0]:
        if i + 1 >= len(d): 
            continue
        direction = int(sig.iloc[i])
        entry = float(d["Open"].iloc[i+1])
        stop = float(stops.iloc[i]) if pd.notna(stops.iloc[i]) else np.nan
        target = float(targets.iloc[i]) if pd.notna(targets.iloc[i]) else np.nan
        if not np.isfinite(stop) or not np.isfinite(target):
            continue
        if (direction == 1 and not (stop < entry < target)) or (direction == -1 and not (target < entry < stop)):
            continue
        exit_price, exit_time, exit_reason = None, None, "time exit"
        last = min(len(d)-1, i+1+max_hold)
        for k in range(i+1, last+1):
            hi, lo = float(d["High"].iloc[k]), float(d["Low"].iloc[k])
            if direction == 1:
                stop_hit, target_hit = lo <= stop, hi >= target
            else:
                stop_hit, target_hit = hi >= stop, lo <= target
            if stop_hit:
                exit_price, exit_time, exit_reason = stop, d.index[k], "stop"
                break
            if target_hit:
                exit_price, exit_time, exit_reason = target, d.index[k], "1.5R target"
                break
        if exit_price is None:
            exit_price, exit_time = float(d["Close"].iloc[last]), d.index[last]
        gross = ((exit_price / entry) - 1) * direction
        net = gross - cost
        rows.append({"timestamp":d.index[i], "exit_timestamp":exit_time, "direction":direction,
                     "entry":entry, "stop":stop, "target":target, "exit":exit_price,
                     "exit_reason":exit_reason, "gross_return":gross, "net_return":net})
    trades = pd.DataFrame(rows)
    if not trades.empty:
        trades["result"] = np.where(trades.net_return > 0, "Win", "Loss")
    return trades

def summarize(trades):
    if trades.empty:
        return {"Trades":0, "Wins":0, "Losses":0, "Win rate %":np.nan,
                "Net return %":0.0, "Avg trade %":np.nan, "Profit factor":np.nan}
    wins = trades.loc[trades.net_return > 0, "net_return"]
    losses = trades.loc[trades.net_return < 0, "net_return"]
    pf = wins.sum()/abs(losses.sum()) if len(losses) and losses.sum()!=0 else np.inf if len(wins) else np.nan
    return {"Trades":len(trades), "Wins":int((trades.net_return>0).sum()),
            "Losses":int((trades.net_return<=0).sum()), "Win rate %":100*(trades.net_return>0).mean(),
            "Net return %":100*((1+trades.net_return).prod()-1),
            "Avg trade %":100*trades.net_return.mean(), "Profit factor":pf}

def run_backtests(data, enriched, signal_panel, cost):
    rows, all_trades = [], []
    panel = signal_panel.set_index(["instrument", "timestamp"])
    for strat in STRATEGIES:
        strat_trades = []
        for instrument, frame in enriched.items():
            try:
                block = panel.loc[instrument].reindex(frame.index)
                sig = block[strat].fillna(0)
            except KeyError:
                block = pd.DataFrame(index=frame.index)
                sig = pd.Series(0, index=frame.index)
            if strat == STRATEGIES[1]:
                stops = block.get("Kmer stop", pd.Series(np.nan, index=frame.index))
                targets = block.get("Kmer target (1.5R)", pd.Series(np.nan, index=frame.index))
                trades = backtest_kmer(frame, sig, stops, targets, cost)
            else:
                trades = backtest_macd(frame, sig, cost)
            if not trades.empty:
                trades["instrument"] = instrument
                trades["strategy"] = strat
                strat_trades.append(trades)
        combined = pd.concat(strat_trades, ignore_index=True) if strat_trades else pd.DataFrame()
        if not combined.empty:
            combined = combined.sort_values("timestamp")
            split_time = combined["timestamp"].quantile(0.70)
            train = combined[combined.timestamp <= split_time]
            test = combined[combined.timestamp > split_time]
        else:
            train, test = pd.DataFrame(), pd.DataFrame()
        row = {"Strategy":strat, "All-history trades":len(combined)}
        row.update({"OOS "+k:v for k,v in summarize(test).items()})
        row["OOS split begins"] = str(test.timestamp.min()) if not test.empty else "Insufficient data"
        row["In-sample trades"] = len(train)
        rows.append(row)
        if not combined.empty: all_trades.append(combined)
    return pd.DataFrame(rows), (pd.concat(all_trades, ignore_index=True) if all_trades else pd.DataFrame())

st.markdown("### The four strategies")
st.markdown("""
**1. MACD 12/26/9 + 200 EMA**
- CALL: MACD crosses above its signal line while both are below zero, and price is above EMA200.
- PUT: MACD crosses below its signal line while both are above zero, and price is below EMA200.

**2. Chris Kmer market-structure process (OHLCV proxy)**
- Higher-timeframe trend context, approximate rolling value area, rejection/volume proxy, dominance-shift candle and failed retest.
- Stop beyond the failed-auction extreme; 1.5R target.

**3. JJ Simon fair-price / structure (adapted)**
- Uses the 09:30 New York session open as fair price, then looks for a structure-confirmed move back toward it after displacement; it also checks early opening-direction continuation.
- Signals are restricted to the first 90 minutes of the New York session and require intraday data. This adapts a NASDAQ-futures method to percentage/ATR-based rules; it is not an exact NQ implementation.

**4. Price action: break-and-retest**
- Detects a close beyond the prior five-bar swing, then a pullback/retest and confirming candle close; EMA200 is used as directional context.
""")
st.warning("Data limitations: Yahoo OHLCV does not provide true options GEX, call/put walls, bid/ask delta, footprint/order-flow candles or order-book behavior. Chris Kmer is therefore an explicitly labelled candle/volume approximation. JJ Simon's source method is designed for NASDAQ futures; the scanner's forex/crypto version is an ATR-based adaptation. Yahoo regular-market FX/crypto quotes are not Pocket Option OTC prices. No strategy can guarantee profitable trades.")
st.caption("JJ Simon signals require intraday timestamps and the New York 09:30–11:00 ET window. Daily timeframe will show no JJ Simon signals. The scanner does not submit orders.")

if run_scan:
    tickers = list(ALL_SYMBOLS.values())
    with st.spinner("Downloading historical candles for all 11 instruments together…"):
        try:
            raw = yf.download(tickers=tickers, period=period, interval=interval,
                              group_by="ticker", auto_adjust=False, actions=False,
                              progress=False, threads=True)
            downloaded = flatten_yahoo(raw, tickers)
            data = {name:downloaded[ticker] for name,ticker in ALL_SYMBOLS.items()
                    if ticker in downloaded and len(downloaded[ticker]) >= 80}
        except Exception as exc:
            st.error(f"Market-data download failed: {exc}")
            data = {}
    if not data:
        st.error("No usable data was returned. Check the data provider or choose a different timeframe/history window.")
    else:
        st.session_state["gl_data"] = data
        st.session_state["gl_download_time"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        st.session_state["gl_interval"] = interval_label
        st.session_state["gl_period"] = period_label

if "gl_data" in st.session_state:
    data = st.session_state["gl_data"]
    st.success(f"Loaded {len(data)} of 11 instruments together • {st.session_state['gl_period']} • {st.session_state['gl_interval']} • {st.session_state['gl_download_time']}")
    missing = [name for name in ALL_SYMBOLS if name not in data]
    if missing:
        st.warning("No usable candles returned for: " + ", ".join(missing))
    signals, enriched = make_signals(data)
    latest = signals.sort_values("timestamp").groupby("instrument", as_index=False).tail(1).copy()
    for strat in STRATEGIES:
        latest[strat] = latest[strat].map({1:"CALL", -1:"PUT", 0:"NO TRADE"})
    st.subheader("Latest signals — all instruments × all four strategies")
    st.dataframe(latest[["instrument"]+STRATEGIES].sort_values("instrument"), use_container_width=True, hide_index=True)

    st.subheader("Strategy agreement")
    agreement = []
    for _, row in latest.iterrows():
        vals = [row[s] for s in STRATEGIES]
        agreement.append({"Instrument":row["instrument"], "CALL strategies":vals.count("CALL"),
                          "PUT strategies":vals.count("PUT"),
                          "Combined view":"CALL consensus" if vals.count("CALL") >= 3 else
                                          "PUT consensus" if vals.count("PUT") >= 3 else "NO 3-OF-4 CONSENSUS"})
    st.dataframe(pd.DataFrame(agreement).sort_values("Instrument"), use_container_width=True, hide_index=True)

    cost = float(cost_bps)/10000
    with st.spinner("Testing all four strategies across the downloaded history…"):
        perf, trades = run_backtests(data, enriched, signals, cost)
    st.subheader("Historical performance — chronological 70/30 split")
    if not perf.empty:
        st.dataframe(perf, use_container_width=True, hide_index=True)
        st.caption("MACD, JJ Simon and price action use next-candle entry/exit for a one-candle test. Chris Kmer uses the next candle open, a stop beyond the failed-auction extreme, a 1.5R target, and a 50-candle maximum holding period. Costs are subtracted from every trade. These are simplified signal tests, not broker-executable simulations.")
        if not trades.empty:
            st.subheader("Per-instrument results")
            per_rows = []
            for (strategy, instrument), group in trades.groupby(["strategy","instrument"]):
                split = group["timestamp"].quantile(0.70)
                oos = group[group.timestamp > split]
                per_rows.append({"Strategy":strategy, "Instrument":instrument, **summarize(oos)})
            if per_rows:
                st.dataframe(pd.DataFrame(per_rows), use_container_width=True, hide_index=True)
            st.subheader("Historical trade log")
            st.dataframe(trades.sort_values("timestamp", ascending=False), use_container_width=True, hide_index=True)
            st.download_button("Download historical trade log (CSV)", trades.to_csv(index=False).encode("utf-8"),
                               "greenlight_historical_trades.csv", "text/csv")
            st.download_button("Download performance summary (CSV)", perf.to_csv(index=False).encode("utf-8"),
                               "greenlight_performance.csv", "text/csv")
    else:
        st.info("No strategy trades were generated from the downloaded history.")
else:
    st.info("Press **RUN FULL 11 × 4 SCAN** to download all 11 instruments together and calculate all four strategies.")

st.divider()
st.caption("Research tool only. It does not place trades or guarantee profitable signals. Backtests are simplified and are not a forecast of future results.")

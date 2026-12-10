"""
replay3.py - Round three of the read-only replay: the same bot rules on about two years
of 30-minute candles from Coinbase's public market data (spot prices, no account, no keys).

Why: Hyperliquid only serves about 83 days of 30-minute candles, and those were a falling
market. This run covers up, down and sideways stretches, so we can see whether an idea
(like the trend filter) only worked because prices were falling.

It reuses the simulator from replay2.py, so replay2.py must stay in the repo.
The history is cut into 90-day windows, and each variant is scored window by window and
by market type (down / sideways / up).

No orders, no keys, no secrets. Coinbase spot prices differ slightly from Hyperliquid's
perpetuals; costs are the same assumptions as before. Not a forecast.
"""

import math
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests

import replay2
from replay2 import simulate_coin, v

TICKERS = replay2.TICKERS
PRODUCT = {"SUI20947-USD": "SUI-USD"}          # bot ticker -> Coinbase product
DAYS = 730                                      # about two years of history
WINDOW_DAYS = 90
UP_DOWN_PCT = 10.0                              # window is "up"/"down" beyond +/- this move

BRK_URL = "https://api.coinbase.com/api/v3/brokerage/market/products/{p}/candles"
EXC_URL = "https://api.exchange.coinbase.com/products/{p}/candles"
HEADERS = {"User-Agent": "crypto-yall-replay"}

VARIANTS = [
    ("A",       "current bot (the baseline)", v()),
    ("T50",     "trend filter, 50-bar average", v(trend=50)),
    ("T100",    "trend filter, 100-bar average", v(trend=100)),
    ("T200",    "trend filter, 200-bar average", v(trend=200)),
    ("T300",    "trend filter, 300-bar average", v(trend=300)),
    ("G200",    "ETH and alts follow BTC's 200-bar trend", v(gate=True)),
    ("AS",      "alts may short as well", v(alt_short=True)),
    ("AS+T100", "alts may short + 100-bar trend filter", v(alt_short=True, trend=100)),
    ("AS+T200", "alts may short + 200-bar trend filter", v(alt_short=True, trend=200)),
    ("W50",     "wider entry thresholds (+/-0.50)", v(lower=-0.50, upper=0.50)),
    ("S25",     "strategy ATR stop 2.5 (instead of 1.5)", v(atr=2.5)),
]


# ---------------------------------------------------------------- data download

def _get(url, params, tries=4):
    last = "unknown error"
    for k in range(tries):
        try:
            r = requests.get(url, params=params, timeout=20, headers=HEADERS)
            if r.status_code == 200:
                return r.json()
            last = f"HTTP {r.status_code}"
            if r.status_code in (400, 401, 403, 404):
                break
        except Exception as e:                       # network hiccup: try again
            last = str(e)
        time.sleep(1 + k)
    raise RuntimeError(last)


def fetch_brokerage(product, start, end):
    """30-minute candles from Coinbase's public market endpoint (up to 350 per request)."""
    rows = []
    step = 340 * 1800
    cur, stop = int(start.timestamp()), int(end.timestamp())
    while cur < stop:
        nxt = min(cur + step, stop)
        data = _get(BRK_URL.format(p=product),
                    {"start": str(cur), "end": str(nxt), "granularity": "THIRTY_MINUTE", "limit": 350})
        for c in data.get("candles", []):
            rows.append((int(c["start"]), float(c["open"]), float(c["high"]),
                         float(c["low"]), float(c["close"]), float(c["volume"])))
        cur = nxt
        time.sleep(0.2)
    return rows


def fetch_exchange(product, start, end):
    """Fallback: 15-minute candles from the Exchange API (up to 300 per request)."""
    rows = []
    step = 299 * 900
    cur, stop = int(start.timestamp()), int(end.timestamp())
    while cur < stop:
        nxt = min(cur + step, stop)
        params = {"granularity": 900,
                  "start": datetime.fromtimestamp(cur, timezone.utc).isoformat(),
                  "end": datetime.fromtimestamp(nxt, timezone.utc).isoformat()}
        data = _get(EXC_URL.format(p=product), params)
        for t, low, high, op, cl, vol in data:
            rows.append((int(t), float(op), float(high), float(low), float(cl), float(vol)))
        cur = nxt
        time.sleep(0.2)
    return rows


def to_frame(rows):
    cols = ["Open", "High", "Low", "Close", "Volume"]
    if not rows:
        return pd.DataFrame(columns=cols)
    df = pd.DataFrame(rows, columns=["t"] + cols).drop_duplicates("t").sort_values("t")
    df.index = pd.to_datetime(df["t"], unit="s")
    return df.drop(columns="t")


def load_history(ticker):
    product = PRODUCT.get(ticker, ticker)
    now = datetime.now(timezone.utc)
    end = now.replace(minute=(now.minute // 30) * 30, second=0, microsecond=0)
    start = end - timedelta(days=DAYS)
    try:
        df = to_frame(fetch_brokerage(product, start, end))
    except Exception as e:
        print(f"  {ticker}: public market endpoint failed ({e}); trying the exchange endpoint")
        df = to_frame(fetch_exchange(product, start, end))
        if not df.empty:
            df = df.resample("30min").agg({"Open": "first", "High": "max", "Low": "min",
                                           "Close": "last", "Volume": "sum"}).dropna(subset=["Close"])
    if df.empty:
        return df
    grid = pd.date_range(df.index[0], df.index[-1], freq="30min")     # fill bars with no trades
    df = df.reindex(grid)
    df["Close"] = df["Close"].ffill()
    for col in ("Open", "High", "Low"):
        df[col] = df[col].fillna(df["Close"])
    df["Volume"] = df["Volume"].fillna(0.0)
    df.index.name = "Date"
    return df


# -------------------------------------------------------------------- scoring

def summarize(tdf):
    if tdf.empty:
        return dict(trades=0, win_pct=0.0, net=0.0, gross=0.0, costs=0.0, profit_factor=0.0, max_dd=0.0)
    net = tdf["net"]
    wins, losses = net[net > 0], net[net <= 0]
    eq = pd.concat([pd.Series([0.0]), tdf.sort_values("exit_time")["net"].cumsum().reset_index(drop=True)])
    pf = wins.sum() / abs(losses.sum()) if losses.sum() != 0 else float("inf")
    return dict(trades=len(net), win_pct=round(100.0 * len(wins) / len(net), 1),
                net=round(net.sum(), 2), gross=round(tdf["gross"].sum(), 2),
                costs=round(tdf["cost"].sum(), 2), profit_factor=round(pf, 2),
                max_dd=round((eq - eq.cummax()).min(), 2))


def window_of(tdf, t0, nwin):
    w = np.floor((tdf["exit_time"] - t0) / pd.Timedelta(days=WINDOW_DAYS)).astype(int)
    return np.clip(w, 0, nwin - 1)


def main():
    print(f"Downloading about {DAYS} days of 30-minute candles from Coinbase (public data, no keys)...")
    usable = {}
    for t in TICKERS:
        try:
            df = load_history(t)
        except Exception as e:
            print(f"  skipping {t}: {e}")
            continue
        if len(df) < replay2.WARMUP + 200:
            print(f"  skipping {t}: only {len(df)} bars")
            continue
        usable[t] = df
        chg = 100.0 * (df["Close"].iloc[-1] / df["Close"].iloc[0] - 1.0)
        print(f"  {t}: {len(df)} bars, {df.index[0]} to {df.index[-1]}, price change {chg:+.1f}%")
    if "BTC-USD" not in usable or len(usable) < 3:
        print("Not enough data to run the test.")
        return

    t0 = min(df.index[replay2.WARMUP] for df in usable.values())
    t1 = max(df.index[-1] for df in usable.values())
    nwin = max(1, math.floor((t1 - t0) / pd.Timedelta(days=WINDOW_DAYS)))   # the last window absorbs any leftover days
    print(f"\nTested period: {t0} to {t1}, cut into {nwin} windows of {WINDOW_DAYS} days.")

    # market move in each window (average over the coins that exist then)
    wlabel, wrows = [], []
    for k in range(nwin):
        ws = t0 + k * pd.Timedelta(days=WINDOW_DAYS)
        we = t1 if k == nwin - 1 else ws + pd.Timedelta(days=WINDOW_DAYS)
        moves = []
        for df in usable.values():
            c = df["Close"]
            ia, ib = c.index.searchsorted(ws), min(c.index.searchsorted(we), len(c) - 1)
            if ia < len(c) and ib > ia:
                moves.append(100.0 * (c.iloc[ib] / c.iloc[ia] - 1.0))
        mv = float(np.mean(moves)) if moves else 0.0
        lab = "up" if mv > UP_DOWN_PCT else ("down" if mv < -UP_DOWN_PCT else "sideways")
        wlabel.append(lab)
        wrows.append(dict(window=k + 1, start=str(ws.date()), end=str(we.date()),
                          avg_coin_move_pct=round(mv, 1), market=lab))
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    print("\n=== Market in each window ===")
    print(pd.DataFrame(wrows).set_index("window").to_string())

    c = usable["BTC-USD"]["Close"]
    sma = c.rolling(200, min_periods=200).mean()
    btc_up = (c > sma).astype(float).where(sma.notna())

    coins = list(usable.keys())
    sig_cache, rows, per_win, per_coin = {}, {}, {}, {}
    for code, desc, var in VARIANTS:
        allt = []
        for t, df in usable.items():
            allt.extend(simulate_coin(t, df, var, sig_cache, btc_up))
        tdf = pd.DataFrame(allt)
        rows[code] = summarize(tdf)
        if tdf.empty:
            per_win[code] = pd.Series(0.0, index=range(nwin))
            per_coin[code] = pd.Series(0.0, index=coins)
            continue
        tdf["window"] = window_of(tdf, t0, nwin)
        per_win[code] = tdf.groupby("window")["net"].sum().reindex(range(nwin)).fillna(0.0)
        per_coin[code] = tdf.groupby("coin")["net"].sum().reindex(coins).fillna(0.0)

    for code in rows:
        isA = code == "A"
        rows[code]["windows_better_than_A"] = "-" if isA else f"{int((per_win[code] > per_win['A'] + 1e-9).sum())} of {nwin}"
        rows[code]["coins_better_than_A"] = "-" if isA else f"{int((per_coin[code] > per_coin['A'] + 1e-9).sum())} of {len(coins)}"
        rows[code]["worst_window"] = round(float(per_win[code].min()), 2)
        rows[code]["best_window"] = round(float(per_win[code].max()), 2)

    print("\n=== Variant comparison over the whole history (fixed position sizes, costs included) ===")
    print(pd.DataFrame(rows).T.to_string())

    print("\n=== Net dollars by 90-day window ===")
    m = pd.DataFrame(per_win).T.round(1)
    m.columns = [f"W{k + 1} {wlabel[k]}" for k in range(nwin)]
    m["total"] = m.sum(axis=1).round(1)
    print(m.to_string())

    print("\n=== Net dollars by market type (sum over windows of that type) ===")
    types = {}
    for lab in ("down", "sideways", "up"):
        idxs = [k for k in range(nwin) if wlabel[k] == lab]
        types[f"{lab} ({len(idxs)} windows)"] = {code: round(float(per_win[code].iloc[idxs].sum()), 1) for code in per_win}
    print(pd.DataFrame(types).to_string())

    print("\n=== Net dollars by coin ===")
    pc = pd.DataFrame(per_coin).T.round(1)
    pc.columns = [x.replace("-USD", "").replace("20947", "") for x in pc.columns]
    print(pc.to_string())

    print("\n=== Legend ===")
    for code, desc, _ in VARIANTS:
        print(f"  {code:8s} {desc}")
    print("\nHow to read this: a rule is worth keeping only if it helps in most windows of EVERY market")
    print("type (down, sideways and up), helps most coins, and the reason makes sense on its own.")
    print("Spot prices and assumed costs make this an approximation, not a forecast.")


if __name__ == "__main__":
    main()

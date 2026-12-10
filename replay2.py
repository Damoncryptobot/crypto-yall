"""
replay2.py - Round two of the read-only replay of the Aggressive bot.

Tests one idea at a time against the bot's current rules, plus a few combinations:
  T100 / T200 / T300  trend filter (long only above, short only below, a moving average)
  G200                other coins follow BTC's 200-bar trend
  CD4 / CD8           cooldown after any exit (4 or 8 bars = 2 or 4 hours)
  W50 / W75           wider entry thresholds (fewer signals)
  S25 / S30           looser ATR stop inside the strategy
  AS                  let the alts short too

Every variant is also split into a first half and a second half of the period, and
compared with the current bot coin by coin, so a change that only worked in one
stretch or in one coin is easy to spot.

Uses the bot's own signal code and candle loader. No orders, no keys, no secrets.
Fills at the next bar's open; slippage is an assumption; pyramids, the daily halt and
funding are not modelled. One price history only. This is not a forecast.
"""

import numpy as np
import pandas as pd

from intraday_data_loader import fetch_all_intraday
from aggressive_strategy import (generate_aggressive_signals, classify_aggressive_signal,
                                 OSC_LOWER, OSC_UPPER, ATR_STOP_MULT)
from backtester import get_asset_profile

TICKERS = ["BTC-USD", "ETH-USD", "SOL-USD", "AVAX-USD", "LINK-USD", "SUI20947-USD", "XRP-USD"]
LOOKBACK_HOURS = 2000            # about 83 days of 30-minute bars
CAPITAL = 1000.0                 # AGGRESSIVE_CAPITAL
POSITION_SIZE_PCT = 0.10         # POSITION_SIZE_PCT in aggressive_executor.py
MIN_TRADE_USD = 15
FEE_PCT = 0.0432 / 100           # taker fee per side
SLIPPAGE_PCT = 0.03 / 100        # assumed extra cost per side
WARMUP = 300                     # bars skipped at the start (also covers the longest filter)
TRAIL = 10.0                     # the bot's trailing stop, in margin points

BASE = dict(trend=None, gate=False, cooldown=0, lower=OSC_LOWER, upper=OSC_UPPER,
            atr=ATR_STOP_MULT, alt_short=False)


def v(**kw):
    d = dict(BASE)
    d.update(kw)
    return d


VARIANTS = [
    ("A",        "current bot (the baseline)", v()),
    ("T100",     "trend filter, 100-bar average", v(trend=100)),
    ("T200",     "trend filter, 200-bar average", v(trend=200)),
    ("T300",     "trend filter, 300-bar average", v(trend=300)),
    ("G200",     "ETH and alts follow BTC's 200-bar trend", v(gate=True)),
    ("CD4",      "cooldown 4 bars (2 hours) after any exit", v(cooldown=4)),
    ("CD8",      "cooldown 8 bars (4 hours) after any exit", v(cooldown=8)),
    ("W50",      "wider entry thresholds (+/-0.50)", v(lower=-0.50, upper=0.50)),
    ("W75",      "wider entry thresholds (+/-0.75)", v(lower=-0.75, upper=0.75)),
    ("S25",      "strategy ATR stop 2.5 (instead of 1.5)", v(atr=2.5)),
    ("S30",      "strategy ATR stop 3.0 (instead of 1.5)", v(atr=3.0)),
    ("AS",       "alts may short as well", v(alt_short=True)),
    ("AS+T200",  "alts may short + 200-bar trend filter", v(alt_short=True, trend=200)),
    ("T200+CD4", "200-bar trend filter + 2-hour cooldown", v(trend=200, cooldown=4)),
    ("G200+CD4", "BTC trend gate + 2-hour cooldown", v(gate=True, cooldown=4)),
    ("W50+T200", "wider entries (+/-0.50) + 200-bar trend filter", v(lower=-0.50, upper=0.50, trend=200)),
]


def direction_of(action):
    if action in ("buy", "hold_long"):
        return "long"
    if action in ("enter_short", "hold_short"):
        return "short"
    return None


def action_series(signal):
    acts = [None]
    for i in range(1, len(signal)):
        acts.append(classify_aggressive_signal(int(signal[i]), int(signal[i - 1])))
    return acts


def simulate_coin(ticker, df, var, sig_cache, btc_up):
    prof = get_asset_profile(ticker)
    lev_float = min(4.0, prof["max_bull_leverage"] * 1.33)   # same as the live bot
    lev_ex = max(1, int(lev_float))                           # what Hyperliquid is told
    notional = CAPITAL * POSITION_SIZE_PCT * lev_float
    if notional < MIN_TRADE_USD:
        return []

    allow_short = bool(prof["allow_short"] or var["alt_short"])
    key = (ticker, allow_short, var["lower"], var["upper"], var["atr"])
    if key not in sig_cache:
        sig = generate_aggressive_signals(df, allow_short=allow_short, osc_lower=var["lower"],
                                          osc_upper=var["upper"], atr_stop_mult=var["atr"])
        s = sig["Signal"].values
        sig_cache[key] = (s, action_series(s))
    signal, acts = sig_cache[key]

    opens = df["Open"].values
    closes = df["Close"].values
    idx = df.index
    n = len(df)
    sma = None
    if var["trend"]:
        sma = pd.Series(closes).rolling(var["trend"], min_periods=var["trend"]).mean().values
    gate_up = None
    if var["gate"] and ticker != "BTC-USD" and btc_up is not None:
        gate_up = btc_up.reindex(idx).ffill().values
    cost_rate = 2 * (FEE_PCT + SLIPPAGE_PCT)

    trades = []
    pos, entry, entry_i, peak, kind, blocked = 0, np.nan, 0, 0.0, "", None
    last_exit_i = -10 ** 9

    def record(exit_i, px, reason):
        gross = pos * (px - entry) / entry * notional
        cost = notional * cost_rate
        return dict(coin=ticker, side="long" if pos == 1 else "short", kind=kind,
                    entry_time=idx[entry_i], exit_time=idx[exit_i],
                    hold_h=(idx[exit_i] - idx[entry_i]).total_seconds() / 3600.0,
                    gross=gross, cost=cost, net=gross - cost, reason=reason)

    for i in range(WARMUP, n - 1):
        act = acts[i]
        direction = direction_of(act)
        px = opens[i + 1]               # fills and marks happen at the next bar's open

        if blocked is not None and direction != blocked:
            blocked = None

        stopped_now = False
        if pos != 0:
            roe = pos * (px - entry) / px * lev_ex * 100.0     # % of margin used
            peak = max(peak, roe)
            if roe <= peak - TRAIL:
                trades.append(record(i + 1, px, "trailing stop"))
                blocked = direction
                pos = 0
                stopped_now = True
                last_exit_i = i
            elif (pos == 1 and direction != "long") or (pos == -1 and direction != "short"):
                trades.append(record(i + 1, px, "signal exit"))
                pos = 0
                last_exit_i = i

        if (pos == 0 and not stopped_now and blocked is None and direction is not None
                and i - last_exit_i >= var["cooldown"]):
            ok = True
            if sma is not None:
                ok = closes[i] > sma[i] if direction == "long" else closes[i] < sma[i]
            if ok and gate_up is not None:
                g = gate_up[i]
                ok = (not np.isnan(g)) and ((g == 1.0) if direction == "long" else (g == 0.0))
            if ok:
                pos = 1 if direction == "long" else -1
                entry, entry_i, peak = px, i + 1, 0.0
                kind = "fresh" if act in ("buy", "enter_short") else "sync"

    if pos != 0:
        trades.append(record(n - 1, closes[-1], "open at end"))
    return trades


def summarize(tdf, mid):
    if tdf.empty:
        return dict(trades=0, win_pct=0.0, net=0.0, gross=0.0, costs=0.0, profit_factor=0.0,
                    max_dd=0.0, half1=0.0, half2=0.0)
    net = tdf["net"]
    wins, losses = net[net > 0], net[net <= 0]
    eq = pd.concat([pd.Series([0.0]), tdf.sort_values("exit_time")["net"].cumsum().reset_index(drop=True)])
    pf = wins.sum() / abs(losses.sum()) if losses.sum() != 0 else float("inf")
    first = tdf[tdf["exit_time"] <= mid]["net"].sum()
    return dict(trades=len(net), win_pct=round(100.0 * len(wins) / len(net), 1),
                net=round(net.sum(), 2), gross=round(tdf["gross"].sum(), 2),
                costs=round(tdf["cost"].sum(), 2), profit_factor=round(pf, 2),
                max_dd=round((eq - eq.cummax()).min(), 2),
                half1=round(first, 2), half2=round(net.sum() - first, 2))


def main():
    print("Fetching 30-minute candles from Hyperliquid (public data, no keys)...")
    data = fetch_all_intraday(TICKERS, interval="30m", lookback_hours=LOOKBACK_HOURS)
    usable = {}
    for t in TICKERS:
        df = data.get(t)
        if df is None or len(df) < WARMUP + 50:
            print(f"  skipping {t}: not enough bars")
            continue
        usable[t] = df
        change = 100.0 * (df["Close"].iloc[-1] / df["Close"].iloc[0] - 1.0)
        print(f"  {t}: {len(df)} bars, {df.index[0]} to {df.index[-1]}, price change {change:+.1f}%")

    t0 = min(df.index[WARMUP] for df in usable.values())
    t1 = max(df.index[-1] for df in usable.values())
    mid = t0 + (t1 - t0) / 2
    print(f"\nTested period: {t0} to {t1}. Halves split at {mid}.")
    halves = []
    for t, df in usable.items():
        c = df["Close"]
        a, b, e = c.iloc[c.index.searchsorted(t0)], c.iloc[min(c.index.searchsorted(mid), len(c) - 1)], c.iloc[-1]
        halves.append((100 * (b / a - 1), 100 * (e / b - 1)))
    print("Average price change across the coins: first half %+.1f%%, second half %+.1f%%" %
          (np.mean([h[0] for h in halves]), np.mean([h[1] for h in halves])))

    btc_up = None
    if "BTC-USD" in usable:
        c = usable["BTC-USD"]["Close"]
        sma = c.rolling(200, min_periods=200).mean()
        btc_up = (c > sma).astype(float).where(sma.notna())

    sig_cache, rows, percoin = {}, {}, {}
    coins = list(usable.keys())
    for code, desc, var in VARIANTS:
        allt = []
        for t, df in usable.items():
            allt.extend(simulate_coin(t, df, var, sig_cache, btc_up))
        tdf = pd.DataFrame(allt)
        rows[code] = summarize(tdf, mid)
        percoin[code] = (tdf.groupby("coin")["net"].sum().reindex(coins).fillna(0.0)
                         if not tdf.empty else pd.Series(0.0, index=coins))

    base_pc, base = percoin["A"], rows["A"]
    for code in rows:
        rows[code]["coins_better_than_A"] = int((percoin[code] > base_pc + 1e-9).sum()) if code != "A" else 0
        rows[code]["beats_A_both_halves"] = ("yes" if (rows[code]["half1"] > base["half1"] and
                                                       rows[code]["half2"] > base["half2"]) else "no") if code != "A" else "-"

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print("\n=== Variant comparison (fixed position sizes, costs included) ===")
    print(pd.DataFrame(rows).T.to_string())
    print("\nColumns: net/gross/costs/half1/half2/max_dd in dollars. 'coins_better_than_A' counts the coins")
    print("(of %d) where the variant made more than A. 'beats_A_both_halves' needs both halves better." % len(coins))

    print("\n=== Net dollars by coin ===")
    mat = pd.DataFrame(percoin).T.round(2)
    mat.columns = [c.replace("-USD", "").replace("20947", "") for c in mat.columns]
    print(mat.to_string())

    print("\n=== Legend ===")
    for code, desc, _ in VARIANTS:
        print(f"  {code:9s} {desc}")
    print("\nHow to read this: keep an idea only if it beats A in both halves AND in most coins AND the")
    print("reason makes sense on its own. A rule picked because it won over these 83 days can be noise.")


if __name__ == "__main__":
    main()

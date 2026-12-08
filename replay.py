"""
replay.py - Read-only replay of the Aggressive bot's rules on past 30-minute candles.

Uses the bot's own signal code (aggressive_strategy.py) and candle loader
(intraday_data_loader.py). It places no orders and uses no keys or secrets.

How it works
  * Each coin's signals are computed once over the whole candle history.
  * At every closed 30-minute bar the bot's rules are applied, and trades are
    filled at the NEXT bar's open (the live bot runs about a minute after a bar opens).
  * Costs: taker fee plus an assumed slippage per side (the slippage is a guess).
  * Not modelled: pyramid adds, the daily drawdown halt, funding payments.

It is an approximation over one stretch of history, so treat the numbers as a
way to see patterns, not as a forecast.
"""

import numpy as np
import pandas as pd

from intraday_data_loader import fetch_all_intraday
from aggressive_strategy import generate_aggressive_signals, classify_aggressive_signal
from backtester import get_asset_profile

TICKERS = ["BTC-USD", "ETH-USD", "SOL-USD", "AVAX-USD", "LINK-USD", "SUI20947-USD", "XRP-USD"]
LOOKBACK_HOURS = 2000            # about 83 days of 30-minute bars
CAPITAL = 1000.0                 # AGGRESSIVE_CAPITAL
POSITION_SIZE_PCT = 0.10         # POSITION_SIZE_PCT in aggressive_executor.py
MIN_TRADE_USD = 15
FEE_PCT = 0.0432 / 100           # taker fee per side
SLIPPAGE_PCT = 0.03 / 100        # assumed extra cost per side
WARMUP = 200                     # bars skipped at the start (filters need time to settle)

VARIANTS = {
    "A current bot (flat exit, sync entries, 10pt margin trail)":
        dict(exit_mode="flat", sync=True, trail=10.0, trend=False),
    "B no trailing stop":
        dict(exit_mode="flat", sync=True, trail=None, trend=False),
    "C original exits (only exit on an exit signal)":
        dict(exit_mode="orig", sync=True, trail=10.0, trend=False),
    "D fresh entries only (no sync entries)":
        dict(exit_mode="flat", sync=False, trail=10.0, trend=False),
    "E trend filter (long above 200-bar average, short below)":
        dict(exit_mode="flat", sync=True, trail=10.0, trend=True),
    "F wider trail (20 margin points)":
        dict(exit_mode="flat", sync=True, trail=20.0, trend=False),
}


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


def simulate_coin(ticker, df, variant, sig_cache):
    prof = get_asset_profile(ticker)
    lev_float = min(4.0, prof["max_bull_leverage"] * 1.33)   # same as the live bot
    lev_ex = max(1, int(lev_float))                           # what Hyperliquid is told
    notional = CAPITAL * POSITION_SIZE_PCT * lev_float
    if notional < MIN_TRADE_USD:
        return []

    if ticker not in sig_cache:
        sig = generate_aggressive_signals(df, allow_short=prof["allow_short"])
        sig_cache[ticker] = (sig["Signal"].values, action_series(sig["Signal"].values))
    signal, acts = sig_cache[ticker]

    opens = df["Open"].values
    closes = df["Close"].values
    idx = df.index
    sma = pd.Series(closes).rolling(200, min_periods=200).mean().values
    n = len(df)
    cost_rate = 2 * (FEE_PCT + SLIPPAGE_PCT)

    trades = []
    pos, entry, entry_i, peak, kind, blocked = 0, np.nan, 0, 0.0, "", None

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
            if variant["trail"] is not None and roe <= peak - variant["trail"]:
                trades.append(record(i + 1, px, "trailing stop"))
                blocked = direction
                pos = 0
                stopped_now = True
            else:
                if variant["exit_mode"] == "flat":
                    sig_close = (pos == 1 and direction != "long") or (pos == -1 and direction != "short")
                else:
                    sig_close = ((act == "sell_exit" and pos == 1) or (act == "cover_short" and pos == -1)
                                 or (act == "buy" and pos == -1) or (act == "enter_short" and pos == 1))
                if sig_close:
                    trades.append(record(i + 1, px, "signal exit"))
                    pos = 0

        if pos == 0 and not stopped_now and blocked is None and direction is not None:
            fresh = act in ("buy", "enter_short")
            if variant["sync"] or fresh:
                ok = True
                if variant["trend"] and not np.isnan(sma[i]):
                    ok = closes[i] > sma[i] if direction == "long" else closes[i] < sma[i]
                if ok:
                    pos = 1 if direction == "long" else -1
                    entry, entry_i, peak = px, i + 1, 0.0
                    kind = "fresh" if fresh else "sync"

    if pos != 0:
        trades.append(record(n - 1, closes[-1], "open at end"))
    return trades


def summarize(tdf):
    if tdf.empty:
        return dict(trades=0)
    net = tdf["net"]
    wins, losses = net[net > 0], net[net <= 0]
    eq = pd.concat([pd.Series([0.0]), tdf.sort_values("exit_time")["net"].cumsum().reset_index(drop=True)])
    max_dd = (eq - eq.cummax()).min()
    pf = wins.sum() / abs(losses.sum()) if losses.sum() != 0 else float("inf")
    return dict(
        trades=len(net),
        win_rate_pct=round(100.0 * len(wins) / len(net), 1),
        net_usd=round(net.sum(), 2),
        gross_usd=round(tdf["gross"].sum(), 2),
        costs_usd=round(tdf["cost"].sum(), 2),
        avg_win=round(wins.mean(), 2) if len(wins) else 0.0,
        avg_loss=round(losses.mean(), 2) if len(losses) else 0.0,
        profit_factor=round(pf, 2),
        avg_hold_h=round(tdf["hold_h"].mean(), 1),
        max_drawdown_usd=round(max_dd, 2),
    )


def group_table(tdf, col):
    g = tdf.groupby(col)["net"]
    out = pd.DataFrame({
        "trades": g.count(),
        "net_usd": g.sum().round(2),
        "avg_usd": g.mean().round(2),
        "win_rate_pct": g.apply(lambda s: round(100.0 * (s > 0).mean(), 1)),
    })
    return out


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
        print(f"  {t}: {len(df)} bars, {df.index[0]} to {df.index[-1]}, price change over the period {change:+.1f}%")

    sig_cache = {}
    results, all_trades = {}, {}
    for name, variant in VARIANTS.items():
        rows = []
        for t, df in usable.items():
            rows.extend(simulate_coin(t, df, variant, sig_cache))
        tdf = pd.DataFrame(rows)
        all_trades[name] = tdf
        results[name] = summarize(tdf)

    print("\n=== Variant comparison (fixed position sizes, costs included) ===")
    table = pd.DataFrame(results).T
    table.index = [k.split(" (")[0] if k[0] in "ABCDEF" and len(k) > 2 else k for k in table.index]
    print(table.to_string())
    print("\nKey: A = what the bot does now. B-F change one rule at a time.")
    for name in VARIANTS:
        print(f"  {name}")

    a = all_trades[list(VARIANTS)[0]]
    if not a.empty:
        print("\n=== Variant A by coin ===")
        print(group_table(a, "coin").to_string())
        print("\n=== Variant A by exit reason ===")
        print(group_table(a, "reason").to_string())
        print("\n=== Variant A by entry kind (fresh signal vs sync) ===")
        print(group_table(a, "kind").to_string())
        print("\n=== Variant A by side ===")
        print(group_table(a, "side").to_string())

    print("\nNotes: fills at the next bar's open; slippage is an assumption; pyramids, the daily halt")
    print("and funding are not modelled; one price history only. This is not a forecast.")


if __name__ == "__main__":
    main()

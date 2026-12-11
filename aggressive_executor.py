"""
aggressive_executor.py — 30-min trade executor with pyramiding.

Higher trade frequency than the standard intraday bot. Tighter stops,
tighter drawdown halt, more max positions. Operates on a completely
separate capital pool and state Gist.

Required environment variables:
    HL_PRIVATE_KEY / HL_ACCOUNT_ADDRESS / HL_TESTNET
    GIST_TOKEN / AGGRESSIVE_GIST_ID    (separate from daily & intraday Gists)
    AGGRESSIVE_CAPITAL                  (capital pool, e.g. 3000)
    AGGRESSIVE_MAX_POSITIONS            (defaults to 4)
    AGGRESSIVE_DD_PCT                   (defaults to 3 — tighter than others)
    AGGRESSIVE_KILL_SWITCH              ("OFF" halts aggressive only)
    GMAIL_USER / GMAIL_APP_PASSWORD / NOTIFY_EMAILS
    TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID
"""

import json
import os
import sys
import datetime as dt

import requests

from intraday_data_loader import fetch_all_intraday, HL_SYMBOL_MAP
from aggressive_strategy import generate_aggressive_signals, classify_aggressive_signal
from hyperliquid_executor import (
    ASSETS,
    get_client,
    get_account_equity,
    get_open_positions,
    get_mid_price,
    get_size_decimals,
    round_size,
    _parse_response,
    _send_email,
    _send_telegram,
)
from backtester import get_asset_profile

# Coins this bot trades. Everything else in ASSETS is ignored.
ACTIVE_ASSETS = {t: ASSETS[t] for t in ASSETS if t in ("BTC-USD", "ETH-USD")}


STATE_FILENAME = "aggressive_state.json"
POSITION_SIZE_PCT = 0.10  # 1.5% per trade — higher than standard intraday
PYRAMID_SIZE_PCT = 0.005   # 0.5% extra per pyramid add (max 2 adds)


# ── State persistence (separate Gist) ───────────────────────────────────────


def load_state() -> dict:
    gist_token = os.environ.get("GIST_TOKEN")
    gist_id = os.environ.get("AGGRESSIVE_GIST_ID")
    if not gist_token or not gist_id:
        print("STATE: GIST_TOKEN or AGGRESSIVE_GIST_ID is missing")
        return {}
    resp = requests.get(
        f"https://api.github.com/gists/{gist_id}",
        headers={"Authorization": f"token {gist_token}"},
        timeout=15,
    )
    if resp.status_code != 200:
        print(f"STATE load failed: HTTP {resp.status_code} {resp.text[:200]}")
        return {}
    files = resp.json().get("files", {})
    if STATE_FILENAME not in files:
        print(f"STATE load: '{STATE_FILENAME}' not found, gist has {list(files)}")
        return {}
    try:
        data = json.loads(files[STATE_FILENAME]["content"])
        print(f"STATE loaded: {len(data)} keys")
        return data
    except Exception as e:
        print(f"STATE load parse error: {e}")
        return {}


def save_state(state: dict):
    gist_token = os.environ.get("GIST_TOKEN")
    gist_id = os.environ.get("AGGRESSIVE_GIST_ID")
    if not gist_token or not gist_id:
        print("STATE: cannot save, GIST_TOKEN or AGGRESSIVE_GIST_ID is missing")
        return
    resp = requests.patch(
        f"https://api.github.com/gists/{gist_id}",
        headers={"Authorization": f"token {gist_token}"},
        json={"files": {STATE_FILENAME: {"content": json.dumps(state, indent=2)}}},
        timeout=15,
    )
    if resp.status_code == 200:
        print("STATE saved")
    else:
        print(f"STATE save failed: HTTP {resp.status_code} {resp.text[:200]}")


# ── Signal computation ─────────────────────────────────────────────────────

def compute_aggressive_signals() -> dict:
    """Fetch 30-min candles and compute aggressive signals per asset."""
    all_data = fetch_all_intraday(list(ACTIVE_ASSETS.keys()), interval="30m", lookback_hours=1000)
    current = {}

    for ticker in ACTIVE_ASSETS:
        try:
            df = all_data.get(ticker)
            if df is None or df.empty or len(df) < 50:
                continue

            profile = get_asset_profile(ticker)
            sig = generate_aggressive_signals(df, allow_short=profile["allow_short"])

            last = int(sig["Signal"].iloc[-1])
            prev = int(sig["Signal"].iloc[-2]) if len(sig) >= 2 else last
            action = classify_aggressive_signal(last, prev)
            price = float(df["Close"].iloc[-1])
            osc = float(sig["TwoPole_Osc"].iloc[-1]) if "TwoPole_Osc" in sig.columns else 0.0
            pyramid = int(sig["Pyramid"].iloc[-1]) if "Pyramid" in sig.columns else 0
            prev_pyramid = int(sig["Pyramid"].iloc[-2]) if len(sig) >= 2 and "Pyramid" in sig.columns else pyramid

            current[ticker] = {
                "signal": last,
                "action": action,
                "price": price,
                "osc": osc,
                "pyramid": pyramid,
                "pyramid_added": pyramid > prev_pyramid,  # fresh pyramid this bar
            }
        except Exception as e:
            print(f"Error on {ticker}: {e}")

    return current


# ── Trade decisions ─────────────────────────────────────────────────────────

def decide_trades(signals: dict, open_positions: dict, max_positions: int,
                  pyramid_state: dict) -> list[dict]:
    """Decide trades, including pyramid adds on existing winners."""
    trades = []

    # Close out positions that should exit
    for ticker, info in signals.items():
        hl_coin = HL_SYMBOL_MAP[ticker]
        pos = open_positions.get(hl_coin)
        if pos is None:
            continue
        is_long = pos["size"] > 0
        is_short = pos["size"] < 0

        action = info["action"]
        direction = signal_direction(action)
        if (is_long and direction != "long") or (is_short and direction != "short"):
            trades.append({
                "ticker": ticker, "hl_coin": hl_coin,
                "action": "close",
                "side": "long" if is_long else "short",
                "reason": f"{action} signal",
            })

    closes = {t["hl_coin"] for t in trades if t["action"] == "close"}
    remaining = {c: p for c, p in open_positions.items() if c not in closes}

    # Pyramid adds on existing winners — these don't count toward max_positions
    for ticker, info in signals.items():
        hl_coin = HL_SYMBOL_MAP[ticker]
        if hl_coin not in remaining:
            continue
        if not info.get("pyramid_added"):
            continue
        # Limit pyramid count
        current_pyramid = pyramid_state.get(hl_coin, 0)
        if current_pyramid >= 2:
            continue
        side = "long" if remaining[hl_coin]["size"] > 0 else "short"
        trades.append({
            "ticker": ticker, "hl_coin": hl_coin,
            "action": f"pyramid_{side}",
            "side": side,
            "reason": f"pyramid add #{current_pyramid + 1} (osc re-entry)",
        })

    slots = max_positions - len(remaining)

    # Open new positions, prioritized by oscillator magnitude
    candidates = []
    for ticker, info in signals.items():
        hl_coin = HL_SYMBOL_MAP[ticker]
        if hl_coin in remaining:
            continue
        action = info["action"]
        if action in ("buy", "hold_long"):
            reason = "buy signal" if action == "buy" else "sync to hold_long"
            candidates.append({
                "ticker": ticker, "hl_coin": hl_coin,
                "action": "open_long", "side": "long",
                "reason": reason,
                "priority": abs(info["osc"]),
            })
        elif action in ("enter_short", "hold_short"):
            reason = "enter_short signal" if action == "enter_short" else "sync to hold_short"
            candidates.append({
                "ticker": ticker, "hl_coin": hl_coin,
                "action": "open_short", "side": "short",
                "reason": reason,
                "priority": abs(info["osc"]),
            })

    candidates.sort(key=lambda c: c["priority"], reverse=True)
    trades.extend(candidates[:slots])
    return trades


def execute_trade(info, exchange, trade: dict, capital: float, leverage: float) -> dict:
    coin = trade["hl_coin"]
    if trade["action"] == "close":
        resp = exchange.market_close(coin)
        return _parse_response(trade, resp, info, coin)

    mid = get_mid_price(info, coin)
    # Pyramid adds use smaller size
    size_pct = PYRAMID_SIZE_PCT if trade["action"].startswith("pyramid_") else POSITION_SIZE_PCT
    notional = capital * size_pct * leverage
    MIN_TRADE_USD = 15
    if notional < MIN_TRADE_USD:
        return {**trade, "status": "skipped", "reason": f"Below minimum trade size (${notional:.2f} < ${MIN_TRADE_USD})"}
    raw_size = notional / mid
    sz_decimals = get_size_decimals(info, coin)
    size = round_size(raw_size, sz_decimals)
    if size <= 0:
        return {**trade, "status": "skipped", "reason": "Size rounded to zero"}

    try:
        exchange.update_leverage(int(leverage), coin, True)
    except Exception as e:
        print(f"Leverage warning for {coin}: {e}")

    is_buy = trade["action"] in ("open_long", "pyramid_long")
    resp = exchange.market_open(coin, is_buy, size)
    return _parse_response(trade, resp, info, coin)


# ── Guardrails ──────────────────────────────────────────────────────────────

def kill_switch_off() -> bool:
    return os.environ.get("AGGRESSIVE_KILL_SWITCH", "ON").upper() == "OFF"


def check_daily_drawdown(state: dict, equity: float, threshold: float) -> tuple[bool, dict]:
    today = dt.date.today().isoformat()
    key = f"day_start_{today}"
    start = state.get(key)
    update = {}
    if not start:
        update[key] = equity
        return False, update
    dd = (equity - start) / start * 100 if start > 0 else 0
    if dd <= -threshold:
        update["halted_today"] = today
        update["halt_reason"] = f"Aggressive DD {dd:.2f}% exceeded {-threshold}%"
        return True, update
    return False, update

TRAIL_PCT = 10.0  # close when price move falls this many points below its best

def get_margins(info, address: str) -> dict:
    """Return {coin: margin used} per open position (for margin-based stops)."""
    try:
        state = info.user_state(address)
        out = {}
        for p in state.get("assetPositions", []):
            pos = p["position"]
            if float(pos["szi"]) != 0:
                out[pos["coin"]] = float(pos["marginUsed"])
        return out
    except Exception as e:
        print(f"Margin lookup failed: {e}")
        return {}
        
def compute_stops(managed_positions: dict, state: dict, trail_pct: float, margins: dict = None):
    """Return (stops, new_peaks). stops = {coin: side} to close now.
    Gains are measured as % of margin used (same basis as Hyperliquid's ROE)."""
    old = state.get("peak_move", {})
    new = {}
    stops = {}
    margins = margins or {}
    for coin, pos in managed_positions.items():
        entry = pos["entry_px"]
        base = margins.get(coin) or 0.0
        if base <= 0:
            base = abs(pos["size"]) * entry  # fall back to position value
        if base <= 0:
            continue
        move = pos["unrealized_pnl"] / base * 100  # % of margin
        prev = old.get(coin)
        if prev and abs(entry - prev["entry"]) / prev["entry"] < 0.001:
            peak = max(prev["peak"], move)
        else:
            peak = max(move, 0.0)  # new position, or entry changed (pyramid add)
        new[coin] = {"peak": peak, "entry": entry}
        if move <= peak - trail_pct:
            stops[coin] = "long" if pos["size"] > 0 else "short"
    return stops, new

STOP_DRY_RUN = False  # True = only log stops, don't close. Set False to go live.


def signal_direction(action: str):
    """Collapse a signal action to 'long', 'short' or None."""
    if action in ("buy", "hold_long"):
        return "long"
    if action in ("enter_short", "hold_short"):
        return "short"
    return None

def get_total_equity(info, address: str) -> float:
    """Total account value. In Unified Account mode the perps value only counts
    collateral in use, so add up spot USDC plus unrealized PNL instead."""
    perp = get_account_equity(info, address)
    try:
        state = info.user_state(address)
        upnl = sum(
            float(p["position"]["unrealizedPnl"]) for p in state.get("assetPositions", [])
        )
        spot = info.spot_user_state(address)
        usdc = sum(
            float(b["total"]) for b in spot.get("balances", []) if b.get("coin") == "USDC"
        )
        total = max(perp, usdc + upnl)
        print(f"Equity check: perps={perp:.2f} spot_usdc={usdc:.2f} upnl={upnl:.2f} -> {total:.2f}")
        return total
    except Exception as e:
        print(f"Equity fallback failed: {e}")
        return perp


# ── Main ────────────────────────────────────────────────────────────────────

def main():
    print(f"Aggressive executor started at {dt.datetime.now(dt.UTC).isoformat()}")

    if kill_switch_off():
        print("Aggressive KILL_SWITCH is OFF — halting")
        sys.exit(0)

    try:
        info, exchange, address = get_client()
    except Exception as e:
        print(f"Client init failed: {e}")
        _send_email([], f"AGGRESSIVE CLIENT INIT FAILED: {e}")
        sys.exit(1)

    state = load_state()
    equity = get_total_equity(info, address)
    threshold = float(os.environ.get("AGGRESSIVE_DD_PCT", "3"))
    halted, state_update = check_daily_drawdown(state, equity, threshold)
    state.update(state_update)

    # CHANGED: a drawdown halt is now close-only instead of exiting
    today = dt.date.today().isoformat()
    close_only = False
    if halted:
        msg = f"Aggressive halted (close-only): {state_update.get('halt_reason')}"
        print(msg)
        _send_email([], msg)
        close_only = True
    elif state.get("halted_today") == today:
        print(f"Already halted today (close-only): {state.get('halt_reason')}")
        close_only = True

    signals = compute_aggressive_signals()
    open_positions = get_open_positions(info, address)
    capital = float(os.environ.get("AGGRESSIVE_CAPITAL", "3000"))
    max_positions = int(os.environ.get("AGGRESSIVE_MAX_POSITIONS", "4"))

    # Filter assets to those listed on this Hyperliquid environment
    available = set(info.all_mids().keys())
    signals = {t: s for t, s in signals.items() if HL_SYMBOL_MAP[t] in available}
    skipped = [t for t in ACTIVE_ASSETS if t not in signals]
    if skipped:
        print(f"Skipping unavailable assets on this env: {skipped}")

    # Ownership tracking with stale-position reconciliation
    owned_coins = set(state.get("owned_coins", []))
    stale_owned = owned_coins - set(open_positions.keys())
    if stale_owned:
        print(f"Dropping stale owned coins (no position on exchange): {stale_owned}")
        owned_coins -= stale_owned

    managed_positions = {c: p for c, p in open_positions.items() if c in owned_coins}

    # Per-coin pyramid state (persisted across runs)
    pyramid_state = state.get("pyramid_state", {})

    # NEW: trailing stop check
    stops, new_peaks = compute_stops(managed_positions, state, TRAIL_PCT, get_margins(info, address))
    state["peak_move"] = new_peaks
    peak_view = {c: round(v["peak"], 1) for c, v in new_peaks.items()}
    print(f"Trailing peaks (% price move): {peak_view}")
    if stops:
        note = " (dry run, no action)" if STOP_DRY_RUN else ""
        print(f"Trailing stop hit: {sorted(stops)}{note}")
    if STOP_DRY_RUN:
        stops = {}

    # NEW: coins stopped out earlier stay blocked until their signal direction changes
    stopped = state.get("stopped", {})
    for ticker, sig in signals.items():
        coin = HL_SYMBOL_MAP[ticker]
        if coin in stopped and signal_direction(sig["action"]) != stopped[coin]:
            stopped.pop(coin)

    # NEW: hide stopped and blocked coins from decide_trades so they don't reopen
    blocked = set(stopped) | set(stops)
    decide_signals = {t: s for t, s in signals.items() if HL_SYMBOL_MAP[t] not in blocked}
    decide_positions = {c: p for c, p in managed_positions.items() if c not in stops}

    trades = decide_trades(decide_signals, decide_positions, max_positions, pyramid_state)

    # NEW: turn stop-outs into normal close trades
    coin_to_ticker = {v: k for k, v in HL_SYMBOL_MAP.items()}
    stop_trades = []
    for coin, side in stops.items():
        ticker = coin_to_ticker.get(coin)
        if ticker is None:
            continue
        sig = signals.get(ticker)
        stop_trades.append({
            "ticker": ticker, "hl_coin": coin,
            "action": "close", "side": side,
            "reason": f"trailing stop ({TRAIL_PCT:.0f}% from peak)",
            "stop_dir": signal_direction(sig["action"]) if sig else None,
        })
    trades = stop_trades + trades

    # NEW: during a halt, allow closes only
    if close_only:
        trades = [t for t in trades if t["action"] == "close"]

    print(f"Decided on {len(trades)} aggressive trade(s) (own {len(owned_coins)} position(s))")

    results = []
    for trade in trades:
        # Aggressive leverage: 4x for large cap (capped at 3x by HL), 1.5x for mid cap
        profile = get_asset_profile(trade["ticker"])
        leverage = min(4.0, profile["max_bull_leverage"] * 1.33)  # bumped from standard
        result = execute_trade(info, exchange, trade, capital, leverage)
        results.append(result)
        print(f"  {result['ticker']} {result['action']}: {result.get('status')} | {result.get('error', '')}")
        if result.get("status") == "filled":
            coin = result["hl_coin"]
            if result["action"] == "close":
                owned_coins.discard(coin)
                pyramid_state.pop(coin, None)
                new_peaks.pop(coin, None)  # NEW
                if result.get("stop_dir"):  # NEW
                    stopped[coin] = result["stop_dir"]
            elif result["action"].startswith("pyramid_"):
                pyramid_state[coin] = pyramid_state.get(coin, 0) + 1
            else:
                owned_coins.add(coin)
                pyramid_state[coin] = 0

    history = state.get("history", [])
    for r in results:
        history.append({
            "timestamp": dt.datetime.now(dt.UTC).isoformat(),
            **{k: v for k, v in r.items() if k != "raw"},
        })
    state["history"] = history[-500:]
    state["last_equity"] = equity
    state["last_run"] = dt.datetime.now(dt.UTC).isoformat()
    state["owned_coins"] = sorted(owned_coins)
    state["pyramid_state"] = pyramid_state
    state["stopped"] = stopped  # NEW
    latest = get_open_positions(info, address)
    state["open_positions"] = {c: p for c, p in latest.items() if c in owned_coins}
    state["last_signals"] = signals
    save_state(state)

    summary = f"{len(results)} aggressive trade(s) | Equity: ${equity:,.2f}"
    if results:
        _send_email(results, summary)
        _send_telegram(results, summary)
    print("Done")


if __name__ == "__main__":
    main()

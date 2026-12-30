"""Portfolio rules. Pure functions on plain dicts: no network, files or clock.

One session is handled in two steps:
  open_session   applies splits and dividends, then fills earlier decisions at the opening price
  close_session  marks at the closing price and decides sales for the next opening

An order is only filled in a session that opened after the order was decided, so a late run
can never trade at a price that was already known.
"""

from datetime import date, timedelta

# A move outside this range since the last price may be a split the source has not recorded
JUMP_LOW, JUMP_HIGH = 0.72, 1.40
DELISTED_AFTER = 5   # sessions without a price before the SEC is asked about a delisting


def new_portfolio(name, kind, cash, slots, cost, trail=None, max_weight=None, max_days=None):
    return {"name": name, "kind": kind, "cash": float(cash), "slots": slots, "cost": cost, "trail": trail,
            "max_weight": max_weight, "max_days": max_days, "positions": {}, "orders": [],
            "value": float(cash), "peak": float(cash), "brake_peak": float(cash), "paused_until": None,
            "halted": False}


def value(p):
    return p["cash"] + sum(x["shares"] * x["last"] for x in p["positions"].values())


def _jump(price, last):
    return not JUMP_LOW < price / last < JUMP_HIGH


def _apply_events(p, session, bars, trades):
    for key, x in list(p["positions"].items()):
        bar = bars.get(x["ticker"])
        if not bar:
            continue
        if bar.get("split"):
            r = bar["split"]
            x["shares"] *= r
            for f in ("last", "high", "entry"):
                x[f] /= r
        if bar.get("dividend"):
            amount = x["shares"] * bar["dividend"]
            if p["kind"] == "index":
                x["shares"] += amount / bar["open"]
            else:
                p["cash"] += amount
                x["dividends"] = x.get("dividends", 0.0) + amount
                trades.append(_trade(p, session, "DIVIDEND", key, x["shares"], bar["dividend"], "utbytte"))


def _trade(p, session, action, key, shares, price, reason):
    return {"session": session, "portfolio": p["name"], "action": action, "ticker": key,
            "shares": round(shares, 6), "price": round(price, 4), "reason": reason}


def settle(p, session, key, per_share, reason):
    """Pay out a position that no longer trades."""
    x = p["positions"].pop(key)
    p["cash"] += x["shares"] * per_share
    p["orders"] = [o for o in p["orders"] if o["key"] != key]
    return _trade(p, session, "SETTLED", key, x["shares"], per_share, reason)


def open_session(p, session, opened_at, bars, spy_open=None):
    """Apply splits/dividends and fill orders decided before the opening. Returns trades."""
    trades = []
    _apply_events(p, session, bars, trades)
    waiting = [o for o in p["orders"] if o["decided_at"] >= opened_at]
    ready = [o for o in p["orders"] if o["decided_at"] < opened_at]
    total = value(p)
    buys_left = sum(o["side"] == "BUY" for o in ready)
    for o in sorted(ready, key=lambda o: o["side"] == "BUY"):   # sales first
        bar = bars.get(o["ticker"])
        price = bar and bar.get("open")
        key = o["key"]
        if o["side"] == "BUY":
            share = p["cash"] / buys_left / (1 + p["cost"])     # the last purchases share what is left
            buys_left -= 1
            if not price or key in p["positions"]:
                trades.append(_trade(p, session, "SKIPPED", key, 0, price or 0, "ingen åpningskurs"))
                continue
            if o["ref_price"] and _jump(price, o["ref_price"] / (bar.get("split") or 1)):
                trades.append(_trade(p, session, "SKIPPED", key, 0, price, "uvanlig kurshopp før kjøpet"))
                continue
            target = total / p["slots"]
            amount = min(target, share)
            if amount < 0.3 * target:
                trades.append(_trade(p, session, "SKIPPED", key, 0, price, "for lite kontanter"))
                continue
            p["cash"] -= amount * (1 + p["cost"])
            p["positions"][key] = {"ticker": o["ticker"], "shares": amount / price, "entry": price, "last": price,
                                   "high": price, "buy_date": session, "spy_entry": spy_open, "missing": 0,
                                   **o.get("info", {})}
            trades.append(_trade(p, session, "BUY", key, amount / price, price, o["reason"]))
        elif key in p["positions"]:
            x = p["positions"][key]
            if not price:
                waiting.append(o)
                continue
            if _jump(price, x["last"]) and x.get("check_session") is None and o["side"] == "SELL":
                waiting.append(o)       # hold a split-like opening until the close has been checked
                continue
            shares = x["shares"]
            if o["side"] == "TRIM":
                shares = max(0.0, x["shares"] - p["max_weight"] * total / price)
            if shares <= 0:
                continue
            p["cash"] += shares * price * (1 - p["cost"])
            x["shares"] -= shares
            if o["side"] == "SELL":
                del p["positions"][key]
            trades.append(_trade(p, session, o["side"], key, shares, price, o["reason"]))
    p["orders"] = waiting
    return trades


def close_session(p, session, decided_at, bars, brake, bad_accounts=(), spy_close=None):
    """Mark at the close and decide sales for the next opening. Returns (warnings)."""
    warnings = []
    for key, x in p["positions"].items():
        bar = bars.get(x["ticker"])
        price = bar and bar.get("close")
        if not price:
            x["missing"] += 1
            warnings.append(("no_price", x["ticker"], x["missing"]))
            continue
        x["missing"] = 0
        if _jump(price, x["last"]) and x.get("check_session") is None:
            x["check_session"] = session
            warnings.append(("jump", x["ticker"], round(price / x["last"] - 1, 3)))
            continue
        x["check_session"] = None
        x["last"] = price
        x["high"] = max(x["high"], price)

    p["value"] = total = value(p)
    _update_brake(p, session, total, brake)
    if p["kind"] in ("index", "mirror"):
        return warnings

    pending = {o["key"] for o in p["orders"] if o["side"] in ("SELL", "TRIM")}
    for key, x in p["positions"].items():
        if key in pending or x["missing"] or x.get("check_session"):
            continue
        reason = None
        if x["last"] <= x["high"] * (1 - p["trail"]):
            reason = f"{p['trail']:.0%} under høyeste sluttkurs"
        elif x["ticker"] in bad_accounts:
            reason = "underskudd og negativ kontantstrøm to kvartaler på rad"
        elif p["max_days"] and _days(x["buy_date"], session) >= p["max_days"] and spy_close and x.get("spy_entry"):
            own = (x["last"] * x["shares"] + x.get("dividends", 0)) / (x["entry"] * x["shares"])
            if own < spy_close / x["spy_entry"]:
                reason = "bak S&P 500 etter tolv måneder"
        if reason:
            p["orders"].append(_order("SELL", key, x["ticker"], decided_at, reason, x["last"]))
        elif p["max_weight"] and x["shares"] * x["last"] > p["max_weight"] * total * 1.0001:
            p["orders"].append(_order("TRIM", key, x["ticker"], decided_at, "over taket på 25 %", x["last"]))
    return warnings


def _days(a, b):
    return (date.fromisoformat(b) - date.fromisoformat(a)).days


def _order(side, key, ticker, decided_at, reason, ref_price, info=None):
    o = {"side": side, "key": key, "ticker": ticker, "decided_at": decided_at, "reason": reason,
         "ref_price": ref_price}
    if info:
        o["info"] = info
    return o


def _update_brake(p, session, total, brake):
    p["peak"] = max(p["peak"], total)
    if p["kind"] in ("index", "mirror"):
        return
    if p["paused_until"] and session >= p["paused_until"]:
        p["paused_until"] = None
        p["brake_peak"] = total      # buy again whatever the market looks like
    p["brake_peak"] = max(p["brake_peak"], total)
    if not p["paused_until"] and total <= p["brake_peak"] * (1 - brake["drawdown"]):
        p["paused_until"] = (date.fromisoformat(session) + timedelta(days=brake["pause_days"])).isoformat()
    if total <= p["peak"] * (1 - brake["halt_drawdown"]):
        p["halted"] = True


def can_buy(p):
    # A draw is never halted for good: that would make it easier to beat
    return not p["paused_until"] and not (p["halted"] and p["kind"] != "lottery")


def free_slots(p):
    leaving = {o["key"] for o in p["orders"] if o["side"] == "SELL"}
    coming = {o["key"] for o in p["orders"] if o["side"] == "BUY"}
    return p["slots"] - len(set(p["positions"]) - leaving) - len(coming)


def plan_buys(p, ranked, decided_at, max_per_group, limit):
    """Order the first `limit` acceptable candidates. ranked: dicts with ticker, group, price, reason, info."""
    if not can_buy(p):
        return []
    leaving = {o["key"] for o in p["orders"] if o["side"] == "SELL"}
    groups, taken = {}, set(p["positions"])
    for key, x in p["positions"].items():
        if key not in leaving:
            groups[x.get("group")] = groups.get(x.get("group"), 0) + 1
    for o in p["orders"]:
        if o["side"] == "BUY":
            taken.add(o["key"])
            g = o["info"].get("group")
            groups[g] = groups.get(g, 0) + 1
    room, made = min(limit, free_slots(p)), []
    for c in ranked:
        if len(made) >= room:
            break
        if c["ticker"] in taken or groups.get(c["group"], 0) >= max_per_group:
            continue
        made.append(_order("BUY", c["ticker"], c["ticker"], decided_at, c["reason"], c["price"],
                           {"group": c["group"], **c.get("info", {})}))
        taken.add(c["ticker"])
        groups[c["group"]] = groups.get(c["group"], 0) + 1
    p["orders"] += made
    return made

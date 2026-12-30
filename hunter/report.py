"""Messages to Tarjei, in plain Norwegian."""

from datetime import date, timedelta

from hunter import common

NAMES = {"jeger": "Jegerboten", "speider": "AI-speideren"}
VERB = {"BUY": "Kjøpte", "SELL": "Solgte", "TRIM": "Solgte litt av", "SETTLED": "Fikk oppgjør for", "SKIPPED": "Kjøpte ikke"}


def pct(x):
    return f"{x * 100:+.1f} %".replace(".", ",")


def daily(state, trades, notes, since):
    """Only sent when something happened."""
    lines = [f"{NAMES[t['portfolio']]}: {VERB[t['action']]} {t['ticker']} til ${t['price']:.2f}. {t['reason']}"
             for t in trades if t["portfolio"] in NAMES and t["action"] in VERB]
    for name in NAMES:
        for o in state["portfolios"].get(name, {}).get("orders", []):
            if o["decided_at"] < since:
                continue
            word = {"BUY": "Kjøper", "SELL": "Selger", "TRIM": "Selger litt av"}[o["side"]]
            lines.append(f"{NAMES[name]}: {word} {o['ticker']} ved neste åpning. {o['reason']}")
    if notes or lines:
        common.alert("\n".join([f"Børsdag {state['last_session']}", *notes, *lines]))


def monthly(cfg, state):
    last_month = (date.fromisoformat(state["last_session"]).replace(day=1) - timedelta(days=1)).strftime("%Y-%m")
    ps, cash = state["portfolios"], cfg["start_cash"]
    out = [f"Månedsrapport per {state['last_session']}" + ("" if state["real"] else " (prøvekjøring, teller ikke)")]
    for name, prefix in (("jeger", "lodd-"), ("speider", "speiderlodd-")):
        if name not in ps:
            continue
        p, draws = ps[name], [x["value"] for n, x in ps.items() if n.startswith(prefix)]
        out.append(f"\n{NAMES[name]}: ${p['value']:,.0f} ({pct(p['value'] / cash - 1)}), største fall nå "
                   f"{pct(p['value'] / p['peak'] - 1)}. Slår {sum(v < p['value'] for v in draws)} av {len(draws)} loddtrekninger.")
        for key, x in sorted(p["positions"].items(), key=lambda kv: -kv[1]["shares"] * kv[1]["last"]):
            out.append(f"  {key}: {pct(x['last'] / x['entry'] - 1)}, {x['shares'] * x['last'] / p['value']:.0%} av porteføljen")
    out.append("")
    for name, text in (("SPY", "S&P 500-fond"), ("IJR", "Fond med små selskaper"), ("speider-sektorfond", "Sektorfond kjøpt med speideren")):
        if name in ps:
            out.append(f"{text}: {pct(ps[name]['value'] / cash - 1)}")
    out.append(f"\nKostnad i {last_month}: AI ${common.spent('ai', last_month):.2f} av ${cfg['ai']['monthly_cap_usd']}, "
               f"X ${common.spent('x', last_month):.2f} av ${cfg['x']['monthly_cap_usd']}.")
    common.alert("\n".join(out))

"""Run jegerboten:  python -m hunter.bot daily | news | check | resume | start | start --real

daily  after the close: handles every session since the last run, then plans purchases
news   three times a day: warns about owned stocks and can postpone a candidate
check  the AI reads and scores ten candidates, for a check by hand. Buys nothing
resume lifts the stop after a 50 % fall
start  creates the portfolios. --real archives the trial and starts the measurement
"""

import hashlib
import os
import random
import shutil
import sys
from datetime import date, timedelta

import requests

from hunter import ai, common, engine, news, prices, report, sec, universe, xapi
from modules.corporate_actions import load_mergers
from modules.exchange_calendar import last_completed_session, nth_session_after, session_open_utc
from modules.market_data import StalePriceDataError

PROBLEMS = (ai.AIError, common.BudgetError, sec.SecError, xapi.XError, StalePriceDataError,
            requests.RequestException)
MAX_UNREAD_REPORTS = 0.30


def stamp():
    return common.utc_now().isoformat(timespec="seconds")


def week(session):
    y, w, _ = date.fromisoformat(session).isocalendar()
    return f"{y}-{w:02d}"


# ---------------------------------------------------------------- start

def new_state(cfg, session, real):
    cash, cost, h, s, n = cfg["start_cash"], cfg["cost_per_trade"], cfg["hunter"], cfg["scout"], cfg["lotteries"]
    ps = [engine.new_portfolio("jeger", "hunter", cash, h["slots"], cost, h["trail"], h["max_weight"])]
    ps += [engine.new_portfolio(f"lodd-{j:03d}", "lottery", cash, h["slots"], cost, h["trail"], h["max_weight"])
           for j in range(n)]
    if s["enabled"]:
        ps += [engine.new_portfolio("speider", "scout", cash, s["slots"], cost, s["trail"], s["max_weight"], s["max_days"]),
               engine.new_portfolio("speider-sektorfond", "mirror", cash, s["slots"], cost)]
        ps += [engine.new_portfolio(f"speiderlodd-{j:03d}", "lottery", cash, s["slots"], cost, s["trail"],
                                    s["max_weight"], s["max_days"]) for j in range(n)]
    for t in prices.BENCHMARKS:
        p = engine.new_portfolio(t, "index", cash, 1, 0.0)
        p["orders"] = [{"side": "BUY", "key": t, "ticker": t, "decided_at": stamp(), "reason": "målestokk",
                        "ref_price": None, "info": {}}]
        ps.append(p)
    return {"version": 1, "real": real, "seed": session, "started": session, "last_session": session,
            "month": None, "buy_week": None, "buy_month": None, "x_full": None, "scout_week": None, "accounts_week": None, "social_day": None,
            "bad_accounts": [], "plan": None, "portfolios": {p["name"]: p for p in ps}}


def start(cfg, real=False):
    if common.load("state.json") is not None:
        if not real:
            raise SystemExit("Boten er allerede startet. Bruk --real for å starte målingen på nytt.")
        old = common.DATA / "archive" / common.utc_now().strftime("%Y-%m-%d-%H%M%S")
        old.mkdir(parents=True)
        for f in common.DATA.iterdir():
            if f.is_file() and f.name not in ("costs.jsonl", "notes.json"):   # money spent still counts
                shutil.move(str(f), str(old / f.name))
    state = new_state(cfg, last_completed_session(), real)
    common.save("state.json", state)
    common.alert(f"Startet {'målingen' if real else 'prøvekjøringen'} med ${cfg['start_cash']} i lekepenger.")


# ---------------------------------------------------------------- the daily run

def sessions_after(last, target):
    out = []
    while last < target:
        last = nth_session_after(last, 1)
        if last <= target:
            out.append(last)
    return out


def held(state, *kinds):
    out = {}
    for p in state["portfolios"].values():
        if not kinds or p["kind"] in kinds:
            for x in p["positions"].values():
                out[x["ticker"]] = x.get("cik")
    return out


def record(trades):
    """Append trades once, also when a run is repeated after a crash."""
    key = lambda t: (t["session"], t["portfolio"], t["action"], t["ticker"])   # noqa: E731
    known = {key(t) for t in common.read_log("trades.jsonl")}
    for t in trades:
        if key(t) not in known:
            common.log("trades.jsonl", t)


def run_daily(cfg):
    state = common.load("state.json")
    if state is None:
        raise SystemExit("Boten er ikke startet ennå (kjør start).")
    target = last_completed_session()
    todo = sessions_after(state["last_session"], target)
    trades, notes, began = [], [], stamp()
    if todo:
        tickers = set(held(state)) | set(prices.BENCHMARKS)
        tickers |= {o["ticker"] for p in state["portfolios"].values() for o in p["orders"]}
        tickers |= {c["ticker"] for c in (state["plan"] or {}).get("candidates", [])}
        first = (date.fromisoformat(state["last_session"]) - timedelta(days=7)).isoformat()
        try:
            frames = prices.fetch_ready(sorted(tickers), first, target)
        except StalePriceDataError as exc:
            if os.environ.get("HUNTER_LAST_ATTEMPT") == "false":
                print(f"{exc}. Reservekjøringen prøver igjen.")
                return
            raise
        for session in todo:
            trades += handle_session(cfg, state, session, prices.bars_for(frames, session), notes)
        for c in (state["plan"] or {}).get("candidates", []):
            bar = prices.bars_for({c["ticker"]: frames[c["ticker"]]}, target) if c["ticker"] in frames else {}
            c["price"] = bar[c["ticker"]]["close"] if bar else None
        record(trades)
        save_history(state)
        common.save("state.json", state)
    problems = plan(cfg, state, target)
    report.daily(state, trades, notes, began)
    if problems:
        common.alert("Noe gikk ikke som det skulle. Boten prøver igjen ved neste kjøring:\n- " + "\n- ".join(problems))
        raise SystemExit(1)


def handle_session(cfg, state, session, bars, notes):
    trades, missing = [], {}
    opened, decided = session_open_utc(session).isoformat(timespec="seconds"), stamp()
    ps = state["portfolios"]
    trades += settle_mergers(state, session)
    index = ps["SPY"]
    for p in sorted(ps.values(), key=lambda p: p["kind"] != "index"):   # the comparison is bought first
        spy_open = _index_value(index, bars["SPY"]["open"])
        trades += engine.open_session(p, session, opened, bars, spy_open)
    spy_close = _index_value(index, bars["SPY"]["close"])
    refresh_accounts(state, session, notes)
    for p in ps.values():
        paused, halted = p["paused_until"], p["halted"]
        by_accounts = p["name"] == "jeger" or p["name"].startswith("lodd-")     # the scout may own loss makers
        for kind, ticker, detail in engine.close_session(p, session, decided, bars, cfg["brake"],
                                                         state["bad_accounts"] if by_accounts else [],
                                                         spy_close):
            if kind == "no_price":
                missing[ticker] = max(missing.get(ticker, 0), detail)
                if p["kind"] in ("hunter", "scout") and detail == 1:
                    notes.append(f"{ticker} mangler kurs for {session}. Den beholdes til siste kjente kurs.")
            elif p["kind"] in ("hunter", "scout"):
                notes.append(f"{ticker} endret seg {detail:+.0%} på én dag. Kontrolleres mot neste sluttkurs før noe selges.")
        if p["kind"] in ("hunter", "scout"):
            if p["halted"] and not halted:
                notes.append(f"STOPP: {p['name']} har falt 50 % fra toppen. Ingen nye kjøp før du har bestemt hva som skal skje.")
            elif p["paused_until"] and not paused:
                notes.append(f"{p['name']} har falt 40 %. Nye kjøp stopper til {p['paused_until']}.")
    trades += settle_delisted(state, session, missing, notes)
    if "speider" in ps:
        mirror_sales(ps, decided)
    state["last_session"] = session
    return trades


def _index_value(p, price):
    """Value of the S&P 500 comparison with dividends. Falls back to the price before it is bought."""
    x = p["positions"].get("SPY")
    return p["cash"] + x["shares"] * price if x and price else price


def settle_mergers(state, session):
    out = []
    for m in load_mergers():
        for p in state["portfolios"].values():
            for key, x in list(p["positions"].items()):
                if x["ticker"] == m["ticker"] and x["buy_date"] < str(m["effective_date"]) <= session:
                    pay = m["cash_per_share"] + m.get("stock_ratio", 0) * m.get("stock_price", 0)
                    out.append(engine.settle(p, session, key, pay, "oppkjøp"))
    return out


def settle_delisted(state, session, missing, notes):
    """A stock without prices is only paid out when the SEC has a notice that it left the exchange."""
    out, ciks = [], held(state)
    for ticker, days in missing.items():
        if days < engine.DELISTED_AFTER or days % engine.DELISTED_AFTER or not ciks.get(ticker):
            continue
        since = (date.fromisoformat(session) - timedelta(days=days * 2 + 20)).isoformat()
        try:
            gone = sec.filings(sec.submissions(ciks[ticker]), ("25", "25-NSE", "15-12B", "15-12G"), since)
        except sec.SecError as exc:
            notes.append(f"{ticker} har manglet kurs i {days} børsdager, og SEC svarte ikke: {exc}")
            continue
        if not gone:
            if ticker in held(state, "hunter", "scout"):
                notes.append(f"{ticker} har manglet kurs i {days} børsdager uten melding om at den har forlatt børsen. Må sjekkes.")
            continue
        for p in state["portfolios"].values():
            for key, x in list(p["positions"].items()):
                if x["ticker"] == ticker:
                    out.append(engine.settle(p, session, key, x["last"], "tatt av børs, siste kurs"))
                    if p["kind"] in ("hunter", "scout"):
                        notes.append(f"{ticker} er tatt av børs og gjort opp til siste kurs, {x['last']:.2f}. Sjekk vilkårene.")
    return out


def refresh_accounts(state, session, notes):
    """Once a week: which owned companies have had two loss-making quarters in a row?"""
    if state["accounts_week"] == week(session):
        return
    bad, unknown = [], []
    owned = held(state, "hunter", "lottery")
    own = {x["ticker"] for n, p in state["portfolios"].items() if n == "jeger" or n.startswith("lodd-")
           for x in p["positions"].values()}
    for t in sorted(own):
        try:
            if owned[t] and sec.key_figures(sec.company_facts(owned[t]), session)["two_bad_quarters"]:
                bad.append(t)
        except sec.SecError:
            unknown.append(t)
            if t in state["bad_accounts"]:
                bad.append(t)
    state["bad_accounts"] = bad
    if unknown and len(unknown) > 0.1 * len(own):
        notes.append(f"Regnskapene til {len(unknown)} av {len(own)} selskaper kunne ikke kontrolleres. Prøver igjen.")
    else:
        state["accounts_week"] = week(session)


def mirror_sales(ps, decided):
    """The sector fund bought with a scout stock is sold with it."""
    scout, funds = ps["speider"], ps["speider-sektorfond"]
    selling = {o["key"] for o in scout["orders"] if o["side"] == "SELL"}
    keep = (set(scout["positions"]) - selling) | {o["key"] for o in scout["orders"] if o["side"] == "BUY"}
    funds["orders"] = [o for o in funds["orders"] if o["side"] != "BUY" or o["key"].split(":")[1] in keep]
    pending = {o["key"] for o in funds["orders"]}
    for key, x in funds["positions"].items():
        if key.split(":")[1] not in keep and key not in pending:
            funds["orders"].append({"side": "SELL", "key": key, "ticker": x["ticker"], "decided_at": decided,
                                    "reason": "speideren solgte aksjen", "ref_price": x["last"]})


def save_history(state):
    ps, session = state["portfolios"], state["last_session"]
    row = {"session": session, "real": state["real"]}
    for name in ("jeger", "speider", "speider-sektorfond", "SPY", "IJR"):
        if name in ps:
            row[name] = round(ps[name]["value"], 2)
    for prefix, me in (("lodd-", "jeger"), ("speiderlodd-", "speider")):
        draws = sorted(p["value"] for n, p in ps.items() if n.startswith(prefix))
        if draws:
            row[prefix + "midt"] = round(draws[len(draws) // 2], 2)
            row[me + "-slår"] = sum(v < ps[me]["value"] for v in draws)
    if not any(r["session"] == session for r in common.read_log("history.jsonl")):
        common.log("history.jsonl", row)


# ---------------------------------------------------------------- planning

def plan(cfg, state, session):
    """Monthly choice, purchases, X and the scout. Each part is saved, so a failure is retried alone."""
    problems = []

    def attempt(text, step):
        try:
            step()
        except PROBLEMS as exc:
            problems.append(f"{text}: {exc}")
        common.save("state.json", state)

    if state["month"] != session[:7]:
        attempt("Månedens valg", lambda: monthly_choice(cfg, state, session, problems))
    attempt("Kjøp", lambda: buy_round(cfg, state, session))
    scout_day = nth_session_after(session, 1)[:10]
    last_of_week = week(scout_day) != week(session)
    if (last_of_week or date.fromisoformat(session).weekday() == 1) and state["social_day"] != session:
        attempt("X", lambda: read_x_within_cap(cfg, state, session, last_of_week))
    if last_of_week and "speider" in state["portfolios"] and cfg["ai_enabled"] and state["scout_week"] != week(session):
        attempt("Speideren", lambda: scout(cfg, state, session))
    return problems


def monthly_choice(cfg, state, session, problems):
    rules = cfg["universe"]
    companies, remarks = universe.base_list(rules["indexes"] + [500])
    if remarks:
        common.alert("\n".join(remarks))
    results = universe.examine(companies, session, rules)
    base = [c for c in universe.candidates(results) if companies[c["ticker"]]["index"] in rules["indexes"]]
    if len(base) < cfg["hunter"]["slots"] * 1.5:
        raise sec.SecError(f"bare {len(base)} selskaper består kravene, så noe er trolig galt med dataene")
    common.save("pool.json", {t: {"sector": r["sector"], "market_cap": r["market_cap"], "cik": r["cik"]}
                              for t, r in results.items() if r.get("market_cap")})

    found = []
    if cfg["ai_enabled"]:
        found = find_companies(cfg, companies, session, problems)
        scores = score_candidates(cfg, base + found)
        common.log("scores.jsonl", {"session": session, "scores": scores, "found_by_ai": [c["ticker"] for c in found]})
        log_insiders(base + found, session)
    names = {c["ticker"] for c in found}
    state["plan"] = {"month": session[:7], "candidates": [
        {"ticker": c["ticker"], "name": c["name"], "group": c["sector"], "price": c["price"], "base": c["ticker"] not in names,
         "score": scores[c["ticker"]]["score"] if cfg["ai_enabled"] else None,
         "why": scores[c["ticker"]]["reason"] if cfg["ai_enabled"] else "loddtrekning i prøveperioden",
         "info": {"cik": c["cik"], "found_by_ai": c["ticker"] in names}} for c in base + found]}
    state["month"] = session[:7]
    common.save("blocked.json", {})
    if any(p["positions"] for p in state["portfolios"].values() if p["kind"] != "index"):
        report.monthly(cfg, state)


def _check_outside(cfg, tips, session, rules, known=()):
    """Run tips from the AI through the same requirements. Returns the results by ticker."""
    ciks = sec.cik_map()
    todo = {}
    for x in tips:
        t = x["ticker"].strip().upper().replace(".", "-").lstrip("$")
        if t not in known:
            todo[t] = {"name": x["name"], "sector": x["sector"], "cik": ciks.get(t), "check_sic": True}
    return universe.examine(todo, session, rules, min_share=0.0) if todo else {}


def find_companies(cfg, companies, session, problems):
    try:
        tips = ai.discover(cfg["ai"])
    except (ai.AIError, common.BudgetError) as exc:
        problems.append(f"Leting etter nye selskaper: {exc}")   # the base list is enough to go on
        return []
    results = _check_outside(cfg, tips["companies"], session, cfg["universe"], companies)
    common.log("discoveries.jsonl", {"session": session, "tips": tips["companies"], "watchlist": tips["watchlist"],
                                     "fails": {t: r["fails"] for t, r in results.items()}})
    return universe.candidates(results)


def score_candidates(cfg, companies):
    """Read reports that are new since last time, then compare all candidates."""
    notes, unread = common.load("notes.json", {}), []
    cap = cfg["ai"]["monthly_cap_usd"] - cfg["ai"]["reserve_usd"]
    for c in companies:
        t = c["ticker"]
        try:
            latest = sec.filings(sec.submissions(c["cik"]), ("10-K", "10-Q"))[:1]
            if not latest:
                raise sec.SecError("fant ingen rapport")
            f, old = latest[0], notes.get(t)
            if old and old["filing"] == f["accessionNumber"]:
                continue
            common.check_budget("ai", 0.40, cap)
            text, gaps = sec.report_text(c["cik"], f)
            note = ai.read_report(c, f, text, gaps, old and old["note"], cfg["ai"])
            notes[t] = {"filing": f["accessionNumber"], "form": f["form"], "filed": f["filingDate"], "gaps": gaps, "note": note}
            common.save("notes.json", notes)
        except (sec.SecError, common.BudgetError) as exc:
            unread.append(f"{t} ({exc})")
    if sum(c["ticker"] not in notes for c in companies) > MAX_UNREAD_REPORTS * len(companies):
        raise ai.AIError(f"{len(unread)} av {len(companies)} rapporter kunne ikke leses, blant annet {unread[0]}")
    if unread:
        common.alert(f"Vurdert uten den nyeste rapporten: {len(unread)} selskaper, blant annet " + ", ".join(unread[:5]))
    return ai.score(companies, notes, cfg["ai"])


def log_insiders(companies, session):
    """Only logged. Never used in scores or purchases."""
    since, rows, failed = (date.fromisoformat(session) - timedelta(days=31)).isoformat(), {}, []
    for c in companies:
        try:
            bought = sec.insider_purchases(c["cik"], sec.submissions(c["cik"]), since)
            if bought:
                rows[c["ticker"]] = bought
        except (sec.SecError, ValueError, SyntaxError):
            failed.append(c["ticker"])
    common.log("insiders.jsonl", {"session": session, "purchases": rows, "failed": failed})


def draw(seed, ticker):
    """A fixed random number per draw and stock, so one missing company does not change all the others."""
    return hashlib.sha256(f"{seed}|{ticker}".encode()).hexdigest()


def _ranked(cands, order=None, seed=None):
    rows = [c for c in cands if c.get("price")]
    if seed is not None:
        rows.sort(key=lambda c: draw(seed, c["ticker"]))
    else:
        rows.sort(key=order)
    return [{"ticker": c["ticker"], "group": c["group"], "price": c["price"], "info": c["info"],
             "reason": "loddtrekning" if seed is not None else f"{c['score']} poeng: {c['why']}"} for c in rows]


def in_startup(cfg, state, session):
    return (date.fromisoformat(session) - date.fromisoformat(state["started"])).days < cfg["hunter"]["startup_days"]


def buy_round(cfg, state, session):
    """Five purchases a week in the first four weeks, afterwards only once a month."""
    plan_, h = state["plan"], cfg["hunter"]
    if not plan_ or plan_["month"] != session[:7]:
        return
    if in_startup(cfg, state, session):
        limit = h["startup_buys_per_week"]
        if state["buy_week"] == week(session):
            return
    else:
        limit = h["slots"]
        if state["buy_month"] == plan_["month"]:
            return
    blocked, now = common.load("blocked.json", {}), stamp()
    cands = plan_["candidates"]
    for name, p in state["portfolios"].items():
        if name == "jeger":
            mine = [c for c in cands if c["ticker"] not in blocked]
            if cfg["ai_enabled"]:
                ranked = _ranked(mine, order=lambda c: (-c["score"], c["ticker"]))
            else:
                ranked = _ranked(mine, seed=f"{state['seed']}-jeger-{plan_['month']}")
        elif name.startswith("lodd-"):
            ranked = _ranked([c for c in cands if c["base"]], seed=f"{state['seed']}-{name}-{plan_['month']}")
        else:
            continue
        engine.plan_buys(p, ranked, now, h["max_per_group"], limit)
    state["buy_week"], state["buy_month"] = week(session), plan_["month"]


# ---------------------------------------------------------------- X and the scout

def read_x_within_cap(cfg, state, session, accounts):
    try:
        read_x(cfg, state, session, accounts)
    except common.BudgetError as exc:        # planned: reading stops until next month
        if state["x_full"] != session[:7]:
            common.alert(f"{exc}. X leses ikke mer denne måneden.")
        state["x_full"] = session[:7]


def read_x(cfg, state, session, accounts):
    """Counts for the candidates twice a week, and the chosen accounts once a week."""
    if not xapi.ready() or not cfg["ai_enabled"]:
        return
    cap, plan_ = cfg["x"]["monthly_cap_usd"], state["plan"] or {"candidates": []}
    state["social_day"] = session           # a failure halfway must not be paid for twice
    if accounts and cfg["x"]["accounts"]:
        known, posts, failed = common.load("x_accounts.json", {}), [], []
        for name in cfg["x"]["accounts"]:
            try:
                posts += xapi.account_posts(name, known, cap)
            except xapi.XError as exc:
                failed.append(f"{name} ({exc})")
        if posts:
            common.log("x_mentions.jsonl", {"session": session, "mentions": ai.account_notes(posts, cfg["ai"])})
        common.save("x_accounts.json", known)
        if failed:
            common.alert("Disse X-kontoene kunne ikke leses: " + ", ".join(failed))
    counts = {}
    for c in plan_["candidates"]:
        counts[c["ticker"]] = xapi.daily_counts(c["ticker"], cap)
    spikes = {}
    for t, n in counts.items():
        if xapi.is_spike(n):
            posts = xapi.search(f"${t}", 50, cap, "topp")
            if posts:
                spikes[t] = {**ai.explain_spike(t, posts, cfg["ai"]), "post_ids": [p["id"] for p in posts]}
    common.log("x_counts.jsonl", {"session": session, "counts": counts, "spikes": spikes})


def scout(cfg, state, session):
    """Themes, companies, fixed checks, then orders for the next opening."""
    ps, rules = state["portfolios"], cfg["scout"]
    since = (date.fromisoformat(session) - timedelta(days=7)).isoformat()
    recent = lambda name: [r for r in common.read_log(name) if r["logged_at"] >= since]   # noqa: E731
    material = {"nyheter": [{k: e[k] for k in ("ticker", "kind", "summary")} for e in recent("news_events.jsonl")],
                "X-kontoer": [m for r in recent("x_mentions.jsonl") for m in r["mentions"]]}
    themes = ai.find_themes(material, cfg["ai"])
    if not themes:
        common.log("scout.jsonl", {"session": session, "themes": [], "picks": []})
        state["scout_week"] = week(session)
        return
    if xapi.ready():
        try:
            material["X om temaene"] = {t["name"]: [p["text"] for p in xapi.search(
                t["x_query"].replace(":", " "), 15, cfg["x"]["monthly_cap_usd"], "temaer")] for t in themes}
        except (xapi.XError, common.BudgetError) as exc:
            common.alert(f"Speideren fikk ikke lest X om temaene: {exc}")
    picks = ai.find_picks(themes, material, cfg["ai"])

    limits = {**cfg["universe"], "max_market_cap": float("inf")}
    results = _check_outside(cfg, picks, session, limits)
    ranked, rows = [], []
    for pick in picks:
        t = pick["ticker"].strip().upper().replace(".", "-").lstrip("$")
        why = pick["problem"] or scout_problem(results.get(t), rules, limits)
        if not why and len(ranked) < rules["buys_per_week"]:
            why = ai.check_sources({**pick, "ticker": t}, cfg["ai"])
        elif not why:
            why = "ikke kontrollert, de første valgene fylte uken"
        rows.append({**pick, "ticker": t, "rejected": why, "month_rise": results.get(t, {}).get("month_rise"),
                     "price": results.get(t, {}).get("price")})
        if not why:
            r = results[t]
            ranked.append({"ticker": t, "group": pick["theme"], "price": r["price"], "reason": pick["reason"],
                           "info": {"cik": r["cik"], "sector": pick["sector"], "market_cap": r["market_cap"]}})
    common.log("scout.jsonl", {"session": session, "themes": themes, "picks": rows})   # stored before any purchase
    made = engine.plan_buys(ps["speider"], ranked, stamp(), rules["max_per_group"], rules["buys_per_week"])
    if made:
        compare_scout(state, made, session, rules)
    state["scout_week"] = week(session)


def scout_problem(r, rules, limits):
    if not r or r.get("price") is None:
        return "ikke funnet på børs"
    if r["daily_value"] < limits["min_daily_value"]:
        return "handles for lite"
    if not r.get("market_cap"):
        return "ukjent markedsverdi"
    if r["market_cap"] < limits["min_market_cap"]:
        return "for liten"
    if r["month_rise"] is None:
        return "for kort kurshistorikk"
    if r["month_rise"] > rules["max_month_rise"]:
        return "har allerede steget over 50 % siste måned"
    return None


def compare_scout(state, made, session, rules):
    """Buy the sector fund and one random stock of similar kind and size for each scout purchase."""
    ps, pool = state["portfolios"], common.load("pool.json", {})
    now, chosen, draws = stamp(), {}, set()
    for o in made:
        info = o["info"]
        same = {t for t, c in pool.items() if c["sector"] == info["sector"] and t != o["ticker"]}
        near = {t for t in same if 0.5 <= pool[t]["market_cap"] / info["market_cap"] <= 2}
        if len(near) < 10:      # few of the same size: take the ten closest
            near = set(sorted(same, key=lambda t: abs(pool[t]["market_cap"] - info["market_cap"]))[:10])
        for name in ps:
            if name.startswith("speiderlodd-"):
                order = sorted(near, key=lambda t: draw(f"{state['seed']}-{name}-{session}-{o['ticker']}", t))
                chosen[name, o["key"]] = order
                draws.update(order[:4])
    funds = {o["key"]: prices.SECTOR_ETF[o["info"]["sector"]] for o in made}
    start = (date.fromisoformat(session) - timedelta(days=7)).isoformat()
    bars = prices.bars_for(prices.download(sorted(draws | set(funds.values())), start), session)
    for o in made:
        for name in ps:
            if name.startswith("speiderlodd-"):
                ranked = [{"ticker": t, "group": o["info"]["group"], "price": bars[t]["close"], "reason": "loddtrekning",
                           "info": {"cik": pool[t]["cik"]}} for t in chosen[name, o["key"]][:4] if t in bars]
                engine.plan_buys(ps[name], ranked, now, rules["max_per_group"], 1)
        fund = funds[o["key"]]
        if fund in bars:
            ps["speider-sektorfond"]["orders"].append(
                {"side": "BUY", "key": f"{fund}:{o['key']}", "ticker": fund, "decided_at": now, "reason": "samme sektor",
                 "ref_price": bars[fund]["close"], "info": {}})


# ---------------------------------------------------------------- news

def run_news(cfg):
    state = common.load("state.json")
    if state is None or not cfg["ai_enabled"]:
        return
    owned = held(state, "hunter", "scout")
    cands = {c["ticker"]: c["info"]["cik"] for c in (state["plan"] or {}).get("candidates", [])}
    seen = common.load("news_seen.json")
    first = seen is None
    seen = seen or {}
    items, failed = news.collect({**cands, **owned}, seen, common.utc_now().date())
    if first:            # old headlines are not news
        common.save("news_seen.json", seen)
        return
    events = news.fixed_flags(items)
    problem = None
    if items:
        try:
            done = {e["id"] for e in events}
            events += [e for e in ai.check_news(items, news.recent_events(), cfg["ai"]) if e["id"] not in done]
        except (ai.AIError, common.BudgetError) as exc:
            problem = str(exc)
    by_id, blocked, lines = {i["id"]: i for i in items}, common.load("blocked.json", {}), []
    fixed = {e["id"] for e in news.fixed_flags(items)}
    new = {}
    for e in events:
        source = by_id[e["id"]]
        common.log("news_events.jsonl", {**e, "url": source["url"], "title": source["title"], "owned": e["ticker"] in owned})
        if e["serious"] and e["ticker"] in owned:
            lines.append(f"⚠️ {e['ticker']}: {e['summary']} {source['url']}")
        if e["serious"] and e["ticker"] in cands and e["ticker"] not in blocked:
            if not new.get(e["ticker"], ("", False))[1]:        # a notice to the SEC is never replaced
                new[e["ticker"]] = (e["summary"], e["id"] in fixed)
    # A notice to the SEC always counts. The AI alone can only stop a few candidates.
    by_ai = [t for t, (_, sure) in new.items() if not sure]
    limit = max(3, int(cfg["ai"]["max_blocked_share"] * len(cands)))
    if by_ai and len(blocked) + len(new) > limit:
        common.alert(f"AI ville stoppe {len(by_ai)} kandidater til, men {len(blocked)} er stoppet fra før og grensen er "
                     f"{limit} i måneden. Det kan være en feil, så AI har ikke stoppet noen nå: {', '.join(by_ai[:15])}")
        new = {t: v for t, v in new.items() if v[1]}
    if new:
        blocked.update({t: text for t, (text, _) in new.items()})
        common.alert("Kjøpes ikke denne måneden på grunn av alvorlige nyheter:\n" + "\n".join(
            f"{t}: {text}" for t, (text, _) in new.items()))
    common.save("blocked.json", blocked)
    if problem:          # keep the headlines unseen, so that the next run reads them
        for i in items:
            seen.pop(i["id"], None)
    common.save("news_seen.json", seen)
    if lines:
        common.alert("Alvorlige nyheter om aksjer boten eier. Den selger ikke på grunn av dem.\n" + "\n".join(lines))
    if len(failed) > 0.3 * max(1, len(cands) + len(owned)):
        problem = (problem + ". " if problem else "") + f"Nyheter for {len(failed)} aksjer kunne ikke hentes"
    if problem:
        common.alert(f"Nyhetssjekken er ikke fullstendig: {problem}")
        raise SystemExit(1)


def resume():
    """Lift the 50 % stop. Only run by hand, when Tarjei has decided to go on."""
    state = common.load("state.json")
    stopped = [p for p in (state or {"portfolios": {}})["portfolios"].values() if p["halted"] and p["kind"] != "lottery"]
    if not stopped:
        raise SystemExit("Ingen portefølje er stoppet.")
    for p in stopped:
        p.update(halted=False, paused_until=None, peak=p["value"], brake_peak=p["value"])
        common.log("resumed.jsonl", {"portfolio": p["name"], "value": p["value"], "session": state["last_session"]})
    common.save("state.json", state)
    common.alert("Stoppen er opphevet for " + ", ".join(p["name"] for p in stopped) + ". Fallet måles nå fra dagens verdi.")


def run_check(cfg, n=10):
    """Let the AI read and score ten candidates, for a check by hand. Buys nothing."""
    state = common.load("state.json")
    if not (state and state["plan"]):
        raise SystemExit("Kjør start og daily først, så det finnes kandidater.")
    cands = sorted(state["plan"]["candidates"], key=lambda c: c["ticker"])
    chosen = random.Random(state["seed"]).sample(cands, min(n, len(cands)))
    results = universe.examine({c["ticker"]: {"name": c["name"], "sector": c["group"], "cik": c["info"]["cik"]}
                                for c in chosen}, state["last_session"], cfg["universe"])
    companies = [r for r in results.values() if r.get("market_cap")]
    scores, notes = score_candidates(cfg, companies), common.load("notes.json", {})
    common.save("ai_check.json", {t: {**s, "notat": notes.get(t)} for t, s in scores.items()})
    common.alert(f"AI har lest og vurdert {len(scores)} selskaper. Ingenting er kjøpt.\n" + "\n".join(
        f"{t}: {s['score']} poeng. {s['reason']}" for t, s in sorted(scores.items(), key=lambda x: -x[1]["score"])))


def main(args):
    cfg = common.config()
    mode = args[0] if args else "daily"
    if not cfg["enabled"]:
        print("Jegerboten er ikke slått på (enabled: false i hunter/config.yml).")
        return
    try:
        if mode == "start":
            start(cfg, real="--real" in args)
        elif mode == "daily":
            run_daily(cfg)
        elif mode == "news":
            run_news(cfg)
        elif mode == "resume":
            resume()
        elif mode == "check":
            run_check(cfg)
        else:
            raise SystemExit(f"Ukjent modus: {mode}")
    except Exception as exc:
        common.alert(f"Kjøringen «{mode}» stoppet: {type(exc).__name__}: {exc}")
        raise


if __name__ == "__main__":
    main(sys.argv[1:])

"""Accounts, filings and insider purchases from the SEC (free).

data.sec.gov answers any client. The texts on www.sec.gov/Archives need a contact address in
the User-Agent, which Tarjei sets as the secret SEC_USER_AGENT. Without it, texts are missing
and that is reported.
"""

import json
import os
import re
import time
from datetime import date, timedelta

import requests
from lxml import etree, html

from hunter.common import ROOT

GENERIC_AGENT = "personal-research-script"
_last_call = [0.0]


class SecError(RuntimeError):
    pass


def has_contact():
    return bool(os.environ.get("SEC_USER_AGENT", "").strip())


def _get(url, attempts=3):
    agent = os.environ.get("SEC_USER_AGENT", "").strip() or GENERIC_AGENT
    problem = None
    for attempt in range(attempts):
        time.sleep(max(0, 0.15 - (time.monotonic() - _last_call[0])))   # SEC allows 10 per second
        _last_call[0] = time.monotonic()
        try:
            r = requests.get(url, headers={"User-Agent": agent}, timeout=30)
        except requests.RequestException as exc:
            problem = type(exc).__name__
        else:
            if r.status_code == 200:
                return r
            problem = f"svar {r.status_code}"
            if r.status_code in (403, 404):
                break
        time.sleep(2 ** attempt)
    raise SecError(f"SEC svarte ikke for {url.split('/')[-1]}: {problem}")


def cik_map():
    with open(ROOT / "cik_map.json", encoding="utf-8") as f:
        return json.load(f)


def company_facts(cik):
    return _get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{int(cik):010d}.json").json()


def submissions(cik):
    return _get(f"https://data.sec.gov/submissions/CIK{int(cik):010d}.json").json()


def filings(sub, forms, since=None):
    f = sub["filings"]["recent"]
    keys = ("form", "filingDate", "reportDate", "accessionNumber", "primaryDocument", "items", "acceptanceDateTime")
    rows = [dict(zip(keys, v)) for v in zip(*(f[k] for k in keys))]
    return [r for r in rows if r["form"] in forms and (not since or r["filingDate"] >= since)]


# ---------------------------------------------------------------- key figures

OPERATING = ["OperatingIncomeLoss"]
PRETAX = ["IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
          "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments",
          "IncomeLossFromContinuingOperationsBeforeIncomeTaxesDomestic"]
INTEREST = ["InterestExpense", "InterestExpenseNonoperating", "InterestExpenseDebt", "InterestIncomeExpenseNet"]
FLOWS = {
    "net_income": ["NetIncomeLoss", "ProfitLoss", "NetIncomeLossAvailableToCommonStockholdersBasic"],
    "operating_cash": ["NetCashProvidedByUsedInOperatingActivities",
                       "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"],
    "capex": ["PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets",
              "PaymentsToAcquireOtherPropertyPlantAndEquipment", "PaymentsForCapitalImprovements"],
    "depreciation": ["DepreciationDepletionAndAmortization", "DepreciationAmortizationAndAccretionNet",
                     "DepreciationAndAmortization", "Depreciation"],
    "revenue": ["RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues",
                "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueNet"],
}
# Each variant is a sum. The largest variant is used, so double counting cannot occur.
DEBT = [["LongTermDebt", "ShortTermBorrowings"], ["LongTermDebtNoncurrent", "LongTermDebtCurrent", "ShortTermBorrowings"],
        ["LongTermDebtNoncurrent", "DebtCurrent"], ["DebtInstrumentCarryingAmount"], ["DebtLongtermAndShorttermCombinedAmount"],
        ["LongTermDebtAndCapitalLeaseObligations", "LongTermDebtAndCapitalLeaseObligationsCurrent"],
        ["ConvertibleNotesPayable"], ["ConvertibleDebtNoncurrent", "ConvertibleDebtCurrent"], ["SeniorNotes"],
        ["LongTermLineOfCredit"], ["LineOfCredit"], ["SeniorLongTermNotes"], ["NotesPayable"]]
MAX_AGE = 200   # days since the last balance date


def _d(s):
    return date.fromisoformat(s)


def _rows(facts, tag, unit="USD", taxonomy="us-gaap"):
    return facts.get("facts", {}).get(taxonomy, {}).get(tag, {}).get("units", {}).get(unit, [])


def _flow(facts, tags):
    """{(start, end): amount} for the tag with the newest period. The newest filing wins."""
    best, newest = {}, ""
    for tag in tags:
        out = {}
        for r in sorted(_rows(facts, tag), key=lambda r: r["filed"]):
            if r.get("start"):
                out[(r["start"], r["end"])] = r["val"]
        end = max((k[1] for k in out), default="")
        if end > newest:
            best, newest = out, end
    return best


def _merged(facts, tags):
    """All tags together, the first tag first. For companies that use one name in the annual
    report and another in the quarterly ones."""
    out = {}
    for tag in tags:
        for k, v in _flow(facts, [tag]).items():
            out.setdefault(k, v)
    return out


def _year(facts, tags, end):
    amount = trailing_year(_flow(facts, tags), end)
    return trailing_year(_merged(facts, tags), end) if amount is None else amount


def _near(a, b, days=10):
    return abs((_d(a) - _d(b)).days) <= days


def _length(k):
    return (_d(k[1]) - _d(k[0])).days


def trailing_year(flow, end=None):
    """Sum of the twelve months up to the newest (or given) period end, or None."""
    end = end or max((k[1] for k in flow), default=None)
    if not end:
        return None
    here = [k for k in flow if k[1] == end]
    year = [k for k in here if 340 <= _length(k) <= 380]
    if year:
        return flow[year[0]]
    ytd = max(here, key=_length, default=None)
    if ytd and _length(ytd) < 340:
        before = (_d(ytd[0]) - timedelta(days=1)).isoformat()
        full = [k for k in flow if 340 <= _length(k) <= 380 and _near(k[1], before)]
        prior = [k for k in flow if abs(_length(k) - _length(ytd)) <= 10
                 and _near(k[1], (_d(end) - timedelta(days=364)).isoformat())]
        if full and prior:
            return flow[full[0]] + flow[ytd] - flow[prior[0]]
    total, at = 0.0, end                      # four single quarters
    for _ in range(4):
        q = [k for k in flow if 80 <= _length(k) <= 100 and _near(k[1], at, 7)]
        if not q:
            return None
        total, at = total + flow[q[0]], (_d(q[0][0]) - timedelta(days=1)).isoformat()
    return total


def last_quarters(flow, n=2):
    """The newest n single quarters as [(end, amount)], newest first. Shorter if data is missing."""
    ends = sorted({k[1] for k in flow}, reverse=True)
    out = []
    for end in ends:
        if len(out) == n:
            break
        if out and not 80 <= (_d(out[-1][0]) - _d(end)).days <= 100:
            continue
        single = [k for k in flow if k[1] == end and 80 <= _length(k) <= 100]
        if single:
            out.append((end, flow[single[0]]))
            continue
        for k in sorted((k for k in flow if k[1] == end), key=_length):
            shorter = [j for j in flow if j[0] == k[0] and 80 <= (_d(end) - _d(j[1])).days <= 100]
            if shorter:
                out.append((end, flow[k] - flow[shorter[0]]))
                break
    return out


def _balance(facts, tag, as_of):
    rows = [r for r in _rows(facts, tag) if not r.get("start") and 0 <= (as_of - _d(r["end"])).days <= MAX_AGE]
    return max(rows, key=lambda r: (r["end"], r["filed"])) if rows else None


def total_debt(facts, as_of):
    best = None
    for variant in DEBT:
        parts = [b for b in (_balance(facts, t, as_of) for t in variant) if b]
        if parts:
            newest = max(b["end"] for b in parts)
            amount = sum(b["val"] for b in parts if b["end"] == newest)
            best = amount if best is None else max(best, amount)
    return best


def shares_outstanding(facts, as_of):
    """(shares, date) from the cover page, or the diluted average when share classes are split up."""
    rows = [r for r in _rows(facts, "EntityCommonStockSharesOutstanding", "shares", "dei")
            if 0 <= (as_of - _d(r["end"])).days <= MAX_AGE and r["val"] > 1e5]
    if rows:
        newest = max(r["end"] for r in rows)
        return max(r["val"] for r in rows if r["end"] == newest), newest
    rows = [r for r in _rows(facts, "WeightedAverageNumberOfDilutedSharesOutstanding", "shares")
            if (as_of - _d(r["end"])).days <= MAX_AGE and r["val"] > 1e5]
    if rows:
        r = max(rows, key=lambda r: (r["end"], r["filed"]))
        return r["val"], r["end"]
    return None, None


USED = {t for tags in FLOWS.values() for t in tags} | {t for v in DEBT for t in v} | set(OPERATING + PRETAX + INTEREST) | {
    "EntityCommonStockSharesOutstanding", "WeightedAverageNumberOfDilutedSharesOutstanding"}


def known_facts(facts, as_of):
    """Only the figures we use, and only what had been filed by the date."""
    limit = as_of.isoformat()
    return {"facts": {tax: {tag: {"units": {u: [r for r in rows if r["filed"] <= limit]
                                            for u, rows in x["units"].items()}}
                            for tag, x in tags.items() if tag in USED}
                      for tax, tags in facts.get("facts", {}).items()}}


def key_figures(facts, as_of):
    """Figures for the fixed requirements. A figure that cannot be found is None."""
    as_of = _d(as_of) if isinstance(as_of, str) else as_of
    facts = known_facts(facts, as_of)
    flows = {name: _flow(facts, tags) for name, tags in FLOWS.items()}
    end = max((k[1] for k in flows["net_income"]), default=None)
    out = {"period_end": end, "fresh": bool(end) and (as_of - _d(end)).days <= MAX_AGE}
    for name, tags in FLOWS.items():
        out[name] = _year(facts, tags, end) if end else None
    if out["capex"] is None and end and not any(k[1] >= f"{int(end[:4]) - 1}" for k in flows["capex"]):
        out["capex"] = 0.0                    # the company has reported no investments for a year
    operating = _year(facts, OPERATING, end) if end else None
    interest = _year(facts, INTEREST, end) if end else None
    out["interest"] = abs(interest) if interest is not None else None
    if operating is None and end:
        pretax = _year(facts, PRETAX, end)
        if pretax is not None:
            operating = pretax + abs(interest or 0)
    out["operating_income"] = operating
    out["ebitda"] = None if operating is None else operating + (out["depreciation"] or 0)
    out["debt"] = total_debt(facts, as_of)
    out["free_cash"] = None if None in (out["operating_cash"], out["capex"]) else out["operating_cash"] - out["capex"]
    rev = flows["revenue"]
    year_ago = [k[1] for k in rev if end and _near(k[1], (_d(end) - timedelta(days=364)).isoformat())]
    old = trailing_year(rev, year_ago[0]) if year_ago else None
    out["revenue_growth"] = out["revenue"] / old - 1 if out["revenue"] and old and old > 0 else None
    out["shares"], out["shares_date"] = shares_outstanding(facts, as_of)
    ni, cfo = last_quarters(flows["net_income"]), last_quarters(flows["operating_cash"])
    same = len(ni) == len(cfo) == 2 and [q[0] for q in ni] == [q[0] for q in cfo]
    out["two_bad_quarters"] = bool(same and all(v < 0 for _, v in ni + cfo))
    return out


def check_requirements(fig, price, daily_value, sector, sic, rules):
    """Reasons a company fails the fixed requirements. Empty list = candidate. Missing data fails."""
    fails = []
    cap = price * fig["shares"] if fig["shares"] else None
    if sector in rules["excluded_sectors"] or 6000 <= int(sic or 0) <= 6799:
        fails.append("bank, forsikring eller eiendom")
    if not fig["fresh"]:
        fails.append("mangler ferske regnskap")
    if cap is None:
        fails.append("mangler antall aksjer")
    elif not rules["min_market_cap"] <= cap <= rules["max_market_cap"]:
        fails.append("feil størrelse")
    if daily_value < rules["min_daily_value"]:
        fails.append("handles for lite")
    if fig["net_income"] is None or fig["operating_cash"] is None:
        fails.append("mangler resultat eller kontantstrøm")
    elif fig["net_income"] <= 0 or fig["operating_cash"] <= 0:
        fails.append("underskudd eller negativ kontantstrøm")
    debt = fig["debt"] or 0
    if fig["ebitda"] is None:
        fails.append("mangler driftsresultat")
    elif fig["debt"] is None and (fig["interest"] or 0) > 0.10 * fig["ebitda"]:
        fails.append("mangler gjeld")         # pays interest, but the debt was not found
    elif debt > 0 and debt >= rules["max_debt_to_ebitda"] * fig["ebitda"]:
        fails.append("for høy gjeld")
    if fig["free_cash"] is None:
        fails.append("mangler investeringer")
    elif cap and fig["free_cash"] < rules["min_fcf_yield"] * cap:
        fails.append("for lite kontanter i forhold til prisen")
    return fails


# ---------------------------------------------------------------- texts (need SEC_USER_AGENT)

def _archive(cik, filing, document=None):
    acc = filing["accessionNumber"].replace("-", "")
    return f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc}/{document or filing['primaryDocument']}"


# Section and the most characters read from it. About 13,000 tokens in all, to keep the cost down.
SECTIONS = [(r"management.s\s+discussion\s+and\s+analysis", 30_000), (r"risk\s+factors", 14_000),
            (r"legal\s+proceedings", 6_000)]


def relevant_text(text):
    """The sections about results, risk and lawsuits. Returns (text, complete)."""
    parts, complete = [], True
    for pattern, limit in SECTIONS:
        hits = [m.start() for m in re.finditer(r"item\s+\d+a?\.?\s*[:\-–—.]?\s*" + pattern, text, re.I)]
        best = ""
        for start in hits:                     # the table of contents gives a very short section
            nxt = re.search(r"\bitem\s+\d+[a-c]?\.", text[start + 40:], re.I)
            section = text[start:start + 40 + nxt.start()] if nxt else text[start:]
            best = max(best, section, key=len)
        if best:
            parts.append(best[:limit])
            complete = complete and len(best) <= limit
    if not parts:
        limit = sum(n for _, n in SECTIONS)
        return text[:limit], len(text) <= limit
    return "\n\n".join(parts), complete


def report_text(cik, filing):
    if not has_contact():
        raise SecError("rapporttekster krever SEC_USER_AGENT")
    tree = html.fromstring(_get(_archive(cik, filing)).content)
    for bad in tree.xpath("//script|//style|//*[contains(@style,'display:none')]"):
        bad.drop_tree()
    return relevant_text(re.sub(r"\s+", " ", tree.text_content()))


def insider_purchases(cik, sub, since):
    """Purchases in the open market (code P) by insiders, from form 4."""
    if not has_contact():
        raise SecError("innsidekjøp krever SEC_USER_AGENT")
    out = []
    for f in filings(sub, ("4",), since):
        root = etree.fromstring(_get(_archive(cik, f, f["primaryDocument"].split("/")[-1])).content,
                                etree.XMLParser(resolve_entities=False, no_network=True))
        for t in root.iterfind(".//nonDerivativeTransaction"):
            if t.findtext(".//transactionCode") == "P":
                n, price = (float(t.findtext(f".//{k}/value") or 0)
                            for k in ("transactionShares", "transactionPricePerShare"))
                out.append({"filed": f["filingDate"], "date": t.findtext(".//transactionDate/value"),
                            "role": root.findtext(".//officerTitle") or "styremedlem eller eier",
                            "usd": round(n * price), "filing": f["accessionNumber"]})
    return out

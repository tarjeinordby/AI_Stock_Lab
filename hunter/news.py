"""News for owned stocks and candidates: Yahoo headlines and notices to the SEC (8-K)."""

import hashlib
from datetime import timedelta

import requests
from lxml import etree

from hunter import common, sec

# Notices that are serious whatever the text says
SERIOUS_ITEMS = {"1.03": "konkurs eller konkursbeskyttelse", "3.01": "kan bli tatt av børs",
                 "4.02": "tidligere regnskap kan ikke brukes"}
SEEN_DAYS = 30


def headlines(ticker):
    r = requests.get("https://feeds.finance.yahoo.com/rss/2.0/headline",
                     params={"s": ticker, "region": "US", "lang": "en-US"},
                     headers={"User-Agent": "Mozilla/5.0"}, timeout=20)
    r.raise_for_status()
    root = etree.fromstring(r.content, etree.XMLParser(resolve_entities=False, no_network=True))
    return [{"title": i.findtext("title") or "", "text": (i.findtext("description") or "")[:500],
             "url": i.findtext("link") or "", "published": i.findtext("pubDate") or ""} for i in root.iterfind(".//item")]


def collect(companies, seen, today):
    """New items for {ticker: cik}. Returns (items, tickers that could not be checked)."""
    items, failed = [], []
    since = (today - timedelta(days=4)).isoformat()
    for t, cik in sorted(companies.items()):
        found = []
        try:
            found += [{"kind": "nyhet", **h} for h in headlines(t)]
            if cik:
                found += [{"kind": "børsmelding", "title": f"8-K, punkt {f['items']}", "text": "", "url": "",
                           "published": f["acceptanceDateTime"], "codes": f["items"].split(","),
                           "ref": f["accessionNumber"]} for f in sec.filings(sec.submissions(cik), ("8-K",), since)]
        except (requests.RequestException, etree.XMLSyntaxError, sec.SecError):
            failed.append(t)
        for n in found:
            key = hashlib.sha256(f"{t}|{n.get('ref') or n['url'] or n['title']}".encode()).hexdigest()[:12]
            if key not in seen:
                seen[key] = today.isoformat()
                items.append({"id": key, "ticker": t, **n})
    limit = (today - timedelta(days=SEEN_DAYS)).isoformat()
    for k in [k for k, d in seen.items() if d < limit]:
        del seen[k]
    return items, failed


def fixed_flags(items):
    return [{"id": i["id"], "ticker": i["ticker"], "serious": True, "kind": "børsmelding", "summary": SERIOUS_ITEMS[c]}
            for i in items for c in i.get("codes", []) if c.strip() in SERIOUS_ITEMS]


def recent_events(days=14):
    since = (common.utc_now() - timedelta(days=days)).isoformat()
    return [{k: e[k] for k in ("ticker", "kind", "summary")} for e in common.read_log("news_events.jsonl")
            if e["logged_at"] >= since]

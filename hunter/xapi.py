"""Reading X through its paid API. Nothing here affects jegerboten's trades.

Texts are never stored: only counts, post ids and the AI's own notes.
"""

import os
from datetime import timedelta

import requests

from hunter import common

BASE = "https://api.x.com/2"
POST_USD = COUNT_USD = 0.005
USER_USD = 0.010
SPIKE_TIMES, SPIKE_MIN = 3, 20


class XError(RuntimeError):
    pass


def ready():
    return bool(os.environ.get("X_BEARER_TOKEN", "").strip())


def _get(path, params, estimate, cap, purpose, price, count=None):
    common.check_budget("x", estimate, cap)
    try:
        r = requests.get(BASE + path, params=params, timeout=30,
                         headers={"Authorization": "Bearer " + os.environ["X_BEARER_TOKEN"].strip()})
    except requests.RequestException as exc:
        raise XError(f"X svarte ikke ({type(exc).__name__})") from exc
    if r.status_code != 200:
        raise XError(f"X svarte {r.status_code} på {purpose}")
    body = r.json()
    n = count if count is not None else len(body.get("data") or [])
    if n:
        common.add_cost("x", n * price, purpose)
    return body


def daily_counts(ticker, cap):
    """Posts per full day for the last week, oldest first."""
    body = _get("/tweets/counts/recent", {"query": f"${ticker} -is:retweet", "granularity": "day"},
                COUNT_USD, cap, "telling", COUNT_USD, count=1)
    full = [b for b in body.get("data", []) if b["start"].endswith("T00:00:00.000Z") and b["end"].endswith("T00:00:00.000Z")]
    return [b["post_count"] for b in full]


def is_spike(counts):
    if len(counts) < 4:
        return False
    usual = sum(counts[:-1]) / len(counts[:-1])
    return counts[-1] >= SPIKE_MIN and counts[-1] >= SPIKE_TIMES * usual


def search(query, n, cap, purpose):
    body = _get("/tweets/search/recent", {"query": f"{query} -is:retweet lang:en", "max_results": max(10, n),
                                          "sort_order": "relevancy"}, max(10, n) * POST_USD, cap, purpose, POST_USD)
    return [{"id": p["id"], "text": p["text"]} for p in body.get("data") or []]


def account_posts(name, known, cap):
    """New posts from one account. known holds user ids and the last post read, and is updated."""
    me = known.setdefault(name.lower().lstrip("@"), {})
    if "id" not in me:
        body = _get(f"/users/by/username/{name.lstrip('@')}", {}, USER_USD, cap, "konto", USER_USD, count=1)
        if not body.get("data"):
            raise XError(f"Fant ikke kontoen {name}")
        me["id"] = body["data"]["id"]
    params = {"max_results": 50, "exclude": "retweets,replies"}
    if me.get("last"):
        params["since_id"] = me["last"]
    else:
        params["start_time"] = (common.utc_now() - timedelta(days=7)).strftime("%Y-%m-%dT%H:%M:%SZ")
    body = _get(f"/users/{me['id']}/tweets", params, 50 * POST_USD, cap, "kontoer", POST_USD)
    posts = body.get("data") or []
    if posts:
        me["last"] = str(max(int(p["id"]) for p in posts))
    return [{"id": p["id"], "account": name, "text": p["text"]} for p in posts]

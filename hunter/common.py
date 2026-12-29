"""Paths, files, alerts and the monthly cost ledger."""

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).parent
DATA = Path(os.environ.get("HUNTER_DATA", "data_hunter"))


class BudgetError(RuntimeError):
    """The monthly cost cap would be passed."""


def config():
    with open(ROOT / "config.yml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def utc_now():
    return datetime.now(timezone.utc)


def load(name, default=None):
    """Read a JSON file. A damaged file raises, so a portfolio never restarts silently."""
    path = DATA / name
    if not path.exists():
        return default
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save(name, payload):
    DATA.mkdir(parents=True, exist_ok=True)
    tmp = DATA / (name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=1, sort_keys=True, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, DATA / name)


def log(name, record):
    """Append one timestamped record. These files are never rewritten."""
    DATA.mkdir(parents=True, exist_ok=True)
    row = {"logged_at": utc_now().isoformat(timespec="seconds"), **record}
    with open(DATA / name, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n")


def read_log(name):
    path = DATA / name
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def alert(text):
    from modules.reporting import send_telegram
    send_telegram(f"🏹 Jegerboten\n{text}")


def spent(kind, month=None):
    month = month or utc_now().strftime("%Y-%m")
    return sum(r["usd"] for r in read_log("costs.jsonl") if r["kind"] == kind and r["logged_at"].startswith(month))


def check_budget(kind, estimate, cap):
    used = spent(kind)
    if used + estimate > cap:
        raise BudgetError(f"Månedstaket for {kind} er nådd: ${used:.2f} av ${cap} brukt")


def add_cost(kind, usd, purpose):
    log("costs.jsonl", {"kind": kind, "usd": round(usd, 5), "purpose": purpose})

"""Token usage of the model calls and the cost report.

The API returns the token counts of every response (``usage``); the clients
append one line per **billed API response** to ``usage.jsonl``:

* ``AnthropicClient`` through ``RecordingClient``  -> next to ``conversations.jsonl``  (mode ``api``)
* ``BatchClient.fetch``                            -> in the exchange folder ``llm/``  (mode ``batch``)

A response is billed even when it is not used (an empty reply that is retried
or resubmitted), so the count is taken per response, not per reply file.
The agent transport (``provider: agent``) makes no API call and records nothing.

Nothing here reaches a prompt: the records do not affect the replay.

The API does not return prices.  ``PRICES`` is a table of list prices in USD
per million tokens (checked against the pricing page on ``PRICES_AS_OF``) that
has to be kept up to date by hand; the token counts are
exact, the dollar figure is only as right as this table (``cost --price-in /
--price-out`` override it).  Output tokens include the thinking tokens.
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

log = logging.getLogger(__name__)

USAGE_FILE = "usage.jsonl"
TOKEN_KEYS = ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")

PRICES_AS_OF = "2026-12-18"                 # https://platform.claude.com/docs/en/about-claude/pricing, read on this date
# model id -> (input, output) USD per million tokens, Anthropic first-party API list prices
PRICES: Dict[str, Tuple[float, float]] = {
    "claude-fable-5-2": (8.0, 40.0),
    "claude-fable-5-1": (10.0, 50.0),
    "claude-fable-5": (10.0, 50.0),
    "claude-opus-5-5": (4.0, 20.0),
    "claude-opus-5": (5.0, 25.0),
    "claude-opus-4-8": (5.0, 25.0),
    "claude-opus-4-7": (5.0, 25.0),
    "claude-opus-4-6": (5.0, 25.0),
    "claude-opus-4-5": (5.0, 25.0),
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-sonnet-5": (2.0, 10.0),
    "claude-sonnet-4-6": (3.0, 15.0),
    "claude-haiku-5-5": (0.10, 0.50),       # requests with up to 100,000 input tokens; LONG_PROMPT above
    "claude-haiku-4-5": (1.0, 5.0),
}
BATCH_DISCOUNT = 0.5                         # Message Batches API: half price
CACHE_WRITE_FACTOR = 1.25                    # 5-minute cache write, relative to the input price
CACHE_READ_FACTOR = 0.1                      # cache read, relative to the input price (the code does not use caching)
CACHE_READ_FACTORS = {"claude-fable-5-2": 0.025, "claude-fable-5-1": 0.025, "claude-opus-5-5": 0.05, "claude-sonnet-5-5": 0.05}
# model id -> (input-token threshold of one request, (input, output) above it); input = all input tokens incl. cache
LONG_PROMPT: Dict[str, Tuple[int, Tuple[float, float]]] = {"claude-haiku-5-5": (100_000, (0.50, 2.50))}

# first words of each system prompt -> agent name (the same dispatch as the dummy client)
AGENTS = (
    ("You are an expert materials scientist", "cif2text"),
    ("You are a crystal-structure motif standardizer", "standardizer"),
    ("You are a crystallographic structure generator", "text2cif"),
    ("You are an expert crystallographer deciding", "coverage"),
    ("You are a materials design assistant", "evo_operator"),
)


def agent_of(system: str) -> str:
    """The agent a system prompt belongs to (``other`` if it is none of the framework's)."""
    for opening, name in AGENTS:
        if (system or "").lstrip().startswith(opening):
            return name
    return "other"


def usage_dict(usage: object) -> Optional[Dict[str, int]]:
    """The token counts of an SDK ``usage`` object (or dict); None if there is none."""
    if usage is None:
        return None
    if isinstance(usage, dict):
        if not any(k in usage for k in TOKEN_KEYS):
            return None
        return {k: int(usage.get(k, 0) or 0) for k in TOKEN_KEYS}
    if not any(hasattr(usage, k) for k in TOKEN_KEYS):
        return None
    return {k: int(getattr(usage, k, 0) or 0) for k in TOKEN_KEYS}


def record(path: Path, usage: object, *, mode: str, model: str, step: str = "", chain: str = "", agent: str = "",
           request: str = "", batch: str = "", used: bool = True) -> None:
    """Append one billed API response to ``usage.jsonl`` (nothing if the response carries no usage)."""
    try:
        _record(path, usage, mode=mode, model=model, step=step, chain=chain, agent=agent, request=request, batch=batch, used=used)
    except Exception as exc:                # bookkeeping only: never stop a run because of it
        log.warning("token usage not recorded (%s)", exc)


def _record(path: Path, usage: object, *, mode: str, model: str, step: str, chain: str, agent: str,
            request: str, batch: str, used: bool) -> None:
    u = usage_dict(usage)
    if u is None:
        return
    rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "mode": mode, "model": model, "step": step,
           "chain": chain, "agent": agent, "request": request, "batch": batch, "used": used, **u}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def load(root: Path) -> List[Dict[str, object]]:
    """Every record of every ``usage.jsonl`` under ``root`` (a run folder, an output folder or one file)."""
    root = Path(root)
    files = [root] if root.is_file() else sorted(root.rglob(USAGE_FILE))
    out: List[Dict[str, object]] = []
    seen = set()
    for f in files:
        for line in f.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("mode") == "batch":      # a fetch interrupted before the ledger was saved records a result twice
                key = (str(f), rec.get("batch"), rec.get("request"))
                if key in seen:
                    continue
                seen.add(key)
            out.append(rec)
    return out


def _lookup(model: str, table: Dict[str, object]) -> Optional[object]:
    """Exact id, else the longest table id the model id starts with (dated ids)."""
    if model in table:
        return table[model]
    hits = [k for k in table if model.startswith(k + "-")]
    return table[max(hits, key=len)] if hits else None


def price_of(model: str, input_tokens: int = 0) -> Optional[Tuple[float, float]]:
    """(input, output) USD per million tokens of one request with ``input_tokens`` input tokens in all."""
    long = _lookup(model, LONG_PROMPT)
    if long is not None and input_tokens > long[0]:
        return long[1]
    return _lookup(model, PRICES)


def cost_of(rec: Dict[str, object], price: Optional[Tuple[float, float]] = None) -> Optional[float]:
    """USD of one record (None if the model has no price); batch records at half price."""
    model = str(rec.get("model", ""))
    p = price or price_of(model, sum(int(rec.get(k, 0)) for k in TOKEN_KEYS if k != "output_tokens"))
    if p is None:
        return None
    pin, pout = p
    read = _lookup(model, CACHE_READ_FACTORS) or CACHE_READ_FACTOR
    usd = (int(rec.get("input_tokens", 0)) * pin
           + int(rec.get("cache_creation_input_tokens", 0)) * pin * CACHE_WRITE_FACTOR
           + int(rec.get("cache_read_input_tokens", 0)) * pin * read
           + int(rec.get("output_tokens", 0)) * pout) / 1e6
    return usd * (BATCH_DISCOUNT if rec.get("mode") == "batch" else 1.0)


def summarize(records: Iterable[Dict[str, object]], by: Sequence[str] = ("chain",),
              price: Optional[Tuple[float, float]] = None) -> Dict[str, object]:
    """Totals and one row per value of the ``by`` keys (rows sorted by key: deterministic)."""
    def empty() -> Dict[str, object]:
        return {"calls": 0, "unused": 0, "input": 0, "output": 0, "usd": 0.0, "unpriced": 0}

    rows: Dict[Tuple[str, ...], Dict[str, object]] = {}
    total = empty()
    for rec in records:
        key = tuple(str(rec.get(k, "") or "-") for k in by)
        usd = cost_of(rec, price)
        for row in (rows.setdefault(key, empty()), total):
            row["calls"] += 1
            row["unused"] += 0 if rec.get("used", True) else 1
            row["input"] += sum(int(rec.get(k, 0)) for k in TOKEN_KEYS if k != "output_tokens")
            row["output"] += int(rec.get("output_tokens", 0))
            if usd is None:
                row["unpriced"] += 1
            else:
                row["usd"] += usd
    return {"by": list(by), "rows": [{"key": list(k), **rows[k]} for k in sorted(rows)], "total": total}


def format_report(summary: Dict[str, object]) -> str:
    """The summary as a plain-text table."""
    by = summary["by"]
    rows = list(summary["rows"]) + [{"key": ["TOTAL"] + [""] * (len(by) - 1), **summary["total"]}]
    widths = [max(len(str(r["key"][i])) for r in rows + [{"key": by}]) for i in range(len(by))]
    head = "  ".join(f"{b:<{w}}" for b, w in zip(by, widths)) + f"  {'calls':>6}  {'input tok':>11}  {'output tok':>11}  {'USD':>9}"
    lines = [head, "-" * len(head)]
    for r in rows:
        if r is rows[-1]:
            lines.append("-" * len(head))
        # no price for the model: the cost is skipped, the tokens are still reported
        usd = f"{'n/a':>9}" if r["unpriced"] == r["calls"] else f"{r['usd']:9.4f}" + (" *" if r["unpriced"] else "")
        lines.append("  ".join(f"{str(k):<{w}}" for k, w in zip(r["key"], widths))
                     + f"  {r['calls']:>6}  {r['input']:>11,}  {r['output']:>11,}  {usd}")
    t = summary["total"]
    if t["unused"]:
        lines.append(f"{t['unused']} of the {t['calls']} responses were billed but not used (empty reply, sent again).")
    if t["unpriced"]:
        lines.append(f"{'* ' if t['unpriced'] < t['calls'] else ''}{t['unpriced']} response(s) of a model without a price in "
                     "matevolve/usage.py::PRICES: cost not calculated for them (tokens are counted; --price-in / --price-out "
                     "give a price).")
    return "\n".join(lines)

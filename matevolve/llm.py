"""Language-model clients.

All MatEvolve agents talk to a language model through the small
:class:`LLMClient` interface below: a list of chat messages in, a string
out.  The reported experiments used a single frozen commercial model
(Claude Fable 5, API identifier ``claude-fable-5``) at decoding temperature
0.5 for every agent; :class:`AnthropicClient` reproduces that setting.
:class:`OpenAICompatibleClient` targets any server that speaks the
OpenAI chat-completions protocol, so the framework can be re-run with other
hosted or self-hosted models.  :class:`AgentClient` exchanges requests and
replies as files with the Claude session that runs a skill, and
:class:`BatchClient` sends the same request files to the Anthropic Message
Batches API (half price, asynchronous).  :class:`RecordingClient` and
:class:`ScriptedClient` support logging and offline tests.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from . import usage

Message = Dict[str, str]
log = logging.getLogger(__name__)

#: Model and decoding temperature used for every agent in the reported runs.
DEFAULT_MODEL = "claude-fable-5"
DEFAULT_TEMPERATURE = 0.5

#: Model families whose Messages API rejects a sampling temperature (400 "temperature: Extra inputs are not
#: permitted"): the parameter is not sent to them at all.  A model that is not listed and rejects it anyway is
#: still handled at run time (the request is repeated without the parameter).
NO_TEMPERATURE_MODELS = ("claude-fable-5", "claude-mythos-5", "claude-opus-5", "claude-opus-4-8", "claude-opus-4-7",
                         "claude-sonnet-5", "claude-haiku-5-5")
_no_temperature_reported = set()


def accepts_temperature(model: str) -> bool:
    """False for the models of ``NO_TEMPERATURE_MODELS`` (the family id itself or a longer id of that family)."""
    fixed = any(model == m or model.startswith(m + "-") for m in NO_TEMPERATURE_MODELS)
    if fixed and model not in _no_temperature_reported:
        _no_temperature_reported.add(model)
        log.info("%s does not accept a sampling temperature: the parameter is not sent (model default sampling)", model)
    return not fixed


class LLMClient(ABC):
    """Minimal chat interface shared by every agent."""

    def __init__(self, model: str, temperature: float = DEFAULT_TEMPERATURE) -> None:
        self.model = model
        self.temperature = temperature

    @abstractmethod
    def complete(self, messages: Sequence[Message], temperature: Optional[float] = None) -> str:
        """Return the assistant reply for an OpenAI-style message list.

        ``messages`` holds dicts with ``role`` in {system, user, assistant}
        and ``content``.  Implementations must raise on hard failures so the
        calling loop can decide whether to retry.
        """

    # convenience -----------------------------------------------------------
    def chat(self, system: str, user: str, temperature: Optional[float] = None) -> str:
        return self.complete(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=temperature,
        )


def _split_system(messages: Sequence[Message]):
    system_parts = [m["content"] for m in messages if m["role"] == "system"]
    rest = [m for m in messages if m["role"] != "system"]
    return "\n\n".join(system_parts), rest


def message_hash(messages: Sequence[Message], attempt: int = 0) -> str:
    """Identifier of a request: hash of its message sequence (and of ``attempt`` if non-zero)."""
    payload = json.dumps([{"role": m["role"], "content": m["content"]} for m in messages], ensure_ascii=False)
    if attempt:
        payload += f"\n#attempt {int(attempt)}"
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]


class EmptyReply(RuntimeError):
    """The model returned no text, or text cut off at the output budget; treated as a transient error and retried."""


class ReplyUnavailable(EmptyReply):
    """No usable reply after the allowed number of tries (empty, or cut off at ``max_tokens``).

    Not transient: asking again costs the full output budget each time.  The translation loops count the
    attempt as failed and go on; nothing of the unusable reply is used.
    """


MAX_UNUSABLE_REPLIES = 2    # batch transport: tries of one request that may come back empty / cut off before it is given up


class AnthropicClient(LLMClient):
    """Claude models through the official ``anthropic`` SDK.

    Parameters
    ----------
    model:
        API identifier; the reported runs used ``claude-fable-5``.
    temperature:
        Decoding temperature; 0.5 in the reported runs.  SDK versions >= 1.0
        no longer expose it on ``Messages.create``; it is then passed through
        ``extra_body`` and, if the API of the model rejects it, dropped with a
        warning (the model default applies).
    max_tokens:
        Generation budget.  CIF files for 100-atom cells need several
        thousand tokens, hence the generous default.
    api_key:
        Defaults to the ``ANTHROPIC_API_KEY`` environment variable.
    max_retries:
        Retries on transient API errors with exponential back-off.
    """

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        temperature: float = DEFAULT_TEMPERATURE,
        max_tokens: int = 16000,
        api_key: Optional[str] = None,
        max_retries: int = 5,
        timeout: float = 600.0,
    ) -> None:
        super().__init__(model, temperature)
        try:
            import anthropic  # type: ignore
        except ImportError as exc:  # pragma: no cover
            raise ImportError("pip install anthropic") from exc
        self._client = anthropic.Anthropic(
            api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"), timeout=timeout
        )
        self.max_tokens = max_tokens
        self.max_retries = max_retries
        self.last_usages: List[Tuple[object, bool]] = []     # (usage, reply used) of every response of the last complete()

    _temperature_unsupported = False       # set once the API has rejected the parameter (class-wide)

    def _supports_temperature_kwarg(self) -> bool:
        """``anthropic`` < 1.0 exposes ``temperature`` on ``Messages.create``; later SDKs do not."""
        import inspect
        try:
            return "temperature" in inspect.signature(self._client.messages.create).parameters
        except (TypeError, ValueError):  # pragma: no cover
            return False

    def complete(self, messages: Sequence[Message], temperature: Optional[float] = None) -> str:
        system, rest = _split_system(messages)
        t = self.temperature if temperature is None else temperature
        kwargs = dict(
            model=self.model,
            max_tokens=self.max_tokens,
            messages=[{"role": m["role"], "content": m["content"]} for m in rest],
        )
        if system:
            kwargs["system"] = system
        if getattr(self, "effort", None):
            kwargs["output_config"] = {"effort": self.effort}
        if t is not None and not self._temperature_unsupported and accepts_temperature(self.model):
            if self._supports_temperature_kwarg():
                kwargs["temperature"] = t
            else:
                kwargs["extra_body"] = {"temperature": t}      # SDK >= 1.0: pass it through to the API
        delay = 2.0
        self.last_usages = []
        for attempt in range(self.max_retries):
            try:
                resp = self._client.messages.create(**kwargs)
                text = "".join(block.text for block in resp.content if getattr(block, "type", "") == "text").strip()
                cut = getattr(resp, "stop_reason", None) == "max_tokens"      # cut off at the budget: not a complete reply
                self.last_usages.append((getattr(resp, "usage", None), bool(text) and not cut))     # billed even if unused
                if text and not cut:
                    return text
                # no text block (e.g. the model stopped before writing any): a transient failure, retried below
                raise EmptyReply(f"empty reply (stop_reason={getattr(resp, 'stop_reason', None)!r}, "
                                 f"{len(resp.content)} content blocks)")
            except TypeError:
                raise                                          # a programming error, not a transient API failure
            except Exception as exc:
                status = getattr(exc, "status_code", None)
                if status == 400 and "temperature" in str(exc).lower() and ("temperature" in kwargs or "extra_body" in kwargs):
                    # the Messages API of this model does not accept a sampling temperature
                    AnthropicClient._temperature_unsupported = True
                    kwargs.pop("temperature", None)
                    kwargs.pop("extra_body", None)
                    log.warning("the Messages API of %s does not accept a 'temperature' parameter; the same model is "
                                "used with its built-in default sampling (requested T=%.2f cannot be set)", self.model, t)
                    continue
                if status is not None and 400 <= status < 500 and status not in (408, 409, 429):
                    raise                                      # bad request / auth: retrying cannot help
                if attempt == self.max_retries - 1:
                    raise
                log.warning("Anthropic API error (%s); retry %d in %.0fs", exc, attempt + 1, delay)
                time.sleep(delay)
                delay = min(delay * 2, 60)
        raise RuntimeError("unreachable")


class OpenAICompatibleClient(LLMClient):
    """Any endpoint implementing the OpenAI chat-completions protocol.

    Covers the OpenAI API itself as well as self-hosted servers (vLLM,
    llama.cpp, LM Studio, ...) that expose ``/v1/chat/completions``.
    """

    def __init__(
        self,
        model: str,
        temperature: float = DEFAULT_TEMPERATURE,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        max_tokens: int = 16000,
        max_retries: int = 5,
        timeout: float = 600.0,
    ) -> None:
        super().__init__(model, temperature)
        try:
            import openai  # type: ignore
        except ImportError as exc:  # pragma: no cover
            raise ImportError("pip install openai") from exc
        self._client = openai.OpenAI(
            api_key=api_key or os.environ.get("OPENAI_API_KEY", "EMPTY"),
            base_url=base_url,
            timeout=timeout,
        )
        self.max_tokens = max_tokens
        self.max_retries = max_retries

    _temperature_unsupported = False       # set once the API has rejected the parameter (class-wide)

    def complete(self, messages: Sequence[Message], temperature: Optional[float] = None) -> str:
        delay = 2.0
        for attempt in range(self.max_retries):
            try:
                resp = self._client.chat.completions.create(
                    model=self.model,
                    messages=list(messages),
                    temperature=self.temperature if temperature is None else temperature,
                    max_tokens=self.max_tokens,
                )
                return (resp.choices[0].message.content or "").strip()
            except Exception as exc:
                if attempt == self.max_retries - 1:
                    raise
                log.warning("OpenAI-compatible API error (%s); retry %d in %.0fs", exc, attempt + 1, delay)
                time.sleep(delay)
                delay = min(delay * 2, 60)
        raise RuntimeError("unreachable")


class RecordingClient(LLMClient):
    """Wraps another client and appends every exchange to a JSONL log.

    Every agent conversation of a run is therefore auditable after the fact
    (the ``conversation.jsonl`` files referred to in the documentation).
    """

    def __init__(self, inner: LLMClient, log_path: Path, step: str = "") -> None:
        super().__init__(inner.model, inner.temperature)
        self.inner = inner
        self.log_path = Path(log_path)
        self.step = step
        self.chain = ""                     # label of the current chain (structure id / design step), set by the caller
        self.usage_path = self.log_path.parent / usage.USAGE_FILE
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def _record_usage(self, messages: Sequence[Message]) -> None:
        """Token counts of every API response of the call just made (``usage.jsonl`` next to the log)."""
        spent = list(getattr(self.inner, "last_usages", None) or [])
        if not spent:
            return
        self.inner.last_usages = []
        system = next((m["content"] for m in messages if m["role"] == "system"), "")
        for u, used in spent:
            usage.record(self.usage_path, u, mode="api", model=self.model, step=self.step, chain=self.chain,
                         agent=usage.agent_of(system), request=message_hash(messages), used=used)

    def complete(self, messages: Sequence[Message], temperature: Optional[float] = None) -> str:
        try:
            reply = self.inner.complete(messages, temperature=temperature)
        finally:
            self._record_usage(messages)        # also the responses of a call that ended in an error
        ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with self.log_path.open("a", encoding="utf-8") as fh:
            for m in messages:
                fh.write(json.dumps({"step": self.step, "role": m["role"], "content": m["content"], "ts": ts}) + "\n")
            fh.write(json.dumps({"step": self.step, "role": "assistant", "content": reply, "ts": ts}) + "\n")
        return reply


class NeedReply(Exception):
    """Raised by :class:`AgentClient` when a model reply has to be supplied by the agent session.

    The caller (a translation chain, a design step) stops; the orchestrating
    agent answers the request file and re-runs the command, which replays all
    earlier replies and continues from here.
    """

    def __init__(self, request_path: Path, request_id: str, step: str) -> None:
        super().__init__(f"model reply needed: {request_path}")
        self.request_path = Path(request_path)
        self.request_id = request_id
        self.step = step


class AgentClient(LLMClient):
    """The skill transport: model replies are written by the Claude session that runs the skill.

    Same code path as the API clients -- every agent calls ``complete(messages)`` --
    but the reply is exchanged through files under ``exchange``::

        pending/<id>.json   a request the agent has to answer (system prompt, messages, step)
        replies/<id>.txt    the reply, written by the agent (the orchestrator or a worker sub-agent)
        conversations.jsonl every answered exchange, same format as RecordingClient

    ``<id>`` is a hash of the message sequence, so re-running a command replays the
    replies already given (deterministically, the code asks the same questions in
    the same order) and raises :class:`NeedReply` at the first unanswered one.  The
    same request asked twice (identical messages) receives the same reply.
    """

    def __init__(self, exchange: Path, model: str = "agent", temperature: float = DEFAULT_TEMPERATURE) -> None:
        super().__init__(model, temperature)
        self.exchange = Path(exchange)
        self.pending_dir = self.exchange / "pending"
        self.replies_dir = self.exchange / "replies"
        self.pending_dir.mkdir(parents=True, exist_ok=True)
        self.replies_dir.mkdir(parents=True, exist_ok=True)
        self.step = ""                      # label of the current step (set by the caller for the request files)
        self.chain = ""                     # label of the current chain (structure id / design step)
        self.requested: List[Path] = []     # requests raised during this process
        self.id_by_attempt = False          # llm.request_id_by_attempt: the attempt number is part of the request id
        self.attempt = 0                    # attempt of the translation loop in progress (set by the Translator)

    def request_id(self, messages: Sequence[Message]) -> str:
        """Hash of the message sequence; with ``id_by_attempt`` also of the attempt number.

        Without it, an attempt whose messages equal those of an earlier attempt (same feedback, e.g. "the rebuilt
        structure does not match the original" twice) replays the earlier reply instead of asking the model
        again, so the attempt is not a new try.  With it, such an attempt is a new request, as in the API
        version.  The attempt number is never part of a prompt; replay stays deterministic.
        """
        return message_hash(messages, self.attempt if self.id_by_attempt else 0)

    def complete(self, messages: Sequence[Message], temperature: Optional[float] = None) -> str:
        rid = self.request_id(messages)
        reply_path = self.replies_dir / f"{rid}.txt"
        if reply_path.is_file():
            reply = reply_path.read_text(encoding="utf-8").strip()
            if reply:
                self._log_once(rid, messages, reply)
                pend = self.pending_dir / f"{rid}.json"
                if pend.is_file():
                    pend.unlink()
                return reply
        failed = self.exchange / "failed" / f"{rid}.txt"
        if failed.is_file():                    # given up by the transport (BatchClient): the same answer on every replay
            raise ReplyUnavailable(failed.read_text(encoding="utf-8").strip() or "no usable reply")
        req = self.pending_dir / f"{rid}.json"
        if not req.is_file():
            system = next((m["content"] for m in messages if m["role"] == "system"), "")
            req.write_text(json.dumps({
                "id": rid, "step": self.step, "chain": self.chain,
                "reply_file": str(reply_path),
                "instructions": "Act as the language model of this agent: read the system prompt and the conversation, "
                                "and write the next assistant reply -- the reply text only, no commentary -- to reply_file.",
                "system": system,
                "messages": [{"role": m["role"], "content": m["content"]} for m in messages if m["role"] != "system"],
            }, indent=1, ensure_ascii=False), encoding="utf-8")
        self.requested.append(req)
        raise NeedReply(req, rid, self.step)

    def _log_once(self, rid: str, messages: Sequence[Message], reply: str) -> None:
        used = self.exchange / "used.txt"
        seen = set(used.read_text().split()) if used.is_file() else set()
        if rid in seen:
            return
        ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with (self.exchange / "conversations.jsonl").open("a", encoding="utf-8") as fh:
            for m in messages:
                fh.write(json.dumps({"step": self.step, "chain": self.chain, "role": m["role"], "content": m["content"], "ts": ts}) + "\n")
            fh.write(json.dumps({"step": self.step, "chain": self.chain, "role": "assistant", "content": reply, "ts": ts}) + "\n")
        with used.open("a") as fh:
            fh.write(rid + "\n")

    def pending(self) -> List[Path]:
        """Every request still waiting for a reply (across runs).

        BatchClient: this includes the requests already sent to the API (``in_flight``)."""
        return sorted(self.pending_dir.glob("*.json"))


class BatchClient(AgentClient):
    """The batch transport: the request files of :class:`AgentClient` are answered by the Message Batches API.

    Same file exchange as the skill version -- every agent call is ``complete(messages)``; a
    reply present in ``replies/<id>.txt`` is returned, otherwise the request is written to
    ``pending/<id>.json`` and :class:`NeedReply` stops the chain -- but the replies are
    fetched from the Anthropic Message Batches API (``POST /v1/messages/batches``), which
    processes requests asynchronously at half the price of the Messages API:

    * :meth:`submit` sends every pending request not yet in an open batch as one batch
      (``custom_id`` = request id) and records the batch in ``batches.json``;
    * :meth:`fetch` retrieves every batch that has ended and writes each successful result
      to ``replies/<id>.txt``; a request that errored or expired stays pending and is sent
      again by the next ``submit`` (the error is kept in ``batches.json``).

    A command (``init``, ``generate``, ``update``, ``structure-translate``, ...) run with this
    client advances every chain to its next model call and stops; ``run_matevolve.py batch``
    fetches / submits; re-running the command replays the replies and advances every chain
    one more step.  One batch round trip (usually well under an hour, 24 h at most) therefore
    moves all ``loop.parallel_chains`` chains together by one model call.  The API client is
    created lazily, so the file exchange works without the ``anthropic`` package (tests).
    """

    LEDGER = "batches.json"

    def __init__(self, exchange: Path, model: str = DEFAULT_MODEL, temperature: float = DEFAULT_TEMPERATURE,
                 max_tokens: int = 16000, api_key: Optional[str] = None, effort: Optional[str] = None) -> None:
        super().__init__(exchange, model, temperature)
        self.max_tokens = max_tokens
        self.effort = effort                # output_config.effort (low | medium | high | xhigh | max); None: model default
        self.api_key = api_key
        self.ledger_path = self.exchange / self.LEDGER
        self.usage_path = self.exchange / usage.USAGE_FILE
        self._api = None                    # anthropic.Anthropic(...).messages.batches, created on first use

    # -- API ----------------------------------------------------------------
    @property
    def api(self):
        """The ``messages.batches`` resource of the SDK (tests inject a stand-in)."""
        if self._api is None:
            try:
                import anthropic  # type: ignore
            except ImportError as exc:  # pragma: no cover
                raise ImportError("pip install anthropic") from exc
            self._api = anthropic.Anthropic(api_key=self.api_key or os.environ.get("ANTHROPIC_API_KEY")).messages.batches
        return self._api

    # -- ledger -------------------------------------------------------------
    def ledger(self) -> Dict[str, object]:
        if self.ledger_path.is_file():
            return json.loads(self.ledger_path.read_text(encoding="utf-8"))
        return {"batches": [], "temperature_unsupported": False}

    def _save(self, ledger: Dict[str, object]) -> None:
        self.ledger_path.write_text(json.dumps(ledger, indent=1, ensure_ascii=False), encoding="utf-8")

    def open_batches(self) -> List[Dict[str, object]]:
        """Batches submitted and not yet fetched (results not written)."""
        return [b for b in self.ledger()["batches"] if not b.get("fetched")]

    def in_flight(self) -> Dict[str, str]:
        """request id -> batch id, for every request in an open batch."""
        return {rid: b["id"] for b in self.open_batches() for rid in b["ids"]}

    def unsubmitted(self) -> List[Path]:
        """Pending requests that are in no open batch (new, or errored / expired in an earlier one)."""
        flying = self.in_flight()
        return [p for p in self.pending() if p.stem not in flying and not (self.replies_dir / f"{p.stem}.txt").is_file()]

    # -- requests the model does not answer within the budget --------------------
    UNUSABLE = ("empty reply", "truncated reply")

    def unusable_count(self, rid: str, ledger: Optional[Dict[str, object]] = None) -> int:
        """How often request ``rid`` came back empty or cut off at ``max_tokens`` (each one billed)."""
        ledger = ledger or self.ledger()
        return sum(1 for b in ledger["batches"] if str((b.get("errors") or {}).get(rid, "")).startswith(self.UNUSABLE))

    def give_up(self, rid: str, reason: str) -> None:
        """Stop asking: ``failed/<rid>.txt`` makes ``complete`` raise :class:`ReplyUnavailable` for this request."""
        d = self.exchange / "failed"
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{rid}.txt").write_text(reason, encoding="utf-8")
        pend = self.pending_dir / f"{rid}.json"
        if pend.is_file():
            pend.rename(d / f"{rid}.json")          # kept for the record, no longer pending
        log.warning("request %s given up: %s", rid, reason)

    # -- requests -----------------------------------------------------------
    def params(self, request: Dict[str, object], temperature_unsupported: bool = False) -> Dict[str, object]:
        """The Messages API parameters of one request file."""
        p: Dict[str, object] = {"model": self.model, "max_tokens": self.max_tokens, "messages": request["messages"]}
        if request.get("system"):
            p["system"] = request["system"]
        if self.temperature is not None and not temperature_unsupported and accepts_temperature(self.model):
            p["temperature"] = self.temperature
        if self.effort:
            p["output_config"] = {"effort": self.effort}
        return p

    def submit(self) -> Optional[str]:
        """Send every unsubmitted pending request as one batch; returns the batch id (None if nothing to send)."""
        ledger = self.ledger()
        for path in self.unsubmitted():             # unusable too often already (e.g. counted before the limit existed)
            n = self.unusable_count(path.stem, ledger)
            if n >= MAX_UNUSABLE_REPLIES:
                self.give_up(path.stem, f"no usable reply in {n} tries (empty or cut off at max_tokens={self.max_tokens})")
        paths = self.unsubmitted()
        if not paths:
            return None
        requests, ids = [], []
        for path in paths:
            d = json.loads(path.read_text(encoding="utf-8"))
            requests.append({"custom_id": d["id"], "params": self.params(d, bool(ledger.get("temperature_unsupported")))})
            ids.append(d["id"])
        batch = self.api.create(requests=requests)
        ledger["batches"].append({"id": batch.id, "status": batch.processing_status, "ids": ids, "step": self.step,
                                  "submitted": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "fetched": False, "errors": {}})
        self._save(ledger)
        log.info("batch %s: %d request(s) submitted", batch.id, len(ids))
        return batch.id

    def _record_usage(self, rid: str, batch_id: str, message: object, used: bool) -> None:
        """Token counts of one batch result (``usage.jsonl`` in the exchange folder), labelled from its request file."""
        pend = self.pending_dir / f"{rid}.json"
        req = json.loads(pend.read_text(encoding="utf-8")) if pend.is_file() else {}
        usage.record(self.usage_path, getattr(message, "usage", None), mode="batch",
                     model=getattr(message, "model", None) or self.model, step=str(req.get("step", "")),
                     chain=str(req.get("chain", "")), agent=usage.agent_of(str(req.get("system", ""))),
                     request=rid, batch=batch_id, used=used)

    def fetch(self) -> Dict[str, int]:
        """Write the results of every ended batch to ``replies/``; returns counts (written / errored / processing)."""
        counts = {"written": 0, "errored": 0, "processing": 0}
        ledger = self.ledger()
        for entry in ledger["batches"]:
            if entry.get("fetched"):
                continue
            batch = self.api.retrieve(entry["id"])
            entry["status"] = batch.processing_status
            if batch.processing_status != "ended":
                counts["processing"] += len(entry["ids"])
                continue
            errors: Dict[str, str] = {}
            for result in self.api.results(entry["id"]):
                rid, kind = result.custom_id, result.result.type
                if kind == "succeeded":
                    text = "".join(b.text for b in result.result.message.content if getattr(b, "type", "") == "text").strip()
                    stop = getattr(result.result.message, "stop_reason", None)
                    cut = stop == "max_tokens"              # cut off at the budget: never used, even if some text came
                    self._record_usage(rid, entry["id"], result.result.message, bool(text) and not cut)   # billed either way
                    if text and not cut:
                        (self.replies_dir / f"{rid}.txt").write_text(text, encoding="utf-8")
                        pend = self.pending_dir / f"{rid}.json"
                        if pend.is_file():
                            pend.unlink()                           # answered: no longer pending
                        counts["written"] += 1
                        continue
                    errors[rid] = f"{'truncated' if text else 'empty'} reply (stop_reason={stop!r})"
                    entry["errors"] = errors                # counted below together with the earlier batches
                    n = self.unusable_count(rid, ledger)
                    if n >= MAX_UNUSABLE_REPLIES:
                        self.give_up(rid, f"no usable reply in {n} tries (empty or cut off at max_tokens={self.max_tokens})")
                elif kind == "errored":
                    err = result.result.error.error
                    errors[rid] = f"{getattr(err, 'type', 'error')}: {getattr(err, 'message', '')}"
                    if "temperature" in str(getattr(err, "message", "")).lower():
                        ledger["temperature_unsupported"] = True        # resent without it (model default sampling)
                        log.warning("the Messages API of %s does not accept a 'temperature' parameter; the requests are "
                                    "resubmitted with the model's default sampling (requested T=%.2f cannot be set)",
                                    self.model, self.temperature)
                else:
                    errors[rid] = kind                                  # canceled | expired: resubmitted
            entry["errors"] = errors
            entry["fetched"] = True
            entry["ended"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            counts["errored"] += len(errors)
            log.info("batch %s: %d reply(ies) written, %d error(s)", entry["id"], len(entry["ids"]) - len(errors), len(errors))
        self._save(ledger)
        return counts


class ScriptedClient(LLMClient):
    """Offline client for tests: replies come from a queue or a callback."""

    def __init__(self, replies: Optional[Sequence[str]] = None, responder: Optional[Callable[[Sequence[Message]], str]] = None) -> None:
        super().__init__("scripted", 0.0)
        self._replies = list(replies or [])
        self._responder = responder
        self.calls: List[List[Message]] = []

    def complete(self, messages: Sequence[Message], temperature: Optional[float] = None) -> str:
        self.calls.append([dict(m) for m in messages])
        if self._responder is not None:
            return self._responder(messages)
        if not self._replies:
            raise RuntimeError("ScriptedClient ran out of replies")
        return self._replies.pop(0)


@dataclass
class LLMConfig:
    """Serializable description of a client (see ``configs/*.yaml``)."""

    provider: str = "anthropic"          # anthropic | openai | agent (replies supplied by the Claude session running a skill)
                                         # | batch (Anthropic Message Batches API, half price, asynchronous)
                                         # | dummy (request-derived placeholder replies, no model: smoke tests)
    exchange: str = "runs/matevolve/llm"  # providers agent / batch: folder of the request / reply files
    model: str = DEFAULT_MODEL
    temperature: float = DEFAULT_TEMPERATURE
    max_tokens: int = 16000
    effort: Optional[str] = None         # Anthropic output_config.effort (low | medium | high | xhigh | max); None: model default
    request_id_by_attempt: bool = False  # agent / batch: an attempt with the same messages as an earlier one is asked anew
    base_url: Optional[str] = None
    api_key_env: str = "ANTHROPIC_API_KEY"
    extra: Dict[str, object] = field(default_factory=dict)

    def build(self) -> LLMClient:
        api_key = os.environ.get(self.api_key_env)
        if self.provider == "anthropic":
            client = AnthropicClient(self.model, self.temperature, self.max_tokens, api_key=api_key)
            client.effort = self.effort
            return client
        if self.provider == "openai":
            return OpenAICompatibleClient(self.model, self.temperature, base_url=self.base_url, api_key=api_key, max_tokens=self.max_tokens)
        if self.provider == "agent":
            agent = AgentClient(Path(self.exchange), self.model, self.temperature)
            agent.id_by_attempt = bool(self.request_id_by_attempt)
            return agent
        if self.provider == "batch":
            batch = BatchClient(Path(self.exchange), self.model, self.temperature, max_tokens=self.max_tokens,
                                api_key=api_key, effort=self.effort)
            batch.id_by_attempt = bool(self.request_id_by_attempt)
            return batch
        if self.provider == "dummy":
            from .dummy_llm import DummyClient

            return DummyClient()
        raise ValueError(f"unknown LLM provider {self.provider!r}")


def strip_code_fences(text: str) -> str:
    """Remove a surrounding ```...``` fence if the model added one."""
    t = text.strip()
    if t.startswith("```"):
        first_nl = t.find("\n")
        t = t[first_nl + 1 :] if first_nl != -1 else t[3:]
        if t.rstrip().endswith("```"):
            t = t.rstrip()[:-3]
    return t.strip()


_TRAILING_COMMA = re.compile(r",\s*([}\]])")


def extract_json(text: str, expect: type = dict):
    """Parse the first JSON object (or array) found in ``text``.

    Models occasionally wrap JSON in prose or fences, or copy the trailing
    comma of the design-prompt example (``],\n}``); this is the single
    tolerant parser every agent uses.  Raises ``ValueError`` on failure or
    when the parsed value is not of type ``expect``.
    """
    t = strip_code_fences(text)
    candidates = [t]
    for opener, closer in (("{", "}"), ("[", "]")):
        start, end = t.find(opener), t.rfind(closer)
        if start != -1 and end > start:
            candidates.append(t[start : end + 1])
    for cand in candidates:
        for attempt in (cand, _TRAILING_COMMA.sub(r"\1", cand)):
            try:
                obj = json.loads(attempt)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, expect):
                return obj
    raise ValueError(f"no JSON {expect.__name__} found in model reply")

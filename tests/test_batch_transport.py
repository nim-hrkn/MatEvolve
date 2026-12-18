"""The batch transport: the request files of the agent transport answered by the Message Batches API (stand-in here)."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from matevolve.agents import CIF2Text, CoverageJudge, Text2CIF
from matevolve.llm import BatchClient, LLMConfig, NeedReply
from matevolve.translate import Translator

from test_loop import make_responder


class FakeBatches:
    """Stand-in for ``anthropic.Anthropic().messages.batches``: answers with the scripted model."""

    def __init__(self, responder, fail_ids=(), ended_after=1):
        self.responder = responder
        self.fail_ids = set(fail_ids)
        self.ended_after = ended_after          # retrieve() calls before a batch ends
        self.batches = {}
        self.created = []

    def create(self, requests):
        bid = f"msgbatch_{len(self.batches):03d}"
        self.created.append([r["custom_id"] for r in requests])
        self.batches[bid] = {"requests": requests, "polls": 0}
        return SimpleNamespace(id=bid, processing_status="in_progress")

    def retrieve(self, bid):
        b = self.batches[bid]
        b["polls"] += 1
        return SimpleNamespace(id=bid, processing_status="ended" if b["polls"] >= self.ended_after else "in_progress")

    def results(self, bid):
        for r in self.batches[bid]["requests"]:
            p = r["params"]
            if r["custom_id"] in self.fail_ids:
                self.fail_ids.discard(r["custom_id"])          # fails once, succeeds when resubmitted
                err = SimpleNamespace(type="api_error", message="Overloaded")
                yield SimpleNamespace(custom_id=r["custom_id"], result=SimpleNamespace(type="errored", error=SimpleNamespace(error=err)))
                continue
            messages = ([{"role": "system", "content": p["system"]}] if p.get("system") else []) + list(p["messages"])
            text = self.responder(messages)
            msg = SimpleNamespace(content=[SimpleNamespace(type="text", text=text)], stop_reason="end_turn")
            yield SimpleNamespace(custom_id=r["custom_id"], result=SimpleNamespace(type="succeeded", message=msg))


def cycle(client: BatchClient, work, max_rounds=60):
    """submit -> (poll) -> fetch -> re-run ``work`` until it no longer asks for a reply; returns the rounds."""
    rounds = 0
    while True:
        try:
            result = work()
        except NeedReply:
            result = None
        if not client.pending():
            return result, rounds
        assert client.submit() is not None
        while client.open_batches():
            client.fetch()
        rounds += 1
        assert rounds < max_rounds


def test_batch_transport_reproduces_the_direct_run(tmp_path, bcc_fe):
    responder = make_responder(bcc_fe.to(fmt="cif"))
    client = BatchClient(tmp_path / "llm", model="claude-test", temperature=0.5, max_tokens=1234)
    client._api = api = FakeBatches(responder)
    translator = Translator(CIF2Text(client), Text2CIF(client, prerelax=False), CoverageJudge(client))

    res, rounds = cycle(client, lambda: translator.structure_translate(bcc_fe, source="fe"))
    assert res is not None and res.accepted
    assert rounds >= 3                                             # extraction, standardizer, Text2CIF, ... each one round trip
    # every request went through one batch, keyed by the request id, with the config's parameters
    ids = [i for batch in api.created for i in batch]
    assert len(ids) == len(set(ids)) == rounds
    first = api.batches["msgbatch_000"]["requests"][0]["params"]
    assert first["model"] == "claude-test" and first["max_tokens"] == 1234 and first["temperature"] == 0.5
    assert first["system"] and all(m["role"] != "system" for m in first["messages"])
    # the ledger records every batch as fetched, the exchange holds one reply per request, nothing pending
    ledger = json.loads((tmp_path / "llm" / "batches.json").read_text())
    assert len(ledger["batches"]) == rounds and all(b["fetched"] and not b["errors"] for b in ledger["batches"])
    assert len(list((tmp_path / "llm" / "replies").glob("*.txt"))) == rounds
    assert not client.pending()
    # same result as the direct run with the scripted model
    from matevolve.llm import ScriptedClient
    direct = ScriptedClient(responder=responder)
    ref = Translator(CIF2Text(direct), Text2CIF(direct, prerelax=False), CoverageJudge(direct)).structure_translate(bcc_fe, source="fe")
    assert [m.text for m in res.profile.motifs] == [m.text for m in ref.profile.motifs]


def test_errored_requests_stay_pending_and_are_resubmitted(tmp_path, bcc_fe):
    responder = make_responder(bcc_fe.to(fmt="cif"))
    client = BatchClient(tmp_path / "llm")
    translator = Translator(CIF2Text(client), Text2CIF(client, prerelax=False), CoverageJudge(client))
    with pytest.raises(NeedReply):
        translator.structure_translate(bcc_fe, source="fe")
    (rid,) = [p.stem for p in client.pending()]
    client._api = api = FakeBatches(responder, fail_ids=[rid], ended_after=2)

    assert client.submit() == "msgbatch_000"
    assert client.submit() is None                                 # already in flight: not sent twice
    assert client.fetch() == {"written": 0, "errored": 0, "processing": 1}   # still processing
    counts = client.fetch()
    assert counts == {"written": 0, "errored": 1, "processing": 0}
    assert client.pending() and not client.in_flight()             # errored: pending again, no longer in flight
    ledger = client.ledger()
    assert ledger["batches"][0]["errors"] == {rid: "api_error: Overloaded"}
    assert client.submit() == "msgbatch_001" and api.created[1] == [rid]
    client.fetch(); client.fetch()
    assert (client.replies_dir / f"{rid}.txt").is_file() and not client.pending()


def test_temperature_not_sent_to_models_that_reject_it(tmp_path):
    from matevolve.llm import accepts_temperature

    request = {"messages": [{"role": "user", "content": "x"}]}
    for model in ("claude-fable-5-2", "claude-fable-5", "claude-opus-5-5", "claude-sonnet-5-5"):
        assert not accepts_temperature(model)
        assert "temperature" not in BatchClient(tmp_path / model, model=model, temperature=0.5).params(request)
    for model in ("claude-sonnet-4-6", "claude-haiku-4-5", "some-model"):
        assert accepts_temperature(model)
        assert BatchClient(tmp_path / model, model=model, temperature=0.5).params(request)["temperature"] == 0.5


def test_temperature_dropped_when_rejected(tmp_path, bcc_fe):
    client = BatchClient(tmp_path / "llm", model="some-model", temperature=0.5)      # a model not in NO_TEMPERATURE_MODELS
    translator = Translator(CIF2Text(client), Text2CIF(client, prerelax=False), CoverageJudge(client))
    with pytest.raises(NeedReply):
        translator.structure_translate(bcc_fe, source="fe")
    (rid,) = [p.stem for p in client.pending()]

    class Rejecting(FakeBatches):
        def results(self, bid):
            err = SimpleNamespace(type="invalid_request_error", message="temperature: Extra inputs are not permitted")
            yield SimpleNamespace(custom_id=rid, result=SimpleNamespace(type="errored", error=SimpleNamespace(error=err)))

    client._api = api = Rejecting(None)
    client.submit()
    assert "temperature" in api.batches["msgbatch_000"]["requests"][0]["params"]
    client.fetch()
    assert client.ledger()["temperature_unsupported"] is True
    client.submit()
    assert "temperature" not in api.batches["msgbatch_001"]["requests"][0]["params"]


def test_config_builds_batch_client(tmp_path):
    llm = LLMConfig(provider="batch", exchange=str(tmp_path / "x"), model="m", max_tokens=99).build()
    assert isinstance(llm, BatchClient) and llm.max_tokens == 99 and llm.model == "m"
    assert (tmp_path / "x" / "pending").is_dir()


class CutOffBatches:
    """Every result is cut off at the output budget: empty first, then with some text."""

    def __init__(self):
        self.batches, self.n = {}, 0

    def create(self, requests):
        self.n += 1
        self.batches[f"b{self.n}"] = list(requests)
        return SimpleNamespace(id=f"b{self.n}", processing_status="in_progress")

    def retrieve(self, bid):
        return SimpleNamespace(id=bid, processing_status="ended")

    def results(self, bid):
        for r in self.batches[bid]:
            text = "" if bid == "b1" else "data_x\n_cell_length_a 3.0\nFe1 Fe 0.0 0."
            msg = SimpleNamespace(content=[SimpleNamespace(type="text", text=text)], stop_reason="max_tokens",
                                  usage=SimpleNamespace(input_tokens=10, output_tokens=100))
            yield SimpleNamespace(custom_id=r["custom_id"], result=SimpleNamespace(type="succeeded", message=msg))


def test_reply_cut_off_at_the_budget_is_not_used_and_given_up_after_two_tries(tmp_path):
    from matevolve.llm import BatchClient, NeedReply, ReplyUnavailable

    client = BatchClient(tmp_path / "llm", model="some-model", max_tokens=100)
    client._api = CutOffBatches()
    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
    rid = client.request_id(messages)
    for _ in range(2):                                   # empty, then truncated: neither becomes a reply
        try:
            client.complete(messages)
        except NeedReply:
            pass
        assert client.submit() is not None
        client.fetch()
        assert not (client.replies_dir / f"{rid}.txt").exists()
    assert (client.exchange / "failed" / f"{rid}.txt").is_file() and not client.pending()
    assert client.submit() is None                       # not sent a third time
    try:
        client.complete(messages)
    except ReplyUnavailable as exc:
        assert "2 tries" in str(exc)
    else:
        raise AssertionError("ReplyUnavailable expected")
    assert [e for b in client.ledger()["batches"] for e in b["errors"].values()] == [
        "empty reply (stop_reason='max_tokens')", "truncated reply (stop_reason='max_tokens')"]


def test_request_id_by_attempt_and_effort(tmp_path):
    from matevolve.llm import BatchClient, LLMConfig

    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
    plain = BatchClient(tmp_path / "a", model="some-model")
    plain.attempt = 3
    assert plain.request_id(messages) == BatchClient(tmp_path / "b", model="some-model").request_id(messages)   # default: off
    client = LLMConfig(provider="batch", exchange=str(tmp_path / "c"), model="claude-fable-5-2", effort="medium",
                       request_id_by_attempt=True).build()
    ids = []
    for attempt in (1, 2, 2):
        client.attempt = attempt
        ids.append(client.request_id(messages))
    assert ids[0] != ids[1] == ids[2] and ids[0] != plain.request_id(messages)
    p = client.params({"messages": messages[1:], "system": "s"})
    assert p["output_config"] == {"effort": "medium"} and "temperature" not in p
    assert "output_config" not in plain.params({"messages": messages[1:]})

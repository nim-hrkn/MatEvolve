"""Token usage recording (API and batch clients) and the cost report. Offline: stand-ins for the SDK."""
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from matevolve import usage
from matevolve.llm import AnthropicClient, BatchClient, NeedReply, RecordingClient

ROOT = Path(__file__).resolve().parents[1]
SYSTEM = "You are a crystal-structure motif standardizer. Convert raw motif descriptions."
MESSAGES = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "motif"}]


def response(text, n_in=100, n_out=20):
    return SimpleNamespace(content=[SimpleNamespace(type="text", text=text)] if text else [], stop_reason="end_turn",
                           model="claude-fable-5-2",
                           usage=SimpleNamespace(input_tokens=n_in, output_tokens=n_out, cache_creation_input_tokens=0,
                                                 cache_read_input_tokens=0))


def api_client(replies):
    """An AnthropicClient whose SDK is replaced by canned responses (no key, no network)."""
    c = AnthropicClient.__new__(AnthropicClient)
    c.model, c.temperature, c.max_tokens, c.max_retries, c.last_usages = "claude-fable-5-2", None, 100, 3, []
    it = iter(replies)
    c._client = SimpleNamespace(messages=SimpleNamespace(create=lambda **kw: next(it)))
    return c


def test_agent_names_follow_the_system_prompts():
    for folder, name in (("cif2text", "cif2text"), ("standardizer", "standardizer"), ("text2cif", "text2cif"),
                         ("coverage", "coverage"), ("evo_operator", "evo_operator")):
        assert usage.agent_of((ROOT / "prompts" / folder / "system.txt").read_text(encoding="utf-8")) == name
    assert usage.agent_of("something else") == "other"


def test_api_client_records_every_response(tmp_path, monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    llm = RecordingClient(api_client([response(""), response("ok", 300, 50)]), tmp_path / "conversations.jsonl", step="structure-translate")
    llm.chain = "s1"
    assert llm.complete(MESSAGES) == "ok"
    recs = usage.load(tmp_path)
    assert [(r["used"], r["input_tokens"], r["output_tokens"]) for r in recs] == [(False, 100, 20), (True, 300, 50)]
    assert {(r["mode"], r["chain"], r["agent"], r["step"], r["model"]) for r in recs} == \
        {("api", "s1", "standardizer", "structure-translate", "claude-fable-5-2")}
    s = usage.summarize(recs, by=("chain", "agent"))
    assert s["total"]["calls"] == 2 and s["total"]["unused"] == 1
    assert s["total"]["usd"] == pytest.approx((400 * 8 + 70 * 40) / 1e6)


class Batches:
    def __init__(self, texts):
        self.texts, self.requests = list(texts), []

    def create(self, requests):
        self.requests, self.n = requests, getattr(self, "n", 0) + 1
        return SimpleNamespace(id=f"msgbatch_{self.n}", processing_status="in_progress")

    def retrieve(self, bid):
        return SimpleNamespace(id=bid, processing_status="ended")

    def results(self, bid):
        for r in self.requests:
            yield SimpleNamespace(custom_id=r["custom_id"],
                                  result=SimpleNamespace(type="succeeded", message=response(self.texts.pop(0), 1000, 500)))


def test_batch_client_records_usage_at_half_price(tmp_path):
    llm = BatchClient(tmp_path / "llm", model="claude-fable-5-2")
    llm.step, llm.chain = "structure-translate", "s1"
    llm._api = Batches(["", "ok"])                    # first result empty: billed, resubmitted
    for _ in range(2):
        with pytest.raises(NeedReply):
            llm.complete(MESSAGES)
        llm.submit()
        llm.fetch()
    assert llm.complete(MESSAGES) == "ok"
    recs = usage.load(tmp_path)
    assert [(r["mode"], r["used"], r["chain"], r["agent"]) for r in recs] == \
        [("batch", False, "s1", "standardizer"), ("batch", True, "s1", "standardizer")]
    one = (1000 * 8 + 500 * 40) / 1e6 * 0.5
    assert usage.summarize(recs)["total"]["usd"] == pytest.approx(2 * one)
    # a result recorded twice (fetch interrupted before the ledger was saved) is counted once
    f = tmp_path / "llm" / usage.USAGE_FILE
    f.write_text(f.read_text() + f.read_text().splitlines()[-1] + "\n")
    assert len(usage.load(tmp_path)) == 2


def test_prices_and_unknown_models():
    assert usage.price_of("claude-fable-5-2") == (8.0, 40.0)
    assert usage.price_of("claude-fable-5") == (10.0, 50.0)
    assert usage.price_of("claude-haiku-4-5-20251001") == (1.0, 5.0)
    assert usage.price_of("some-model") is None
    assert usage.price_of("claude-haiku-5-5", 100_000) == (0.10, 0.50) and usage.price_of("claude-haiku-5-5", 100_001) == (0.50, 2.50)
    cached = {"model": "claude-fable-5-2", "mode": "api", "cache_read_input_tokens": 1_000_000, "cache_creation_input_tokens": 1_000_000}
    assert usage.cost_of(cached) == pytest.approx(0.20 + 10.0)
    rec = {"model": "some-model", "mode": "api", "input_tokens": 10, "output_tokens": 10}
    s = usage.summarize([rec])
    assert s["total"]["unpriced"] == 1 and s["total"]["usd"] == 0
    assert "n/a" in usage.format_report(s) and "cost not calculated" in usage.format_report(s)
    usage.record(Path("/proc/no/such/dir/usage.jsonl"), {"input_tokens": 1}, mode="api", model="m")     # warns, does not raise
    assert usage.summarize([rec], price=(1.0, 2.0))["total"]["usd"] == pytest.approx(30 / 1e6)
    assert usage.usage_dict(None) is None and usage.usage_dict(SimpleNamespace()) is None


def test_cost_command(tmp_path):
    usage.record(tmp_path / "out" / "llm" / usage.USAGE_FILE, {"input_tokens": 2_000_000, "output_tokens": 1_000_000},
                 mode="batch", model="claude-fable-5-2", chain="s1", agent="text2cif", request="a", batch="b")
    run = lambda *a: subprocess.run([sys.executable, str(ROOT / "scripts" / "run_matevolve.py"), "cost", *a],
                                    capture_output=True, text=True)
    r = run("--run", str(tmp_path), "--by", "chain", "agent")
    assert r.returncode == 0, r.stderr
    assert "28.0000" in r.stdout and "s1" in r.stdout and "text2cif" in r.stdout
    assert json.loads((tmp_path / "usage_summary.json").read_text())["total"]["calls"] == 1
    assert run("--run", str(tmp_path / "nothing")).returncode != 0

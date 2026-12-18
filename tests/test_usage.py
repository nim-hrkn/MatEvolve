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


def test_whole_cell_cshm():
    from pymatgen.core import Lattice, Structure
    from matevolve.geometry import cshm, rmsd

    a = Structure(Lattice.cubic(4.0), ["Fe", "Co", "Y", "B"], [[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]])
    assert cshm(a, a) == pytest.approx(0.0, abs=1e-8)
    b = a.copy()
    b.translate_sites([1], [0.03, 0, 0])
    c = cshm(a, b)
    q = a.cart_coords - a.cart_coords.mean(axis=0)
    assert 0 < c <= 100 * 0.12 ** 2 / (q ** 2).sum() + 1e-9      # one atom moved by 0.12 A: superposition can only lower it
    big = a.copy()
    big.scale_lattice(a.volume * 1.2)                 # uniform scaling and a rigid shift cost nothing
    big.translate_sites(range(len(big)), [0.1, 0.2, 0.3])
    assert cshm(a, big) == pytest.approx(0.0, abs=1e-8)
    assert cshm(a, Structure(Lattice.cubic(4.0), ["Fe"], [[0, 0, 0]])) is None      # no correspondence


def test_standardizer_notes_are_split_off():
    from matevolve.agents.cif2text import Standardizer

    reply = ("Motif #1: A [cage] of [center] Y.\nSecond line of the paragraph.\n\n"
             "Motif #2: A [layer] of [framework] Co. [Co-Co] in [typical bond] regime.\n\n"
             "Notes on choices I made:\n\n- **Radii:** Cordero radii.\n- **Motif #1:** no tag fits.")
    parsed, notes = Standardizer.parse_with_notes(reply)
    assert parsed == {1: "A [cage] of [center] Y. Second line of the paragraph.",
                      2: "A [layer] of [framework] Co. [Co-Co] in [typical bond] regime."}
    assert notes.startswith("Notes on choices") and "Motif #1:** no tag fits" in notes
    assert Standardizer.parse(reply) == parsed
    plain = "Motif #1: A [cage] of [center] Y.\n\nMotif #2: A [layer] of Co.\n\nIt shares corners with adjacent motifs."
    parsed, notes = Standardizer.parse_with_notes(plain)                 # a second block that is not a note is kept
    assert notes == "" and parsed[2].endswith("It shares corners with adjacent motifs.")


def test_collect_motif_results(tmp_path):
    out = tmp_path / "out"
    (out / "s2" / "xyz").mkdir(parents=True)
    (out / "s2" / "summary.json").write_text(json.dumps({
        "accepted": True, "n_attempts": 2, "fidelity": {"structure_match": True, "rmsd_A": 0.1, "cshm": 0.2},
        "xyz_coverage": {"n_sites": 4, "centre": 3, "centre_or_shell": 4, "not_covered": 0, "motifs_without_xyz": ["1"],
                         "motifs_shell_mismatch": [], "n_sites_shell_mismatch": 0}}))
    (out / "s2" / "motif_summary.csv").write_text("entry_id,motif_id,motif_file\ns2,1,\ns2,2,m2_x.xyz\n")
    (out / "s10").mkdir()
    (out / "s10" / "summary.json").write_text(json.dumps({"accepted": False, "n_attempts": 5}))
    cifs = tmp_path / "cifs"
    cifs.mkdir()
    for n in ("s2", "s10", "s3"):
        (cifs / f"{n}.cif").write_text("")
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "collect_motif_results.py"), "--root", str(out), "--cifs", str(cifs)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    import csv
    rows = list(csv.DictReader((out / "annotation_status.csv").open()))
    assert [(x["entry_id"], x["status"]) for x in rows] == [("s2", "accepted"), ("s3", "no result"), ("s10", "rejected")]
    assert rows[0]["cshm"] == "0.2" and rows[0]["n_motifs_without_xyz"] == "1" and rows[2]["n_attempts"] == "5"
    assert len(list(csv.DictReader((out / "motif_summary_all.csv").open()))) == 2


def test_read_cif_keeps_the_coordinates_of_the_file(tmp_path):
    from pymatgen.core import Lattice, Structure
    from matevolve.geometry import read_cif

    s = Structure(Lattice.hexagonal(5.0, 8.0), ["Y", "Co"], [[0.33331, 0.66669, 0.25], [0.0, 0.0, 0.0]])
    f = tmp_path / "a.cif"
    f.write_text(s.to(fmt="cif"))
    assert abs(read_cif(f).frac_coords[0][0] - 0.33331) < 1e-7           # pymatgen's default would snap it to 1/3
    assert abs(Structure.from_file(f).frac_coords[0][0] - 1 / 3) < 1e-7


def test_cshm_with_cells_of_different_size():
    from pymatgen.core import Lattice, Structure
    from matevolve.geometry import cshm

    a = Structure(Lattice.hexagonal(5.0, 8.0), ["Y", "Co", "Co"], [[0, 0, 0], [1 / 3, 2 / 3, 0.25], [2 / 3, 1 / 3, 0.75]])
    b = a.copy()
    b.make_supercell([2, 1, 1])
    assert cshm(a, b) is not None and cshm(a, b) < 1e-8 and abs(cshm(a, b) - cshm(b, a)) < 1e-8


def test_motif_xyz_element_selected_shell():
    import importlib.util
    spec = importlib.util.spec_from_file_location("motif_xyz", ROOT / "scripts" / "motif_xyz.py")
    mx = importlib.util.module_from_spec(spec)
    sys.modules["motif_xyz"] = mx
    spec.loader.exec_module(mx)
    nb = lambda el, d, k: (el, None, d, k, [0, 0, 0])
    # a B centre: 4 Co, then one B, then 4 Y, four more B, and a fifth Y (the text counts 4 Co + 5 Y, B...B non-bonded)
    nbrs = [nb("Co", 2.0, k) for k in range(4)] + [nb("B", 2.87, 4)] + [nb("Y", 2.89, k) for k in range(5, 9)] \
        + [nb("B", 3.11, k) for k in range(9, 13)] + [nb("Y", 3.28, 13)]
    shell = mx._element_selected(nbrs, {"Co": 4, "Y": 5})
    assert shell is not None and [t[3] for t in shell] == [0, 1, 2, 3, 5, 6, 7, 8, 13]
    # a nearer atom of a stated element is left out: the count of the text does not fit the site
    nbrs = [nb("Co", 2.5, k) for k in range(6)] + [nb("Co", 2.877, k) for k in range(6, 9)] + [nb("Y", 2.8771, k) for k in range(9, 12)]
    assert mx._element_selected(nbrs, {"Co": 6, "Y": 3}) is None
    assert mx._element_selected(nbrs, {"Co": 6, "Y": 5}) is None        # not that many Y within the cutoff


def test_motif_xyz_count_ranges_and_boundary_ties():
    mx = sys.modules.get("motif_xyz")
    if mx is None:
        import importlib.util
        spec = importlib.util.spec_from_file_location("motif_xyz", ROOT / "scripts" / "motif_xyz.py")
        mx = importlib.util.module_from_spec(spec)
        sys.modules["motif_xyz"] = mx
        spec.loader.exec_module(mx)
    m = mx.parse_motif({"motif_id": 10, "description_standardized":
                        "A [polyhedron] of [center] Co, [vertex] Co, [vertex] Y in [distorted-cuboctahedral] coordination "
                        "with [high CN] 11–12, [binary shell] of 8 Co + 3–4 Y, [0D] [vertex-sharing]."})
    assert m.shell == {"Co": 8, "Y": 4} and m.lo("Y") == 3 and m.lo("Co") == 8 and m.shell_text == "Co8Y3-4"
    assert sorted(mx._shell_spec(m)[1]) == [11, 12]
    nb = lambda el, d, k: (el, None, d, k, [0, 0, 0])
    for d, ok in ((2.9999, False), (3.0, False), (3.0001, False), (3.2, True)):      # a stated element tied with the last shell atom
        got = mx._element_selected([nb("Co", 2.0, 0), nb("B", 2.5, 1), nb("Co", d, 3), nb("Y", 3.0, 2)], {"Co": 1, "Y": 1})
        assert (got is not None) is ok, d

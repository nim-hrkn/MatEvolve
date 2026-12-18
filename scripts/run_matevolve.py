#!/usr/bin/env python
"""MatEvolve command line: the generation loop and the two translators.

The database is a folder with ``data.csv`` and one ``<id>.cif`` (+ ``<id>.txt``
motif profile) per structure; its path is ``database.csv`` in the config.
First-principles relaxation is done by a separate tool, so one generation is
two commands with the DFT step in between:

    init                 step 0  mark the seeds (generation 0); Structure-Translate every structure without a profile
                                 -> the matevolve-cluster skill clusters the motifs into groups (fresh database) or
                                    assigns them to the frozen vocabulary (set_names)
    generate             step 1  parents -> 200 offspring (crossover + Motif Translate)   gen_XX/offspring.json
                                 -> the skill assigns the offspring motifs to the groups (motif_groups)
    rank                 step 2  ERS ranking of the offspring, 100 selected, exported one subfolder per structure
                                 for the DFT tool   gen_XX/dft/<oid>/structure.cif  (re-run it to re-rank, e.g.
                                 after changing loop.ers_* in the config; your own selection rule can replace it)
            -- run the DFT tool; copy the relaxed <oid>.cif into the database folder and append the property
               rows to data.csv (gen_XX/offspring.csv has the id / generation / parents / selected columns) --
    update               step 3  Structure Translate of the relaxed structures -> <oid>.txt, profile_file
                                 -> the skill assigns the new motifs to the groups (set_names)
                         step 4  can the next generation start?

Motif clustering and assignment are done by the matevolve-cluster skill (skills/matevolve-cluster/SKILL.md),
run in a Claude session: worker sub-agents vote, its Python tool counts, and 'apply' writes the groups back.
Each command above prints the exact skill commands when a hand-over is due.

The generation number is read from the database: 'generate' and 'rank' work on (highest generation with
properties) + 1 -- 'generate' refuses if that generation is already exported but not back in data.csv, 'rank'
refuses if its offspring are not all proposed or not yet assigned to groups; 'update' processes the highest
generation present.  --gen N overrides any of them.

    score                optional report, outside the loop: leave-one-out ERS masses per row (m_stable /
                         m_unstable / m_unknown) and the stable / >1 T counts of the seeds, of every
                         generation (selected vs unselected) and of all candidates  -> <run>/metrics.json

Batch API version (configs/batch_run.yaml, llm.provider: batch -- half price, asynchronous):

    batch                     fetch the results of every ended Message Batch into <run>/llm/replies/, then submit the
                              pending requests of <run>/llm/pending/ as a new batch; --wait polls until the open batches
                              have ended; --drive 'CMD' repeats CMD -> submit -> wait -> fetch until CMD stops asking.
                              Any command run with llm.provider: batch stops at the next model call of every chain
                              (loop.parallel_chains / --parallel of them) and prints what to do; e.g.
                                  python scripts/run_matevolve.py batch --config configs/batch_run.yaml --run runs/magnet \
                                      --drive 'python scripts/run_matevolve.py update --config configs/batch_run.yaml --run runs/magnet'

Setup check:

    check [--llm]             versions, API key, M3GNet (matgl + weights), database and motif-group files;
                              --llm also sends one short message to the model

Your own initial database:

    template [--cifs DIR]     write database/data.csv with the expected columns (one row per CIF in DIR,
                              properties left blank for you to fill) and copy the CIFs next to it

The translators on their own (no database needed):

    structure-translate --cif FILE_OR_DIR   Structure Translate: CIF -> motif profile (+ rebuilt CIF; StructureMatcher verdict at
                                            ltol 0.3 / stol 0.5 / 10 deg, RMSD and whole-cell CShM of the rebuilt structure are
                                            printed and written to summary.json "fidelity")
                                            --xyz [csm|all]: also export every site-centred motif as an XYZ cluster cut from the
                                            original CIF (xyz/*.xyz, xyz/index.json, motif_summary.csv; scripts/motif_xyz.py,
                                            no model call; docs/MOTIF_ABBREVIATIONS.md explains the file names)
    cost --run RUN [--by chain agent ...]   token usage and cost of the API calls of a run (usage.jsonl, written by the providers
                                            anthropic and batch; prices: matevolve/usage.py) -- needs no --config
    motif-translate     --profile FILE      Motif Translate: motif profile (.txt / .json / design.json) -> CIF
    motif-translate     --parents A.txt B.txt   motif editing first: the design agent crosses the parent profiles
                                            (--operator CROSSOVER) into one design, which is then realized -> CIF

Examples::

    python scripts/run_matevolve.py init     --config configs/magnet_run.yaml --run runs/magnet
    python scripts/run_matevolve.py generate --config configs/magnet_run.yaml --run runs/magnet
    #   ... the matevolve-cluster skill assigns the offspring motifs (commands printed by 'generate') ...
    python scripts/run_matevolve.py rank     --config configs/magnet_run.yaml --run runs/magnet
    #   ... DFT; copy the relaxed CIFs and append the rows to database/data.csv ...
    python scripts/run_matevolve.py update   --config configs/magnet_run.yaml --run runs/magnet
    python scripts/run_matevolve.py structure-translate --config configs/magnet_run.yaml --cif SmFe12.cif --out runs/translate
    python scripts/run_matevolve.py motif-translate     --config configs/magnet_run.yaml --profile SmFe12.txt --out runs/translate
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import shlex
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from matevolve.config import build_llm, build_operator, build_translator, load_yaml  # noqa: E402
from matevolve.database import Columns, Database  # noqa: E402
from matevolve.llm import AgentClient, BatchClient, NeedReply  # noqa: E402
from matevolve.loop import LoopConfig, MatEvolve  # noqa: E402


SKILL = Path(__file__).resolve().parents[1] / "skills" / "matevolve-cluster"
SKILL_TOOL = SKILL / "scripts" / "cluster_tools.py"


DUMMY_NOTE = ("This folder was produced with llm.provider: dummy (matevolve/dummy_llm.py): every model reply is a placeholder "
              "built from the request. Smoke test only -- nothing here is a scientific result.\n")


def mark_dummy(cfg, folder: Path) -> None:
    """Leave DUMMY_LLM.txt in a run / output folder produced without a language model."""
    if (cfg.get("llm") or {}).get("provider") == "dummy":
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "DUMMY_LLM.txt").write_text(DUMMY_NOTE, encoding="utf-8")
        print("DUMMY MODEL: llm.provider is 'dummy' -- placeholder replies, smoke test only")


def build(args) -> MatEvolve:
    cfg = load_yaml(Path(args.config))
    run_dir = Path(args.run)
    mark_dummy(cfg, run_dir)
    if (cfg.get("llm") or {}).get("provider") in ("agent", "batch"):
        cfg.setdefault("llm", {}).setdefault("exchange", str(run_dir / "llm"))   # <run>/llm/{pending,replies,...}
    llm = build_llm(cfg, run_dir / "logs" / "conversations.jsonl", step="matevolve")
    translator = build_translator(cfg, llm)
    operator = build_operator(cfg, llm)
    dcfg = cfg.get("database") or {}
    db_csv = Path(args.database or dcfg.get("csv", "database/data.csv"))
    columns = Columns(**{k: v for k, v in (dcfg.get("columns") or {}).items() if k in Columns.__dataclass_fields__})
    db = Database(db_csv, columns)
    loop_cfg = LoopConfig(**{k: v for k, v in (cfg.get("loop") or {}).items() if k in LoopConfig.__dataclass_fields__})
    if getattr(args, "parallel", None):
        loop_cfg.parallel_chains = args.parallel
    me = MatEvolve(run_dir, db, translator, operator, loop_cfg)
    me._clusters_path = Path((cfg.get("clustering") or {}).get("clusters_json", str(db.dir / "motif_groups" / "clusters.json")))  # type: ignore[attr-defined]
    me._dummy = (cfg.get("llm") or {}).get("provider") == "dummy"  # type: ignore[attr-defined]
    return me


def skill_step(me: MatEvolve, what: str, source: Path, state: Path, apply_target: str) -> str:
    """The hand-over message to the matevolve-cluster skill (run in Claude: Cowork / Claude Code).
    With llm.provider: dummy the same tool is driven without workers (``dummy-votes``), so the smoke test
    can follow the printed commands literally."""
    vocab = me._clusters_path  # type: ignore[attr-defined]
    frozen = vocab.is_file()
    dummy = getattr(me, "_dummy", False)
    q = shlex.quote                                        # paths may contain spaces: the printed lines must be pasteable
    tool, vocab_q, source_q, state_q = q(str(SKILL_TOOL)), q(str(vocab)), q(str(source)), q(str(state))
    if dummy:
        init = (f"python {tool} init --motifs {source_q} --state {state_q} --mode full"
                + (f" --dictionary {vocab_q}" if frozen else "") + (" --only-unassigned" if source.is_dir() and frozen else ""))
        return "\n".join([
            f"next (DUMMY): {'assign the ' + what + ' to the frozen motif groups' if frozen else 'build the motif-group vocabulary from the ' + what}"
            " without a model -- tag-based votes, smoke test only:",
            f"  {init}",
            f"  python {tool} passes      --state {state_q} --round 0",
            f"  python {tool} dummy-votes --state {state_q} --round 0",
            f"  python {tool} tally       --state {state_q} --round 0",
            f"  python {tool} finalize    --state {state_q} --round 0",
            f"  python {tool} apply       --state {state_q} {apply_target}",
        ])
    head = (f"next: assign the {what} to the frozen motif groups with the matevolve-cluster skill"
            if frozen else f"next: build the motif-group vocabulary from the {what} with the matevolve-cluster skill")
    init = (f"python {tool} init --motifs {source_q} --state {state_q} --dictionary {vocab_q}"
            + (" --only-unassigned" if source.is_dir() else "")) if frozen else \
           f"python {tool} init --motifs {source_q} --state {state_q} --mode pilot"
    return "\n".join([
        head,
        f"  open {SKILL / 'SKILL.md'} in a Claude session and follow it; the Python steps are:",
        f"  {init}",
        f"  python {tool} passes --state {state_q} --round 0      # then the worker votes, tally, "
        + ("finalize" if frozen else "decide / converge ... finalize"),
        f"  python {tool} apply --state {state_q} {apply_target}",
    ])


def report_pending(llm, command: str) -> bool:
    """Agent transport: list the model replies the skill session has to supply, then the command to re-run."""
    if not isinstance(llm, AgentClient):
        return False
    pend = llm.pending()
    if not pend:
        return False
    if isinstance(llm, BatchClient):
        flying = llm.in_flight()
        new = [p for p in pend if p.stem not in flying]
        print(f"\nMODEL REPLIES NEEDED: {len(pend)} request(s) in {llm.pending_dir} -- "
              f"{len(flying)} in {len(llm.open_batches())} open batch(es), {len(new)} not yet submitted")
        words = shlex.split(command)
        keep = [w for i, w in enumerate(words) if w in ("--config", "--run", "--out") or (i and words[i - 1] in ("--config", "--run", "--out"))]
        batch_cmd = " ".join([words[0], words[1], "batch"] + [shlex.quote(w) for w in keep])
        print(f"next:  {batch_cmd}   (submits the new requests; later fetches the results)\n"
              f"then re-run:  {command}\n"
              f"or let it cycle:  {batch_cmd} --drive {shlex.quote(command)}")
        return True
    print(f"\nMODEL REPLIES NEEDED: {len(pend)} request(s) in {llm.pending_dir}")
    for req in pend:
        d = json.loads(req.read_text(encoding="utf-8"))
        print(f"  {req.name}  step={d.get('step', '')}  chain={d.get('chain', '')}  -> write the reply to {d['reply_file']}")
    print(f"answer them (see skills/README.md: the worker reads the request file and returns the reply text only),\n"
          f"then re-run:  {command}")
    return True


def step_init(args) -> None:
    me = build(args)
    me.init()
    if report_pending(me._agent(), f"python scripts/run_matevolve.py init --config {shlex.quote(str(args.config))} --run {shlex.quote(str(args.run))}"):
        return
    print(f"database: {len(me.db)} structures, {len(me.db.validated_ids())} with properties, "
          f"{len(me.db) - len(me.db.needs_profile())} with motif profiles, {len(me.db.needs_groups())} without motif groups")
    if me.needs_assignment():
        print(skill_step(me, "database motifs", me.db.dir, Path(args.run) / "cluster_init", f"--database {shlex.quote(str(me.db.dir))}"))
    else:
        print("every structure has motif groups: run 'generate'")


def check_cli(args) -> None:
    """Report whether everything a run needs is in place; exit code 1 if something essential is missing."""
    import importlib.metadata as md
    import os
    import platform

    ok = True

    def line(status, what, detail=""):
        print(f"  [{status}] {what}" + (f": {detail}" if detail else ""))

    print(f"python {platform.python_version()} on {platform.system()} {platform.machine()}")
    for pkg in ("pymatgen", "anthropic", "numpy", "scipy", "pyyaml"):
        try:
            line("ok", pkg, md.version(pkg))
        except md.PackageNotFoundError:
            line("MISSING", pkg); ok = False
    cfg = load_yaml(Path(args.config))
    lcfg = cfg.get("llm") or {}
    provider = lcfg.get("provider", "anthropic")
    if provider == "dummy":
        line("DUMMY", "model", "llm.provider: dummy -- placeholder replies built from each request, no language model; "
             "SMOKE TEST ONLY, nothing this run produces is a result")
    elif provider == "agent":
        line("ok", "model", "llm.provider: agent -- replies are written by the Claude session running the skills (no API key needed)")
    elif provider == "batch":
        key_env = lcfg.get("api_key_env", "ANTHROPIC_API_KEY")
        line("ok" if os.environ.get(key_env) else "MISSING", key_env,
             "set -- llm.provider: batch sends the requests to the Message Batches API with 'batch'" if os.environ.get(key_env)
             else f"export {key_env}=... (needed by 'batch', which sends the requests to the Message Batches API)")
        ok = ok and bool(os.environ.get(key_env))
    else:
        key_env = lcfg.get("api_key_env", "ANTHROPIC_API_KEY")
        line("ok" if os.environ.get(key_env) else "MISSING", key_env,
             "set" if os.environ.get(key_env) else f"export {key_env}=... (needed for every model call)")
        ok = ok and bool(os.environ.get(key_env))

    t = cfg.get("translate") or {}
    if t.get("prerelax", True):
        try:
            line("ok", "matgl", md.version("matgl"))
            from matevolve.geometry import DEFAULT_M3GNET, M3GNetRelaxer
            rel = M3GNetRelaxer(fmax=t.get("prerelax_fmax", 1.0), steps=t.get("prerelax_steps", 100),
                                model=t.get("prerelax_model", DEFAULT_M3GNET))
            rel._load()
            if rel._relaxer is None:
                line("WARN", "M3GNet weights", f"'{rel.model_name}' could not be loaded (see the warning above); matgl fetches "
                     "it from the Hugging Face org 'materialyze' into ~/.cache/matgl on first use")
                try:
                    from huggingface_hub import HfApi
                    names = sorted(m.id.split("/", 1)[1] for m in HfApi().list_models(author="materialyze"))
                    line("info", "models offered by materialyze", ", ".join(names) or "(none visible)")
                    line("info", "to switch", "set translate.prerelax_model in the config to one of them")
                except Exception as exc:
                    line("info", "could not list the materialyze models", str(exc)[:120])
            else:
                from pymatgen.core import Lattice, Structure
                s = Structure(Lattice.cubic(2.9), ["Fe", "Fe"], [[0, 0, 0], [0.5, 0.5, 0.5]])
                r = rel(s)
                line("ok", "M3GNet pre-relaxation", f"test relaxation of bcc Fe: a = {r.lattice.a:.3f} A")
        except md.PackageNotFoundError:
            line("WARN", "matgl", "not installed: pip install matgl  (Text2CIF structures will be re-translated unrelaxed)")
    else:
        line("ok", "pre-relaxation", "disabled in the config (translate.prerelax: false)")

    dcfg = cfg.get("database") or {}
    db_csv = Path(args.database or dcfg.get("csv", "database/data.csv"))
    if db_csv.is_file():
        from matevolve.database import Database
        db = Database(db_csv)
        line("ok", "database", f"{db_csv} -- {len(db)} structures, {len(db.validated_ids())} with properties, "
             f"{len(db) - len(db.needs_profile())} with motif profiles")
    else:
        line("WARN", "database", f"{db_csv} not found: scripts/fetch_database.py or run_matevolve.py template")
    clusters = Path((cfg.get("clustering") or {}).get("clusters_json", str(db_csv.parent / "motif_groups" / "clusters.json")))
    line("ok" if clusters.is_file() else "WARN", "motif-group vocabulary",
         str(clusters) if clusters.is_file() else f"{clusters} not found: the matevolve-cluster skill builds it (see 'init')")

    if args.llm:
        llm = build_llm(cfg)
        if isinstance(llm, BatchClient):
            line("ok", "model", "provider 'batch': requests are collected in the exchange folder and sent with 'batch', nothing to call now")
            llm = None
        elif isinstance(llm, AgentClient):
            line("ok", "model", "provider 'agent': replies are written by the skill session, nothing to call")
            llm = None
        elif provider == "dummy":
            line("DUMMY", "model", "provider 'dummy': nothing to call")
            llm = None
    if args.llm and llm is not None:
        try:
            reply = llm.complete([{"role": "user", "content": "Reply with the single word OK."}])
            line("ok", f"model {llm.model}", f"replied {reply[:40]!r}")
        except Exception as exc:
            line("FAIL", f"model {llm.model}", str(exc)[:200]); ok = False
    print("setup complete" if ok else "setup incomplete -- fix the MISSING/FAIL items above")
    if not ok:
        raise SystemExit(1)


def template_cli(args) -> None:
    """An empty database folder in the expected layout (optionally one row per CIF of --cifs)."""
    from pymatgen.core import Structure

    cfg = load_yaml(Path(args.config))
    dcfg = cfg.get("database") or {}
    out = Path(args.out or Path(args.database or dcfg.get("csv", "database/data.csv")).parent)
    out.mkdir(parents=True, exist_ok=True)
    col = Columns(**{k: v for k, v in (dcfg.get("columns") or {}).items() if k in Columns.__dataclass_fields__})
    fields = [col.id, col.formula, col.e_hull, col.mu0ms, col.spacegroup, col.generation, col.parents, col.selected,
              col.groups, col.profile_file, col.novel, col.new_prototype]
    csv_path = out / "data.csv"
    if csv_path.is_file() and not args.force:
        raise SystemExit(f"{csv_path} exists; pass --force to overwrite")
    rows = []
    for cif in (sorted(Path(args.cifs).glob("*.cif")) if args.cifs else []):
        s = Structure.from_file(cif)
        (out / cif.name).write_bytes(cif.read_bytes())
        rows.append({col.id: cif.stem, col.formula: s.composition.reduced_formula})
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})
    (out / "README.txt").write_text(f"""MatEvolve database folder -- one row of data.csv per structure, <id>.cif next to it.

Fill in before 'init':
  {col.id:22s} structure id = file stem of <id>.cif
  {col.formula:22s} reduced formula (optional, filled from the CIF by 'template')
  {col.e_hull:22s} energy above the convex hull, eV/atom (from your DFT / property tool)   -- required
  {col.mu0ms:22s} saturation magnetization mu0*Ms, tesla                                   -- required for the magnetic parent pool
Optional, read by 'score':
  {col.spacegroup:22s} space-group number of the relaxed structure (else computed from the CIF)
  {col.novel:22s} True/False: no match in the reference database (novelty)
  {col.new_prototype:22s} True/False: prototype absent from the reference database
Written by the loop (leave empty):
  {col.generation}, {col.parents}, {col.selected}, {col.groups}, {col.profile_file}, m_stable, m_unstable, m_unknown
""", encoding="utf-8")
    print(f"{len(rows)} rows -> {csv_path}; fill in {col.e_hull} (and {col.mu0ms}) then run 'init'")


def cost_cli(args) -> None:
    """Token usage and cost of a run, from every usage.jsonl under --run (or --out); writes usage_summary.json there."""
    from matevolve import usage

    root = Path(args.out) if args.out else Path(args.run)
    records = usage.load(root)
    if not records:
        raise SystemExit(f"no {usage.USAGE_FILE} under {root}: nothing was recorded. Usage is recorded by llm.provider anthropic "
                         "(next to conversations.jsonl) and batch (in llm/); the agent transport makes no API call.")
    if (args.price_in is None) != (args.price_out is None):
        raise SystemExit("--price-in and --price-out go together")
    price = (args.price_in, args.price_out) if args.price_in is not None else None
    summary = usage.summarize(records, by=args.by, price=price)
    print(usage.format_report(summary))
    models = sorted({str(r.get("model", "")) for r in records})
    if price:
        print(f"prices: ${price[0]:g} input / ${price[1]:g} output per million tokens (given), batch responses at half price")
    else:
        print("prices (USD per million tokens, input / output; table of " + usage.PRICES_AS_OF + "; batch responses at half price): "
              + ", ".join(f"{m} {'%g / %g' % usage.price_of(m) if usage.price_of(m) else 'no price'}" for m in models))
    print("output tokens include the thinking tokens; the Anthropic Console has the billed amount.")
    if root.is_dir():
        (root / "usage_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
        print("->", root / "usage_summary.json")


def batch_cli(args) -> None:
    """Message Batches transport: fetch the ended batches, submit the pending requests (optionally wait / drive a command)."""
    import subprocess
    import time

    cfg = load_yaml(Path(args.config))
    if (cfg.get("llm") or {}).get("provider") != "batch":
        raise SystemExit(f"{args.config}: llm.provider is {(cfg.get('llm') or {}).get('provider')!r}, 'batch' needs llm.provider: batch "
                         "(configs/batch_run.yaml)")
    exchange = (cfg.get("llm") or {}).get("exchange") or str((Path(args.out) if args.out else Path(args.run)) / "llm")
    cfg.setdefault("llm", {})["exchange"] = exchange
    llm = build_llm(cfg, step="batch")
    assert isinstance(llm, BatchClient)

    def fetch() -> dict:
        c = llm.fetch()
        if c["written"] or c["errored"]:
            print(f"fetched: {c['written']} reply(ies) written to {llm.replies_dir}, {c['errored']} request(s) errored / expired "
                  f"(kept pending, resubmitted; details in {llm.ledger_path})")
        return c

    def wait() -> None:
        while llm.open_batches():
            c = fetch()
            if not llm.open_batches():
                break
            print(f"waiting: {c['processing']} request(s) in {len(llm.open_batches())} batch(es) still processing; "
                  f"next check in {args.poll}s")
            time.sleep(args.poll)

    def submit() -> None:
        try:
            bid = llm.submit()
        except TypeError as exc:                       # the SDK found no credentials
            raise SystemExit(f"cannot submit the batch: {exc}\n"
                             f"sign in with 'ant auth login' (Claude Console account) or export {(cfg.get('llm') or {}).get('api_key_env', 'ANTHROPIC_API_KEY')}=...") from None
        if bid:
            print(f"submitted batch {bid}: {len(llm.in_flight())} request(s) in flight ({llm.ledger_path})")

    if args.drive:
        rounds = 0
        while True:
            print(f"--- round {rounds}: {args.drive}")
            res = subprocess.run(shlex.split(args.drive))
            if res.returncode != 0:
                raise SystemExit(f"the driven command exited with {res.returncode}; stopping")
            if not llm.pending():
                print("the command no longer asks for model replies -- done")
                return
            submit()
            wait()
            rounds += 1
        return
    if args.wait:
        wait()
    else:
        fetch()
    submit()
    flying, pend = llm.in_flight(), llm.pending()
    print(f"status: {len(pend)} pending request(s), {len(flying)} in {len(llm.open_batches())} open batch(es), "
          f"{len(pend) - len(flying)} unsubmitted")
    if llm.open_batches():
        print(f"later: python scripts/run_matevolve.py batch --config {shlex.quote(str(args.config))} "
              + (f"--out {shlex.quote(str(args.out))}" if args.out else f"--run {shlex.quote(str(args.run))}")
              + "   (fetches the results once the batch has ended; add --wait to block until then)")


def export_motif_xyz(sdir: Path, cif: Path, mode: str) -> None:
    """--xyz: write <sdir>/xyz/*.xyz, xyz/index.json and <sdir>/motif_summary.csv with scripts/motif_xyz.py.

    Deterministic post-processing of files already on disk (profile.json + the original CIF): no model call,
    so it adds no request to the agent / batch exchange and does not change the replay.
    """
    if not (sdir / "profile.json").is_file():
        return
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import motif_xyz

    extra = {"plain": [], "csm": ["--csm"], "all": ["--csm", "--all-sites"]}[mode]
    motif_xyz.main(["--profile", str(sdir), "--cif", str(cif)] + extra)


def record_run_conditions(out: Path, cfg: dict, args) -> None:
    """<out>/run_conditions.json: what is needed to state how the results of this folder were produced.

    Code version, model, settings, tolerances and every distinct command run on the folder (a run through the
    agent / batch transport repeats the same command; it is listed once).  Bookkeeping only: nothing of it reaches
    a prompt.
    """
    import subprocess
    from datetime import datetime, timezone
    from matevolve.geometry import REPORT_TOLERANCES, RMSD_TOLERANCES
    from matevolve.llm import accepts_temperature

    ROOT = Path(__file__).resolve().parents[1]

    def git(*a: str) -> str:
        try:
            return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, timeout=20).stdout.strip()
        except Exception:
            return ""

    def version(name: str) -> str:
        try:
            from importlib.metadata import version as v
            return v(name)
        except Exception:
            return ""

    path = out / "run_conditions.json"
    old = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    command = "python " + " ".join(shlex.quote(a) for a in [Path(sys.argv[0]).as_posix().replace(ROOT.as_posix() + "/", "")] + sys.argv[1:])
    llm = cfg.get("llm") or {}
    cond = {
        "first_run_utc": old.get("first_run_utc", now), "last_run_utc": now,
        "commands": old.get("commands", []) + ([command] if command not in old.get("commands", []) else []),
        "code": {"commit": git("rev-parse", "HEAD"), "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
                 "uncommitted_changes": bool(git("status", "--porcelain", "--untracked-files=no"))},
        "llm": {k: llm.get(k) for k in ("provider", "model", "temperature", "max_tokens", "effort", "request_id_by_attempt")},
        "temperature_sent": bool(llm.get("temperature") is not None and accepts_temperature(str(llm.get("model", "")))),
        "translate": cfg.get("translate") or {},
        "acceptance": "coverage recall == 1 and precision >= translate.precision_threshold (motif-by-motif verdicts by the "
                      "language model, ratios and rule in Python) and StructureMatcher(original, rebuilt)",
        "structure_matcher_report": dict(REPORT_TOLERANCES), "rmsd_correspondence_tolerances": dict(RMSD_TOLERANCES),
        "fidelity": "rmsd_A: pymatgen get_rms_dist (rebuilt scaled to the volume per atom of the original); cshm: Eq. S5 of "
                    "the paper's SI S4.2 over the cell, translation / rotation (proper or improper) / uniform scaling "
                    "minimized, atom correspondence from StructureMatcher",
        "xyz": getattr(args, "xyz", None),
        "packages": {n: version(n) for n in ("pymatgen", "spglib", "matgl", "torch", "numpy", "anthropic")},
    }
    path.write_text(json.dumps(cond, indent=1), encoding="utf-8")


def translate_cli(args) -> None:
    """structure-translate / motif-translate on files, without the database."""
    from pymatgen.core import Structure

    from matevolve.geometry import REPORT_TOLERANCES, cshm, rmsd, structures_match
    from matevolve.profile import DesignConcept, MotifProfile, parse_profile_txt, profile_to_txt

    cfg = load_yaml(Path(args.config))
    out = Path(args.out or Path(args.run) / args.step.replace("-", "_"))
    mark_dummy(cfg, out)
    llm = build_llm(cfg, out / "conversations.jsonl", step=args.step)
    translator = build_translator(cfg, llm)

    if args.step == "structure-translate":
        xyz = getattr(args, "xyz", None)
        out.mkdir(parents=True, exist_ok=True)
        record_run_conditions(out, cfg, args)
        src = Path(args.cif)
        cifs = sorted(src.glob("*.cif")) if src.is_dir() else [src]
        import hashlib
        from matevolve.geometry import CIF_FRAC_TOLERANCE, read_cif
        for cif in cifs:
            s = read_cif(cif)                 # coordinates as written in the file, full cell
            sdir = out / cif.stem
            source = {"cif": cif.name, "cif_sha256": hashlib.sha256(cif.read_bytes()).hexdigest(),
                      "cif_frac_tolerance": CIF_FRAC_TOLERANCE, "model": (cfg.get("llm") or {}).get("model"),
                      "n_sites": len(s), "formula": s.composition.formula}     # the cell handed to the model, unconverted
            if (cfg.get("llm") or {}).get("effort"):      # only when set, so that earlier records stay comparable
                source["effort"] = cfg["llm"]["effort"]
            if (sdir / "summary.json").is_file():
                old = json.loads((sdir / "summary.json").read_text()).get("input")
                if old != source:
                    # a result of another input file, reading rule or model: neither reused silently nor overwritten
                    print(f"{cif.stem}: NOT REUSED, NOT OVERWRITTEN -- {sdir} holds a result for a different input "
                          f"(recorded {old}, now {source}); move that folder away or use another --out")
                    continue
                print(f"{cif.stem}: done earlier -> {sdir}")
                done = json.loads((sdir / "summary.json").read_text())
                fid = done.get("fidelity")
                if fid and fid.get("cshm") is None and (sdir / "rebuilt.cif").is_file():
                    c = cshm(s, Structure.from_file(sdir / "rebuilt.cif"))     # no model call: a value left open earlier
                    if c is not None:
                        fid["cshm"] = round(c, 4)
                        (sdir / "summary.json").write_text(json.dumps(done, indent=1))
                if xyz and not (sdir / "xyz" / "index.json").is_file():
                    export_motif_xyz(sdir, cif, xyz)
                continue
            if hasattr(llm, "chain"):
                llm.chain = cif.stem
            try:
                res = translator.structure_translate(s, source=cif.stem)
            except NeedReply:
                if len(llm.requested) >= int(getattr(args, "parallel", 6) or 6):
                    break
                continue
            res.save(sdir)
            sfile = sdir / "summary.json"
            summary = json.loads(sfile.read_text())
            summary["input"] = source
            last = res.attempts[-1].coverage if res.attempts else None
            if last is not None:              # the numbers behind the verdict (motif-by-motif judgements are the model's)
                summary["coverage"] = {"recall": last.get("recall"), "precision": last.get("precision")}
            sfile.write_text(json.dumps(summary, indent=1))
            line = f"{cif.stem}: accepted={res.accepted} attempts={len(res.attempts)}"
            if res.profile is not None:
                (sdir / f"{cif.stem}.txt").write_text(profile_to_txt(res.profile), encoding="utf-8")
                line += f" motifs={len(res.profile)}"
            if res.rebuilt is not None:
                d, c = rmsd(s, res.rebuilt), cshm(s, res.rebuilt)
                ok = structures_match(s, res.rebuilt, REPORT_TOLERANCES)
                line += f" match={ok} rmsd={d if d is None else round(d, 3)} cshm={c if c is None else round(c, 4)}"
                # whole-cell fidelity of the rebuilt structure, kept with the result (the other keys are untouched)
                sfile = sdir / "summary.json"
                if sfile.is_file():
                    summary = json.loads(sfile.read_text())
                    summary["fidelity"] = {"structure_match": bool(ok), "rmsd_A": d if d is None else round(d, 4),
                                           "cshm": c if c is None else round(c, 4)}
                    sfile.write_text(json.dumps(summary, indent=1))
            print(line, "->", sdir)
            if xyz:
                export_motif_xyz(sdir, cif, xyz)
        report_pending(llm, f"python scripts/run_matevolve.py structure-translate --config {args.config} --cif {shlex.quote(str(args.cif))} --out {shlex.quote(str(out))}")
        return

    def load_profile(path: Path) -> MotifProfile:
        if path.suffix == ".json":
            return MotifProfile.from_dict(json.loads(path.read_text(encoding="utf-8")))
        prof = parse_profile_txt(path.read_text(encoding="utf-8"), composition=args.composition or "", source=path.stem)
        if not prof.composition:
            raise SystemExit(f"{path}: no 'Composition:' line -- pass --composition")
        return prof

    if getattr(args, "parents", None):                              # motif editing first: parents -> design -> structure
        parents = [load_profile(Path(x)) for x in args.parents]
        name = "+".join(p.source or Path(x).stem for p, x in zip(parents, args.parents))
        sdir = out / name
        sdir.mkdir(parents=True, exist_ok=True)
        operator = build_operator(cfg, llm)
        if hasattr(llm, "chain"):
            llm.chain = name
        try:
            if (sdir / "design.json").is_file():
                design = DesignConcept.from_dict(json.loads((sdir / "design.json").read_text(encoding="utf-8")))
            else:
                designs = operator.propose(parents, operator=args.operator, max_designs=1)
                if not designs:
                    raise SystemExit("the design agent returned no usable design")
                design = designs[0]
                (sdir / "design.json").write_text(json.dumps(design.to_dict(), indent=1), encoding="utf-8")
                print(f"design ({args.operator}): {design.composition}\n{design.text_description}")
            res = translator.motif_translate(design)
        except NeedReply:
            report_pending(llm, f"python scripts/run_matevolve.py motif-translate --config {args.config} "
                                f"--parents {' '.join(shlex.quote(x) for x in args.parents)} --out {shlex.quote(str(out))}")
            return
        res.save(sdir)
        print(f"{name}: accepted={res.accepted} attempts={len(res.attempts)}"
              + (f" -> {sdir / 'final.cif'}" if res.structure is not None else " (no valid structure)"))
        return

    prof_path = Path(args.profile)
    if prof_path.suffix == ".json":
        d = json.loads(prof_path.read_text(encoding="utf-8"))
        if "text_description" in d:                                 # a design.json of the EvoOperator
            design = DesignConcept(composition=d["composition"], text_description=d["text_description"],
                                   motifs=list(d.get("motifs", [])), operator=d.get("operator", "MANUAL"),
                                   parents=list(d.get("parents", [])))
        else:                                                       # a <id>.profile.json
            prof = MotifProfile.from_dict(d)
            design = DesignConcept(composition=args.composition or prof.composition, text_description=prof.text_description(),
                                   motifs=[m.text for m in prof.motifs], operator="MANUAL")
    else:                                                           # a <id>.txt
        prof = parse_profile_txt(prof_path.read_text(encoding="utf-8"), composition=args.composition or "", source=prof_path.stem)
        if not prof.composition:
            raise SystemExit("the profile has no 'Composition:' line: pass --composition")
        design = DesignConcept(composition=prof.composition, text_description=prof.text_description(),
                               motifs=[m.text for m in prof.motifs], operator="MANUAL")
    if hasattr(llm, "chain"):
        llm.chain = prof_path.stem
    try:
        res = translator.motif_translate(design)
    except NeedReply:
        report_pending(llm, f"python scripts/run_matevolve.py motif-translate --config {args.config} --profile {shlex.quote(str(args.profile))} --out {shlex.quote(str(out))}")
        return
    sdir = out / prof_path.stem
    res.save(sdir)
    print(f"{prof_path.stem}: accepted={res.accepted} attempts={len(res.attempts)}"
          + (f" -> {sdir / 'final.cif'}" if res.structure is not None else " (no valid structure)"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["check", "init", "generate", "rank", "update", "score", "template", "structure-translate", "motif-translate", "batch", "cost"])
    ap.add_argument("--config", help="the run's YAML configuration (every command except cost)")
    ap.add_argument("--run", default="runs/matevolve", help="run directory (gen_XX/, translate/, logs/)")
    ap.add_argument("--database", help="path of data.csv (default: database.csv in the config)")
    ap.add_argument("--gen", type=int, help="override the generation number detected from the database (generate / rank / update)")
    ap.add_argument("--grid-search-alpha", action="store_true", help="score: re-select the ERS alpha by cross-validation")
    ap.add_argument("--score", action="store_true", help="update: also write the ERS report")
    ap.add_argument("--cif", help="structure-translate: a CIF file or a folder of CIFs")
    ap.add_argument("--xyz", nargs="?", const="plain", choices=["plain", "csm", "all"],
                    help="structure-translate: also write xyz/*.xyz, xyz/index.json and motif_summary.csv per structure "
                         "(scripts/motif_xyz.py; 'csm' adds the ChemEnv continuous symmetry measures; 'all' = csm and one XYZ "
                         "per matching site instead of one per symmetry orbit)")
    ap.add_argument("--profile", help="motif-translate: a motif profile (<id>.txt, <id>.profile.json or design.json)")
    ap.add_argument("--parents", nargs="+", help="motif-translate: two (or more) parent profiles -> the design agent edits them "
                                                 "into one offspring design (--operator), which is then realized")
    ap.add_argument("--operator", default="CROSSOVER", help="motif-translate --parents: CROSSOVER | 'ELEMENT MUTATION' | 'GEOMETRY MUTATION'")
    ap.add_argument("--composition", help="motif-translate: composition if the profile file has none")
    ap.add_argument("--out", help="structure-translate / motif-translate: output folder (default <run>/<step>); template: database folder")
    ap.add_argument("--cifs", help="template: folder of CIFs to list in data.csv (copied into the database folder)")
    ap.add_argument("--force", action="store_true", help="template: overwrite an existing data.csv")
    ap.add_argument("--llm", action="store_true", help="check: also send one short message to the model")
    ap.add_argument("--parallel", type=int, default=None, help="agent / batch transport: chains advanced per run (default loop.parallel_chains)")
    ap.add_argument("--wait", action="store_true", help="batch: poll until every open batch has ended before fetching")
    ap.add_argument("--poll", type=int, default=60, help="batch --wait / --drive: seconds between status checks (default 60)")
    ap.add_argument("--drive", metavar="CMD", help="batch: repeat CMD -> submit -> wait -> fetch until CMD asks for no more replies")
    ap.add_argument("--by", nargs="+", default=["chain"], choices=["chain", "agent", "step", "model", "mode", "batch"],
                    help="cost: one row per value of these keys (default chain = structure / design step)")
    ap.add_argument("--price-in", type=float, help="cost: USD per million input tokens (default: the table in matevolve/usage.py)")
    ap.add_argument("--price-out", type=float, help="cost: USD per million output tokens")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()
    if args.step == "cost":
        cost_cli(args)
        return
    if not args.config:
        ap.error("--config is required")
    import warnings
    warnings.filterwarnings("ignore", message="Issues encountered while parsing CIF")   # pymatgen rounding notices
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    if args.step == "check":
        check_cli(args)
        return
    if args.step == "template":
        template_cli(args)
        return
    if args.step == "batch":
        batch_cli(args)
        return
    if args.step in ("structure-translate", "motif-translate"):
        if not (args.cif if args.step == "structure-translate" else (args.profile or args.parents)):
            ap.error(f"{args.step} needs --{'cif' if args.step == 'structure-translate' else 'profile (or --parents)'}")
        translate_cli(args)
        return
    if args.step == "init":
        step_init(args)
        return
    me = build(args)
    g = args.gen
    if args.step == "generate":
        if g is None:
            g, why = me.generation_to_generate()
            if why:
                raise SystemExit(why)
        pending = me.needs_assignment()
        if pending:
            raise SystemExit(f"{len(pending)} pool structures have a profile but no motif groups yet.\n"
                             + skill_step(me, "database motifs", me.db.dir, Path(args.run) / f"cluster_db_g{g:02d}", f"--database {shlex.quote(str(me.db.dir))}"))
        gdir = me.gen_dir(g)
        print(f"database: generations 0..{g - 1} present -> generating the offspring of generation {g}")
        offspring = me.propose(g)
        if report_pending(me._agent(), f"python scripts/run_matevolve.py generate --config {shlex.quote(str(args.config))} --run {shlex.quote(str(args.run))}"):
            print(f"generation {g}: {len(offspring)}/{me.cfg.offspring_per_generation} offspring accepted so far")
            return
        print(f"generation {g}: {len(offspring)} offspring -> {gdir / 'offspring.json'}")
        if me.unassigned_offspring(g):
            print(skill_step(me, f"offspring of generation {g}", gdir / "offspring.json", gdir / "cluster_offspring",
                             f"--offspring {shlex.quote(str(gdir / 'offspring.json'))}"))
        print(f"then: python scripts/run_matevolve.py rank --config {shlex.quote(str(args.config))} --run {shlex.quote(str(args.run))}")
    elif args.step == "rank":
        if g is None:
            g, why = me.generation_to_rank()
            if why:
                raise SystemExit(why)
        gdir = me.gen_dir(g)
        if me.unassigned_offspring(g):
            raise SystemExit(f"generation {g}: {len(me.unassigned_offspring(g))} offspring have no motif groups yet.\n"
                             + skill_step(me, f"offspring of generation {g}", gdir / "offspring.json", gdir / "cluster_offspring",
                                          f"--offspring {shlex.quote(str(gdir / 'offspring.json'))}"))
        print(f"generation {g}: ranking {len(json.loads((gdir / 'offspring.json').read_text()))} offspring "
              f"(ERS alpha {me.cfg.ers_alpha}, by {me.cfg.ers_rank_by})")
        for i, (oid, m_t, m_n, m_o) in enumerate(me.rank(g)[:10], 1):
            print(f"  {i:2d}. {oid:10s} m_stable={m_t:.3f} m_unstable={m_n:.3f} m_unknown={m_o:.3f}")
        manifest = me.export(g)
        if getattr(me, "_dummy", False):
            print(f"exported: {manifest} -- DUMMY: python scripts/dummy_dft.py --config {shlex.quote(str(args.config))} --run {shlex.quote(str(args.run))}   "
                  f"(placeholder properties instead of the DFT tool), then 'update'")
        else:
            print("exported:", manifest, "-- run the DFT tool, add the relaxed structures to the database, then 'update'")
    elif args.step == "update":
        if g is None:
            g, why = me.generation_to_update()
            if why:
                raise SystemExit(why)
            print(f"database: newest generation is {g} -> updating generation {g}")
        n_t = me.translate_generation(g)
        print(f"{n_t} structures translated")
        if report_pending(me._agent(), f"python scripts/run_matevolve.py update --config {shlex.quote(str(args.config))} --run {shlex.quote(str(args.run))}"):
            return
        if args.score:
            me.score(grid_search_alpha=args.grid_search_alpha)
        ok, why = me.next_generation(g)
        print(why)
        if me.needs_assignment():
            print(skill_step(me, "new structures", me.db.dir, Path(args.run) / f"cluster_db_g{g:02d}", f"--database {shlex.quote(str(me.db.dir))}"))
            print("then run 'generate' for the next generation")
    elif args.step == "score":
        print(json.dumps(me.score(grid_search_alpha=args.grid_search_alpha), indent=1))


if __name__ == "__main__":
    main()

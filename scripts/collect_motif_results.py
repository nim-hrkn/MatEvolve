#!/usr/bin/env python
"""Collect the per-structure results of ``structure-translate --xyz`` into two tables.

    python scripts/collect_motif_results.py --root OUT [--cifs DIR] [--out DIR]

``OUT`` is the output folder of structure-translate (one sub-folder per structure).  Written to ``--out``
(default ``OUT``):

``annotation_status.csv``   one row per structure: acceptance, attempts, whole-cell fidelity (StructureMatcher,
                            RMSD, CShM) and atom coverage.  Structures that were rejected keep their row
                            (``accepted`` = False); with ``--cifs`` every CIF of that folder gets a row, also the
                            ones without a result yet (``status`` = ``no result``).
``motif_summary_all.csv``   every row of every ``<id>/motif_summary.csv``, in the order of the structure ids.

Deterministic, standard library only, no model call.  Keys: a structure is ``entry_id``; a motif description is
``entry_id`` + ``motif_id``; an occurrence is ``entry_id`` + ``motif_id`` + ``centre_site`` (0-based site of the
CIF).  Rows without ``motif_file`` are descriptions for which no cluster was cut (see ``note``).
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence

STATUS_FIELDS = ["entry_id", "status", "accepted", "n_attempts", "n_motifs", "recall", "precision", "structure_match", "rmsd_A", "cshm",
                 "n_sites_input", "n_sites", "n_sites_centre", "n_sites_centre_or_shell", "n_sites_not_covered", "n_motifs_without_xyz",
                 "n_motifs_shell_mismatch", "n_sites_shell_mismatch", "n_motifs_element_selected", "n_sites_element_selected", "n_motifs_element_filtered", "n_sites_centre_nearest_shell_only", "n_sites_centre_or_shell_nearest_shell_only",
                 "n_motifs_cn_cuts_tie", "n_xyz_files", "model", "cif_sha256"]


def natural_key(name: str) -> List[object]:
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", name)]


def status_row(sdir: Path) -> Dict[str, object]:
    summary = json.loads((sdir / "summary.json").read_text(encoding="utf-8"))
    fid = summary.get("fidelity") or {}
    cov = summary.get("xyz_coverage") or {}
    profile = sdir / "profile.json"
    index = sdir / "xyz" / "index.json"
    n_motifs: object = ""
    if profile.is_file():
        n_motifs = len(json.loads(profile.read_text(encoding="utf-8")).get("motifs", []))
    return {"entry_id": sdir.name, "status": "accepted" if summary.get("accepted") else "rejected",
            "accepted": bool(summary.get("accepted")), "n_attempts": summary.get("n_attempts", ""), "n_motifs": n_motifs,
            "recall": (summary.get("coverage") or {}).get("recall", ""), "precision": (summary.get("coverage") or {}).get("precision", ""),
            "n_motifs_element_filtered": len(cov["motifs_element_filtered"]) if "motifs_element_filtered" in cov else "",
            "n_sites_centre_nearest_shell_only": cov.get("centre_nearest_shell_only", ""),
            "n_sites_centre_or_shell_nearest_shell_only": cov.get("centre_or_shell_nearest_shell_only", ""),
            "n_motifs_cn_cuts_tie": len(cov["motifs_cn_cuts_tie"]) if "motifs_cn_cuts_tie" in cov else "",
            "model": (summary.get("input") or {}).get("model", ""),
            "structure_match": fid.get("structure_match", ""), "rmsd_A": fid.get("rmsd_A", ""), "cshm": fid.get("cshm", ""),
            "n_sites_input": (summary.get("input") or {}).get("n_sites", ""),
            "n_sites": cov.get("n_sites", ""), "n_sites_centre": cov.get("centre", ""),
            "n_sites_centre_or_shell": cov.get("centre_or_shell", ""), "n_sites_not_covered": cov.get("not_covered", ""),
            "n_motifs_without_xyz": len(cov["motifs_without_xyz"]) if "motifs_without_xyz" in cov else "",
            "n_motifs_shell_mismatch": len(cov["motifs_shell_mismatch"]) if "motifs_shell_mismatch" in cov else "",
            "n_sites_shell_mismatch": cov.get("n_sites_shell_mismatch", ""),
            "n_motifs_element_selected": len(cov["motifs_element_selected"]) if "motifs_element_selected" in cov else "",
            "n_sites_element_selected": cov.get("n_sites_element_selected", ""),
            "n_xyz_files": len(list((sdir / "xyz").glob("*.xyz"))) if (sdir / "xyz").is_dir() else "",
            "cif_sha256": (summary.get("input") or {}).get("cif_sha256", "")
                          or (json.loads(index.read_text(encoding="utf-8")).get("cif_sha256", "") if index.is_file() else "")}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="output folder of structure-translate")
    ap.add_argument("--cifs", help="folder of the input CIFs: structures without a result are listed too")
    ap.add_argument("--out", help="where to write the two tables (default: --root)")
    args = ap.parse_args(argv)
    root = Path(args.root)
    out = Path(args.out) if args.out else root
    out.mkdir(parents=True, exist_ok=True)

    done = {d.name: d for d in root.iterdir() if d.is_dir() and (d / "summary.json").is_file()}
    ids = set(done)
    if args.cifs:
        ids |= {p.stem for p in Path(args.cifs).glob("*.cif")}
    order = sorted(ids, key=natural_key)

    with (out / "annotation_status.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=STATUS_FIELDS)
        w.writeheader()
        for i in order:
            w.writerow(status_row(done[i]) if i in done else {**{k: "" for k in STATUS_FIELDS}, "entry_id": i, "status": "no result"})

    fields: List[str] = []
    rows: List[Dict[str, str]] = []
    for i in order:
        f = done[i] / "motif_summary.csv" if i in done else None
        if f is None or not f.is_file():
            continue
        with f.open(newline="", encoding="utf-8") as fh:
            r = csv.DictReader(fh)
            fields += [k for k in (r.fieldnames or []) if k not in fields]
            rows += list(r)
    with (out / "motif_summary_all.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, restval="")
        w.writeheader()
        w.writerows(rows)

    n_acc = sum(1 for i in done if json.loads((done[i] / "summary.json").read_text()).get("accepted"))
    print(f"{len(order)} structures ({len(done)} with a result, {n_acc} accepted) -> {out / 'annotation_status.csv'}")
    print(f"{len(rows)} motif rows -> {out / 'motif_summary_all.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python
"""Export the site-centred motifs of a MatEvolve profile as XYZ clusters.

MatEvolve keeps a motif profile as text only.  This post-processing tool reads
``profile.json`` written by ``run_matevolve.py structure-translate`` (or
``<id>.profile.json`` of a database row), parses the machine-readable parts of
every standardized motif paragraph -- the centre element (``[center] El``, or
the first ``[framework] El`` of a layer/chain/network), the coordination
number (``[high CN] 12``) and the shell composition (``[binary shell] of
7 Co + 5 Y``) -- and looks for the sites of the original CIF whose neighbour
shell has that composition.  One XYZ file is written per motif and per
symmetry-inequivalent matching site, centre atom at the origin, in the layout
``xyz/m<k>_<TYPE>_<ARCH>-<CN>_<centre>_<shell>.xyz`` + ``motif_summary.csv``; the\ncodes are abbreviations of the MatEvolve vocabulary listed in ``docs/MOTIF_ABBREVIATIONS.md``.

Motifs without a parsable shell composition (whole-cell stackings, nets
described without counts) are listed in the summary without an XYZ file.

Usage
-----
    python scripts/motif_xyz.py --profile runs/x/structure_translate/gen0-id10 \
        --cif runs/x/cifs [--out DIR] [--csm] [--cutoff 5.0] [--symprec 0.1]

``--profile`` is a folder holding ``profile.json`` or the JSON file itself;
``--cif`` is the original CIF or a folder in which ``<source>.cif`` is found.
``--csm`` adds ChemEnv's continuous symmetry measure (CN <= 13; the closest
reference polyhedron and its CSM, comparable to the CShM column of the bundle).
Deterministic; pymatgen only (ChemEnv optional).
"""
from __future__ import annotations

import argparse
import itertools
import csv
import json
import math
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from pymatgen.core import Element, Structure

# ---------------------------------------------------------------------------
# parsing of the standardized paragraph
# ---------------------------------------------------------------------------
_EL = r"[A-Z][a-z]?"
_TYPE = re.compile(r"\[(polyhedron|cage|cluster|network|layer|chain|ring|dimer|isolated_site|void|sublattice|interpenetrating)\]")
_CENTER = re.compile(rf"\[center\]\s*({_EL})\b")
_FRAMEWORK = re.compile(rf"\[framework\]\s*({_EL})\b")
_CN = re.compile(r"\[(?:very high|high|medium|low) CN\]\s*(\d+)(?:\s*[-–]\s*(\d+))?")
_SHELL = re.compile(r"\[(pure|binary|mixed) shell\]\s*of\s*([^;.\[]*)")
_COUNT_EL = re.compile(rf"(?:(\d+)\s*[-–]\s*)?(\d+)\s*({_EL})\b")     # "8 Co", "3–4 Y" (a range of counts)
_AROUND = re.compile(rf"\bof\s+({_EL})\s+around\s+(?:each\s+|every\s+|the\s+)?({_EL})\b")
_ARCHETYPE = re.compile(r"\bin\s+\[?([a-zA-Z0-9][a-zA-Z0-9\- ]*?)\]?\s+coordination\b")


@dataclass
class MotifSpec:
    motif_id: str
    name: str
    kind: Optional[str]
    centre: Optional[str]
    cn_min: Optional[int]
    cn_max: Optional[int]
    shell: Dict[str, int]            # element -> count; empty if unknown
    pure_shell_el: Optional[str]     # element of a [pure shell] when the count is not given
    archetype: Optional[str]
    note: str = ""
    shell_els: Tuple[str, ...] = ()   # elements of a shell named without counts
    shell_lo: Dict[str, int] = field(default_factory=dict)   # lower counts where the text gives a range ("3–4 Y"); shell holds the upper

    def lo(self, el: str) -> int:
        return self.shell_lo.get(el, self.shell.get(el, 0))

    @property
    def shell_text(self) -> str:
        """The shell as the text states it, e.g. Co8Y3-4."""
        if self.shell:
            return "".join(f"{el}{self.lo(el)}-{n}" if self.lo(el) != n else f"{el}{n}"
                           for el, n in sorted(self.shell.items(), key=lambda t: (-t[1], t[0])))
        if self.pure_shell_el:
            return f"{self.pure_shell_el}*"
        return "+".join(self.shell_els) + "?" if self.shell_els else ""

    @property
    def site_centred(self) -> bool:
        if self.centre is None:
            return False
        return bool(self.shell) or (self.cn_min is not None and (self.pure_shell_el is not None or bool(self.shell_els)))


def parse_motif(motif: dict) -> MotifSpec:
    text = motif.get("description_standardized") or motif.get("description") or ""
    head = text.split(";", 1)[0]  # the S1 clause carries type, roles, CN and shell
    kind = (_TYPE.search(head) or _TYPE.search(text))
    kind_s = kind.group(1) if kind else None
    centre = _CENTER.search(text)
    centre_el = centre.group(1) if centre else None
    if centre_el is None:
        fw = _FRAMEWORK.search(head)
        centre_el = fw.group(1) if fw else None
    cn = _CN.search(text)
    cn_min = cn_max = None
    if cn:
        cn_min = int(cn.group(1))
        cn_max = int(cn.group(2)) if cn.group(2) else cn_min
    shell: Dict[str, int] = {}
    shell_lo: Dict[str, int] = {}
    pure_el = None
    shell_els: Tuple[str, ...] = ()
    sh = _SHELL.search(text)
    if sh:
        body = sh.group(2)
        for lo, n, el in _COUNT_EL.findall(body):
            if Element.is_valid_symbol(el):
                shell[el] = shell.get(el, 0) + int(n)
                shell_lo[el] = shell_lo.get(el, 0) + int(lo or n)
        if not shell:
            m = _AROUND.search(sh.group(0))
            if m:
                pure_el = m.group(1)
                if centre_el is None:
                    centre_el = m.group(2)
            elif sh.group(1) == "pure":
                m2 = re.match(rf"\s*({_EL})\b", body)
                if m2 and Element.is_valid_symbol(m2.group(1)):
                    pure_el = m2.group(1)
            else:   # "[binary shell] of Co and Y": the elements are named, the counts are not
                shell_els = tuple(el for el in dict.fromkeys(re.findall(rf"\b({_EL})\b", body)) if Element.is_valid_symbol(el))
    arch = _ARCHETYPE.search(text)
    note = ""
    if centre_el is None:
        note = "no centre element"
    elif not shell and pure_el is None and not (shell_els and cn_min is not None):
        note = "no shell composition"
    elif not shell and cn_min is None:
        note = "pure shell without CN"
    return MotifSpec(str(motif.get("motif_id")), motif.get("name", ""), kind_s, centre_el, cn_min, cn_max,
                     shell, pure_el, arch.group(1).strip() if arch else None, note, shell_els,
                     {el: n for el, n in shell_lo.items() if n != shell.get(el)})


# ---------------------------------------------------------------------------
# abbreviations of the MatEvolve vocabulary (see docs/MOTIF_ABBREVIATIONS.md)
# ---------------------------------------------------------------------------
TYPE_ABBREV = {
    "polyhedron": "POLY", "cage": "CAGE", "cluster": "CLU", "network": "NET", "layer": "LAY", "chain": "CHN",
    "ring": "RNG", "dimer": "DIM", "isolated_site": "ISO", "void": "VOID", "sublattice": "SUB", "interpenetrating": "IPN",
}
ARCHETYPE_ABBREV = {
    # section 3 of the vocabulary (COORDINATION GEOMETRY), members only: low CN
    "linear": "LIN", "bent": "BNT", "trigonal-planar": "TPL", "trigonal-pyramidal": "TPY", "tetrahedral": "TET",
    "square-planar": "SQP",
    # medium CN
    "square-pyramidal": "SPY", "trigonal-bipyramidal": "TBP", "octahedral": "OCT", "pentagonal-bipyramidal": "PBP",
    "square-antiprismatic": "SAP", "tri-capped-trigonal-prismatic": "TCTP",
    # high CN
    "cuboctahedral": "CUBO", "icosahedral": "ICO", "frank-kasper-z14": "FKZ14", "frank-kasper-z15": "FKZ15",
    "frank-kasper-z16": "FKZ16",
}
# the vocabulary's own capped member (tri-capped-trigonal-prismatic) fixes the base word of the capping qualifier
CAPPED_BASE_ABBREV = {"trigonal-prismatic": "TPR"}
QUALIFIER_ABBREV = {"distorted-": "d", "mono-capped-": "1c", "bi-capped-": "2c", "tri-capped-": "3c"}
NOT_IN_VOCABULARY = "NV"


def abbreviate_archetype(arch: Optional[str]) -> str:
    """``distorted-icosahedral`` -> ``dICO``. Only vocabulary words get a code: anything else is ``NV``.

    The code is a pure function of the text, so two runs (or two agents) that write the same vocabulary
    words get the same code; a word outside the vocabulary never produces a code of its own.
    """
    if not arch:
        return "NA"
    a = arch.strip().lower().replace(" ", "-")
    prefix, capped = "", False
    while a not in ARCHETYPE_ABBREV:
        for q, code in QUALIFIER_ABBREV.items():
            if a.startswith(q) and len(a) > len(q):
                prefix += code
                capped = capped or q != "distorted-"
                a = a[len(q):]
                break
        else:
            break
    if a in ARCHETYPE_ABBREV:
        return prefix + ARCHETYPE_ABBREV[a]
    if capped and a in CAPPED_BASE_ABBREV:
        return prefix + CAPPED_BASE_ABBREV[a]
    return NOT_IN_VOCABULARY


def archetype_in_vocabulary(arch: Optional[str]) -> Optional[bool]:
    """None when the paragraph names no coordination geometry."""
    return None if not arch else abbreviate_archetype(arch) != NOT_IN_VOCABULARY


def motif_code(spec: "MotifSpec", cn: Optional[int]) -> str:
    """``POLY_dICO-12`` : motif type, coordination archetype and CN, all in MatEvolve terms."""
    t = TYPE_ABBREV.get(spec.kind or "", "UNK")
    a = abbreviate_archetype(spec.archetype)
    return f"{t}_{a}-{cn}" if cn is not None else f"{t}_{a}"


# ---------------------------------------------------------------------------
# site matching
# ---------------------------------------------------------------------------
@dataclass
class ShellMatch:
    site: int
    neighbours: List[Tuple[str, np.ndarray, float]]   # (element, cartesian coords, distance)
    composition: Dict[str, int]
    score: int
    orbit: int = -1
    selected: bool = False            # the shell is the text's: the stated number of nearest atoms of each stated element
    skipped: List[tuple] = field(default_factory=list)            # nearer atoms left out of a selected shell
    nearest_composition: Dict[str, int] = field(default_factory=dict)   # the distance-ordered shell at the same site
    nearest_score: int = 0                                        # its difference from the text
    shell_sites: List[int] = field(default_factory=list)          # cell-site index (0-based) of every shell atom
    shell_images: List[List[int]] = field(default_factory=list)   # its periodic image: integer lattice translation

    @property
    def cn(self) -> int:
        return len(self.neighbours)


def _shell_at_cn(nbrs: Sequence[tuple], cn: int, tol: float) -> List[tuple]:
    """The ``cn`` nearest neighbours, extended by every neighbour tied with the last one."""
    if cn <= 0 or cn > len(nbrs):
        return list(nbrs[:cn])
    d_last = nbrs[cn - 1][2]
    out = list(nbrs[:cn])
    for t in nbrs[cn:]:
        if t[2] - d_last <= max(tol, 0.02 * d_last):
            out.append(t)
        else:
            break
    return out


def _shell_spec(spec: MotifSpec) -> Tuple[Dict[str, int], List[int], Optional[str], Optional[set]]:
    """(target composition, CN candidates, element the shell is restricted to, elements it is restricted to)."""
    target = dict(spec.shell)
    cn_candidates: List[int]
    if spec.cn_min is not None:
        cn_candidates = list(range(spec.cn_min, (spec.cn_max or spec.cn_min) + 1))
    else:
        cn_candidates = [sum(target.values())]
    for total in range(sum(spec.lo(el) for el in target), sum(target.values()) + 1):   # every size the stated counts allow
        if target and total not in cn_candidates:
            cn_candidates.append(total)
    if spec.pure_shell_el and not target:
        target = {spec.pure_shell_el: cn_candidates[0]}
    restrict = spec.pure_shell_el if (spec.pure_shell_el and len(target) == 1) else None
    allowed = set(spec.shell_els) if (not target and spec.shell_els) else None   # elements named, counts not given
    return target, cn_candidates, restrict, allowed


def shell_rule(structure: Structure, spec: MotifSpec) -> str:
    """'nearest': the shell is the nearest neighbours of the centre.  'element_filtered': only the elements the
    text names were considered and the cell holds other elements, so nearer atoms may be left out (not a
    coordination shell: a neighbour relation within a sublattice)."""
    _, _, restrict, allowed = _shell_spec(spec)
    kept = {restrict} if restrict else allowed
    if not kept:
        return "nearest"
    return "element_filtered" if {site.specie.symbol for site in structure} - set(kept) else "nearest"


def _neighbours(all_nbrs, i: int, restrict: Optional[str], allowed: Optional[set]) -> List[tuple]:
    nbrs = sorted(((n.specie.symbol, np.array(n.coords), float(n.nn_distance), int(n.index), [int(x) for x in n.image])
                   for n in all_nbrs[i]), key=lambda t: t[2])
    if restrict:
        nbrs = [t for t in nbrs if t[0] == restrict]
    if allowed:
        nbrs = [t for t in nbrs if t[0] in allowed]
    return nbrs


def cn_tie_check(structure: Structure, spec: MotifSpec, cutoff: float, tol: float) -> Dict[int, Tuple[Optional[float], bool]]:
    """For every site of the centre element: (gap, tie) at the coordination number the text states.

    gap = distance of neighbour CN+1 minus distance of neighbour CN (Angstrom); tie = the gap is within the tie
    tolerance, i.e. the stated CN stops in the middle of a set of neighbours at the same distance, so no shell of
    that size is geometrically defined at the site.  Independent of which sites the motif was matched to.
    """
    _, cn_candidates, restrict, allowed = _shell_spec(spec)
    all_nbrs = structure.get_all_neighbors(cutoff)
    out: Dict[int, Tuple[Optional[float], bool]] = {}
    for i, site in enumerate(structure):
        if site.specie.symbol != spec.centre:
            continue
        nbrs = _neighbours(all_nbrs, i, restrict, allowed)
        gaps = [nbrs[cn][2] - nbrs[cn - 1][2] for cn in cn_candidates if 0 < cn < len(nbrs)]
        if not gaps:
            out[i] = (None, False)
            continue
        # a range of CN ("11–12") is cut cleanly if any of its values is: the largest gap decides
        cn_best = max((cn for cn in cn_candidates if 0 < cn < len(nbrs)), key=lambda cn: nbrs[cn][2] - nbrs[cn - 1][2])
        gap = nbrs[cn_best][2] - nbrs[cn_best - 1][2]
        out[i] = (round(gap, 4), bool(gap <= max(tol, 0.02 * nbrs[cn_best - 1][2])))
    return out


def match_sites(structure: Structure, spec: MotifSpec, cutoff: float, tol: float) -> List[ShellMatch]:
    all_nbrs = structure.get_all_neighbors(cutoff)
    target, cn_candidates, restrict, allowed = _shell_spec(spec)
    matches: List[ShellMatch] = []
    for i, site in enumerate(structure):
        if site.specie.symbol != spec.centre:
            continue
        nbrs = _neighbours(all_nbrs, i, restrict, allowed)
        best: Optional[ShellMatch] = None
        for cn in cn_candidates:
            shell = _shell_at_cn(nbrs, cn, tol)
            comp = dict(Counter(t[0] for t in shell))
            # distance of the shell from the counts of the text; a count inside a stated range ("3–4 Y") costs nothing
            score = sum(max(0, spec.lo(el) - comp.get(el, 0), comp.get(el, 0) - target.get(el, 0)) for el in set(comp) | set(target))
            if allowed:   # no counts to compare: only a named element missing from the shell counts against the site
                score = len(allowed - set(comp)) + abs(len(shell) - cn)
            if best is None or score < best.score:
                best = ShellMatch(i, [t[:3] for t in shell], comp, score,
                                  shell_sites=[t[3] for t in shell], shell_images=[t[4] for t in shell])
        if best is not None:
            best.nearest_composition, best.nearest_score = dict(best.composition), best.score
            if best.score and spec.shell and not restrict and not allowed:
                sel = None
                ranges = [range(spec.lo(el), n + 1) for el, n in target.items()]
                for counts in sorted(itertools.product(*ranges), key=sum):      # every composition the text allows
                    sel = _element_selected(nbrs, dict(zip(target, counts)), tol)
                    if sel is not None:
                        break
                if sel is not None:
                    best = sel_match(i, sel, nbrs, best)
            matches.append(best)
    if not matches:
        return []
    # exact distance-ordered shells first, then shells that follow the text's choice of elements, then the closest mismatch
    key = min((m.score, m.selected) for m in matches)
    # sites that reach the same score only with an element-selected shell: not adopted while a distance-ordered shell
    # matches elsewhere (the composition fits, the geometry of the text is not checked), but kept for the record
    DROPPED_CANDIDATES[spec.motif_id] = [m for m in matches if not key[1] and m.selected and m.score == key[0]]
    return [m for m in matches if (m.score, m.selected) == key]


DROPPED_CANDIDATES: Dict[str, List[ShellMatch]] = {}     # motif id -> candidates of the last match_sites call per motif


def _tied(d: float, d_ref: float, tol: float) -> bool:
    """Same distance within the tolerance used for the distance-ordered shell."""
    return abs(d - d_ref) <= max(tol, 0.02 * d_ref)


def _element_selected(nbrs: Sequence[tuple], target: Dict[str, int], tol: float = 0.05) -> Optional[List[tuple]]:
    """The shell as the text counts it: for every stated element its stated number of nearest atoms.

    Returned only if the atoms left out although nearer than the farthest shell atom all belong to elements the
    text does not put into the shell (e.g. a B centre with a 4 Co + 5 Y shell and B...B contacts the text calls
    non-bonded).  If a nearer atom of a stated element is left out, the text's count itself does not fit the
    site (None): that stays a mismatch.  "Nearer" includes "at the same distance within the tolerance", so an atom
    of a stated element tied with the farthest shell atom also makes the count ambiguous (None), whichever side of
    the boundary rounding puts it on.
    """
    shell: List[tuple] = []
    for el, n in target.items():
        same = [t for t in nbrs if t[0] == el]
        if len(same) < n:
            return None
        shell += same[:n]
    shell.sort(key=lambda t: t[2])
    d_max = shell[-1][2]
    chosen = {(t[3], tuple(t[4])) for t in shell}
    skipped = [t for t in nbrs if (t[2] < d_max or _tied(t[2], d_max, tol)) and (t[3], tuple(t[4])) not in chosen]
    if any(t[0] in target for t in skipped) or not any(t[2] < d_max for t in skipped):
        return None
    return shell


def sel_match(i: int, shell: List[tuple], nbrs: Sequence[tuple], nearest: ShellMatch) -> ShellMatch:
    d_max = shell[-1][2]
    chosen = {(t[3], tuple(t[4])) for t in shell}
    return ShellMatch(i, [t[:3] for t in shell], dict(Counter(t[0] for t in shell)), 0, selected=True,
                      skipped=[t for t in nbrs if t[2] < d_max and (t[3], tuple(t[4])) not in chosen],
                      nearest_composition=dict(nearest.composition), nearest_score=nearest.score,
                      shell_sites=[t[3] for t in shell], shell_images=[t[4] for t in shell])


def symmetry_orbits(structure: Structure, symprec: float) -> List[int]:
    """Orbit label per site (index of the orbit's first site)."""
    try:
        from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
        ds = SpacegroupAnalyzer(structure, symprec=symprec).get_symmetry_dataset()
        eq = list(ds.equivalent_atoms) if hasattr(ds, "equivalent_atoms") else list(ds["equivalent_atoms"])
        return [int(x) for x in eq]
    except Exception:
        return list(range(len(structure)))


# ---------------------------------------------------------------------------
# ChemEnv continuous symmetry measure (optional)
# ---------------------------------------------------------------------------
def chemenv_csm(structure: Structure, m: ShellMatch) -> Tuple[Optional[str], Optional[float]]:
    if m.cn > 13:  # ChemEnv has no reference polyhedra between CN 13 and its CN 20 dodecahedron
        return None, None
    try:
        from pymatgen.analysis.chemenv.coordination_environments.coordination_geometry_finder import LocalGeometryFinder
        import logging
        logging.getLogger("pymatgen.analysis.chemenv").setLevel(logging.ERROR)
        lgf = LocalGeometryFinder()
        lgf.setup_parameters(centering_type="centroid", include_central_site_in_centroid=True, structure_refinement="none")
        lgf.setup_structure(structure)
        lgf.setup_local_geometry(m.site, [c for _, c, _ in m.neighbours])
        res = lgf.get_coordination_symmetry_measures(only_minimum=True)
        if not res:
            return None, None
        sym, val = min(((k, v["csm"]) for k, v in res.items()), key=lambda t: t[1])
        return sym, float(val)
    except Exception:
        return None, None


# ---------------------------------------------------------------------------
# output
# ---------------------------------------------------------------------------
def shell_site_indices(structure: Structure, m: "ShellMatch") -> List[int]:
    """Cell-site index of every shell atom of a match (periodic images folded back into the cell)."""
    return list(m.shell_sites)


def sha256_of(path: Path) -> str:
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def coverage_report(structure: Structure, centres: Dict[str, List[int]], shells: Dict[str, List[int]]) -> dict:
    """Which atoms of the cell are reached by the exported motifs, replicated over all their sites."""
    n = len(structure)
    els = [site.specie.symbol for site in structure]
    c_all = sorted({i for v in centres.values() for i in v})
    any_all = sorted(set(c_all) | {i for v in shells.values() for i in v})
    as_centre = Counter(i for v in centres.values() for i in set(v))

    def by_el(idx: Sequence[int]) -> Dict[str, str]:
        return {el: f"{sum(1 for i in idx if els[i] == el)}/{els.count(el)}" for el in sorted(set(els))}

    return {"n_sites": n,
            "covered_as_centre": len(c_all), "covered_as_centre_by_element": by_el(c_all),
            "not_a_centre": [{"site": i, "element": els[i]} for i in range(n) if i not in set(c_all)],
            "covered_as_centre_or_shell": len(any_all), "covered_as_centre_or_shell_by_element": by_el(any_all),
            "not_covered": [{"site": i, "element": els[i]} for i in range(n) if i not in set(any_all)],
            "centre_of_several_motifs": [{"site": i, "element": els[i], "n_motifs": k} for i, k in sorted(as_centre.items()) if k > 1],
            "centre_sites_by_motif": {k: sorted(v) for k, v in centres.items()}}


def shell_string(comp: Dict[str, int]) -> str:
    return "".join(f"{el}{n}" for el, n in sorted(comp.items(), key=lambda t: (-t[1], t[0])))


def write_xyz(path: Path, structure: Structure, m: ShellMatch, comment: str) -> None:
    centre = structure[m.site]
    lines = [str(1 + m.cn), comment, f"{centre.specie.symbol} 0.0000 0.0000 0.0000"]
    for el, c, _ in m.neighbours:
        v = c - centre.coords
        lines.append(f"{el} {v[0]:.4f} {v[1]:.4f} {v[2]:.4f}")
    path.write_text("\n".join(lines) + "\n")


def resolve_cif(cif_arg: Path, source: str) -> Path:
    if cif_arg.is_file():
        return cif_arg
    for cand in (cif_arg / f"{source}.cif", cif_arg / source / f"{source}.cif", cif_arg / source / "final_structure.cif"):
        if cand.is_file():
            return cand
    raise SystemExit(f"CIF of '{source}' not found under {cif_arg}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", required=True, help="profile.json or the folder holding it")
    ap.add_argument("--cif", required=True, help="original CIF, or a folder holding <source>.cif")
    ap.add_argument("--out", help="output folder (default: <profile folder>/xyz)")
    ap.add_argument("--cutoff", type=float, default=5.0, help="neighbour search radius in A (default 5.0)")
    ap.add_argument("--tol", type=float, default=0.05, help="distance tie tolerance at the shell boundary in A (default 0.05)")
    ap.add_argument("--symprec", type=float, default=0.1, help="symmetry tolerance for grouping equivalent sites (default 0.1)")
    ap.add_argument("--csm", action="store_true", help="compute ChemEnv continuous symmetry measures (CN <= 13)")
    ap.add_argument("--all-sites", action="store_true", help="one XYZ per matching site instead of one per symmetry orbit")
    args = ap.parse_args(argv)

    pdir = Path(args.profile)
    pfile = pdir if pdir.is_file() else pdir / "profile.json"
    if not pfile.is_file():
        raise SystemExit(f"profile not found: {pfile}")
    profile = json.loads(pfile.read_text())
    source = str(profile.get("source") or pfile.parent.name)
    entry_id = source.split(":")[0]
    cif = resolve_cif(Path(args.cif), entry_id)
    from matevolve.geometry import CIF_FRAC_TOLERANCE, read_cif
    structure = read_cif(cif)
    out = Path(args.out) if args.out else pfile.parent / "xyz"
    out.mkdir(parents=True, exist_ok=True)
    orbits = symmetry_orbits(structure, args.symprec)

    rows: List[dict] = []
    index: List[dict] = []
    cov_centres: Dict[str, List[int]] = {}
    cov_shells: Dict[str, List[int]] = {}
    occurrences: List[dict] = []            # every matching site of every motif, whatever is exported as XYZ
    mismatch_motifs: List[str] = []
    candidates: List[dict] = []             # element-selected sites not adopted because a distance-ordered shell matched elsewhere
    DROPPED_CANDIDATES.clear()
    filtered_motifs: List[str] = []         # motifs whose shell is restricted to the elements the text names
    cn_tie: Dict[str, dict] = {}            # motifs whose stated CN cuts a set of equidistant neighbours at some site
    for motif in profile.get("motifs", []):
        spec = parse_motif(motif)
        base = {"entry_id": entry_id, "motif_id": spec.motif_id, "motif_name": spec.name, "kind": spec.kind or "",
                "centre_el": spec.centre or "", "CN_text": "" if spec.cn_min is None else (str(spec.cn_min) if spec.cn_min == spec.cn_max else f"{spec.cn_min}-{spec.cn_max}"),
                "shell_text": spec.shell_text,
                "archetype": spec.archetype or "", "archetype_in_vocabulary": {None: "", True: "yes", False: "no"}[archetype_in_vocabulary(spec.archetype)], "abbrev": motif_code(spec, spec.cn_min if spec.cn_min == spec.cn_max else None)}
        if not spec.site_centred:
            rows.append({**base, "motif_file": "", "shell_found": "", "CN": "", "n_occurrences": 0, "n_orbits": 0,
                         "match_score": "", "centre_site": "", "orbit_id": "", "orbit_representative_site": "", "chemenv_geometry": "", "csm": "", "note": spec.note or "not site-centred"})
            continue
        matches = match_sites(structure, spec, args.cutoff, args.tol)
        if not matches:
            rows.append({**base, "motif_file": "", "shell_found": "", "CN": "", "n_occurrences": 0, "n_orbits": 0,
                         "match_score": "", "centre_site": "", "orbit_id": "", "orbit_representative_site": "", "chemenv_geometry": "", "csm": "", "note": "no site of the centre element"})
            continue
        rule = shell_rule(structure, spec)
        ties = cn_tie_check(structure, spec, args.cutoff, args.tol)
        tie_sites = sorted(i for i, (_, t) in ties.items() if t)
        if tie_sites:
            cn_tie[spec.motif_id] = {"cn_text": _shell_spec(spec)[1], "centre_element": spec.centre,
                                     "sites_where_cn_cuts_tie": tie_sites,
                                     "n_sites_of_centre_element": len(ties)}
        if rule == "element_filtered":
            filtered_motifs.append(spec.motif_id)
        for m in matches:
            m.orbit = orbits[m.site]
            cov_centres.setdefault(spec.motif_id, []).append(m.site)
            cov_shells.setdefault(spec.motif_id, []).extend(shell_site_indices(structure, m))
        reps: Dict[int, ShellMatch] = {}
        counts: Counter = Counter()
        orbit_rep: Dict[int, int] = {}       # orbit -> the first matching site of that orbit (its representative)
        for m in matches:
            key = m.site if args.all_sites else m.orbit
            counts[key] += 1
            reps.setdefault(key, m)
            orbit_rep.setdefault(m.orbit, m.site)
        n_files = len(reps)
        n_orbits = len(orbit_rep)                      # symmetry orbits among the matching sites, whatever is exported
        if any(m.score for m in matches):
            mismatch_motifs.append(spec.motif_id)
        file_of: Dict[int, str] = {}         # centre site -> XYZ file written for it
        pending_rows: List[Tuple[ShellMatch, int]] = []
        for k, (key, m) in enumerate(sorted(reps.items())):
            suffix = "" if n_files == 1 else f"_{chr(ord('a') + k)}" if k < 26 else f"_{k}"
            code = motif_code(spec, m.cn)
            fname = f"m{spec.motif_id}_{code}_{spec.centre}_{shell_string(m.composition)}{suffix}.xyz"
            # ChemEnv compares a coordination shell with ideal polyhedra: not meaningful for an element-filtered shell
            geom, csm = chemenv_csm(structure, m) if (args.csm and rule == "nearest") else (None, None)   # also for a selected shell
            comment = (f"{entry_id} motif {spec.motif_id} {code} '{spec.name}' | centre {spec.centre} site {m.site} "
                       f"frac ({', '.join(f'{x:.4f}' for x in structure[m.site].frac_coords)}) | shell {shell_string(m.composition)} CN {m.cn}"
                       + (f" | ChemEnv {geom} CSM {csm:.3f}" if csm is not None else "")
                       + (f" | score {m.score} (target {base['shell_text']})" if m.score else ""))
            write_xyz(out / fname, structure, m, comment)
            file_of[m.site] = fname
            pending_rows.append((m, len(rows)))
            rows.append({**base, "abbrev": code, "motif_file": fname, "shell_found": shell_string(m.composition), "CN": m.cn,
                         "n_occurrences": counts[key] if args.all_sites else sum(1 for x in matches if x.orbit == key),
                         "n_orbits": n_orbits, "match_score": m.score, "centre_site": m.site,
                         "orbit_id": m.orbit, "orbit_representative_site": orbit_rep[m.orbit],
                         "shell_rule": "element_selected" if m.selected else rule,
                         "nearest_shell_found": shell_string(m.nearest_composition), "nearest_match_score": m.nearest_score,
                         "n_skipped_nearer": len(m.skipped), "skipped_nearer": shell_string(dict(Counter(t[0] for t in m.skipped))),
                         "shell_gap_A": "" if ties[m.site][0] is None else ties[m.site][0],
                         "cn_cuts_tie": ties[m.site][1],
                         "chemenv_geometry": geom or "", "csm": "" if csm is None else f"{csm:.3f}",
                         "note": ("shell composition differs from the text" if m.score else "")
                                 or ("shell as counted in the text: nearer atoms of other elements left out" if m.selected else "")
                                 or ("shell counts not in the text: nearest CN neighbours" if (spec.shell_els and not spec.shell) else "")})
            index.append({"motif_id": spec.motif_id, "file": fname, "centre_site": m.site,
                          "neighbour_distances": [round(d, 4) for _, _, d in m.neighbours]})
        for m, r in pending_rows:             # the XYZ of the orbit representative (the one kept in a reduced distribution)
            rows[r]["representative_file"] = file_of.get(orbit_rep[m.orbit], "")
        for m in DROPPED_CANDIDATES.get(spec.motif_id, []):
            candidates.append({"motif_id": spec.motif_id, "centre_site": m.site, "orbit_id": orbits[m.site],
                               "shell_rule": "element_selected", "shell_found": shell_string(m.composition),
                               "shell_sites": list(m.shell_sites), "shell_images": [list(v) for v in m.shell_images],
                               "shell_elements": [el for el, _, _ in m.neighbours],
                               "shell_distances": [round(d, 4) for _, _, d in m.neighbours],
                               "nearest_shell_found": shell_string(m.nearest_composition), "nearest_match_score": m.nearest_score,
                               "skipped_nearer": [{"site": t[3], "image": list(t[4]), "element": t[0], "distance": round(t[2], 4)}
                                                  for t in m.skipped]})
        for m in matches:                     # shell atoms in the order of the XYZ file (line 2 + k is shell atom k)
            occurrences.append({"motif_id": spec.motif_id, "centre_site": m.site, "orbit_id": m.orbit,
                                "orbit_representative_site": orbit_rep[m.orbit],
                                "file": file_of.get(m.site, ""), "representative_file": file_of.get(orbit_rep[m.orbit], ""),
                                "shell_sites": list(m.shell_sites), "shell_images": [list(v) for v in m.shell_images],
                                "shell_elements": [el for el, _, _ in m.neighbours],
                                "shell_distances": [round(d, 4) for _, _, d in m.neighbours],
                                "shell_found": shell_string(m.composition), "match_score": m.score,
                                "shell_rule": "element_selected" if m.selected else rule,
                                "nearest_shell_found": shell_string(m.nearest_composition), "nearest_match_score": m.nearest_score,
                                "skipped_nearer": [{"site": t[3], "image": list(t[4]), "element": t[0], "distance": round(t[2], 4)}
                                                   for t in m.skipped],
                                "shell_gap_A": ties[m.site][0], "cn_cuts_tie": ties[m.site][1]})

    fields = ["entry_id", "motif_id", "abbrev", "motif_file", "motif_name", "kind", "centre_el", "CN_text", "shell_text", "archetype", "archetype_in_vocabulary",
              "shell_found", "CN", "n_occurrences", "n_orbits", "match_score", "centre_site", "orbit_id",
              "orbit_representative_site", "representative_file", "shell_rule", "nearest_shell_found", "nearest_match_score",
              "n_skipped_nearer", "skipped_nearer", "shell_gap_A", "cn_cuts_tie",
              "chemenv_geometry", "csm", "note",
              "n_centre_sites", "n_sites_in_clusters", "n_sites_cell"]
    for r in rows:      # the motif's share of the cell: sites that are its centres / sites in its clusters (centre + shell)
        centres = set(cov_centres.get(r["motif_id"], []))
        r["n_centre_sites"] = len(centres)
        r["n_sites_in_clusters"] = len(centres | set(cov_shells.get(r["motif_id"], [])))
        r["n_sites_cell"] = len(structure)
    with (out.parent / "motif_summary.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    cov = coverage_report(structure, cov_centres, cov_shells)
    near = [o for o in occurrences if o["shell_rule"] == "nearest"]          # distance-ordered shells only
    cov2 = coverage_report(structure, {"nearest": [o["centre_site"] for o in near]},
                           {"nearest": [i for o in near for i in o["shell_sites"]]})
    settings = {"site_index_base": 0, "site_order": "sites of the CIF as read by pymatgen CifParser.parse_structures(primitive=False)",
                "cif_frac_tolerance": CIF_FRAC_TOLERANCE,
                "cutoff_A": args.cutoff, "tie_tolerance_A": args.tol, "tie_tolerance_relative": 0.02,
                "orbits": f"spglib equivalent_atoms, symprec {args.symprec} A; orbit_id = lowest site index of the orbit",
                "xyz_per": "site" if args.all_sites else "orbit", "chemenv_csm": bool(args.csm),
                "shell_images": "integer lattice translation of each shell atom relative to its cell site",
                "shell_rule": "nearest: the CN nearest atoms (ties included); element_selected: for each element the text "
                              "states, its stated number of nearest atoms, used when the nearest shell differs from the "
                              "text and every nearer atom left out is of an element the text keeps out of the shell; "
                              "element_filtered: the text names only the elements of the shell",
                "match_score": "difference between the exported shell and the text's shell (sum over elements); "
                               "nearest_match_score: the same for the distance-ordered shell at that site"}
    (out / "index.json").write_text(json.dumps({"entry_id": entry_id, "cif": cif.name, "cif_sha256": sha256_of(cif),
                                                "settings": settings, "motifs": index, "occurrences": occurrences, "candidates_not_adopted": candidates,
                                                "cn_tie_check": cn_tie,
                                                "coverage": cov}, indent=1))
    # the structure's totals also go into the summary.json of Structure Translate, if this is such a folder
    # (the other keys are kept; the details per site stay in xyz/index.json)
    sfile = pfile.parent / "summary.json"
    if sfile.is_file():
        summary = json.loads(sfile.read_text())
        without = [r["motif_id"] for r in rows if not r["motif_file"]]
        summary["xyz_coverage"] = {"n_sites": cov["n_sites"], "centre": cov["covered_as_centre"],
                                   "centre_or_shell": cov["covered_as_centre_or_shell"], "not_covered": len(cov["not_covered"]),
                                   "motifs_without_xyz": sorted(set(without), key=without.index),
                                   # the shell cut at a site differs from the shell the text states (see the note column)
                                   "motifs_shell_mismatch": mismatch_motifs,
                                   "n_sites_shell_mismatch": sum(1 for o in occurrences if o["match_score"]),
                                   # the shell follows the text's choice of elements: nearer atoms of elements the text
                                   # keeps out of the shell were left out (not counted as a mismatch; listed in index.json)
                                   "motifs_element_selected": sorted({o["motif_id"] for o in occurrences if o["shell_rule"] == "element_selected"},
                                                                     key=lambda k: int(k) if str(k).isdigit() else 0),
                                   "n_sites_element_selected": sum(1 for o in occurrences if o["shell_rule"] == "element_selected"),
                                   # supplementary: element-selected sites not adopted because the motif already matched a
                                   # distance-ordered shell at another site (index.json "candidates_not_adopted")
                                   "n_candidates_not_adopted": len(candidates),
                                   "centre_with_candidates": len({o["centre_site"] for o in occurrences} | {c["centre_site"] for c in candidates}),
                                   # shells restricted to the elements the text names (nearer atoms of other elements left out)
                                   "motifs_element_filtered": filtered_motifs,
                                   "centre_nearest_shell_only": cov2["covered_as_centre"],
                                   "centre_or_shell_nearest_shell_only": cov2["covered_as_centre_or_shell"],
                                   # the CN of the text stops inside a set of equidistant neighbours at some site of the centre element
                                   "motifs_cn_cuts_tie": sorted(cn_tie, key=lambda k: int(k) if k.isdigit() else 0)}
        sfile.write_text(json.dumps(summary, indent=1))

    print(f"{entry_id}: {len(structure)} sites, {len(profile.get('motifs', []))} motifs -> {out}")
    for r in rows:
        tag = r["motif_file"] or "(no xyz)"
        extra = f" CSM {r['csm']} ({r['chemenv_geometry']})" if r["csm"] else ""
        print(f"  motif {r['motif_id']:>2} {r['abbrev']:<16} {r['centre_el'] or '-':>2} CN {r['CN_text'] or '-':>5} shell {r['shell_text'] or '-':<10} -> {tag:<40} n={r['n_occurrences']}{extra} {r['note']}")
    n = cov["n_sites"]
    print(f"  coverage: centre {cov['covered_as_centre']}/{n} {cov['covered_as_centre_by_element']}"
          f" | centre or shell {cov['covered_as_centre_or_shell']}/{n}"
          + (f" | not a centre: {[(d['site'], d['element']) for d in cov['not_a_centre']]}" if cov["not_a_centre"] else "")
          + (f" | NOT COVERED: {[(d['site'], d['element']) for d in cov['not_covered']]}" if cov["not_covered"] else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())

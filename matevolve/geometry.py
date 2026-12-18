"""Deterministic geometry helpers shared by the agents.

* :func:`geometry_report` -- the tool output that aids CIF2Text:
  neighbour lists within 3.5 Angstrom under periodic boundary conditions and
  Voronoi coordination analysis per site, plus bond-length regimes.
* :func:`bond_regime` -- the element-pair-agnostic bond regime
  (short / typical / long / non-bonded by d / (r_cov(A)+r_cov(B))).
* :func:`validate_cif` -- Text2CIF's validity checks: parseable
  syntax, full occupancy, integral atom counts, minimum interatomic distance.
* :func:`structures_match` -- pymatgen ``StructureMatcher`` with the
  acceptance tolerances (round trip) or reporting tolerances (fidelity).
* :func:`to_primitive`, :class:`M3GNetRelaxer` -- post-processing of a
  valid Text2CIF structure before re-translation.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Composition, Element, Structure

log = logging.getLogger(__name__)

NEIGHBOR_CUTOFF = 3.5           # Angstrom: neighbour-list cutoff of the geometry tool
MIN_INTERATOMIC_DISTANCE = 1.5  # Angstrom: minimum interatomic distance accepted in a generated CIF

# acceptance tolerances of the round-trip test (Structure Translate)
ACCEPT_TOLERANCES = dict(ltol=0.4, stol=0.7, angle_tol=15.0)
# reporting tolerances: the StructureMatcher setting under which generative models report match rates
REPORT_TOLERANCES = dict(ltol=0.3, stol=0.5, angle_tol=10.0)


# ---------------------------------------------------------------------------
# bond regimes (short / typical / long / non-bonded by d / (r_cov(A)+r_cov(B)))
# ---------------------------------------------------------------------------
def covalent_radius(el: str) -> float:
    """Covalent radius in Angstrom (Cordero et al. 2008, Dalton Trans. 2832, as tabulated in pymatgen)."""
    from pymatgen.analysis.molecule_structure_comparator import CovalentRadius
    r = CovalentRadius.radius.get(el)
    if r is None:  # pragma: no cover - elements beyond the Cordero table
        r = Element(el).atomic_radius
    return float(r)


def bond_regime(d: float, el_a: str, el_b: str) -> str:
    """Regime tag of a bond of length ``d`` between ``el_a`` and ``el_b``."""
    r_sum = covalent_radius(el_a) + covalent_radius(el_b)
    x = d / r_sum
    if x < 0.90:
        return "[short bond]"
    if x <= 1.10:
        return "[typical bond]"
    if x <= 1.30:
        return "[long bond]"
    return "[non-bonded]"


# ---------------------------------------------------------------------------
# geometry report for CIF2Text
# ---------------------------------------------------------------------------
@dataclass
class SiteEnvironment:
    index: int
    element: str
    frac_coords: Tuple[float, float, float]
    voronoi_cn: Optional[float]
    neighbours: List[Tuple[str, float]]     # (element, distance) within cutoff, sorted


def site_environments(structure: Structure, cutoff: float = NEIGHBOR_CUTOFF) -> List[SiteEnvironment]:
    """Neighbour list under PBC plus Voronoi coordination number per site."""
    try:
        from pymatgen.analysis.local_env import VoronoiNN
        vnn = VoronoiNN(cutoff=max(cutoff + 3.0, 8.0), allow_pathological=True)
    except Exception:  # pragma: no cover
        vnn = None
    envs: List[SiteEnvironment] = []
    all_nbrs = structure.get_all_neighbors(cutoff)
    for i, site in enumerate(structure):
        nbrs = sorted(((n.specie.symbol, float(n.nn_distance)) for n in all_nbrs[i]), key=lambda t: t[1])
        cn = None
        if vnn is not None:
            try:
                cn = float(vnn.get_cn(structure, i, use_weights=True))
            except Exception:
                cn = None
        envs.append(SiteEnvironment(i, site.specie.symbol, tuple(float(x) for x in site.frac_coords), cn, nbrs))
    return envs


def geometry_report(structure: Structure, cutoff: float = NEIGHBOR_CUTOFF, max_neighbours_per_site: int = 24) -> str:
    """Plain-text summary appended to the CIF shown to CIF2Text.

    Lists, per site, the Voronoi coordination number and the neighbours
    within ``cutoff`` (element, distance, bond regime), and a table of the
    shortest distance for every element pair.  Deterministic, pymatgen only.
    """
    envs = site_environments(structure, cutoff)
    lines = [
        f"Deterministic geometry tool (pymatgen): neighbours within {cutoff:.1f} A under periodic boundary conditions; "
        "CN from Voronoi analysis; bond regime by d / (r_cov(A)+r_cov(B)).",
        f"Formula {structure.composition.reduced_formula}; {len(structure)} sites in the cell.",
        "",
        "Per-site environments:",
    ]
    for env in envs:
        cn_txt = f"{env.voronoi_cn:.1f}" if env.voronoi_cn is not None else "n/a"
        fc = ", ".join(f"{x:.3f}" for x in env.frac_coords)
        lines.append(f"  site {env.index} {env.element} ({fc}) Voronoi CN {cn_txt}; {len(env.neighbours)} neighbours within {cutoff:.1f} A:")
        for el, d in env.neighbours[:max_neighbours_per_site]:
            lines.append(f"      {env.element}-{el} {d:.3f} A {bond_regime(d, env.element, el)}")
        if len(env.neighbours) > max_neighbours_per_site:
            lines.append(f"      ... ({len(env.neighbours) - max_neighbours_per_site} more neighbours not listed)")
    # shortest distance per element pair
    shortest: Dict[Tuple[str, str], float] = {}
    for env in envs:
        for el, d in env.neighbours:
            key = tuple(sorted((env.element, el)))
            if d < shortest.get(key, math.inf):
                shortest[key] = d
    lines += ["", "Shortest distance per element pair:"]
    for (a, b), d in sorted(shortest.items()):
        lines.append(f"  {a}-{b}: {d:.3f} A {bond_regime(d, a, b)}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CIF validity
# ---------------------------------------------------------------------------
CIF_FRAC_TOLERANCE = 0.0   # read_cif: keep the coordinates of the file (pymatgen's default 1e-4 snaps them to 1/3, 1/2, ...)


def read_cif(path) -> Structure:
    """The structure of a CIF file with its coordinates as written and its full cell (no primitive reduction)."""
    from pymatgen.io.cif import CifParser
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        structures = CifParser(str(path), frac_tolerance=CIF_FRAC_TOLERANCE).parse_structures(primitive=False)
    if not structures:
        raise ValueError(f"{path}: no structure in the CIF")
    return structures[0]


def parse_cif(cif_text: str) -> Tuple[Optional[Structure], Optional[str]]:
    """Parse CIF text; return ``(structure, None)`` or ``(None, error)``."""
    if not cif_text or not cif_text.strip():
        return None, "Empty CIF text."
    try:
        return Structure.from_str(cif_text, fmt="cif"), None
    except Exception as exc:
        return None, f"CIF could not be parsed: {exc}"


def min_distance(structure: Structure) -> float:
    """Minimum interatomic distance in the cell under the minimum-image convention."""
    if len(structure) < 2:
        # periodic image of the single atom
        return float(min(structure.lattice.abc))
    dm = structure.distance_matrix
    np.fill_diagonal(dm, np.inf)
    d_min = float(dm.min())
    # also the self-image distance (short lattice vectors)
    return min(d_min, float(min(structure.lattice.abc)))


def validate_cif(
    cif_text: str,
    expected_composition: Optional[str] = None,
    min_dist: float = MIN_INTERATOMIC_DISTANCE,
) -> Tuple[Optional[Structure], Optional[str]]:
    """Text2CIF validity checks.

    Returns ``(structure, None)`` when the CIF passes, else ``(None, issue)``
    with the specific problem to be returned to the agent as ``##ISSUE##``.
    Checks: parseable syntax; every site fully occupied (1.0); integral atom
    counts and, if given, the expected reduced formula; minimum interatomic
    distance above ``min_dist`` (1.5 Angstrom); sane lattice.
    """
    structure, err = parse_cif(cif_text)
    if structure is None:
        return None, err
    for site in structure:
        for occ in site.species.values():
            if abs(occ - 1.0) > 1e-3:
                return None, "Fractional occupancy detected: every site must be fully occupied (occupancy 1.0)."
    counts = structure.composition.get_el_amt_dict()
    for el, n in counts.items():
        if abs(n - round(n)) > 1e-3:
            return None, f"Non-integral atom count for {el} ({n:.3f}); use integral atom counts."
    if expected_composition:
        want = Composition(expected_composition).reduced_formula
        got = structure.composition.reduced_formula
        if want != got:
            extra = sorted(set(counts) - set(Composition(expected_composition).get_el_amt_dict()))
            if extra:
                return None, f"Composition mismatch: unexpected element(s) {', '.join(extra)}; expected {want}, got {got}."
            return None, f"Composition mismatch: expected {want}, got {got}."
    a, b, c, alpha, beta, gamma = structure.lattice.parameters
    if min(a, b, c) <= 0 or not all(30.0 <= x <= 150.0 for x in (alpha, beta, gamma)):
        return None, f"Unphysical lattice: a,b,c=({a:.2f},{b:.2f},{c:.2f}) angles=({alpha:.1f},{beta:.1f},{gamma:.1f})."
    d = min_distance(structure)
    if d < min_dist:
        i, j = _closest_pair(structure)
        return None, (f"Overlapping atoms: minimum interatomic distance {d:.2f} A < {min_dist:.1f} A "
                      f"(sites {i} {structure[i].specie} and {j} {structure[j].specie}).")
    return structure, None


def _closest_pair(structure: Structure) -> Tuple[int, int]:
    dm = structure.distance_matrix
    np.fill_diagonal(dm, np.inf)
    i, j = np.unravel_index(int(np.argmin(dm)), dm.shape)
    return int(i), int(j)


# ---------------------------------------------------------------------------
# StructureMatcher
# ---------------------------------------------------------------------------
def make_matcher(ltol: float, stol: float, angle_tol: float) -> StructureMatcher:
    return StructureMatcher(ltol=ltol, stol=stol, angle_tol=angle_tol,
                            primitive_cell=True, scale=True, attempt_supercell=True)


def structures_match(s1: Structure, s2: Structure, tolerances: Optional[Dict[str, float]] = None) -> bool:
    """``StructureMatcher(S, S')`` of the round trip (acceptance tolerances by default)."""
    tol = tolerances or ACCEPT_TOLERANCES
    try:
        return bool(make_matcher(**tol).fit(s1, s2))
    except Exception as exc:  # pragma: no cover
        log.warning("StructureMatcher failed: %s", exc)
        return False


#: loose tolerances used only to *find the atom correspondence* for the RMSD, so that the
#: displacement can be reported for pairs that fail the match-rate test as well
RMSD_TOLERANCES = dict(ltol=0.6, stol=1.0, angle_tol=25.0)


def rmsd(s1: Structure, s2: Structure, tolerances: Optional[Dict[str, float]] = None) -> Optional[float]:
    """RMSD (Angstrom) between corresponding atoms after optimal superposition, or None.

    pymatgen returns the RMS displacement normalized by (V/N)^(1/3); it is
    converted back to Angstrom.  Primitive-cell reduction is switched off so
    that small displacements are not averaged away by the reduction tolerance.
    """
    tol = tolerances or RMSD_TOLERANCES
    try:
        sm = StructureMatcher(primitive_cell=False, scale=True, attempt_supercell=True, **tol)
        res = sm.get_rms_dist(s1, s2)
    except Exception:
        return None
    if res is None:
        return None
    return float(res[0] * (s1.volume / len(s1)) ** (1 / 3))


def cshm(s1: Structure, s2: Structure, tolerances: Optional[Dict[str, float]] = None) -> Optional[float]:
    """Continuous shape measure (0-100) of ``s2`` relative to ``s1`` over the whole cell, or None.

    Eq. (S5) of the paper's Supplementary Information S4.2:
    ``S = 100 min sum_i |q_i - p_i|^2 / sum_i |q_i - q_0|^2`` with ``q_i`` the atoms of the reference ``s1``,
    ``p_i`` those of ``s2``, ``q_0`` the centroid of the reference, minimized over translation, rotation (proper
    or improper, as StructureMatcher does not distinguish mirror images) and uniform scaling (closed form).

    The atom correspondence is not searched here: it is the one pymatgen's StructureMatcher finds for the
    periodic structures (as for :func:`rmsd`), and each atom of ``s2`` is taken at its periodic image nearest
    to its partner, so the point set is the cell of ``s1`` as given.  The paper computed the values with SHAPE
    and cosymlib, which also minimize over the correspondence; small differences are therefore possible.
    If the cells hold different numbers of atoms (the rebuilt structure is reduced to its primitive cell), the
    smaller one is expanded to the supercell that matches the larger one, and the measure is taken over the
    larger cell; the formula is symmetric in the two point sets once translation, rotation and scale are
    minimized.  None if no correspondence is found.
    """
    tol = tolerances or RMSD_TOLERANCES
    if len(s1) < len(s2):
        s1, s2 = s2, s1
    try:
        sm = StructureMatcher(primitive_cell=False, scale=True, attempt_supercell=len(s1) != len(s2), **tol)
        s2l = sm.get_s2_like_s1(s1, s2)
    except Exception:
        return None
    if s2l is None or len(s2l) != len(s1) or any(x.species != y.species for x, y in zip(s1, s2l)):
        return None
    # s2l: s2 in the basis of s1, sites in the order of s1, translated onto it, each atom in the cell of its partner
    f1 = np.asarray(s1.frac_coords)
    df = np.asarray(s2l.frac_coords) - f1
    df -= np.round(df)                                  # the image of each atom nearest to its partner
    q = np.asarray(s1.cart_coords, dtype=float)
    p = (f1 + df) @ s2l.lattice.matrix
    q = q - q.mean(axis=0)
    p = p - p.mean(axis=0)
    qq, pp = float((q * q).sum()), float((p * p).sum())
    if qq <= 0 or pp <= 0:
        return None
    sv = np.linalg.svd(p.T @ q, compute_uv=False)       # rotations and reflections: a crystal and its mirror image
    return float(max(0.0, 100.0 * (1.0 - sv.sum() ** 2 / (qq * pp))))


# ---------------------------------------------------------------------------
# post-processing of a valid Text2CIF structure
# ---------------------------------------------------------------------------
def to_primitive(structure: Structure) -> Structure:
    """Reduce to the primitive cell, keeping the input if the formula would change."""
    try:
        prim = structure.get_primitive_structure()
        if prim.composition.reduced_formula == structure.composition.reduced_formula:
            return prim
    except Exception as exc:  # pragma: no cover
        log.warning("primitive reduction failed: %s", exc)
    return structure


DEFAULT_M3GNET = "M3GNet-PES-MatPES-PBE-2025.2"


class M3GNetRelaxer:
    """Light M3GNet pre-relaxation (matgl universal potential; the reported runs used ``M3GNet-MP-2021.2.8-PES``,
    which matgl no longer distributes -- the default is its MatPES-PBE retraining).

    A valid Text2CIF structure is pre-relaxed before re-translation so the
    coverage check sees a physically reasonable geometry.  If matgl
    is not installed the relaxer is a no-op and logs a warning once.
    """

    def __init__(self, fmax: float = 1.0, steps: int = 100, model: str = DEFAULT_M3GNET) -> None:
        self.fmax, self.steps, self.model_name = fmax, steps, model
        self._relaxer = None
        self._tried = False

    def _load(self) -> None:
        self._tried = True
        try:
            import matgl  # type: ignore
            from matgl.ext.ase import Relaxer  # type: ignore
            self._relaxer = Relaxer(potential=matgl.load_model(self.model_name))
        except Exception as exc:
            log.warning("M3GNet unavailable (%s); pre-relaxation disabled", exc)

    def __call__(self, structure: Structure) -> Structure:
        if not self._tried:
            self._load()
        if self._relaxer is None:
            return structure
        try:
            return self._relaxer.relax(structure, fmax=self.fmax, steps=self.steps)["final_structure"]
        except Exception as exc:
            log.warning("M3GNet relaxation failed (%s); using unrelaxed structure", exc)
            return structure



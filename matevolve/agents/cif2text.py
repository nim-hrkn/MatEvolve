"""CIF2Text: crystal structure -> motif profile.

Two prompt-based passes:

1. *Extraction.*  The model, acting as a materials scientist and aided by a
   deterministic geometry tool (neighbour lists within 3.5 A under PBC and
   Voronoi coordination; :func:`matevolve.geometry.geometry_report`), reads
   the CIF and returns a JSON motif profile: a list of motifs (count set by
   the model, typically 5-10) and a hard-magnet assessment.
2. *Standardization.*  Each raw motif description is rewritten into the
   geometry-only controlled vocabulary of ``prompts/standardizer/motif_vocabulary.md``.

Only the composition and the standardized motif descriptions leave the
agent (``MotifProfile.text_description``): no lattice parameter, space-group
symbol or structure-type label crosses the round trip.
"""

from __future__ import annotations

import logging
import re
from typing import Dict, List, Optional, Tuple

from pymatgen.core import Structure

from ..geometry import geometry_report
from ..llm import LLMClient
from ..profile import Motif, MotifProfile
from ..prompts import fill, load_prompt
from .base import Agent

log = logging.getLogger(__name__)

STANDARDIZER_BATCH = 10   # motifs per standardizer call (at most 10 per turn)
STANDARDIZER_RETRIES = 2  # further calls for motifs the standardizer skipped


class StandardizationError(ValueError):
    """The standardizer did not return a controlled-vocabulary paragraph for every motif."""


class Standardizer(Agent):
    """Second pass of CIF2Text: raw motif text -> controlled-vocabulary paragraph."""

    def __init__(self, llm: LLMClient, temperature: Optional[float] = None) -> None:
        system = load_prompt("standardizer/system.txt")
        vocabulary = load_prompt("standardizer/motif_vocabulary.md")
        # The prompt refers to motif_vocabulary.md; the file is appended so the
        # model sees the vocabulary it must draw its tags from.
        super().__init__(llm, system + "\n\n### motif_vocabulary.md\n\n" + vocabulary, temperature)
        self.user_template = load_prompt("standardizer/user.txt")
        self.notes: List[str] = []          # notes the model appended in the calls of the last standardize()

    def _user_message(self, motifs: List[Motif]) -> str:
        head = self.user_template.split("## MOTIFS")[0] + "## MOTIFS\n\n"
        body = "\n".join(f"Motif #{m.motif_id}: {m.description_raw}" for m in motifs)
        return head + body

    #: first words of a block the model appends after the last paragraph to comment on its own choices
    _NOTE_START = re.compile(r"^\W*(notes?|remarks?|comments?|assumptions?|caveats?|explanations?|clarifications?)\b", re.I)

    @classmethod
    def split_notes(cls, body: str) -> Tuple[str, str]:
        """(paragraph, notes): a trailing block that starts like a note is not part of the motif paragraph.

        The prompt asks for one paragraph per motif and nothing else; some models add "Notes on choices ..."
        after the last one.  Without this split the notes would become part of the last motif's description
        and travel on to Text2CIF, the coverage judge and the motif grouping.
        """
        blocks = [b for b in re.split(r"\n\s*\n", body.strip()) if b.strip()]
        for k in range(1, len(blocks)):
            if cls._NOTE_START.match(blocks[k].strip()) or re.match(r"^\s*(-{3,}|\*{3,}|#{1,6}\s)", blocks[k]):
                return "\n\n".join(blocks[:k]), "\n\n".join(blocks[k:]).strip()
        return body, ""

    @classmethod
    def parse_with_notes(cls, reply: str) -> Tuple[Dict[int, str], str]:
        """The paragraph of every motif, and the notes the model appended after the last one ("" if none)."""
        out: Dict[int, str] = {}
        notes = ""
        chunks = [c for c in re.split(r"\n(?=\s*\**Motif #\d+)", "\n" + reply)
                  if re.match(r"^\s*\**Motif #\d+", c.strip())]
        for k, chunk in enumerate(chunks):
            m = re.match(r"^\s*\**Motif #(\d+)\**[\s:\-\u2013\u2014]+(.+)$", chunk.strip(), re.S)
            if not m:
                continue
            idx = int(m.group(1))
            text = m.group(2)
            if k == len(chunks) - 1:
                text, notes = cls.split_notes(text)
            body = re.sub(r"\s*\n\s*", " ", text).strip()
            if body:
                out[idx] = body
        return out, notes

    @classmethod
    def parse(cls, reply: str) -> Dict[int, str]:
        return cls.parse_with_notes(reply)[0]

    def standardize(self, motifs: List[Motif], retries: int = STANDARDIZER_RETRIES) -> List[Motif]:
        """Fill ``description_standardized`` of every motif; motifs the model skipped are asked again.

        Raises :class:`StandardizationError` if paragraphs are still missing after
        the retries: a profile must never carry raw text into the round trip.
        """
        self.notes = []
        for start in range(0, len(motifs), STANDARDIZER_BATCH):
            pending = motifs[start : start + STANDARDIZER_BATCH]
            for attempt in range(retries + 1):
                reply = self.call(self.messages(self._user_message(pending)))
                parsed, notes = self.parse_with_notes(reply)
                if notes:
                    self.notes.append(notes)
                    log.warning("standardizer appended %d characters of notes after the last motif; they are kept in "
                                "profile.meta['standardizer_notes'], not in the motif description", len(notes))
                for m in pending:
                    if m.motif_id in parsed:
                        m.description_standardized = parsed[m.motif_id]
                pending = [m for m in pending if not m.description_standardized]
                if not pending:
                    break
                log.warning("standardizer returned no paragraph for motif(s) %s (attempt %d/%d)",
                            [m.motif_id for m in pending], attempt + 1, retries + 1)
            if pending:
                raise StandardizationError(f"no standardized paragraph for motif(s) {[m.motif_id for m in pending]} "
                                           f"after {retries + 1} attempts")
        return motifs


class CIF2Text(Agent):
    """Forward translation agent (basis function CIF2Text: structure -> text)."""

    def __init__(
        self,
        llm: LLMClient,
        temperature: Optional[float] = None,
        use_geometry_tool: bool = True,
        standardize: bool = True,
        standardizer: Optional[Standardizer] = None,
    ) -> None:
        super().__init__(llm, load_prompt("cif2text/system.txt"), temperature)
        self.user_template = load_prompt("cif2text/user.txt")
        self.use_geometry_tool = use_geometry_tool
        self.standardizer = standardizer or (Standardizer(llm, temperature) if standardize else None)

    # ------------------------------------------------------------------
    def _cif_block(self, structure: Structure) -> str:
        cif = structure.to(fmt="cif")
        if not self.use_geometry_tool:
            return cif
        return cif + "\n\n## GEOMETRY TOOL OUTPUT\n" + geometry_report(structure)

    def _user_message(self, structure: Structure, feedback: Optional[str]) -> str:
        user = fill(self.user_template, cif_content=self._cif_block(structure))
        if feedback:
            user += (
                "\n\n## FEEDBACK FROM THE PREVIOUS ATTEMPT\n"
                "The profile drafted last time could not be rebuilt into the original structure. "
                "Revise the profile so that it addresses the following, keeping every motif that was recovered:\n"
                f"{feedback}"
            )
        return user

    @staticmethod
    def _parse(obj: dict) -> List[Motif]:
        motifs: List[Motif] = []
        for i, g in enumerate(obj.get("motifs", obj.get("genes", [])) or []):
            if not isinstance(g, dict):
                g = {"description": str(g)}
            motifs.append(Motif(motif_id=i + 1, name=str(g.get("name", "")).strip(),
                                description_raw=str(g.get("description", "")).strip()))
        return motifs

    def translate(self, structure: Structure, feedback: Optional[str] = None, source: Optional[str] = None) -> MotifProfile:
        """Write the motif profile ``T`` of ``structure`` (``CIF2Text(S, feedback)``)."""
        obj, raw = self.call_json(self.messages(self._user_message(structure, feedback)))
        motifs = self._parse(obj)
        if not motifs:
            raise ValueError("CIF2Text returned no motifs")
        if self.standardizer is not None:
            motifs = self.standardizer.standardize(motifs)
        profile = MotifProfile(
            composition=structure.composition.reduced_formula,
            motifs=motifs,
            source=source,
            hard_magnet_assessment={k: str(v) for k, v in (obj.get("hard_magnet_assessment") or {}).items()},
            meta={"n_sites": len(structure)},
        )
        if self.standardizer is not None and self.standardizer.notes:
            # the model's own remarks on its choices: kept with the profile, never part of a motif description or a prompt
            profile.meta["standardizer_notes"] = list(self.standardizer.notes)
        return profile


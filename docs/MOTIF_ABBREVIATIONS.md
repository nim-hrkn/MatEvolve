# Motif abbreviations (XYZ export)

`scripts/motif_xyz.py` exports the site-centred motifs of a profile as XYZ clusters and names each
file with a short code built from the words of the **MatEvolve controlled vocabulary**
(`prompts/standardizer/motif_vocabulary.md`). The codes are not part of the profile and never reach
a prompt; they exist so that files, CSV rows and figures can refer to a motif without its paragraph.

```
m<k>_<TYPE>_<ARCH>-<CN>_<centre>_<shell>[_a|_b…].xyz        e.g.  m7_POLY_dICO-12_Co_Co6Y6.xyz
```

| part | meaning | source in the paragraph |
|---|---|---|
| `m<k>` | motif number inside the profile (`Motif #k`) | `motif_id` |
| `TYPE` | motif type (table 1) | the `[type]` tag, section 1 of the vocabulary |
| `ARCH` | coordination archetype (table 2), with qualifier prefixes (table 3) | the words between `in` and `coordination` |
| `CN` | exact coordination number when the paragraph gives one | `[high CN] 12` → `12`; a range `17-19` gives no number |
| `centre` | element of the central site | `[center] El`, or the first `[framework] El` of a layer / chain / network |
| `shell` | shell composition found in the structure, largest count first | the neighbours actually selected, e.g. `Co18Y2` |
| `_a`, `_b` | several symmetry-inequivalent sites match the same motif | one file per orbit |

The same code appears in the `abbrev` column of `motif_summary.csv` and in the comment line of each XYZ
file. Ha's bundle uses a different convention (`ICOS_Co7Y5_mixed`, `ACO_Co9Y3`, …); the correspondence is
through the shell composition, not through the shape code.

## Table 1 — motif type (`TYPE`)

| vocabulary term | code | | vocabulary term | code |
|---|---|---|---|---|
| `polyhedron` | `POLY` | | `ring` | `RNG` |
| `cage` | `CAGE` | | `dimer` | `DIM` |
| `cluster` | `CLU` | | `isolated_site` | `ISO` |
| `network` | `NET` | | `void` | `VOID` |
| `layer` | `LAY` | | `sublattice` | `SUB` |
| `chain` | `CHN` | | `interpenetrating` | `IPN` |

## Table 2 — coordination archetype (`ARCH`)

| CN family | vocabulary term | code |
|---|---|---|
| low | `linear` | `LIN` |
| low | `bent` | `BNT` |
| low | `trigonal-planar` | `TPL` |
| low | `trigonal-pyramidal` | `TPY` |
| low | `tetrahedral` | `TET` |
| low | `square-planar` | `SQP` |
| medium | `square-pyramidal` | `SPY` |
| medium | `trigonal-bipyramidal` | `TBP` |
| medium | `octahedral` | `OCT` |
| medium | `pentagonal-bipyramidal` | `PBP` |
| medium | `square-antiprismatic` | `SAP` |
| medium | `tri-capped-trigonal-prismatic` | `TCTP` |
| high | `cuboctahedral` | `CUBO` |
| high | `icosahedral` | `ICO` |
| high | `Frank-Kasper-Z14` | `FKZ14` |
| high | `Frank-Kasper-Z15` | `FKZ15` |
| high | `Frank-Kasper-Z16` | `FKZ16` |

Only the members of section 3 (COORDINATION GEOMETRY) of the vocabulary have a code, so that the same
vocabulary words always give the same code, whichever agent wrote the paragraph. Two special codes:

| code | meaning |
|---|---|
| `NA` | the paragraph names no coordination geometry, which is normal for a `[layer]`, `[chain]` or `[network]` described as a net |
| `NV` | the paragraph names a word that is **not in the vocabulary** (for example `hexagonal-prismatic`, which the standardizer wrote for the CN 20 site of gen0-id10) |

A word outside the vocabulary never gets a code of its own. It stays in the `archetype` column of
`motif_summary.csv`, and the column `archetype_in_vocabulary` says `no` for it. The one base word accepted
under a capping qualifier is `trigonal-prismatic` (`TPR`), because the vocabulary's own member
`tri-capped-trigonal-prismatic` is built on it; alone it is `NV`.

The name "archetype" and the column `archetype` are this script's; the vocabulary calls the same slot
COORDINATION GEOMETRY.

## Table 3 — qualifier prefixes

| vocabulary qualifier | prefix | example |
|---|---|---|
| `distorted-` | `d` | `distorted-icosahedral` → `dICO` |
| `mono-capped-` | `1c` | `mono-capped-trigonal-prismatic` → `1cTPR` |
| `bi-capped-` | `2c` | `bi-capped-trigonal-prismatic` → `2cTPR` |
| `tri-capped-` | `3c` | `tri-capped-trigonal-prismatic` has its own entry `TCTP` |

Prefixes stack in the order they appear in the text: `distorted-mono-capped-trigonal-prismatic` → `d1cTPR`.

## Example — gen0-id10 (YCo3, CeNi3 type)

| code | centre | shell | sites | paragraph |
|---|---|---|---|---|
| `LAY_NA-12` | Co | Co7Y5 | 12 | Co3 kagome layers |
| `POLY_TCTP-12` | Co | Co9Y3 | 2 + 2 | honeycomb Co of the CaCu5 slab |
| `POLY_NV-20` | Y | Co18Y2 | 2 | Y in the CaCu5-type Co18Y2 cage |
| `LAY_NA-6` | Co | Y6 | 2 | Co of the corrugated Y2Co Laves layer, Y shell only |
| `CAGE_FKZ16-16` | Y | Co12Y4 | 4 | Laves-site Y Frank-Kasper polyhedron |
| `POLY_dICO-12` | Co | Co6Y6 | 2 | Co icosahedron at the Laves-layer centre |
| `LAY_NA` | – | – | – | slab stacking, no shell composition, no XYZ |

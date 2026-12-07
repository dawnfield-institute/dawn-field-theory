# exp_08: do the hotspots persist, and do they matter? (exploration)

**Mode**: explore. No thresholds, no scores. The founding document's E10 pass condition (bootstrap CI on the
hub/typical loss ratio excludes 1) is reported as a reading, not scored: this runs on the engine, not on the
Block E graph model E10 was written for, and three seeds give a bootstrap over seeds, not a test.

## Preamble: corpus first (STANDARDS §2.0)

**What exists.**
- *exp_07* (`2026-12-07_exp07_horizon.md`): at productivity horizon 3 (rate 2.5, log score) the top 1% of
  cells hold ~24% of M, against 3% unpruned. No hub rule exists. Horizon 2 gives the strongest structure at
  every scale. Hubs and structure peak one step apart.
- *Founding document* §15.2.7, H8 (foundational nodes emerge), H9 (asymmetric fragility), P10 (loss from
  removing top-influence nodes greatly exceeds loss from removing typical ones), E10 (lesion and recovery),
  open question: does the choice of coherence or influence measure change which nodes are foundational?
- *Lesion precedent*: the language lattice README (`internal/language/origin/structure-lattice-README.md`)
  names gradient-pressure lesioning before and after a transition. There is no engine lesion in the corpus.
- *Instruments*: `Engine.clone` with the seeded engine generator gives an exact twin (exp_01 used it for the
  matched present). Erasure back to E + I is the pruning operator's own move (ledger exact).

**The gap.** Concentration is measured; persistence and consequence are not. A hub that moves every few
hundred ticks is a hotspot, not a node. A hub whose erasure costs no more than erasing the same mass anywhere
else is a reservoir, not a foundation.

**Expected shape.** If the h3 hubs are foundational, their top-1% set overlaps itself across time far above
chance (~0.005), erasing them perturbs the field more than erasing random cells *and* more than removing the
same mass diffusely, and the field regrows memory at the lesioned sites (the location is held by the
surrounding structure, not by the stored mass). If they are reservoirs, the diffuse lesion costs as much as
the hub lesion.

**Local or global.** The lesion is local; the coherence read-outs (spectral large-scale share, correlation
with the unlesioned twin) are global.

**What is looked at.** For control, h2 and h3: persistence (Jaccard of top-1% sets, ticks 1000–3000);
lesions at tick 2000 (hub by M, hub by productivity, random 1%, diffuse mass-matched), each beside an exact
unlesioned twin for 1000 ticks; correlation with the twin, change in coherence, regrowth at the lesioned
sites; overlap of the M ranking with the productivity ranking.

## What the engine showed

**Results**: `results/exp_08_hotspot_lesion_20261207_113241.json` (+ `.png`; sha256 `c93d2d01…`).
reality-engine `ec03158` (main). 256×64, lesion at tick 2000, observed to 3000, seeds 1–3, medians over seeds.
The unlesioned clone diverged from its original by exactly 0 in every arm, so each twin gap is the lesion and
nothing else.

**1. The hubs persist, and at horizon 3 they consolidate.** Jaccard overlap of the top-1% set (chance ~0.005):

| | 1000→1500 | 2000→2500 | 2500→3000 | 2000→3000 |
|---|---|---|---|---|
| control | 0.38 | 0.53 | 0.59 | 0.36 |
| h2 | 0.54 | 0.55 | 0.61 | 0.40 |
| h3 | 0.53 | 0.79 | **0.81** | **0.66** |

Every arm's top cells are far stickier than chance, the control included (M's shape is laid down early,
exp_04). What separates h3 is the trend: its hubs lock in as the run goes on (0.53 → 0.81 for the same
500-tick gap), while the control and h2 drift at a nearly steady rate. Persistence by itself is not what makes
a node; what follows is.

**2. Erasing the hubs costs structure only where pruning made them.** At +1000 ticks, against the twin:

| | lesion | M erased | corr with twin | Δ large-scale share (twin) | Δ ξ_u | erased M regrown |
|---|---|---|---|---|---|---|
| control | hub (by M) | 626 | 0.948 | −0.001 (0.022) | +0.004 | 40% |
| | diffuse, same mass | 626 | 1.000 | +0.000 | +0.001 | 39% |
| h2 | hub (by M) | 615 | 0.855 | −0.019 (0.114) | −0.062 | 22% |
| | hub (by productivity) | 479 | 0.888 | −0.024 | −0.052 | 30% |
| | random 1% | 45 | 0.980 | +0.000 | −0.002 | 55% |
| | diffuse, same mass | 615 | 0.983 | −0.001 | −0.005 | 72% |
| h3 | hub (by M) | 509 | **0.592** | **−0.072 (0.115)** | **−0.100** | **23%** |
| | hub (by productivity) | 306 | 0.770 | −0.049 | −0.071 | 19% |
| | random 1% | 38 | 0.974 | −0.001 | −0.006 | 25% |
| | diffuse, same mass | 509 | 0.968 | −0.003 | −0.009 | 79% |

- **It is the location, not the amount.** The diffuse lesion removes exactly the hub's mass and barely
  touches the field's shape or coherence. Erasing the h3 hubs removes **63% of the field's large-scale
  structure** and drops ξ_u by 0.10. In the unpruned control, the same lesion costs mass and no structure:
  there the top cells are reservoirs, not supports.
- **At h3 the damage grows instead of healing.** Correlation with the twin goes 0.640 (+50) → 0.659 (+200) →
  0.640 (+500) → 0.592 (+1000), and the large-scale loss deepens from −0.052 to −0.072. The twin's own
  large-scale structure keeps growing over these ticks (0.082 → 0.115); the lesioned field's does not. The
  hubs were carrying the field's further development. At h2 the damage partly heals (0.833 → 0.855); in the
  control it stays flat. This is the founding document's "constraints that propagate" (§15.2.7), seen as a
  lesion whose effect pushes into the future.
- **Memory regrows where memory already is.** After a diffuse lesion the pruned field restores 72–79% of the
  erased mass within 1000 ticks; after a hub lesion, 22–23%. Any emptied site regrows slowly (hub and random
  sites alike hold 14–17% of what the twin's same sites hold), so the difference is that a diffuse lesion
  leaves every store in place to regrow from, and a hub lesion does not. The hubs do not come back where they
  were, and nothing elsewhere replaces them. In the unpruned control the hub and diffuse lesions regrow alike
  (40% and 39%): the preference is pruning's, not the raw engine's. The render shows it:
  the h3 hub-lesioned field at +1000 has no concentrated cluster left, while the diffuse-lesioned field keeps
  them. (Each panel is colour-scaled to its own maximum.)
- **The loss ratios** (1 − corr with twin, hub over reference, bootstrap over three seeds, a reading only):
  h3 hub/random 15 [15, 28] and hub/diffuse 13 [11, 13] at +1000; h2 8 and 8; control hub/random 4 with no
  structural loss. At +50 the diffuse lesion is a pure rescaling (corr 1 by construction), so the early
  hub/diffuse ratios (400–6000) measure nothing and are not read.

**3. The ranking changes which nodes are foundational.** The top-1% sets by M and by productivity overlap at
Jaccard 0.20–0.25 (h2) and 0.31–0.34 (h3): mostly different cells. That answers one of the founding document's
open questions for this engine: yes, the measure changes the identification. Erasing the productive cells
costs nearly as much structure as erasing the massive ones with 40–60% of the mass (h3: −0.049 for 306
erased, against −0.072 for 509). Per unit erased, productivity identifies the supports at least as well as
mass does.

## Reading

The h3 hotspots behave as foundational nodes in the founding document's sense. They are few, they persist and
consolidate, erasing them takes away most of the field's large-scale structure where erasing the same mass
elsewhere does not, and the damage propagates forward. None of this was built in. The only rule is that
memory which does not project three steps into the future is erased. The unpruned control is the contrast: it
has top cells too, and they are just stores.

One thing points beyond this round. Memory regrows in proportion to the memory already present, so a
lineage that loses its store does not rebuild it. That is a rich-get-richer dynamic, and the founding
document names rich-get-richer without a coherence term as the null H8 must beat (Block E). The control, with
no pruning, does not concentrate (top 1% holds 3%), so the preference is not the raw engine's. It appears with
selection by productivity. Whether the hubs are chosen by coherence or simply grow from an early lead that
pruning then protects is the question this leaves.

## Where this points

- **Coherence versus early lead.** Run the founding document's null on the engine: give a random 1% of cells
  an early M lead under pruning and see whether they become hubs, against the hubs the dynamics choose. And
  look back from the tick-3000 hubs: were they already large at tick 500, or were they productive first?
- **Where hubs come from (H11).** The ranking-by-productivity cells are mostly not the massive ones. Do
  today's productive cells become tomorrow's massive ones? That is H11's question in the engine's own
  variables.
- **Rate × horizon together** and **filaments** remain open from exp_07.

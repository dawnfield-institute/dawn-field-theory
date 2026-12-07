# exp_11: does redistribution follow the scopes the field forms itself? (exploration)

**Mode**: explore. No thresholds, no scores. **No engine change.**

## Preamble: a correction to method, then corpus first

**Peter (2026-12-07), after exp_10:** are we forgetting locality versus globality again, and enforcing the
emergent behaviour we are looking for instead of letting it emerge? Both, and they are one mistake.

- *Locality and globality.* exp_09's tree and exp_10's hierarchy treated "global" as a bigger neighbourhood (about
  6 cells; 4×4 and 16×16 blocks). That is local geometry at a larger radius. In PAC, global is one conserved
  quantity binding the whole, algebraic and not metric (M14 SYNTHESIS). The engine already had the right split:
  the return lands where the lineage was pruned (local, SEC) and the total is exact while pruning judges each cell
  against the field mean (global, PAC). exp_09's plain local potential return is that split, and it remains the
  best arm. The exp_10 parent test also looked for a global effect with a cell-pair probe (probe scope ≠
  observable).
- *Enforcing emergence.* exp_10 wrote the hoped-for structure into the engine: a fixed scope grid, a hand-inserted
  1/φ split measured in another system, an identity-as-complement weight. It then tested parent correlation along
  the partition it had imposed, a milder form of the legacy suite's wired-in pairs. M16 had already learned this:
  "one imposed partition is still one level"; levels are laid down by accumulated history, not imposed geometry.
  The rule from here: implement laws (conservation, Landauer's return, pruning) and measure structure. Pruning, a
  law, produced hubs, two scales and foundational nodes unaided; the designed mechanisms added nothing.

**What exists** (beyond exp_08–10). exp_03: a swapped present sediments into memory toward the donor history's
M, which is the instrument for fit after a shock. M16: a web is the boundary set of locally conserving patches.

**The gap.** Whether the field's own scopes, found rather than imposed, channel redistribution; and whether a
shocked field moves toward the memory its new present would build (fit), rigid against plastic, over longer
runs.

**Expected shape.** If redistribution is relational along emergent scopes, a forced collapse's effect at a given
distance is larger inside the nudged cell's own domain than outside it. If the response depends only on
distance, the ratio is about 1. For fit: a plastic field approaches the donor's memory faster than a rigid one.

**Local or global.** The nudge is local; the scopes are the field's own; the fit read-outs are global.

**What is looked at.** reality-engine main, h3, rate 2.5; control, local-equal (the rigid baseline) and
local-potential. Emergent scopes are connected domains of the same sign of E − I (the field's own variable, no
threshold), with M clusters (top 20%) as a cross-check. Twelve forced collapses per seed (P set just past the local
threshold; P is outside the ledger), each in its own clone beside an exact twin, read at +50, +150 and +300 by
distance band: same-domain over other-domain mean difference in E − I and in M. Fit: a present swap at tick 2000,
run to 5000 beside the unshocked twin and the donor's own continuation, every 250 ticks.

*Smoke test (64×32, recorded):* every forced collapse fired. Sign domains are one giant connected region (77% of
cells) plus many islands of a cell or two, so "same domain" mostly means "same side". A single forced collapse
reaches essentially the whole field within 50 ticks, through the engine's global operators (M16's near-complete
graph), so reach alone distinguishes nothing; the matched-distance ratios carry the question.

## What the engine showed

**Results**: `results/exp_11_emergent_scopes_20261207_131747.json` (sha256 `90f5baec…`). reality-engine main
`85430df` (no change). 256×64, seeds 1–3, medians; 36 forced collapses per arm, all fired.

**1. Over a longer horizon the concentrated field is not stable, and after a new present its structure erodes; the
distributed field converges, lets go, and rebuilds.** Shocked field against its unshocked twin, ticks 2000 → 5000:

| | unshocked twin: old memory kept at 5000 | twin top 1%, 2250 → 5000 | shocked: large-scale vs twin at 5000 (per seed) | shocked ΣM vs twin | shocked: similarity to the donor's memory (per seed) |
|---|---|---|---|---|---|
| control | 0.944 | 0.030 → 0.030 | 0.88, 0.94, 0.85 | ×0.99 | 0.19, 0.20, 0.19 |
| local, equal | **0.782** | **0.191 → 0.277** | **0.88, 0.68, 0.71** | ×0.69 | 0.25, 0.27, 0.24 |
| local, potential | **0.916** | **0.114 → 0.110** | **1.12, 0.91, 0.94** | ×0.56 | 0.25, 0.27, 0.26 |

- **Rigid is not stable.** Left alone, the baseline keeps consolidating (top 1% from 19% to 28% between ticks 2250
  and 5000) and drifts from its own shape (0.78 kept). The potential-return field is stationary: concentration
  flat at 11%, 0.92 of its shape kept. That is the convergence Peter's reading asks for, in the unshocked field.
- **After the shock the baseline's large-scale structure erodes and does not come back:** ×1.02 at 2250, ×0.79 at
  3750, ×0.71 at 5000, still edging down. The potential-return field's structure rises, dips, and returns to
  ×0.94 (×1.12, 0.91, 0.94 by seed). It is higher in all three seeds (paired).
- **The distributed field lets go of more memory** (ΣM ×0.56 against ×0.69) and re-concentrates (top 1% 11% → 19%)
  while it rebuilds.
- **Fit to the new present is about the same.** Both pruned fields move toward the donor's memory to ~0.25
  (potential higher in all three seeds, but by 0.004–0.022). The plastic field does not copy the new present's
  memory better; it rebuilds its own structure in the new landscape, and the rigid one loses structure.
- This is the direction of Peter's overfit-then-extinct reading, at a slower pace: not extinction in 3000 ticks,
  but erosion in the concentrated field and recovery in the distributed one.

**2. The emergent-scope test is confounded by the scopes the field actually makes.** Sign-of-(E−I) domains are one
percolating region (66–97% of cells) plus islands, mostly single cells (median size 1). 88 of 108 nudges landed in
the giant domain, so "same domain against other domain" measured majority-side cells against minority islands.
The ratios differ by arm (control 1.2–5.2, local-equal 1.06–1.18, local-potential 1.7–2.5 at +300, at every
distance band including 17–32 cells), but with a percolating domain they cannot separate channelling from the
islands simply responding less. The few nudges inside small domains (2, 12, 6) are too few to read; nudges
almost never landed in an M cluster.

The same-domain ratio *does* differ between the arms with the same partition procedure (local-equal ≈ 1.1,
local-potential ≈ 2), and grows over time in local-potential (17–32 cells: 1.01 at +50 → 1.78 at +300). That is
a lead, not a finding, until the design below controls for the responsiveness of the cells themselves.

**3. Reach is total in every arm.** One forced collapse changes essentially every cell within 50 ticks (reach
0.996–0.999), through the engine's global operators. Total response by +300 is 6–8× larger in the pruned arms
than in the control.

## Reading

**The plain local potential return is not only robust (exp_09); it is convergent.** Left alone it holds its shape
and its concentration, where the concentrated baseline keeps running toward its hubs. Given a new present, it
lets go of memory and rebuilds its large-scale structure; the concentrated field holds on to its memory and loses
structure. That is Peter's convergence-by-productivity and his overfitting picture, seen without anything added
to the engine but the return of pruned potential as potential.

The scope question needs a better instrument, and the field told us why: its own sign domains percolate. The
right design compares the same cells' response to a nudge inside their scope against an equidistant nudge
outside it, which removes how responsive the cells are by themselves, and chooses scopes that do not percolate
(M clusters, persistent patches, the boundary sets M16 names), placing nudges in them deliberately.

## Where this points

- **The paired-nudge scope test**: for each emergent cluster, nudge inside it and at an equidistant site outside
  it; compare the same cluster's response. Scopes from M clusters and persistent patches, not sign domains.
- **The erosion, longer.** Run the shocked baseline to 10 000 ticks: does erosion level off, or continue to
  extinction of the large-scale structure? And a second shock to the potential-return field after it rebuilds.
- **The potential return on the other erasure channels** (deactualization, the M cap): if returning pruned
  potential as potential is the erasure half of the cycle, it is missing there too. That is a law, not an outcome.

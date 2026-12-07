# exp_15–16: five successive presents, and the relational question at block level (exploration)

**Mode**: explore. No thresholds, no scores. Neither run changes the engine (reality-engine main `b14b2a7`; all
erasure switches at their defaults except the arms' pruning return).

## Preamble: corpus first

exp_13 (`2026-12-07_exp12_14_scopes_erosion_erasure.md`) found the concentrated baseline losing a quarter of its
large-scale structure to each of two new presents (×0.73, then ×0.57 of its twin), while the potential-return field
absorbed both (×0.95). Its forward path asked whether the loss is geometric. exp_10 and exp_12 asked the relational
("quantum") question at the cell level and on the field's own M clusters: null at both. The butterfly check
(1e-6) was null. The open speculation is that deep redistribution lives at more abstract recursions, so the
cell is the wrong level.

- **exp_15.** Five new presents, one every 2000 ticks (2000 … 10000), each from its own history of the same
  age, memory kept, ledger corrected uniformly. Run to 12000 beside the unshocked twin.
- **exp_16.** The relational question read at 8×8 blocks. Kinship between blocks is how much their mean E − I moved
  together over ticks 1500–2000, so the dynamics write it. Nudge: a forced collapse in every cell of one block (P
  to 1.5× local threshold). Response: block-mean |Δ(E − I)| and |ΔM| against an exact twin at 100, 300, 1000
  and 3000 ticks. Test: within block-distance bins, the Spearman correlation of response with kinship to the
  nudged block, against a permutation null. Paired control: the same response against kinship to another
  nudged block. Six nudges × 3 seeds × 3 arms (control, local equal, local potential).

## exp_15: five presents

**Results**: `results/exp_15_successive_presents_20261207_155014.json` (sha256 `f037e51e…`). Ratio of large-scale
share to the unshocked twin, measured just before each swap and at the end.

| | 2000 | 4000 | 6000 | 8000 | 10000 | 12000 |
|---|---|---|---|---|---|---|
| local, equal (median) | 1.00 | 0.75 | 0.58 | 0.55 | 0.52 | **0.48** |
| per seed | | 0.92, 0.75, 0.71 | 0.71, 0.58, 0.56 | 0.61, 0.55, 0.46 | 0.52, 0.59, 0.50 | 0.48, 0.72, 0.46 |
| local, potential (median) | 1.00 | 1.00 | 1.10 | 1.00 | 1.04 | **1.13** |
| per seed | | 1.16, 0.96, 1.00 | 1.11, 0.82, 1.10 | 0.97, 1.00, 1.05 | 0.98, 1.04, 1.12 | 1.13, 1.00, 1.17 |

Median per-regime factor: baseline 0.75, 0.78, 0.85, 1.06, 0.94; potential 1.00, 0.96, 0.96, 1.04, 1.04.

- **The ratchet is not geometric.** The first two presents each take about a quarter. The next three take less
  (×0.85, then about ×1), and the baseline settles near half its twin's structure (×0.48; seed 2 recovers to
  ×0.72). A geometric ×0.75 would have reached ×0.24 by 12000. The concentrated field loses most of what it will
  lose to the first two new regimes, then holds a reduced structure.
- **The potential-return field holds through all five** (×1.00–1.13, no trend, every seed ≥ 0.82 at every
  swap).
- **Both forget the old memory at the same rate** (similarity to the tick-2000 memory 0.12 against 0.09 at
  12000, twins 0.71 and 0.88). Both drop to about half their twin's mass (×0.45, ×0.46). The difference is not in
  what they keep. It is in what they rebuild: the potential field re-forms structure at the old scale from new
  material, while the baseline rebuilds less.
- **Concentration converges.** Under repeated presents the shocked baseline becomes less concentrated (top 1%:
  0.19 against its twin's 0.27), and the shocked potential field becomes more concentrated (0.23 against 0.11).
  Repeated new regimes push both toward about a fifth of memory in the top 1%. Not followed up here.

This revises exp_13's reading. Extinction under repeated new entropy injections is not what this engine does.
The concentrated field ratchets down to a floor (about half) and stays there; the distributed field does not
ratchet at all.

## exp_16: the relational question at block level

**Results**: `results/exp_16_block_relational_20261207_154913.json` (sha256 `1a0c2ec8…`). 18 nudges per arm.

| (E − I) response | 100 | 300 | 1000 | 3000 |
|---|---|---|---|---|
| control: own ρ / other ρ (own > other) | +0.02 / +0.03 (0.44) | −0.02 / −0.01 (0.56) | −0.02 / −0.01 (0.44) | −0.01 / +0.01 (0.39) |
| local, equal | −0.02 / +0.01 (0.33) | −0.02 / +0.01 (0.33) | −0.01 / +0.01 (0.50) | −0.00 / −0.00 (0.39) |
| local, potential | −0.00 / −0.00 (0.44) | −0.02 / −0.02 (0.44) | −0.02 / −0.00 (0.50) | −0.02 / −0.01 (0.44) |

- **No relational channel at block level either.** Response does not follow kinship beyond distance, at any
  window, in any arm, for E − I or M. Where a Stouffer z reaches about −3 (local equal ΔM at 100; local
  potential ΔM at 3000), the mismatched kinship has the same sign. That is a general effect, not one tied to
  the nudged block. The z also overstates, because the nudges share a field.
- **A limit on this test:** kinship as measured is weak beyond adjacent blocks (mean r within ±0.16 at 1.5–3
  blocks and within ±0.04 from 3 blocks out, sign varying by seed). The field's block means do not co-move much over 500 ticks, so this test has little
  relatedness to work with. A null here says the dynamics write no strong block-level relations of this kind.
  It does not say that relatedness, once present, carries nothing.

**The front: what the block nudge actually does.** Median response by block distance, (E − I):

| arm, window | nudged block | ring | 1.5–3 | 3–6 | 6–12 | ≥ 12 |
|---|---|---|---|---|---|---|
| control, 300 | 4.0e-2 | 1.3e-3 | 8.5e-7 | 6.1e-7 | 5.4e-7 | 6.6e-7 |
| control, 3000 | 3.8e-2 | 1.1e-2 | 4.3e-3 | 3.8e-3 | 3.8e-3 | 4.4e-3 |
| local equal, 300 | 1.2e-1 | 5.7e-3 | 1.6e-5 | 9.9e-6 | 8.5e-6 | 1.2e-5 |
| local equal, 1000 | 1.8e-1 | 7.5e-2 | 2.3e-2 | 2.6e-2 | 2.8e-2 | 3.0e-2 |
| local equal, 3000 | 2.0e-1 | 2.1e-1 | 2.0e-1 | 2.0e-1 | 2.0e-1 | 2.1e-1 |
| local potential, 1000 | 1.0e-1 | 5.1e-2 | 3.2e-2 | 3.3e-2 | 3.0e-2 | 3.4e-2 |
| local potential, 3000 | 1.0e-1 | 9.2e-2 | 9.5e-2 | 8.9e-2 | 9.2e-2 | 9.0e-2 |

- **Beyond the ring there is a distance-independent floor from the first window** (about 1e-6 in the control at
  100–300 ticks, flat from 1.5 to 16 blocks). It appears long before the front could arrive. The likely carrier
  is the engine's global conservation correction: one conserved quantity, algebraic, not metric. It is uniform,
  so the rank test above is blind to it. Not checked directly.
- **In the unpruned control the disturbance stays localised.** At 3000 ticks the nudged block is still ten times
  its far field.
- **In the pruned fields a block-sized collapse reaches the whole field.** By 1000 ticks the far field carries
  about a fifth (baseline) to a third (potential) of the nudged block's response. By 3000 the response is flat in
  distance. The cell-scale butterfly check (1e-6) was null; a collapse-sized event at block scale is not.
  Pruning makes the field globally sensitive to a local event of the right size, on a timescale of about 1000
  ticks.
- **The potential-return field's saturated divergence is about half the baseline's** (9e-2 against 2e-1), in
  line with its convergence in exp_11.

## Reading

The ratchet has a floor. Repeated new regimes cost the concentrated field about half its structure, mostly in the
first two, and then it holds. The field whose pruned potential returns as live imbalance loses nothing in
structure across five, though it lets go of the same share of memory and of its old pattern. What it carries
through a change of regime is not its contents; it is its capacity to re-form.

At block level the field shows no relational channel: responses follow distance and a uniform floor, not kinship.
It does show that under pruning a single block-sized collapse reaches the whole field within about 1000 ticks,
where the unpruned engine keeps it local. That is a butterfly effect of the right size. Its spread is metric (a
front), so it is not the nonlocal channel the quantum speculation needs.

> **Correction (same day, exp_18, `2026-12-07_exp17_18_floor_and_front.md`):** there is no front. Arrival times are
> flat from 10 to 140 cells. Pruning makes the field chaotic, and the field's global terms (including the pruning
> law's own mean) seed a difference in every cell at once, which then grows locally. The memory hubs do not carry
> it. The conclusion stands that this carries no relational structure.

## Where this points

- **Why does the front speed up under pruning?** (Answered in exp_18: there is no front; see the correction above.)
- **Concentration convergence under repeated regimes** (both toward a top-1% share of about 0.2): is that a
  regime-independent attractor?
- **The SCBF bridge.** Groundwork read of dawn-models for a conversation (not filed here). The useful
  observables: contribution concentration, how pruned capacity returns, rebuild capacity after a shift (exp_15's
  "keeps re-forming, not contents").

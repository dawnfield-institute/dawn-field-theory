# exp_17–18: what the floor is made of, and what carries a disturbance across the field (exploration)

**Mode**: explore. No thresholds, no scores. exp_17 runs on reality-engine main (`b14b2a7`). exp_18 runs on
`feat/m19-pruning-mean-fixed` (`775c5de`, merged as #21), which adds one diagnosis switch, `pruning_mean_fixed`.
Its default is bit-identical (sha `5d495b19…` on both).

## Preamble: corpus first

exp_15 (`2026-12-07_exp15_16_presents_and_blocks.md`) found the concentrated baseline settling near half its twin's
large-scale structure after five new presents, and the potential-return field holding. One reading was that the
floor is an invariant core: the part no regime can take, Block D appearing on its own. exp_16 found that under
pruning a block-sized collapse reaches the whole field within about 1000 ticks, and read it as a metric front,
possibly riding the memory hubs. Both readings are tested here, and both are wrong.

- **exp_17.** Two factors. Three sequences of five presents (A, B, C) are applied to each of three starting fields.
  Final memory fields are compared pairwise. Same start with a different sequence measures what the original
  keeps. A different start with the same sequence measures what the regimes write. A different start with a
  different sequence is the null. Comparisons are at cell scale, 4×4 and 16×16, plus top-10% overlap. Fields are
  saved to `data/m19/`.
- **exp_18.** Nudge one 8×8 block (exp_16's block collapse) beside an exact twin. For every cell, record the
  arrival time of |Δ(E − I)| > θ to 1500 ticks. Three readings test the memory-path idea:
  - arrival against the mean memory along the straight path from the nudge, with the cell's own memory ranked out,
    and the memory map rolled half a grid as a null;
  - a hub lesion against a diffuse lesion of equal mass;
  - the far-field (≥ 40 cells) response curve against a uniform nudge.

  Ablations, for diagnosis only, applied from tick 2000 to twin and nudged alike:
  - the long-range forces (gravity, charge: FFT Poisson solves);
  - the global clock (`time_emergence` sets one dt for every cell from the grid's max disequilibrium, and its
    docstring says "There are no regions"; `adaptive` retunes dt and damping globally);
  - the pruning law's one global term, the field mean its score is judged against (frozen at its tick-2000 value).

  Four nudges × 3 seeds per arm, 12 arms.

## exp_17: the floor is the present, not a core

**Results**: `results/exp_17_floor_core_20261207_163135.json` (sha256 `c4cc5a57…`). Fields:
`data/m19/exp_17_floor_core_fields_20261207_163135.npz`. Median pairwise correlation of final memory fields.

| | same start, other sequence | other start, same sequence | null |
|---|---|---|---|
| local equal: cell / 4×4 / 16×16 | 0.06 / 0.20 / 0.18 | **0.45** / 0.16 / 0.09 | 0.00 / −0.01 / 0.00 |
| top-10% overlap (cell) | 0.05 | **0.57** | 0.05 |
| local potential: cell / 4×4 / 16×16 | 0.03 / 0.07 / 0.12 | **0.39 / 0.37 / 0.33** | −0.01 / 0.00 / −0.02 |
| top-10% overlap (cell) | 0.06 | 0.39 | 0.05 |

- **The floor is not an invariant core.** Three fields built from the same start but driven through different
  regimes barely share their fine structure (0.06 against a null of 0.00; top-10% overlap at chance). What
  survives of the original is weak and coarse: about 0.2 at 4×4 and 16×16, and correlation with its own tick-2000
  memory of 0.09 at cell scale, rising to 0.36 at 16×16. The unshocked twin keeps 0.71.
- **The surviving structure is written by the regimes.** Different starts driven through the same sequence
  converge: 0.45 at cell scale, and more than half their top-10% cells in common. The memory a field holds after
  five regimes is mostly the imprint of those regimes.
- **The arms differ in scale, not in what they keep.** The baseline's imprint is fine-scale only (0.45 at cell
  scale, 0.09 at 16×16). The potential field writes the regimes at every scale (0.39, 0.37, 0.33). The
  concentrated field's structural loss in exp_15 is a failure to build large-scale structure out of a new regime,
  not a loss of old structure (both lose that equally).
- The ratchet replicates on new sequences. Baseline ratio to twin at 12 000 is 0.38–0.79 across the 9 runs; the
  potential field is 0.94–1.14.

## exp_18: not a front, and not memory paths

**Results**: `results/exp_18_front_paths_20261207_163747.json` (sha256 `5b8f3a9c…`). Median arrival tick at
θ = 1e-3 by distance from the nudged block (fraction of cells arrived), and far-field median |Δ(E − I)|.

| arm | 10–20 | 20–40 | 40–80 | 80–140 cells | far @300 | far @600 | far @1000 |
|---|---|---|---|---|---|---|---|
| control | none (0.39) | none (0.20) | none (0.21) | none (0.27) | 2.4e-7 | 3.6e-7 | 1.5e-6 |
| control, fixed clock | none (0.40) | none (0.18) | none (0.18) | none (0.24) | 2.4e-7 | 2.3e-7 | 5.1e-7 |
| local equal | 620 | 678 | 685 | 660 | 3.0e-6 | 9.3e-5 | 4.1e-3 |
| no long-range forces | 610 | 675 | 680 | 645 | 3.1e-6 | 1.5e-4 | 6.0e-3 |
| fixed clock | 650 | 690 | 690 | 660 | 2.5e-6 | 7.6e-5 | 3.6e-3 |
| hub lesion | 562 | 610 | 625 | 590 | 2.7e-6 | 1.6e-4 | 8.5e-3 |
| diffuse lesion (same mass) | 615 | 630 | 655 | 615 | 2.3e-6 | 8.8e-5 | 4.0e-3 |
| frozen mean | 705 | 815 | 815 | 785 | 1.2e-6 | 2.0e-5 | 1.6e-3 |
| frozen mean + fixed clock | 700 | 800 | 820 | 780 | 1.6e-6 | 1.5e-5 | 1.1e-3 |
| local potential | 440 | 490 | 480 | 465 | 5.5e-5 | 2.8e-3 | 1.4e-2 |
| potential, frozen mean + fixed clock | 790 | 1035 (0.94) | 1045 (0.94) | 985 (0.95) | 6.4e-7 | 3.6e-6 | 3.8e-4 |

- **There is no front.** In every pruned arm the disturbance crosses θ at 10 cells and at 140 cells within about
  60 ticks of each other. The far-field response then grows exponentially everywhere at once: about one e-fold per
  90–110 ticks between 300 and 1000. The unpruned control does not grow (far field ~1e-6 at 1000). **Pruning makes
  the field chaotic**: a small difference anywhere grows everywhere. exp_16's flat-with-distance profile was this,
  not a front, and its line "its spread is metric (a front)" is withdrawn.
- **Not memory paths.** At matched distance, path memory does not predict arrival once the cell's own memory is
  ranked out (partial ρ between −0.05 and +0.03, the same size as the rolled-map null). The cell's own memory does
  predict it: ρ ≈ −0.2 in every pruned arm, so high-memory cells cross sooner, against ≈ 0 in the control. Cells
  respond in proportion to their memory, wherever they are.
- **Not the hubs.** Erasing the top-1% hubs makes arrival slightly faster, not slower; a diffuse erasure of the
  same mass changes nothing. **Not the long-range forces** (no change without gravity and charge). **The clock is
  minor under pruning.** It is the main distant carrier in the control (fixing it takes the far field at 1000 from
  1.5e-6 to 5.1e-7), where nothing grows anyway.
- **The pruning law's global mean is a measurable part of the coupling.** Freezing it delays arrival by about 130
  ticks and cuts the far field at 600 by about ×5. In the potential arm, freezing the mean and fixing the clock
  delays arrival by 350–550 ticks (some cells never arrive by 1500), cuts the far field at 1000 by about ×40, and
  removes the high-memory cells' head start (endpoint ρ −0.21 → −0.01 to −0.10).
- **The seed is everywhere from the start.** The far field is already about 3e-8 to 4e-7 at tick 10, beyond 40
  cells, with the clock, the mean and the long-range forces all removed. The remaining candidate is the global
  ledger correction (E and I shifted equally every tick, so E − I moves only through nonlinear and rounding terms).
  Not separated here. The uniform nudge grows at the same rate, about 500 ticks behind.
- **The potential field is the more chaotic of the two pruned fields** (arrival ~470 against ~660). It is also
  the one that saturates lower (exp_16) and the one that converges and rebuilds (exp_11, exp_15).

## Reading

Two readings from this morning fail, and what replaces them is clearer.

**The floor.** After repeated regimes neither field holds its past. Both carry the imprint of the regimes they have
lived through. They differ in how deep that imprint goes. The concentrated field writes the present only at fine
scale. The field whose pruned potential returns as live imbalance writes it at every scale, which is why its
large-scale structure holds. "Keeps the capacity to re-form, not its contents" (exp_15) is now sharper: what it
keeps is the capacity to turn a new regime into large-scale structure.

**The spread.** There is no front and no memory medium. Pruning makes the engine sensitive to small differences:
they grow everywhere, roughly ten times per 230 ticks. The field's global terms put a difference into every
cell at once. One of those terms is the pruning law's own field mean, the PAC-global standard every lineage is
judged against, and its footprint is a response proportional to each cell's memory. So the global coupling Peter
described (a single conserved standard, algebraic, not metric) is in the engine and is measurable. What makes it
matter is the instability pruning creates. That is a butterfly effect: a global seed with local amplification. It
carries no relational structure (exp_12, exp_16), which keeps it distinct from the quantum speculation.

The potential field is the more chaotic and the more resilient. Sensitivity to small differences and the ability to
rebuild after a regime change may be the same property.

## Where this points

- **Sensitivity and plasticity as one property.** Across arms (and rates and horizons), does the e-folding rate of
  a small difference predict the structure retained after a new present? That would be a cheap, before-the-shift
  measure of plasticity, the observable SCBF lacks.
- **What seeds the field at tick 10?** Separate the ledger correction from floating-point rounding (float64 run).
- **The imprint by recency.** Does the last regime dominate the surviving structure, or do all five contribute?
  This needs fields saved at each swap (exp_17 kept only the final ones).

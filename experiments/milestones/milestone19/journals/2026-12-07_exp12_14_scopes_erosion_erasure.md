# exp_12–14: paired scopes, the long erosion, and the potential return on every erasure channel (exploration)

**Mode**: explore. No thresholds, no scores. Three follow-ups to exp_11, run in parallel. exp_12 and exp_13 add
nothing to the engine (reality-engine main `85430df`); exp_14 applies one law to two more channels (#20).

## Preamble: corpus first

exp_11 (`2026-12-07_exp11_emergent_scopes.md`) found the potential-return field convergent and plastic, and the
concentrated baseline consolidating and eroding after a new present (×0.71 at tick 5000, still edging down). Its
emergent-scope test was confounded by percolating sign domains, which left a lead (same-domain ratio about 2 in
the potential field against about 1.1 in the baseline). The method rule from exp_11 stands: implement laws,
measure structure. Each question here is one exp_11 left.

- **exp_12.** Does the lead survive a design that controls for how responsive the cells are? Use non-percolating
  scopes: connected top-20% M clusters of 8+ cells. One forced collapse inside the cluster and one at a
  non-cluster cell 2–3 cells from its edge, each beside an exact twin. For each nudge, at matched distance, the
  cluster's cells' response over the background cells' response. A relational channel shows as a higher ratio
  for the inside nudge. (The first design compared the same cells at matched distance from both nudges.
  Clusters are compact, so the bands never overlapped. Caught in the smoke test.)
- **exp_13.** Does the erosion level off or run to extinction? And does the rebuilt field rebuild again? The same
  present swap at 2000, run to 10 000; a second swap at 5000 from a second history.
- **exp_14.** Deactualization and the M cap still returned memory half to E and half to I, which leaves E − I
  unchanged. If returning erased memory as potential is the erasure half of the cycle (exp_09), it is missing
  there too. That is a law, not an outcome: nothing is placed anywhere new.

## exp_12: paired nudge on emergent clusters

**Results**: `results/exp_12_paired_nudge_20261207_135725.json` (sha256 `bfe63563…`). 45 cluster pairs per arm (15
clusters × 3 seeds). M clusters do not percolate (largest 0.1–0.2% of cells; 27 and 59 eligible clusters of 8+).
Only the 3–4-cell band has enough pairs on both sides to read (n = 20 and 28); the other bands have 1–6 and are
not read.

| 3–4 cells, (E−I) response | +50 | +150 | +300 |
|---|---|---|---|
| local, equal: inside/outside ratio (share of pairs > 1) | ×1.33 (0.70) | ×3.07 (0.75) | ×1.95 (0.70) |
| local, potential | ×1.05 (0.50) | ×2.11 (0.54) | ×1.14 (0.54) |

- **exp_11's lead does not survive pairing.** In the potential field the inside nudge's cluster ratio exceeds
  the outside nudge's in about half the pairs, which is chance. The same-domain excess in exp_11 was most likely
  the percolation confound.
- **The baseline shows a mild inside-the-cluster effect,** in about 70% of 20 pairs. That fits its clusters
  being memory hubs, where memory regrows from memory (exp_08), but at n = 20 it is a whisper, not a channel. The
  M-response ratios are heavy-tailed (single pairs at 10³–10⁵) and are not read.
- **No relational signature on the field's own scopes at this resolution.** The quantum speculation stays where
  exp_10 left it: unexamined at the right level, not refuted.

## exp_13: the long erosion and a second shock

**Results**: `results/exp_13_erosion_long_20261207_140443.json` (sha256 `9fbb7d5f…`). Medians over seeds 1–3.

| large-scale share vs unshocked twin | 3000 | 5000 | 7500 | 10 000 | per seed at 10 000 |
|---|---|---|---|---|---|
| local, equal: once shocked | ×0.96 | ×0.71 | ×0.74 | **×0.73** | 0.94, 0.68, 0.73 |
| local, potential: once shocked | ×1.11 | ×0.94 | ×0.90 | **×0.89** | 1.05, 0.86, 0.89 |

| second shock at 5000: twice against once | 5500 | 6000 | 7500 | 10 000 | per seed at 10 000 |
|---|---|---|---|---|---|
| local, equal | ×1.05 | ×0.98 | ×0.86 | **×0.75** (×0.57 vs twin) | 0.64, 0.84, 0.75 |
| local, potential | ×1.12 | ×1.18 | ×1.09 | **×1.01** (×0.95 vs twin) | 1.01, 0.87, 1.06 |

- **One shock: the erosion levels off.** The baseline plateaus at about ×0.73 from 5000 to 10 000; the potential
  field drifts down slowly to ×0.89. Neither goes extinct. The potential field is higher in all three seeds.
- **Two shocks: the concentrated field ratchets.** The second present takes another quarter of the baseline's
  remaining structure (×0.75 against itself after one shock, all three seeds below 1), leaving ×0.57 of its
  unshocked twin. Each new present takes a bite that is not recovered.
- **The distributed field absorbs it.** After the second swap it builds above itself (×1.18 at 6000) and returns
  to ×1.01: no cumulative loss (1.01, 0.87, 1.06).
- **Mass:** the baseline holds about ×0.70 of its twin's memory after one shock and ×0.74 of its once-shocked self
  after two; the potential field ×0.60 and ×0.81. The distributed field lets go of more and loses less shape.
- Unshocked, the baseline keeps drifting from its own shape (0.72 kept at 10 000) and the potential field holds
  (0.88), as exp_11 found to 5000.

This is the closest the engine has come to Peter's overfit-then-extinct picture. Extinction is not a single
event; it is a ratchet under repeated new entropy injections that the memory is out of shape for. The
concentrated field loses a fixed share of its structure with each new regime. The distributed field, in which
pruned potential returns as new imbalance, rebuilds each time.

## exp_14: the potential return on every erasure channel

**Results**: `results/exp_14_erasure_channels_20261207_141239.json` (sha256 `84002349…`). reality-engine
`feat/m19-erasure-return` (merged as #20; defaults bit-identical to main). Medians over seeds 1–3.

| arm | top 1% | ΣM | ξ_u | hub lesion: corr / regrown | shocked large-scale vs twin at 5000 (per seed) |
|---|---|---|---|---|---|
| control | 0.030 | 20 948 | 0.624 | 0.948 / 0.40 | 0.88, 0.94, 0.85 |
| erasure only (no pruning) | 0.030 | 20 945 | 0.624 | 0.948 / 0.40 | 0.87, 0.93, 0.84 |
| local, equal | 0.167 | 3 113 | 0.717 | 0.592 / 0.23 | 0.88, 0.68, 0.71 |
| local, potential (pruning only) | 0.111 | 5 541 | 0.771 | 0.904 / 0.29 | 1.12, 0.91, 0.94 |
| **every channel potential** | 0.111 | 5 493 | 0.773 | 0.906 / **0.38** | 1.09, 1.00, 0.75 |

- **The law on the other channels changes almost nothing, and the flux says why.** Measured over ticks 1900–2000
  (256×64, seed 1): in the unpruned engine, deactualization erases about 20 units of memory per 100 ticks (0.1% of
  ΣM) and the M cap never binds. Under pruning, pruning erases about 610 per 100 ticks (11% of ΣM) against 1.4 for
  deactualization. In this engine pruning carries nearly all of the erasure, so the return's form matters where
  pruning acts and is invisible elsewhere.
- **One small difference:** with every channel returning potential, the hub lesion's erased memory regrows a
  little more (38% against 29%). The shock response is mixed by seed (1.09, 1.00, 0.75 against 1.12, 0.91, 0.94)
  and is not read as a difference.
- **This is the expected result of applying a law consistently, not a null on the law.** The engine now returns
  erased memory the same way on every channel when asked. That consistency matters for any future regime in
  which deactualization carries real flux (faster forgetting rates, or other substrates).

## Reading

The day's thread, seen from tick 10 000. **Pruning by productivity gives memory shape; returning the pruned
potential as potential gives the shape convergence and resilience.** The concentrated field that pruning alone
builds is not stable (it keeps consolidating), and it ratchets down under repeated new presents: each new
entropy regime takes a share of its structure it does not recover. The field in which the pruned lineages'
potential returns as new imbalance at their own site is stationary, and it absorbs repeated shocks, letting go
of memory and rebuilding structure. That is Peter's overfit-then-extinct picture, and his "convergence is
maintained by productivity", without anything added to the engine but one law applied to erasure.

What did not hold up: the field's own scopes do not show a relational channel at the resolution measured
(exp_11's lead was the percolation confound), and the cell is the wrong level for the quantum question.

## Where this points

- **More presents.** The ratchet predicts a geometric loss for the concentrated field (about ×0.75 per new regime).
  Run five successive swaps: does the baseline approach zero structure, while the potential field holds?
- **The SCBF bridge** (Peter, 2026-12-07: "what we are doing will become next gen SCBF"). Concentration of
  contribution, pruned capacity returning live or dead, and the rigid-or-plastic signature before a shift map
  onto continual learning (Dohare et al. 2024, *Nature*, "Loss of plasticity in deep continual learning":
  reinitialising low-utility units restores plasticity). A conversation first.
- **The quantum question at block level,** with collapse-sized nudges on longer windows. Left open, not refuted.

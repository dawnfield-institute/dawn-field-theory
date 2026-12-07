# exp_09: the potential of pruned lineages, redistributed (exploration)

**Mode**: explore. No thresholds, no scores.

## Preamble: corpus first (STANDARDS §2.0)

**What exists.**
- *exp_08* (`2026-12-07_exp08_hotspot_lesion.md`): under pruning, the horizon-3 hubs carry the field's large-scale
  structure; erasing them removes 63% of it and the damage grows. Erased memory does not regrow (hub lesion 22%,
  against 72–79% after a diffuse lesion), and growth comes from existing stores. That is rich-get-richer, and it
  appears only under pruning.
- *The engine's two returns.* Collapse (ActualizationOperator) keeps f_local at the cell and sends the rest
  through the **PAC tree**: Fibonacci-weighted diffusion at 1/φ^k, as an E-for-I shift, which creates new
  imbalance at other cells. The code calls it "the feedback loop that prevents heat death". It reaches about 6
  cells, so it is neighbourhood-scale despite the "global" label. **Erasure does not redistribute.** Pruning,
  the hard M cap and deactualization all return erased memory to E and I equally at the erasing cell. Memory is
  written from E − I (rate γ = (E−I)²/(E²+I²)), and an equal split leaves E − I unchanged. The freed potential
  creates nothing new to be selected.
- *Confluent identity* (Lore `confluent-identity`; 38 experiments plus M6): a node's weight is its coupling to the
  whole, not its size, age or local mass; when SEC fires, redistribution of potential serves identity coherence;
  conservation is "identity coherence, not a scalar". A 9-cell obstacle in the flow shifted identity 1.7× more
  than a 69-cell one outside it. The measured opposite of rich-get-richer.
- *Milestone R's v4 ledger* (Lore `decision-v4-pac-ledger-instrument`): the potential budget pays for entropy
  growth and is repaid on decay. Repayment to a shared account is redistribution; at κ = 0.5 it added
  connectivity.

**Peter's reading (2026-12-07).** Performance does not trickle down: without a global convergence gating
conservation, resources overfit and then go extinct when a new entropy injection arrives that the current memory
is out of shape for (the same failure as in financial systems). Pruning is only part of the expression of
conservation; the potential of pruned lineages needs distributing, and it is part of the cycle.

**A correction to my own exp_08 reading, made before this run.** I argued the equal split also lowers γ at the
erased cell (by raising E² + I²). That needs E and I positive, and in a pruned field (h3, tick 1500) they are
positive in only 39% and 48% of cells, so the argument does not hold in general. The E − I part stands.

**The gap.** The return half of the cycle exists for collapse and is missing for erasure. reality-engine
`feat/m19-pruning-return` (#18) adds two switches to the PruningOperator, so that what does the work can be
separated: **spread** (local | tree, the same `pac_tree_redistribute` collapse uses) and **form** (equal | potential:
all to I, the potential side in the engine's SEC mapping A = E, P = I). The defaults reproduce main bit for bit.

**Expected shape.** If redistribution is the missing half: concentration bounded (a lower top-1% share without
losing the structure), erased regions regrow, and the field survives a change of entropy regime better than the
concentrated baseline. Two outcomes would teach something different. If the potential form alone does the work,
then what was missing is the form of the return (new imbalance), not its reach. If nothing changes, the
concentration is not about the return at all.

**Local or global.** The tree is a neighbourhood redistribution (about 6 cells); it is not yet the global budget
Peter's reading also asks for. This round tests the return; a global gate on memory's concentration is the next
dial if the return is not enough.

**What is looked at.** For control; horizon 3 with all four return modes; horizon 2 with the baseline and
tree-potential: the field at tick 2000; exp_08's hub and diffuse lesions against an exact twin, +1000 ticks; a
**shock**, where a clone's thermal noise steps 0.01 → 0.04 at tick 2000 (a new entropy-injection regime, inside A2's
range) and holds for 1000 ticks: how much of the memory survives, and whether structure re-forms.

## What the engine showed

**Results**: `results/exp_09_pruning_return_20261207_120810.json` (+ `.png`; sha256 `454b891e…`). reality-engine
`72ac3ba` (feat/m19-pruning-return). 256×64, seeds 1–3, medians. The baseline arm (h3, local, equal) reproduces
exp_08's h3 numbers exactly (hub lesion corr 0.592, Δ large-scale −0.0723), as the bit-identity check said it
would.

| h3 unless noted | ΣM at 2000 → 3000 | top 1% share 2000 → 3000 | ξ_u (2000) | large-scale share (3000) | hub lesion: M erased | corr with twin | Δ large-scale | Δ ξ_u |
|---|---|---|---|---|---|---|---|---|
| control (no pruning) | 20 948 → 21 066 | 0.030 → 0.030 | 0.624 | 0.022 | 626 | 0.948 | −0.001 | +0.004 |
| local, equal (exp_08) | 3 113 → 2 365 | 0.167 → **0.245** | 0.717 | 0.115 | 509 | 0.592 | −0.072 | −0.100 |
| **local, potential** | 5 541 → 5 463 | 0.111 → **0.114** | 0.771 | 0.098 | **612** | **0.904** | **−0.019** | −0.032 |
| tree, equal | 2 586 → 1 481 | 0.191 → 0.315 | 0.739 | 0.112 | 493 | 0.443 | −0.061 | −0.132 |
| tree, potential | 3 419 → 2 047 | 0.174 → 0.300 | **0.798** | **0.125** | 593 | 0.602 | −0.049 | −0.098 |
| h2 local, equal | 4 449 → 3 996 | 0.138 → 0.156 | 0.795 | 0.114 | 615 | 0.855 | −0.019 | −0.062 |
| h2 tree, potential | 4 693 → 3 848 | 0.132 → 0.163 | 0.815 | 0.104 | 620 | 0.858 | −0.015 | −0.037 |

**1. Returning the pruned memory as potential bounds the concentration.** With the return all to I at the
erasing cell, the top-1% share holds at 11% from tick 2000 to 3000 (the baseline climbs from 17% to 25% and is
still climbing). Total memory stays level instead of draining (5 541 → 5 463, against 3 113 → 2 365), 2.3× the
baseline's. The structure is kept: ξ_u is higher (0.771 against 0.717), the 4×4 contrast is higher (CV 0.94
against 0.87), and the large-scale share is the same at tick 2000 (0.082 against 0.080) and slightly lower at
3000 (0.098 against 0.115).

**2. And the structure stops hanging on a few hubs.** Erasing the top 1% under the potential return removes *more*
memory than in the baseline (612 against 509) and costs about a quarter of the structure (Δ large-scale −0.019
against −0.072; correlation with the twin 0.90 against 0.59). The field's shape is carried by many cells, not a
handful. Erased hubs still do not regrow (29% of the erased mass back, against 23%); what changed is that losing
them no longer matters as much.

**3. Spreading the return through the PAC tree does not distribute it; it concentrates further.** With the equal
form the tree makes everything more extreme: the top 1% holds 32%, total memory drains fastest, and a hub lesion
costs the most of any arm (corr 0.44). With the potential form the tree gives the most coherent field of the
round (ξ_u 0.80 at 2000, 0.855 at 3000; large-scale share 0.125), but concentration climbs as in the baseline
(30%), and so does fragility. The tree spreads over about 6 cells. Pruning erases the unproductive cells, and
their neighbours include the productive ones, so a neighbourhood spread feeds the cells that are already winning.
That is trickle-up, not trickle-down. Where the return lands decides who it serves.

**4. At horizon 2 the return modes barely differ.** Concentration is already moderate there (14–16%), and
tree-potential gives slightly longer correlation and a slightly cheaper hub lesion. The return matters most where
concentration runs.

**5. The shock did not bite: an instrument limit, not a resilience result.** Stepping thermal noise 0.01 → 0.04
left every arm where its twin was: memory kept 0.86–0.98 in both the shocked copy and the twin, ΣM ×1.00,
large-scale share ×1.00. The noise amplitude is `noise_scale · sqrt(2 T dt)`, which is small at this temperature
even when quadrupled. Peter's extinction question, whether concentrated memory fails when a new entropy regime
arrives, is not tested by this round. It needs a shock the field actually has to reshape for.

**Filaments.** Cell-scale connectivity of the densest 20% is 0.005–0.013 in every arm. No web yet.

## Reading

Peter's reading is borne out in two places. **The form of the return is what matters most:** potential returned
so that it creates new imbalance where a lineage was pruned keeps the field from concentrating, keeps more memory
alive, and makes the structure robust to losing its top cells, without giving up shape. That is the erasure half
of the cycle closing: the freed potential makes new things to be selected. **And local spread is not global
convergence:** redistributing over a neighbourhood hands the potential to the nearest winners and makes the
concentration worse. Performance does not trickle down through a local channel. What Peter called global
convergence, a term that gates the distribution across the whole field, is not something the PAC tree provides
at its reach.

## Where this points

- **A genuinely global return.** Return the pruned potential to a field-wide pool, distributed uniformly or by
  coupling to the whole (confluent identity's weight, not size) rather than by proximity. This is the global half
  of Peter's reading, and the tree's failure says why it has to be global.
- **A shock that bites.** A real change of entropy regime (temperature step, or a re-seeded E/I pattern) to test
  extinction on the concentrated baseline against the potential return.
- **The return on the other erasure channels.** Deactualization and the M cap also return equally and locally.
  If potential form is the missing half, it is missing there too.
- **Instrument note.** With `config.seed` set but no global seed, two runs differ (initialization appears to draw
  from the global RNG; per-tick clones are exact). Every M19 script seeds the global RNG, so no result is
  affected.

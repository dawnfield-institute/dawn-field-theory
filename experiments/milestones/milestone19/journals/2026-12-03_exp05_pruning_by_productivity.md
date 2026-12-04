# exp_05: memory that does not project into the future is pruned (exploration)

**Mode**: explore. A map, no thresholds.

## Preamble: corpus first (STANDARDS §2.0)

**What exists.**
- *Founding document §16.1*: an effect that is retained becomes a future cause and its lineage continues; an
  effect that is erased does not, and its lineage ends. Erasure prunes, retention propagates.
- *Peter, 2026-12-03*: there are two phase transitions. A collapse creates a new certainty, and through
  Landauer it also reinjects entropy, which has to create more things to be selected. The collapse's effect
  (its memory) has to push into the future. If it doesn't, it is noise and is pruned, and convergence is
  maintained by productivity. This joins collapse and Landauer erasure into one principle.
- *The engine* (`memory.py`): the only erasure is present-state (deactualization where γ_local < 1/φ). Nothing
  asks whether memory projected forward (imperfections item 6). Every M result so far fits unpruned residue:
  sub-noise ξ, frozen shape, sedimentation without geometry, M ignoring the refractory.
- *Imperfections item 3, the inverted dial*: harder present-state erasure (deactualization 2.5) left a skeleton
  and streaks. It is the nearest thing to pruning the engine had.
- *exp_04*: a global budget on the firing gate made firing coherent and history faithful, but M did not move.
  The ledger has to sit on the channel that writes and erases M.

**The gap.** Pruning keyed to productivity, on M's own erase channel. reality-engine `PruningOperator`
(`a07cb95`): a collapse is productive when its reinjection feeds new collapses (neighbours fire on the next
tick), memory below the field-mean productivity is erased back to E + I, ledger exact. Local productivity,
judged against a global mean.

**Arms.** Control; pruning rate ∈ {0.25, 2.5, 25, 250} (per-tick erasure up to rate × dt = 2.5e-4 … 0.25 of an
unproductive cell's M); deactualization 2.5 (present-state erasure, the inverted dial) for comparison; pruning
25 combined with the exp_04 budget refractory (κ 0.5, damping 1). 128×32, 3000 ticks, seeds 1–3.

**Looked at.** ΣM; M's geometry (ξ, connectivity at fixed occupancy, void, CV, ξ by coarse depth, confluence
correlation) against white noise; corr(M, M_control) at t = 100 and 3000; the productivity field's own geometry;
renders of M and prod.

## What the engine showed

**Result**: `results/exp_05_pruning_by_productivity_20261203_191550.json` (+ `.png`; sha256 `909137d8…`),
reality-engine `a07cb95`. Medians over seeds 1–3.

| arm | ΣM | ξ_u | void | density CV | conn q05 | ξ by depth 0→3 | corr(M, control) t3000 | confluence corr |
|---|---|---|---|---|---|---|---|---|
| white noise | | 0.628 | 0.063 | 0.756 | 0.015 | 0.63 → 0.61 | | |
| control | 5192 | 0.607 | 0.349 | 0.975 | 0.015 | 0.61, 0.63, 0.65, 0.63 | 1 | 0.59 |
| prune 0.25 | 4312 | 0.634 | 0.362 | 1.15 | 0.020 | 0.63, 0.67, 0.65, 0.61 | 0.96 | 0.50 |
| **prune 2.5** | 1907 | **0.779** | **0.734** | **2.37** | 0.029 | **0.78, 0.84, 0.74, 0.68** | 0.58 | 0.02 |
| **prune 25** | 893 | **0.808** | **0.812** | **3.56** | 0.039 | 0.81, 0.77, 0.65, 0.58 | 0.33 | 0.11 |
| prune 250 | 471 | 0.685 | 0.904 | 5.23 | 0.025 | 0.68, 0.75, 0.65, 0.64 | 0.24 | 0.06 |
| deact 2.5 (present-state) | 2658 | 0.695 | 0.776 | 2.10 | 0.015 | 0.69, 0.72, 0.66, 0.56 | 0.62 | 0.10 |
| prune 25 + budget refractory | 214 | 0.657 | 0.713 | 2.64 | 0.020 | 0.66, 0.68, 0.64, 0.57 | 0.25 | 0.44 |

1. **Pruning clears the noise, and M has geometry for the first time.** Without pruning, M sits below the
   white-noise correlation floor (0.607). With pruning by productivity at 2.5–25 it rises to 0.78–0.81, voids
   open (0.73–0.81) and density contrast climbs (CV 2.4–3.6). The render shows the change directly. The control's
   M is speckle; under pruning M survives as clustered patches and short chains, separated by voids, sitting
   where the productivity field is high (corr(prod, M) 0.73–0.76). The structure has a size: ξ peaks at depth 1
   and falls back by depth 3, which is the bounded shape MED describes.
2. **What is erased matters, not only how much.** Present-state erasure (deact 2.5, this morning's inverted dial)
   removes a comparable amount of memory (ΣM 2658, against 1907 at prune 2.5) but leaves less structure (ξ 0.695
   against 0.779; spine connectivity at noise, 0.015 against 0.029). The amounts are not exactly matched, so this
   is suggestive, but selection by productivity organises M in a way that uniform erasure does not.
3. **The frozen shape unfreezes.** M had correlated 0.94–0.98 with the control under every refractory. Under
   pruning it moves to 0.33–0.58: what the engine remembers is now decided by what projected forward.
4. **Productivity is itself spatially coherent** (ξ 1.0–1.2, against 0.63 for noise): productive collapses come in
   connected regions, and memory survives inside them.
5. **There is a sweet spot.** At rate 250 almost everything is pruned (ΣM 471), and ξ falls back to 0.685: too
   little memory survives to carry shape.
6. **Pruning and the firing refractory work against each other.** With the budget refractory on, 95% of cells
   become unproductive and ξ drops. Suppressing firing stops collapses from feeding their neighbours, so
   productivity cannot be earned. The refractory's job is taken over by pruning, not added to it.
7. **The sheets decouple.** M's correlation with its confluence image falls from 0.59 to ~0.1 under pruning.
   Without pruning, the two sheets of the Möbius band carry largely the same residue. Once residue is selected
   locally, they carry different memories.

**Not yet a web.** The densest 5% of M connect at 0.03–0.04 (2–2.5× noise), so these are clusters with voids,
not filaments. It is the first time the engine's memory field has had structure at all.

## Reading

Peter's two-transition principle, put into the engine as one rule (memory that does not push into the future
through its reinjection is pruned), does what nothing else today did: it reaches M, clears the unpruned residue,
and leaves bounded, clustered geometry where productivity was. The M-field noise of every earlier result was
unpruned genealogy.

## Where this points

- **Map the sweet spot** between rates 2.5 and 25, and at larger grids and longer runs. Does the cluster
  geometry connect into filaments given more room and time?
- **Matched-erasure comparison** against present-state deactualization (equal ΣM), to pin down point 2.
- **The productivity definition.** "A neighbour fires on the next tick" is the simplest reading of "its
  reinjection creates more things to be selected." Longer horizons (the cascade continues for k ticks), or
  following the reinjected energy itself, are the next readings.
- **A1 under pruning.** If memory is now selected by what it projects, a swapped past should matter more,
  or differently. This revisits T2.

## Reading (Peter Groom, same day)

Consistent re-pruning is the mechanism. Gradient descent uses the same one while holding an *engineered*
convergence: the loss, and everything that makes the model work, supply it from many places. Such an
optimizer brute-forces the confluent byproduct, coherence or entropy reduction. Founding document §16.1
already lists gradient descent as the case where the filter is explicit. In the engine the filter is
emergent instead: productivity judged against the field's own mean.

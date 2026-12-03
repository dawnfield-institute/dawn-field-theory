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

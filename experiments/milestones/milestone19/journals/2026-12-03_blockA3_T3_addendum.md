# Block A3 addendum 2: operationalizing M16 exp_01 T3 ("levels by convergence clustering")

**Status**: SEALED by the commit that carries it (approved by Peter Groom, 2026-12-03), made
before any A3 run.
**Why**: M16's T3 says levels are "inferred by convergence clustering (exp_05's method)". exp_05
(`studies/pac_knowledge_discovery/scripts/exp_05_pac_tree_construction.py`, `infer_hierarchy`)
groups *entities* by a pairwise convergence matrix: the most-connected entity and everything
converging with it above a threshold share a level, then the next, and so on. The registration
names neither the entities nor the convergence measure nor the threshold for a field. Choosing
them after the seal would be an unregistered analysis choice, so they are registered here, before the operator
has run at any registered damping value.

## Proposal

- **Entities**: tiles of 8×8 cells on the 128×32 grid, giving 64 tiles. 8 is the block size at which
  `coarse_grain_stack` leaves a 16×4 layer. It is chosen as the smallest tiling with more than 50
  entities, not tuned.
- **Feature per tile**: the tile's actualization-event rate Δn/Δt, in windows of 50 ticks across the
  second half of the run (ticks 1500–3000, 30 windows).
- **Convergence** between two tiles: Pearson correlation of their rate series.
- **Grouping**: exp_05's `infer_hierarchy` as written: descending connectivity, and same level if
  convergence ≥ θ. **θ = 1/φ ≈ 0.618**, the engine's own memory gate (memory.py), named from
  fracton's φ.
- **Level count over time**: recomputed on five consecutive 300-tick sub-windows of the second
  half (six rate samples each), giving five counts per run.
- **T3 passes** when the median level count over seeds is ≥ 3 at every registered damping value
  where T1 passes, and the five-window sequence is non-decreasing (no drop of more than 1) in a
  majority of seeds. The control arm is reported the same way. If the control also shows ≥ 3, T3
  cannot discriminate, and that is reported as an instrument limit, not a pass.

## The alternative not chosen, recorded

Entities could instead be **scales** (block sizes 1, 2, 4, 8, 16 of the event-count field), with
convergence measured as cross-scale correlation. That reads "levels" as depth in a coarse-graining
stack rather than as groups of synchronised regions. It was not chosen because adjacent scales of
one field correlate by construction, so the count would be fixed by the operator, not the
dynamics. That is Block B's question, asked through Block B's instrument.

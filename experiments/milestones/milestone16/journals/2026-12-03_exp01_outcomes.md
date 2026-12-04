# M16 exp_01: what an accumulating local refractory shows (run as M19 Block A3)

**Registrations**: `journals/2026-08-14_exp01_prereg_v2.md`; M19
`journals/2026-12-02_blockA_registration.md` §5 (damping range, sealed `9755fd58`); M19
`journals/2026-12-03_blockA3_T3_addendum.md` (sealed `0fdd250d`). Open analysis choices were fixed in
the script before any run (`85f958b0`, listed in its docstring).
**Result**: `results/exp_01_refractory_hierarchy_20261203_172851.json`
(sha256 `bca3f0381de10d15eb1116a7c3524be38f13b7ce59a589f096c605ea7bf03050`) and the render beside it.
reality-engine `fb36f94` (RefractoryOperator; Ξ = `XI_ANALYTIC` = 1.05843, cap 2.0, saturation count
ln 2 / ln Ξ = 12.2). 128×32, 3000 ticks, seeds 1–5, damping ∈ {0.1, 0.3, 1.0, 3.0} × 0.05 plus control.
No run diverged; PAC held in every run.

## What the engine showed

**A purely local refractory runs away and erases itself, and the memory field's geometry never
notices.** The render shows it before any statistic does: M and its low-k component are the same
pattern in all five arms, while R and the event field change.

| arm | at cap | event CV | void | density CV | ξ_u | n median | P(n≥2s)/P(n≥s) |
|---|---|---|---|---|---|---|---|
| white noise (n = 40) | | | 0.063 | 0.756 | 0.626 | | |
| control | 0.970 | 1.03 | 0.349 | 0.975 | 0.608 | 96 | 0.92 |
| 0.1 | 0.961 | 1.03 | 0.349 | 0.974 | 0.609 | 81 | 0.89 |
| 0.3 | 0.939 | 1.02 | 0.349 | 0.971 | 0.609 | 63 | 0.85 |
| 1.0 | 0.846 | 0.98 | 0.350 | 0.964 | 0.607 | 37 | 0.77 |
| 3.0 | 0.654 | 0.88 | 0.349 | 0.937 | 0.605 | 18 | 0.54 |

An exploratory pair (seed 1, control against damping 3.0, same noise):

| tick | corr(M_control, M_damped) | control: R at cap | control: mean events |
|---|---|---|---|
| 100 | 0.998 | 0.35 | 10.7 |
| 500 | 0.992 | 0.75 | 23.8 |
| 3000 | 0.945 | 0.97 | 136.5 |

1. **The refractory has no global term, so nothing holds the cascade.** Cells fire far past
   saturation (median 18–96 events against 12.2), and by the end 65–97% sit at the cap. A suppression
   field at its ceiling everywhere is uniform: a global threshold shift with the local history erased.
   That is what SEC-local without a PAC-global ledger should do (`asymmetric_conservation`, "SEC local,
   PAC global"). The cascade has nothing to converge against. Stronger damping slows the runaway (the
   tail ratio falls from 0.92 to 0.54) but cannot stop it, because nothing ties one cell's suppression
   to the rest.
2. **M's geometry is written in the first ~100 ticks.** The damped and undamped M fields correlate at
   0.998 by tick 100. This is the frozen shape M19 found from the other side (imperfections item 2, A1
   T3). A mechanism that acts on later firing cannot reach a geometry already laid down.
3. **The depth target was the wrong shape.** The registration asked for "≥ 3 levels and growing". MED
   bounds emergent depth (depth ≤ 2 in two 2D planes, so 3 counted dimensionally) and expects it to
   *converge*. The 11–13 "levels" counted in every arm, control included, are the instrument resolving
   noise in six-sample correlations between 64 tiles, not depth. Read against MED, the engine's two
   scales (cell and box, M16's founding fact) may be on the expected path. The question becomes where
   the third, the dimension created between the planes, comes from.

## The registered failure condition, and what it taught

As registered, T1 (the operator is live) passes at every damping value. T2 (geometry), T3 (depth)
and T4 (gating) do not, so the registration's failure condition is met: a local refractory alone does
not produce web geometry in this substrate. Recorded as 1/4.

What it taught is more useful than the score. **Web cascades need to maintain convergence, and
convergence is global coherence, which is conservation.** A local mechanism without a global ledger
either runs away (this round) or freezes (M's early shape). The pieces that do produce structure in
M19 are ledger operations: retained memory acting as a global boundary (A1), and erasure returning M to
the E/I balance (the inverted dial, where faster deactualization left streak geometry).

(Disclosure: the script's `T3_instrument_limit` flag was coded on the control's full T3 condition and
prints False. The addendum conditions on the count alone, which is ≥ 3 in the control, so T3 is an
instrument limit as the addendum defines it.)

## Where this points

- **A refractory with a global budget.** Total suppression is conserved across the field, so a cell
  gaining it takes it from the whole (f(parent) = Σ f(children)). Local cascades then converge against
  the rest. Map the geometry, and read depth against MED's bounded, convergent shape.
- **The early transient and erasure.** M's geometry is set in the first ~100 ticks, and erasure is the
  one operation seen to change it.
- **Between the planes.** The Möbius Confluence operator relates the two sheets, (u, v) ↔ (u+π, 1−v):
  look for structure in the relation that is in neither sheet alone.
- The global-clock question registered in M16 remains, now as one of several routes rather than the
  next step by default.

All exploration, starting from a corpus-first preamble (STANDARDS §2.0, PR #196).

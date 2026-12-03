# exp_04: a refractory held by a global budget (exploration)

**Mode**: explore. No thresholds, no scores. A map of what a globally conserved suppression budget
does to the field.

## Preamble: corpus first (STANDARDS §2.0)

**What exists.**
- *M16 exp_01 / M19 A3* (`milestone16/journals/2026-12-03_exp01_outcomes.md`): a purely local
  refractory (R ×Ξ per event, cap 2.0) runs away. 65–97% of cells end at the cap, so the suppression is
  uniform and M's geometry (set by tick ~100) is unchanged.
- *Milestone R exp_29 → exp_31, the v4 PAC ledger* (Lore `decision-v4-pac-ledger-instrument`): a
  per-particle potential budget, P(0) = κ·|U_grav(0)|·m_i/Σm, pays for local entropy growth and is
  repaid on decay, with the conserved total audited every tick. The ledgered substrate is bound and
  conserving, and **at κ = 0.5 it adds connectivity to gravity's web** (+0.065 ± 0.015, 6/6, exp_31).
  κ = 1 is a different regime, and the edge sits between κ = 1 and 1.25. exp_30's post-mortem showed
  void/percolation at a fixed overdensity compare arms at unmatched occupancy. exp_31's instrument,
  `connectivity_at_occupancy` (reality-engine `5f5d690`, branch feat/v4-pac-ledger-r1c, not on main),
  ranks cells instead.
- *M19 A1 / exp_03*: memory held in the ledger acts as a stable global boundary, and the present writes
  into it locally. *M19 imperfections item 3*: erasure (faster deactualization) left streak geometry.
- *MED* (`experiments/studies/macro_emergence_dynamics/insights/depth_2_recursion_insight.md`; Lore
  `med-navier-stokes`): emergent structure converges to bounded depth, depth 2 in two 2D planes (3
  dimensionally). "More levels" is not the expected shape. *Confluence* (Lore
  `confluence-time-emergence`): C(u, v) = (u+π, 1−v), period 4, L²-preserving; the engine's one
  relation between the two sheets.

**Expected shape.** SEC is local and free; PAC is global and pinned. A local cascade held by a global
ledger should converge instead of running away, and keep its history heterogeneous. That is the regime
in which the v4 ledger produced connectivity.

**The gap.** The v3 field refractory has no global term. This round adds the v4 ledger's move to it:
local growth stays free (×Ξ per event, no cap), and the field-wide excess Σ(R − 1) is held to κ · cells
by rescaling every cell's excess (reality-engine `refractory_budget`). A cell gaining suppression takes
it from the whole: f(parent) = Σ f(children). κ spans the v4 ledger's range: {0.1, 0.25, 0.5, 1.0}.

**Local or global.** The growth is local (SEC); the budget is global (PAC).

**What is looked at.** The M geometry, with exp_31's connectivity at fixed occupancy beside the legacy
void/CV/ξ, each against white noise. R's heterogeneity (does history stay uneven?). Whether M's shape
moves at all relative to the control (at t = 100 and t = 3000). Correlation length across coarse-graining
depths (does structure settle at a bounded depth?). M against its confluence image. Renders of M and R
for every arm.

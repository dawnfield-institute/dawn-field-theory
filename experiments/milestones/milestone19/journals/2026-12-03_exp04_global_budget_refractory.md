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

## What the engine showed

**Results**: `results/exp_04_global_budget_refractory_20261203_174943.json` (+ `.png`; sha256 `b611ac0a…`),
`results/exp_04b_history_field_geometry_20261203_175253.json` (sha256 `f99242e7…`). reality-engine
`fb36f94` plus the uncommitted budget, committed straight after as `fe998ac` (the JSON records
`re_dirty`). 128×32, 3000 ticks, seeds 1–3. Medians over seeds.

**1. The budget does what the corpus said it would, on the history field.** With a global budget the
suppression history stays uneven instead of saturating: R's CV is 0.12–0.71 (rising with κ), against
0.09–0.15 for the local refractory and 0.04 for the control. The render shows it plainly. The local R is a
flat sheet at the cap; the budgeted R is a field of connected, curving bands.

| arm | R: ξ_u | R: ξ by depth 0→3 | corr(R, n) | corr(R, M) | events: ξ_u |
|---|---|---|---|---|---|
| white noise | 0.627 | 0.63 → 0.61 | | | |
| control | 0.679 | 0.68 → 0.60 | 0.14 | 0.13 | 0.89 |
| local, d1 / d3 | 0.79 / 0.83 | 0.79 → 0.53 | 0.31 / 0.53 | 0.27 / 0.40 | 0.86 / 0.80 |
| budget κ 0.25 / 0.5 / 1.0, d1 | 0.81 / 0.80 / 0.82 | 0.81 → 0.60 | 0.94 / 0.91 / 0.89 | 0.68 | 0.96 / 0.99 / 1.07 |

- **The budgeted history is a faithful record.** R tracks the event count (corr 0.89–0.94) and couples to
  the memory field (0.68, against 0.13 in the control). Under the local refractory the record saturates
  and the information is lost.
- **Firing becomes more coherent.** The event field's correlation length rises under the budget
  (0.96–1.07 against 0.89 control) and falls under the local refractory (0.80–0.86). Holding the cascade
  globally makes where the field fires more spatially organised; leaving it local makes it less so.
- **R's structure lives over about two coarse-graining levels and is gone by the third.** ξ sits well
  above noise at depths 0–2 (0.81 → 0.73) and returns to the noise level at depth 3 (0.60). That is the
  bounded, convergent shape MED expects, seen in the history field. A lead from three seeds, not a
  measurement of depth.
- **Not yet a web by exp_31's connectivity.** The densest 20% of R connect at 0.03–0.06, about 3–4× white
  noise (0.013) but far from percolating. (The control's and local arms' connectivity of ~1.0 is an
  instrument artifact: a field tied at its cap ranks ties by index, which makes a contiguous block. It is
  not structure.)

**2. The memory field M does not move.** corr(M_arm, M_control) is 0.998 at tick 100 and 0.94–0.98 at
3000, and void, CV, ξ_u and connectivity of M all sit where the control's do. The budget organises the
*activity and history* layer, not the mass layer.

**3. One small trend in M, independent of the budget:** M's correlation with its own confluence image
rises with damping (control 0.59 → 0.70 at d3 local → 0.74 at κ = 1, d3). Suppressing firing makes the
two sheets of the Möbius band more alike. It follows damping in both local and budgeted arms, so it is the
gate, not the budget. A lead for the "between the planes" question.

## Reading

The refractory acts on the actualization gate, so it shapes where and when the field fires, and with a
global budget that activity becomes coherent and remembered. But M is written by the Memory operator from
E−I disequilibrium, not from actualization events, and its shape is laid down by tick ~100. Gating firing
reaches M only weakly (R and M correlate at 0.68, but M's shape barely moves). **The global ledger works
where it is applied.** To shape the memory field, the budget has to sit on the channel that writes and
erases M.

## Where this points

- **The same global budget applied to M's own write and erase channels** (Memory's generation and
  deactualization). That is where erasure already produced streak geometry (imperfections item 3), so the
  two leads meet there.
- **R as the web candidate in its own right.** It is a history field with bounded-depth structure that
  couples to M. Map its connectivity at larger grids and longer runs.
- **The confluence trend:** what the gate does to the relation between the sheets.

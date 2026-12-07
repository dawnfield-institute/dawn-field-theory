# exp_06: where pruning by productivity leads with more room and more time (exploration)

**Mode**: explore. A map, no thresholds.

## Preamble: corpus first (STANDARDS §2.0)

**What exists.** exp_05 (`2026-12-03_exp05_pruning_by_productivity.md`): reality-engine `PruningOperator`
cleared M's noise at 128×32 over 3000 ticks. ξ_u went from 0.607 to 0.78–0.81, voids opened, density CV rose
to 2.4–3.6, and depth was bounded (ξ peaks at coarse depth 1). The result was clusters with voids, not a web:
spine connectivity was 2–2.5× noise. Rate 250 over-pruned. Present-state erasure (deactualization 2.5) left
less structure at a comparable but unmatched erased mass. Milestone R's v4 web needed n = 4000 and
box-to-range ≥ 3 before connectivity resolved (exp_30/31), so grid size matters for whether filaments can form.

**The gap.** (1) The sweet spot between rates 2.5 and 25. (2) Whether the clusters connect given room
(256×64, 4× the cells) and time (6000 ticks, sampled every 1500). (3) A matched-erasure comparison:
present-state erasure at deactualization 5 and 10 to bracket the erased mass of prune 2.5.

**Local or global.** Productivity is local; the judgement against the field mean is global.

**Looked at.** M's ξ, void, CV, and connectivity at fixed occupancy (q 0.05, 0.20) over time, against white
noise at each grid size; ΣM; renders of M at the end.

## What the engine showed

**Results**: `results/exp_06_pruning_map_20261207_093926.json` (+ `.png`; sha256 `14bafa68…`), engine `67baa47`
(main). Follow-up `results/exp_06b_mesoscale_20261207_094516.json` (+ `.png`; sha256 `a82eaef3…`), engine
`409fc8c` (adds `pruning_horizon`). Medians over seeds.

### exp_06: room, time, and matched erasure

| 256×64, t = 6000 | ΣM | ξ_u | void | CV | conn q05 (white 0.005) |
|---|---|---|---|---|---|
| control | 20 649 | 0.607 | 0.415 | 1.08 | 0.005 |
| prune 2.5 | 7 908 | 0.797 | 0.796 | 2.44 | 0.006 |
| prune 5 | 5 832 | 0.815 | 0.795 | 2.82 | 0.009 |
| prune 10 | 4 765 | 0.832 | 0.798 | 3.13 | 0.009 |
| prune 25 | 3 804 | 0.814 | 0.819 | 3.57 | 0.012 |

1. **The geometry is a steady state.** The cell-scale structure is the same at both grid sizes (ξ 0.77–0.83),
   reached by t ≈ 1500 and held to 6000. It is intrinsic to pruning, not a transient and not set by the box.
2. **At the cell scale the clusters do not connect** with more room or time (spine connectivity 1–2.4× noise).
3. **Matched erasure.** Present-state erasure saturates: deactualization 5 and 10 reach only ΣM 2416 and 2184 (at
   128×32), because it cannot touch memory where γ ≥ 1/φ. At the closest match (deact 10, ΣM 2184, against prune
   2.5, ΣM 1989), pruning gives more structure: ξ 0.773 against 0.711. **What is erased matters, not how much.**
4. **Sedimentation continues in the control**: its void fraction rose from 0.349 (t = 3000) to 0.415 (t = 6000).

### exp_06b: the meso-scale, which the cell metrics could not see

The 256×64 render at rate 2.5 shows clusters grouping into regions with voids ~10–20 cells across.

| 256×64, t = 3000 | ΣM | variance at k ≤ 0.03 | 0.03–0.08 | 8×8: ξ | 8×8: CV | 8×8: conn q20 |
|---|---|---|---|---|---|---|
| white noise | | 0.002 | 0.017 | 0.631 | 0.09 | 0.124 |
| control | 21 099 | 0.002 | 0.019 | 0.568 | 0.13 | 0.088 |
| prune 0.5 | 14 728 | 0.006 | 0.040 | 0.582 | 0.25 | 0.157 |
| prune 1 | 11 345 | 0.010 | 0.054 | 0.611 | 0.36 | 0.127 |
| **prune 2.5** | 7 737 | **0.015** | **0.074** | 0.665 | 0.57 | 0.167 |
| prune 5 | 5 712 | 0.013 | 0.067 | 0.608 | 0.65 | 0.118 |
| prune 10 | 4 672 | 0.010 | 0.065 | 0.639 | 0.70 | 0.098 |
| prune 2.5, horizon 3 | 2 361 | 0.019 | 0.097 | 0.676 | 0.82 | 0.235 |
| prune 10, horizon 3 | 918 | 0.011 | 0.070 | 0.742 | 0.75 | 0.127 |

5. **Pruning moves the memory field's variance to large scales.** The control's spectrum is white. Under pruning
   the variance at scales above ~12 cells (k ≤ 0.08) rises 4–8×. **The meso-scale peaks at rate 2.5**, while the
   cell-scale ξ peaks at rate 10: the two scales want different rates. At 2.5 the 8×8 field is correlated above
   noise (0.665 against 0.631) with real block contrast (CV 0.57 against 0.09). The render shows bright and dark
   regions tens of cells across.
6. **Horizon 3 concentrates memory into a few hotspots.** It has the strongest large-scale numbers (variance 0.019
   / 0.097; coarse connectivity 0.235, about 2× noise), but the render shows why. It prunes far more (ΣM 2361
   against 7737), and what survives is a handful of bright nodes. **Suspect the implementation first:**
   path counts grow like 8^k, so horizon-3 productivity is heavy-tailed, the field mean is dominated by a few
   cells, and almost every cell falls below it and is pruned. The concentration may be the mean-relative
   criterion meeting a heavy-tailed score, not the physics. Rank- or log-scaled productivity would separate the
   two. If the concentration survives that, it is H8's small set of foundational nodes, appearing without being
   built in.

## Reading

Pruning by productivity gives the memory field a stable structure on two scales: small clusters at the cell
scale, and regions tens of cells across at the meso-scale, with the meso-scale best at a gentler rate (2.5) than
the cell scale. It does not yet connect clusters into filaments. Reaching further into the future (horizon 3)
pushes structure to larger scales and concentrates it into nodes, but the current score may be exaggerating that.

## Where this points

- **Productivity on a fair scale**: rank- or log-transformed descendant counts at horizons 1–5, so a longer
  horizon changes *who* is productive without just changing how heavy the tail is.
- **Two scales, two rates.** The meso-scale peaks at a gentler rate than the cell scale. A pruning rate that varies
  with scale, or two pruning channels, is the natural next question.
- **Filaments**: clusters do not connect by local productivity alone. What links productive regions across
  distance? Candidates already in the engine are gravity (long-range) and the confluence relation.

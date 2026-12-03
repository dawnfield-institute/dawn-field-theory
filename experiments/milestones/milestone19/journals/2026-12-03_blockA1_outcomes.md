# Block A1 outcomes: matched present, different past (T1–T3)

**Registration**: `journals/2026-12-02_blockA_registration.md`, sealed at `9755fd58`.
**Result**: `results/exp_01_matched_present_20261203_104415.json`
(sha256 `55e177e10c71c59f6b0160b2ae7108c85b86087165f557bbddb1df4782797840`); engine `ed60c1a5`,
dft `9755fd58`, torch 2.13.0. 128×32, histories 1–5 settled at T = 2000, all 20 ordered pairs,
10 paired noise seeds each, horizon K = 4000. Run as registered; no deviations.

**A1 score: 2/3.** The registered failure condition (on T1) was not met.

| test | statistic at K | median | 95% CI | bar | |
|---|---|---|---|---|---|
| T1 | imp_diseq_past / floor_diseq | **20.9** | [20.4, 21.8] | ≥ 2, CI lo > 1 | PASS |
| T2 | imp_diseq_past / imp_diseq_present | **0.883** | [0.871, 0.901] | > 1, CI lo > 1 | FAIL |
| T3 | imp_M_past(K) / imp_M_past(0) | **0.941** | [0.937, 0.944] | ≥ 0.5 | PASS |

## T1: memory the engine wrote is a boundary condition on its visible future. PASS

Swapping in another history's memory shape, with the same amount of memory and an identical
present, changes the future E−I field by about 0.81 relative RMS. That is about 21× the seed-noise
floor. A swap of the whole state between histories measured about 0.95 in calibration (§0), so the
past alone moves the visible future roughly 85% of the way to "a different engine".

## T3: the foreign memory is kept. PASS

After 4000 ticks the swapped-in M is still 94% as far from the native one as it was at the swap.
The engine does not rewrite memory from its present; it carries the foreign past forward. This
is the frozen shape (imperfections journal, item 2), confirmed under perturbation.

## T2: the present edges out the past. FAIL, and a bearing

At K the present-swap moves the future slightly more than the past-swap (ratio 0.88). The
trajectory says more than the endpoint does (medians over 200 runs):

| t | past impact | present impact | past / present | M kept |
|---|---|---|---|---|
| 200 | 0.784 | 0.810 | 0.968 | 0.963 |
| 600 | 0.830 | 0.827 | 0.996 | 0.950 |
| 1400 | 0.819 | 0.871 | 0.934 | 0.943 |
| 2600 | 0.812 | 0.893 | 0.900 | 0.941 |
| 4000 | 0.806 | 0.906 | 0.883 | 0.941 |

Three things this shows, each an imperfection to follow rather than a defect:

1. **The past imprints within 200 ticks and then holds flat** (0.78 → 0.83 → 0.81). The E−I field
   is slaved to the retained M almost immediately, and the imprint does not decay over 4000 ticks.
2. **The present's influence grows.** It is not a transient that fades into the memory. A present
   swap keeps A's M but injects B's E−I, and that injection keeps writing (Memory writes from E−I
   disequilibrium), so the future diverges further.
3. **Both sit near the ceiling.** Against a full-history swap at about 0.95, neither arm has room to
   separate much. T2 compares two near-saturated perturbations, so its ratio is compressed toward 1
   by construction. The test was well posed, but the substrate puts both arms at the edge of the
   instrument's range.

T2's failure reads as: **in this engine the past and the present are of the same order. The past
sets a fixed imprint, and the present adds a growing one.** That is neither the pure thread model
(past dominates) nor the Markov reading (present dominates; the past would fade, and it does not).

**Next move this names (exploration, not a new bar):** a dose-response map. Blend the swapped
component at fraction f ∈ {0.05, 0.1, 0.2, 0.5, 1} for each arm, and map impact against f below
saturation. That separates *strength per unit change* from *ceiling*, which is what T2 was reaching
for. Also: an M-swap in which the 1/φ deactualization gate is off, to see whether the flat imprint
is the gate holding the skeleton (imperfections item 3).

## What this does to M19

The thread model's first claim, that retained structure is a boundary condition on later collapse,
is **confirmed** in reality-engine v3 by a wide margin, and the retained structure persists under
perturbation. The stronger claim, that the past outweighs the present, is **not** supported. The
engine treats them as comparable, with different time profiles. Combined with A2: the engine
remembers, does not retrace, and holds its memory's shape; what sets the size of those effects is
still open, and the skeleton (item 3) is the leading lead.

## Reading (Peter Groom, same day)

The T2 failure is a strength, and it fits the theory. T2 tested a sharper claim than the founding
document makes. The document says retained structure is a *boundary condition* on later collapse,
not that it replaces collapse. The engine shows the past as a fixed boundary (flat imprint) and the
present as the thread still writing (growing influence, because each collapse leaves a residue that
becomes the next past). Both are needed, which is why they are of the same order. It is the SEC-local /
PAC-ledger split seen in one experiment.

**Prediction this reading makes (exploration):** the present-swap arm's M should drift steadily from
the own arm's M, while the past-swap arm's M stays frozen. That would make the growing present
influence the sedimentation of imperfections item 1, seen through A1. The A1 result does not record
M for the present arm, so this needs a short rerun on a few pairs.

# The imperfections Block A turned up, read as findings

**Date**: 2026-12-03
**Frame**: the Imperfection Engine (`theory/corrections.md`, MISSION.md): imperfection is fuel,
collapse events are logged and encouraged, and an anomaly is a mechanism not yet understood.
Everything below surfaced while building and calibrating Block A. In each case the first instinct
was to treat it as an obstacle to the measurement. Each is also a result about structural memory.

## 1. Sedimentation: order rises under every schedule

The memory field's order (1 − H(M)/log₂ cells) climbs steadily over time, whatever the noise
schedule does. In A2 its contribution to the loop area is about 2.6× the hysteresis. A2 had to
cancel it in order to measure hysteresis. **It is the thread model's central claim, seen directly:
the engine lays down structure continuously, and the structure accumulates.**

*Open:* its rate, its dependence on noise (does disorder injected faster sediment faster?), whether
it saturates (a capacity bound, the MED question in the founding document §13), and whether it
has a functional form (linear, logarithmic, φ-spaced steps at PhiCascade's shelves).

## 2. Frozen shape: early structure becomes a near-permanent boundary

The mean-removed M on a settled 128×32 engine correlates with itself at 0.96 after 2000 ticks, 0.93
after 4000, and 0.85 after 12 000. The pattern laid down early barely changes. That is "memory, history and
shape are one quantity" in the most literal form available: the shape *is* the record, and it
persists. A1 (running) asks whether that frozen shape steers the visible future.

## 3. The inverted dial: draining memory faster makes its shape hold better

At deactualization 2.5, the "fast forgetting" setting, ΣM halves, yet shape persistence *rises*
(0.97 / 0.97 / 0.96 at 2000 / 4000 / 12 000, against 0.96 / 0.93 / 0.85 at the default). Amount
and shape come apart: the engine drains the quantity while protecting the pattern. **Mechanism
unknown.** The memory operator's 1/φ gate erases only where γ_local < 1/φ, so draining harder may
clear the weak, mobile structure and leave the strong skeleton. That would be erasure as selection
(founding document §16) operating inside one field. To test it, render M at both settings and
check whether what survives is the high-γ skeleton.

**First look (same day, seed 1, 128×32, 2000 ticks; exploratory, one seed).** ΣM is 5167 at the
default against 2558 at 2.5, and corr(M_default, M_fast) = 0.66. Draining is selective. Cells in
the top 10% of default M keep 78% of their memory (and the top 1% keep 78%), while the median cell
keeps 48%. Rendered, fast deactualization leaves a sparse set of bright, near-cap cells and erases
the dim background. **The map of what was kept is spatially organised: connected diagonal streaks and
bands, where default M looks close to noise.** If that survives more seeds and a calibrated metric
(`structure.web_metrics`, ξ against the white-noise floor), then erasure is what reveals geometry
in this engine. That bears directly on M16 (the engine clumps but does not web). One seed, so it
is not a claim yet.

## 4. Hysteresis that does not track persistence

A2 T4 passed (the loop is open, about 355× noise, the same sign in every run), but T5 failed: loop size
is the same at both retention settings. Paired with item 3, this suggests the loop is set by the
skeleton and not by the total memory, which would explain why draining M does not shrink it. To
test it, run the channel ablation named in the A2 outcome, plus a skeleton-only swap in the style
of A1.

## 5. The twin harness carried RNG skew (correction-registry entry)

Thermal noise drew from the global torch RNG, so `durability()`'s lockstep twins differed before
any perturbation (max|ΔE| ≈ 0.043 after 50 ticks at 64×16). This is fixed in reality-engine
`ed60c1a`. Earlier POC durability results measured with noise on carry this skew. They are to be
re-read against their recorded `pre_impulse_gap`. This belongs in `theory/corrections.md` when the
M19 branch lands.

## 6. Nothing in the engine prunes a genealogy for failing to project forward (added same day, Peter)

The founding document §16.1: *an effect that is retained becomes a future cause, and its lineage
continues; an effect that is erased does not, and its lineage ends. Erasure prunes. Retention
propagates.* Peter's sharpening: **a genealogy that does not pass through a phase transition and inject
into the future is pruned.** The programme parked this in Block F, as a graph-model question. It is
operating, or failing to operate, in Block A's engine now.

reality-engine's only erasure (`memory.py`) is `deactualization = η · M · max(γ_attractor − γ_local, 0) /
γ_attractor`. That is a present-state rule. It erases memory where local disequilibrium has resolved,
whether or not that memory ever became a cause of a later collapse or reinjection. Residue that never
projects forward is kept. That fits every M-field result so far: M sits at or below the white-noise
correlation floor (accumulated unpruned residue), its shape freezes early (nothing is removed, so
nothing changes), order sediments without geometry, and M ignores the refractory. The one place geometry
appeared is the inverted dial: harder erasure, the nearest thing the engine has to pruning, left a
skeleton and streaks. **The noise may be unpruned genealogy.** To test it, give the engine a pruning rule
keyed to future projection, with the erased memory returned to the ledger (reinjection), and look at M.

## What changes in the programme

Blocks B, C and D run as **exploration**: renders, panels and sweeps, led by items 1–4, with no new
sealed bars unless a result earns one. Block B (obfuscation layers) starts from the skeleton
question in item 3; Block D (the invariant core) starts from the sedimentation curve in item 1.

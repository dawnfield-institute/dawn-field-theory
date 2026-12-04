# Block A registration — A1 (matched present, different past), A2 (hysteresis), A3 addendum (M16 exp_01 damping range)

**Registered**: 2026-12-02 (SEALED by the commit carrying this file)
**Protocol**: STANDARDS §2.7. Outcomes are committed separately and cite this commit. Thresholds
are module constants in the scripts, byte-equal to §4 here.
**Engine**: reality-engine `feat/structural-memory-instruments` @ `ed60c1a` (canonical 16-operator pipeline).
**Mode**: predict (A1, A2); A3 is M16's registered experiment plus the one parameter its
registration left open.

---

## §0 Disclosure: what was measured before sealing

Calibration only (STANDARDS §2.7.10). Null arms only; no swap or up/down effect arm was run.

- `results/exp_00_instrument_floors_20261202_231050.json` (128×32, T = 2000, K = 2000, three
  histories, four noise pairs each, 3.2 ms/tick):
  - same-seed clones continue bit-identically (3/3);
  - **noise floor, visible field**: relative RMS(ΔE−I) ≈ 0.014 at 100 ticks after the split,
    saturating near 0.04 by about 800 ticks;
  - **noise floor, memory**: relative RMS(ΔM) ≈ 0.0005 at 100 ticks, 0.003–0.006 by 2000
    ticks. Noise barely reaches M;
  - **swap size**: M from a different history, rescaled to the same total, differs by a
    relative RMS of 0.95.
- `results/exp_00b_sweep_floor_20261202_231542.json` (128×32, two histories × three pairs per
  retention): |null area| between two up-sweeps is ≈ 1e-7 at the default retention and
  ≈ 4e-6 at deactualization 2.5. The floor depends on retention, so T4 takes its floor from
  default-retention runs only. Over one sweep the order parameter moves ≈ 0.005.
- **M's spatial pattern is nearly frozen.** On a settled 128×32 engine (seed 1), the correlation of
  mean-removed M with itself is 0.96 at a lag of 2000 ticks, 0.93 at 4000, and 0.85 at 12 000 (default).
  At deactualization 2.5 it is 0.97, 0.97 and 0.96, so faster deactualization holds shape *better*.
  A 1/e memory time is out of reach, so retention is registered as C_M(4000), the correlation at a
  fixed lag.
- **Drift.** The order parameter rises secularly. In an up-then-down sweep the down branch runs later, so
  drift alone produces a loop area. A2 therefore runs both orders (§3).
- Retention dial: `deactualization_rate` is live (memory.py:134) but weak. At 64×16 and
  1000 ticks, going from 0.0025 to 0.25 lowers ΣM by 9%, and 2.5 halves it. Forgetting
  runs mostly through other channels. **So retention is registered as a measured
  quantity, not as the knob** (see A2).

## §1 A1: matched present, different past

**Question.** Given two engines whose present (E, I, T, P, and all operator state) is identical
but whose memory field M was written by a different history, does the future remember which past
it had? And does it remember the past more than it remembers the present?

**Design.**
- Histories: seeds 1–5, canonical pipeline, 128×32, `big_bang`, T = 2000 ticks.
- For each ordered pair (A, B), A ≠ B, there are three variants, all cloned from A at tick T:
  - **own**: A unchanged;
  - **past-swap**: M := M_B · (ΣM_A / ΣM_B). The amount of memory and the PAC ledger are
    unchanged; only its shape, its history, differs;
  - **present-swap** (control): (E, I) := B's, with E+I and E−I each shifted by a uniform
    offset so that Σ(E+I) and Σ(E−I) match A's. The present differs; the past (M) is A's.
- Each variant is run K = 4000 ticks under 10 noise seeds. For each seed, all three variants share
  that seed (a paired design), so their differences are the swap and nothing else.
- The noise floor is re-measured in the same script, as own-vs-own under different seeds.
  Remembered numbers from §0 are never used as the floor.

**Observables** (relative RMS against own, at t ticks after the split):
- `imp_diseq_past(t)` = RMS((E−I)_past-swap − (E−I)_own) / RMS((E−I)_own)
- `imp_diseq_present(t)`: the same for present-swap
- `imp_M_past(t)` = RMS(M_past-swap − M_own) / RMS(M_own)
- `floor_diseq(t)`, `floor_M(t)`: own vs own under different seeds

## §2 A1 tests

Statistics: medians over the 20 ordered pairs × 10 seeds; 95% bootstrap CIs, 10 000 resamples,
resampling pairs.

- **T1: the past is a boundary condition on the visible future.** At t = K,
  median `imp_diseq_past / floor_diseq` ≥ 2, with CI lower bound > 1.
- **T2: the past outlasts the present.** At t = K,
  median `imp_diseq_past / imp_diseq_present` > 1, with CI lower bound > 1.
  The thread model says the future is set by who had which past; a Markov-in-the-present
  reading says the present dominates.
- **T3: retained memory is not overwritten.** At t = K,
  median `imp_M_past(K) / imp_M_past(0)` ≥ 0.5. The engine does not pull a foreign memory
  back toward the one its present would have written.

Score: A1 contributes 3 tests (T1–T3).

**Kill sentence.** *If T1 fails, memory the engine wrote is not a boundary condition on its
visible future at the tested scale. The next move is to locate where M's influence is lost
(which coupling, RBF, gravity or fusion, carries it, by ablation), not to strengthen any coupling.*

T2 or T3 failing alone is a bearing, not a kill. T2 failing means the present dominates the
past in this substrate. T3 failing means the engine re-writes memory from the present, so memory
is a function of the present at long times.

## §3 A2: hysteresis

**Design.**
- Control: `noise_scale`, ramped up through {0, 0.005, 0.01, 0.02, 0.04, 0.08} and back down, on one
  engine, 200 ticks per value.
- Order parameter: 1 − H(M)/log₂(cells), with `structure.shannon_entropy`.
- Engines: seeds 1–5 settled T = 2000, at `deactualization_rate` ∈ {0.025 (default), 2.5}, with
  3 noise seeds each.
- Retention is measured, not set: C_M(4000), the correlation of mean-removed M with itself
  4000 ticks later, measured on a clone of each settled engine before its sweep.
- **Both sweep orders, paired.** A_UD is the loop area (up branch − down branch, ascending
  control) for up-then-down, and A_DU is the same for down-then-up, from clones sharing a noise
  seed. Drift reverses sign between the orders and hysteresis does not, so
  **H = (A_UD + A_DU)/2** is the hysteresis and (A_UD − A_DU)/2 the drift, reported but untested.
- Floor: `null_area`, the area between two up-sweeps of clones under different seeds
  (exp_00b's design), re-measured in the same script, **default-retention runs only**.

**Tests.**
- **T4: the loop is open.** At default retention, median |H| ≥ 3 × the 95th percentile of
  default-retention |null_area|, and the sign of H agrees in at least 80% of runs.
- **T5: the loop tracks memory.** Across all runs, Spearman ρ(C_M(4000), |H|) > 0, with CI lower
  bound > 0. This registers a relation against measured retention, not a coordinate.

Score: A2 contributes 2 tests (T4–T5).

**Kill sentence.** *If T4 fails, the engine retraces under a noise ramp. Structural memory, if
present, does not show as hysteresis in this control, and the next move is a control that acts on
the collapse channel directly (the actualization threshold) rather than on noise.*

## §4 Constants (byte-equal in the scripts)

```
A1_T = 2000; A1_K = 4000; A1_HIST = [1, 2, 3, 4, 5]; A1_NOISE_SEEDS = 10
A1_T1_RATIO = 2.0; A1_T3_RETAIN = 0.5; BOOT = 10000; CI = 0.95
A2_VALUES = [0.0, 0.005, 0.01, 0.02, 0.04, 0.08]; A2_SETTLE = 200
A2_DEACT = [0.025, 2.5]; A2_T4_MULT = 3.0; A2_T4_SIGN = 0.8
GRID = (128, 32); PIPELINE = canonical-16; DTYPE = float64; DEVICE = cpu
```

## §5 A3 addendum: the damping range for M16 exp_01

M16's exp_01 registration (`milestone16/journals/2026-08-14_exp01_prereg_v2.md`, b5406e3b) fixes
T1–T4, the kill sentence and the operator's shape. Its kill sentence fires "across the registered
parameter range", but it never registers that range. That range is registered here, before the operator exists:

- `refractory_damping` ∈ {0.1, 0.3, 1.0, 3.0} × `actualization_threshold` (0.05). This spans a drive
  suppression well below the MAR gate to one well above it, log-spaced.
- `R` is initialised to 1.0, multiplied by **Ξ_analytic** (fracton `XI_ANALYTIC`, 1.05843) per
  actualization event, capped at 2.0, and subtracted as `R · damping` from the drive. This is
  exactly as registered. A uniform baseline suppression at R = 1 is part of the registered shape
  and is reported, not corrected.
- Five seeds per damping value plus the control (refractory disabled), 128×32, 3000 ticks.
- The kill sentence fires only if T2 fails at all four damping values.

All of M16's other terms stand unchanged. The outcome is recorded under M16 and cited by M19.

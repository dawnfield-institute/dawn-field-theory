# exp_03: the present sediments into memory (exploration)

**Mode**: explore (no scored bar). **Script**: `scripts/exp_03_present_sediments.py` (A1's
machinery, unchanged). **Result**: `results/exp_03_present_sediments_20261203_112449.json`
(sha256 `db2eed077097aa72ba72b149bc8b81765147fb5b7298dfa4459ddad491af72da`). 128×32, A1's bases (T = 2000),
pairs 1→2, 2→3, 3→4, 4→5, 3 paired noise seeds each (12 runs), K = 4000. Engine `fb36f94`
(canonical pipeline; the refractory operator is not in it).

**Why**: Peter's reading of A1 T2 (`2026-12-03_blockA1_outcomes.md`): the present's growing
influence is the present turning into memory. Stated in the script before running: the
present-swap arm's M drifts steadily from the own arm's, while the past-swap arm's stays flat.

## What happened (medians over 12 runs)

| t | M distance, past arm | M distance, present arm | present-arm drift toward B's M (corr) | E−I distance, present arm |
|---|---|---|---|---|
| 400 | 0.906 | 0.171 | 0.420 | 0.811 |
| 1200 | 0.895 | 0.286 | 0.453 | 0.868 |
| 2000 | 0.893 | 0.343 | 0.481 | 0.891 |
| 2800 | 0.892 | 0.382 | 0.502 | 0.903 |
| 4000 | 0.894 | 0.427 | 0.520 | 0.911 |

(M distance = rms(M_arm − M_own) / rms(M_own).)

1. **The reading holds.** A swapped present writes itself into memory. The present arm's M starts
   close to the own arm's (it began with A's M, identical) and moves away steadily: 0.17 → 0.43 over
   4000 ticks, still rising. The past arm's M distance stays flat at 0.89–0.91, which is A1 T3
   seen again.
2. **It writes the donor's memory.** The present arm's M moves toward *B's* memory, the history that
   donated the present: the correlation of its displacement with (M_B − M_own) rises from 0.42 to
   0.52. The present carries enough of its own history's pattern that, given time, it rebuilds that
   history's memory in a foreign engine.
3. **The rate decelerates but has not saturated** by 4000 ticks (increments per 400 ticks: 0.071,
   0.044, 0.032, …, 0.014). Early growth is close to √t; it then slows. Not fitted; 12 runs.

## What it means

The thread model's two parts are both visible in one experiment. Retained structure acts as a
boundary condition that does not move (the past arm). The present is the thread: it keeps
collapsing, and each collapse leaves residue that becomes memory (the present arm). A1's growing
"present influence" is this sedimentation seen through E−I. It is the same phenomenon as imperfections
item 1, now caught in a controlled swap instead of as drift in a sweep.

## Open, for later exploration

- The long-time limit: does the present arm's M converge to B's (the present fully rewrites the past),
  or to a hybrid? Run to 12 000+ ticks.
- The rate's functional form, and whether the 1/φ deactualization gate sets it (gate-off arm).
- Whether the rewrite starts at the skeleton or the background (imperfections item 3): render
  M_present − M_own at several t.

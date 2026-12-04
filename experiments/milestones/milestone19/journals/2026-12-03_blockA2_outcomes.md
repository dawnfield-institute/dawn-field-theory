# Block A2 outcomes: hysteresis (T4, T5)

**Registration**: `journals/2026-12-02_blockA_registration.md`, sealed at `9755fd58`.
**Result**: `results/exp_02_hysteresis_20261203_084721.json`
(sha256 `7a0dfb73bebaa118d197017335f403cc86e06e657a78004a07dcaf0e3c6165ad`); engine `ed60c1a5`,
dft `9755fd58`. Run as registered; no deviations.

**A2 score: 1/2.**

## T4: the loop is open. PASS

| | value |
|---|---|
| median \|H\| (default retention, 15 runs) | **1.39 × 10⁻⁴** |
| null floor (p95 of default-retention \|null_area\|) | 3.92 × 10⁻⁷ |
| ratio | ≈ 355× (bar: 3×) |
| sign agreement of H | 15/15 = 1.00 (bar: 0.80) |

H is positive in every run at both retentions. Across a noise ramp of 0 → 0.08 the order
parameter moves about 0.005, so the loop fills roughly a third of its bounding box. **The engine
does not retrace.** Taking it up and back down the same noise schedule leaves its memory field
measurably more ordered on the way down than on the way up, in the same direction in every run.

**The drift correction was load-bearing, and the drift is itself a result.** The secular drift term,
(A_UD − A_DU)/2, has a median of −3.7 × 10⁻⁴ at the default retention: about 2.6× |H|, and of
opposite sign. A single up-then-down sweep (A_UD = H + drift) would have reported a loop of the
wrong orientation, about 1.7× too large. Separating the two was necessary for T4. But the drift is
not noise: the memory field's order rises steadily under every schedule. That is the engine
sedimenting structure tick by tick, which is the thread model's core claim seen directly, and it
is larger than the hysteresis. It is taken up as a phenomenon in its own right (see
`2026-12-03_imperfections_as_findings.md`).

## T5: the loop tracks measured retention. FAIL

Spearman ρ(C_M(4000), |H|) = 0.29, 95% CI [−0.14, 0.61]; the bar was a CI lower bound > 0.

| retention setting | C_M(4000) | median H |
|---|---|---|
| deactualization 0.025 | 0.927–0.933 | 1.39 × 10⁻⁴ |
| deactualization 2.5 | 0.964–0.970 | 1.43 × 10⁻⁴ |

**This is a bearing.** The engine's memory is nearly frozen at every setting it
supports (§0 of the registration), so the retention range available to the dial is narrow (C_M
0.93–0.97). Over that range H does not move. Two readings, not yet separated:

1. **The hysteresis does not live in M's shape-persistence.** It is carried by another channel
   that the M-autocorrelation does not measure. Candidates are operator-internal history
   (PhiCascade, Adaptive's damping), the P buffer, and the temperature blend.
2. **The range is too narrow to resolve a relation.** The engine offers no setting where memory
   is genuinely short.

**Next move this names:** an ablation that removes one history channel at a time (PhiCascade's
two-step rates, Adaptive, the P buffer) and measures H. That discriminates between the two readings
directly, without needing a retention dial the engine does not have. Registered before it runs.

## What this does to M19

The thread model's hysteresis prediction (founding document P2) is **confirmed** in the engine
as it stands: the engine does not retrace, by a large margin over noise, consistently in sign.
The claim that the size of the loop is set by how long memory persists is **not** supported over
the range this engine allows. The registered failure condition (on T4) was not met.

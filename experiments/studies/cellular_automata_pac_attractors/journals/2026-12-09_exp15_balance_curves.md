# exp_15: the balance as a curve over observers, 88 elementary CA (map)

**Mode**: explore, a map. No target value, no thresholds. Calculation: `fracton.balance` 2.1.0 (fracton 2.3.0, #5:
the observer's context is a space-time stencil).

## Why

exp_14 read v2 at one point per rule and found that no scope places Class IV at a boundary, although damage spreading
shows the boundary is real. Peter (2026-12-07): complexity is "not a dial", it is chaos with structure encoded in it.
A single b cannot show that by construction. This reads P as the observer grows:
- **depth:** own history k = 1..10;
- **space:** one-sided and split one-step stencils;
- **frame:** own history in frames moving at v = −2..2.

Corpus check first: the study's `core/invariant_metrics.py::compute_excess_entropy` is a correlation proxy divided
by an "empirical normalization" of 5. Nothing in the corpus measured the conditional-entropy curve.

## Design

Same simulation as exp_14 (width 1000, 1200 steps, first 200 discarded, 3 seeds); all 88 inequivalent rules.
- **Determinism check:** passed. The depth-1 reading reproduces exp_14's b0 exactly for every rule and seed.
- **Degeneracy check:** passed. The stencil {−1, 0, +1} gives max |P| = 2.2e-16.
- **Descriptives per curve:**
  - drop = P(1) − P(10);
  - E = Σ_k (P(k) − P(10)), the weight-free excess-entropy reading over this depth range;
  - half depth, reported only where the drop exceeds 0.01 bits (a declared estimation guard).
- **Finite-size control:** the depth curve again at width 4000 (seed 1).

**Results:** `results/exp_15_balance_curves_20261209_100009.json` (sha256 `2ea8447e…`). The earlier run
`…_095813.json` is the same computation without the width control and with a looser half-depth guard. It is kept
(append-only), and its width-1000 numbers are identical.

## Finite size first

A ring of width W holds far fewer independent bits than its W × T samples suggest. Under a pure shift it holds only
about W, so deep contexts repeat and P falls for that reason alone.
- **The shift rules' deep drops are the lattice:**

  | rule | P(10), width 1000 | P(10), width 4000 |
  |---|---|---|
  | 170 | 0.38 | 0.78 |
  | 15 | 0.57 | 0.90 |
  | 154 | 0.80 | 0.95 |

  Their large E values are therefore not readings of the rule.
- **The curves below survive the control:**

  | rule | P(10), width 1000 | P(10), width 4000 |
  |---|---|---|
  | 110 | 0.150 | 0.132 |
  | 41 | 0.394 | 0.397 |
  | 54 | 0.243 | 0.268 |
  | 25 | 0.107 | 0.084 |
  | 73 | 0.149 | 0.130 |

Any later depth reading on a finite lattice needs this control.

## What the map shows

P(k) along each rule's own column, medians over seeds:

| rule | class (exp_13) | damage | P(1) | P(2) | P(3) | P(4) | P(6) | P(10) | best frame, depth 4 |
|---|---|---|---|---|---|---|---|---|---|
| 30 | 3 | 0.19 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.74 (v = −1) |
| 22 | 3 | 0.21 | 0.92 | 0.87 | 0.83 | 0.82 | 0.80 | 0.77 | rest |
| 18 | 3 | 0.16 | 0.69 | 0.66 | 0.60 | 0.59 | 0.56 | 0.53 | rest |
| 110 | 4 | 0.08 | 0.97 | 0.95 | 0.78 | 0.53 | 0.23 | 0.15 | rest |
| 41 | 4 | 0.10 | 0.86 | 0.83 | 0.80 | 0.78 | 0.67 | 0.39 | 0.42 (v = −1) |
| 54 | 4 | 0.12 | 0.85 | 0.76 | 0.44 | 0.31 | 0.27 | 0.24 | rest |
| 106 | 4 | 0.12 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.62 (v = +1) |
| 25 | 2 | 0.007 | 0.88 | 0.82 | 0.24 | 0.24 | 0.13 | 0.11 | rest |
| 73 | 2 | 0.003 | 0.92 | 0.64 | 0.34 | 0.24 | 0.20 | 0.15 | rest |
| 9 | 2 | 0.020 | 0.90 | 0.80 | 0.64 | 0.27 | 0.23 | 0.22 | 0.00 (v = −1) |
| 62 | 2 | 0.001 | 0.78 | 0.28 | 0.005 | 0.003 | 0.003 | 0.002 | rest |

The curves come in recognisable shapes:
- **Nothing to resolve.** Class 1: H = 0, or P = 0 from depth 1.
- **Resolves at once in the right frame.** Most class 2 rules reach P ≈ 0 by depth 2, or at depth 1 in a co-moving
  frame. The median best-frame P at depth 4 is 0.00 across class 2. This includes the shift rules that read b = +1
  in exp_14: a moving observer sees no potential in them (170: P = 0 at v = +1).
- **Never resolves.** The chaotic rules 30, 45, 60, 90, 105, 122, 126 and 150 hold P ≈ 1.00 at every depth, and no
  frame lowers it much (30 and 45: 0.74 and 0.67 at v = −1, depth 4). 18, 22 and 146 resolve a part early and then
  plateau high (0.53–0.77).
- **Resolves slowly, over several steps.** 110, 41 and 54 start near full potential (0.85–0.97) and fall over depths
  3–10 to 0.13–0.40. In 110 and 41 it is still falling at depth 10 (110: 0.53 at depth 4, 0.15 at depth 10; 41:
  0.78 to 0.39). Among rules that survive the finite-size control, 110 and 41 have the largest E (2.9 and 2.7).
- **The slow shape is not Class IV's alone.** Class 2 rules 25, 73, 9 and 62 also start high and fall over depths
  2–4. Three of them (25, 73, 9) are among the class 2 rules with the most damage spreading (0.003–0.020, against
  a class 2 median of 0.001); 62 is not (0.001). But they finish by depth 3–4 and plateau (25: 0.24 from depth 3; 62: ≈ 0 from depth 3), where 110 and 41
  are still descending.
- **106 reads like chaos in the rest frame** (P ≈ 1.00 at every depth) and resolves only in a frame moving at
  v = +1 (0.62 at depth 4). Its class-IV label and its rest-frame curve disagree; its moving-frame curve resembles
  110's start.

Space stencils, for the record: one-sided observers reproduce the direction of each rule's motion (shift rules: P = 0
on the side the pattern comes from, P ≈ 1 on the other), and the split stencil {−1, +1} resolves the additive rules
whose rule ignores the centre (90: P = 0).

## Reading

Read as curves, the rules spread along two axes: how much the observer must see before the next state is resolved,
and in which frame. Order resolves almost at once (in its own frame), chaos does not resolve, and 110, 41 and 54
resolve slowly over many steps of their own history. That last shape is the one closest to "chaos with structure
encoded in it", and it is visible here where a single point was not. But it is shared in a shorter form by a few
class 2 rules, 106 shows it only in a moving frame, and Class IV here is n = 4. This is a map, not a separation:
the depth over which P keeps falling is the candidate coordinate, not a finding.

## Where this points (mapping)

- **Deeper and wider.** Depth beyond 10 needs width well beyond 4000 (finite size) or a different estimator; this is
  where the slow-resolving rules differ from 25 and 73.
- **Frame and depth together.** The best frame per depth, rather than one frame per rule; 106 points this way.
- **Beyond the 88.** Other substrates (2D Life-like rules, the engine at longer lags) to see whether the slow shape
  appears where damage spreading is intermediate.

# exp_20: the balance quantities across the rate × return-form map (map)

**Mode**: explore, a map. Descriptive only. No engine change (reality-engine main `1117015`).

## Preamble: corpus first

exp_19 (`2026-12-07_exp19_rate_map.md`) found three regions of post-shift response across pruning rate × return
form, lined up by memory concentration. Peter (2026-12-07): it is complex because it is recursive and combines
chaos with order, "chaos encoded with structure in order to create something that is actual"; the corpus has a lot on
this. What the corpus says:
- **RBF** (`recursive-balance-field`, reference grade): E ≫ I is dispersive and chaotic, I ≫ E is rigid and
  frozen, E ≈ I is dynamic and alive. The balance is held by recursive feedback through M.
- **Ξ** (`cellular-automata-xi`, reference grade): Wolfram Class IV rules sit at P/A ≈ 1.0571, where structures
  persist and transform.
- **Peter's 2025 bridge** (`archive/era1-symbolic/bridges/recursive_balance_continual_learning_bridge.md`):
  catastrophic forgetting is field destabilisation; stable continual learning holds balance across transitions.
- **M17's criticality reading was retracted** as a measurement artifact, so no critical-point language is used here.

This run reads the balance quantities across exp_19's 13 settings. It re-runs them to tick 2000 with the same seeds:
the engine is deterministic, and the script checks that every field matches exp_19's exactly. Readings are averaged
over ticks 1800–2000, then joined to exp_19's post-shift outcome.

## The balance map

**Results**: `results/exp_20_balance_map_20261207_171655.json` (sha256 `fdf5cb9f…`). Medians over 3 seeds; post-shift
is exp_19's large-scale share against the twin after two new presents.

| rate | form | mean\|I\|/mean\|E\| | ΣI/ΣE | \|B\| | \|E−I\| | collapses/tick | (ΣE+ΣI)/ΣM | top 1% | post-shift |
|---|---|---|---|---|---|---|---|---|---|
| 0 | none | 0.951 | +0.34 | 3.69 | 0.61 | 800 | 3.7 | 0.030 | ×0.88 |
| 0.5 | equal | 0.980 | +0.26 | 2.79 | 0.51 | 600 | 5.1 | 0.044 | ×1.19 |
| 0.5 | potential | 0.972 | +0.22 | 3.08 | 0.57 | 650 | 5.0 | 0.042 | ×1.19 |
| 1 | equal | 0.995 | +0.18 | 2.26 | 0.44 | 462 | 7.2 | 0.064 | ×1.14 |
| 1 | potential | 0.983 | +0.11 | 2.79 | 0.54 | 589 | 6.6 | 0.057 | ×1.09 |
| 2.5 | equal | 1.014 | +0.03 | 1.27 | 0.27 | 218 | 20.2 | 0.167 | ×0.58 |
| 2.5 | potential | 0.997 | −0.13 | 1.96 | 0.45 | 405 | 12.7 | 0.111 | ×1.09 |
| 5 | equal | 1.027 | −0.25 | 1.23 | 0.26 | 195 | 48.6 | 0.209 | ×0.51 |
| 5 | potential | 1.006 | −0.36 | 1.34 | 0.36 | 271 | 25.2 | 0.208 | ×0.72 |
| 10 | equal | 1.034 | −0.50 | 1.32 | 0.29 | 204 | 70.6 | 0.254 | ×0.60 |
| 10 | potential | 1.015 | −0.51 | 1.38 | 0.36 | 277 | 35.5 | 0.290 | ×0.69 |
| 25 | equal | 1.047 | −0.75 | 1.51 | 0.35 | 230 | 107 | 0.314 | ×0.71 |
| 25 | potential | 1.023 | −0.66 | 1.51 | 0.41 | 293 | 46.8 | 0.374 | ×0.68 |

## What it shows

- **The regions sit on either side of I ≈ E.** Every field that gains from new presents has mean|I|/mean|E| below 1
  (0.972–0.997). Every pruned field that loses is above 1 (1.006–1.047). At rate 2.5, where the return form decides,
  the pair straddles 1: potential at 0.997 gains, equal at 1.014 loses. That is RBF's orientation: the losing fields
  lean toward I, the frozen side. The unpruned engine leans furthest toward E (0.951) and loses a little (×0.88).
  The resilient region is just on the E side of balance.
- **The resilient fields are the ones still working their potential.** They have the most live imbalance
  (|B| 2.0–3.1, |E−I| 0.45–0.57 against 1.2–1.5 and 0.26–0.41) and collapse two to three times as often
  (405–650 per tick against 195–293). The losing fields hold far more unactualized potential per unit of memory
  ((ΣE+ΣI)/ΣM 25–107 against 5–13) and actualize less of it. Their memory is small and concentrated, and their
  potential sits unworked. This is close to Peter's "the potential still needs to be redistributed and worked".
- **At every rate the potential return moves the field toward balance.** It brings I/E closer to 1, raises |B| and
  the collapse rate, and lowers ΣM's share of the ledger. Only at 2.5 is that enough to cross sides.
- **Everything moves with rate, so the quantities cannot be separated on this map.** Every reading correlates
  with post-shift structure at |ρ| ≈ 0.7–0.8 across the 39 runs (collapse rate +0.78, |B| +0.77, I/E −0.76,
  concentration −0.74). This map does not say which one carries the effect. The within-rate pairs are the cleaner
  contrast, and at every rate they point the same way.
- **Ξ, read off as given:**
  - in the engine's SEC mapping (A = E, P = I), the fields nearest Ξ = 1.0571 are the high-rate losers (rate 25
    equal at 1.047);
  - in the inverse orientation (E/I), the unpruned engine sits nearest (1/0.951 = 1.052);
  - neither is the resilient region, which sits within 3% of exact balance.

  The CA P/A embedding and this engine ratio are not shown to be the same quantity, so this is not read as
  bearing on Ξ either way.
- The signed ratio ΣI/ΣE passes through zero inside the rate-2.5 pair (+0.03 equal, −0.13 potential); the sign of ΣI
  turns over across the boundary.

## Reading

The map is more coherent with this layer added. The region that comes out of new regimes with more structure sits
just on the energy side of balance, keeps the most live imbalance, and actualizes the most. Its potential is being
worked. The region that loses sits on the information side, with concentrated memory and potential that piles up
unactualized: RBF's frozen side. Pruning moves the field from the first toward the second as the rate rises.
Returning pruned potential as live imbalance pulls it back toward balance, and around rate 2.5 that is the
difference between the two sides.

The chaos (exp_19) is the same everywhere pruning acts. What differs is how the order sits on it: balanced and
worked, or leaning to information and frozen. That fits Peter's "chaos encoded with structure".

## Where this points (mapping)

- **Separate the quantities.** Everything here co-varies with rate. Moving the balance at fixed rate (another dial
  the engine already has, or the horizon) would show whether balance, collapse rate or concentration lines up with
  post-shift structure when they come apart.
- **The balance over time after a new present.** Does a gaining field return toward its pre-shift balance, and does
  a losing one drift further to I?
- **The SCBF bridge** has a candidate observable here: how much potential a system is still working (collapse rate,
  live imbalance) relative to what it holds. That is close to Peter's 2025 continual-learning bridge's balance
  condition.

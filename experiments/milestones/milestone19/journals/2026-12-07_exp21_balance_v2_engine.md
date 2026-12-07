# exp_21: the balance calculation v2 across the rate × return-form map (map)

**Mode**: explore, a map. Descriptive only. No engine change (reality-engine main `1117015`). Calculation:
`fracton.balance` 2.0.0 (fracton 2.2.0).

## Preamble

exp_20 (`2026-12-07_exp20_balance_map.md`) read improvised balance quantities (mean|I|/mean|E| and others) across
exp_19's map. Peter: treat the math like software. The P/A calc now has a weight-free v2: H(next) = H(next | context)
+ I(context ; next), with P = H(next | context), A = I(context ; next) and b = (P − A)/(P + A). On cellular automata
(CA study exp_14) it showed the reading depends on the observer's scope. Here it is pointed at the engine: E − I in
every cell, every tick over ticks 1801–2000, the same seeds as exp_19 (fields checked identical), read at scope 0
(own past) and scope 1 (von Neumann neighbourhood), lag 1, with 2 bins (the sign of E − I) and 4 quantile bins.

## The map

**Results**: `results/exp_21_balance_v2_engine_20261207_190842.json` (sha256 `e9a64303…`). Medians over 3 seeds.

**Provenance note:** the results JSON records `fracton_commit` 156bd8b, fracton's base at run time; `fracton.balance` was
not yet committed. The code that ran is identical to what merged as fracton #4 (`32e7945`): nothing under
`fracton/balance/` changed after the run, only the changelog and spec were added.

| rate | form | b, scope 0, 2 bins | P | A | b, scope 1, 4 bins | post-shift |
|---|---|---|---|---|---|---|
| 0 | none | −0.844 | 0.078 | 0.922 | −0.813 | ×0.88 |
| 0.5 | equal | −0.830 | 0.085 | 0.915 | −0.808 | ×1.19 |
| 0.5 | potential | −0.847 | 0.076 | 0.924 | −0.824 | ×1.19 |
| 1 | equal | −0.811 | 0.094 | 0.906 | −0.783 | ×1.14 |
| 1 | potential | −0.840 | 0.080 | 0.920 | −0.822 | ×1.09 |
| 2.5 | equal | −0.751 | 0.124 | 0.876 | −0.738 | ×0.58 |
| 2.5 | potential | −0.814 | 0.093 | 0.907 | −0.785 | ×1.09 |
| 5 | equal | −0.700 | 0.150 | 0.850 | −0.724 | ×0.51 |
| 5 | potential | −0.775 | 0.112 | 0.888 | −0.744 | ×0.72 |
| 10 | equal | −0.702 | 0.149 | 0.851 | −0.723 | ×0.60 |
| 10 | potential | −0.773 | 0.114 | 0.886 | −0.736 | ×0.69 |
| 25 | equal | −0.709 | 0.145 | 0.855 | −0.724 | ×0.71 |
| 25 | potential | −0.778 | 0.111 | 0.889 | −0.745 | ×0.68 |

## What it shows

- **Every field sits well on the determined side** (b −0.70 to −0.85). The past carries 85–92% of the next tick's
  state.
- **The fields that gain from new presents are the more determined ones** (b −0.80 to −0.85). The losers carry more
  unresolved potential per tick (−0.70 to −0.75). At rate 2.5 the two return forms separate (−0.81 against −0.75).
- **The potential return makes the field more determined at every rate**, by about 0.04–0.08 in b.
- **Scope barely matters here,** unlike the CA. Scope 0 and scope 1 read within 0.01, and 2 and 4 bins within 0.04:
  at lag 1, the neighbourhood adds almost nothing to what a cell's own past carries.
- **The same confound as exp_20.** b correlates with post-shift structure at ρ ≈ −0.78 across the 39 runs, about as
  strongly as every other quantity, because everything moves with rate.

## Caveats

- **Lag 1 at tick resolution mostly reads how smooth the field is from one tick to the next.** The engine's global
  clock (one dt from the grid's max disequilibrium; exp_18) differs between settings, so b here is not separated from
  the dt artifact. Longer lags, or reading at matched physical time, would separate them.
- **Orientation differs from exp_20's.** exp_20 found the losers holding more unworked potential per unit of memory
  ((ΣE+ΣI)/ΣM). v2 finds them carrying more unresolved potential per tick. Both are consistent with the losing
  fields being less self-carrying, but they are different quantities, and this is not a confirmation.

## Where this points (mapping)

- **Lag and matched physical time.** Read b at lags 1–50, and at matched elapsed dt, so the clock is not doing the
  work.
- **Separate the dials** (as exp_20 pointed): at fixed rate, vary the horizon and read b and the post-shift outcome
  together.
- **Scope in the engine.** Scope matters on CA and not here at lag 1; it may matter at longer lags.

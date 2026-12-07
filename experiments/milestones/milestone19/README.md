# Milestone 19: Structural Memory — the Thread Model

**Status**: active (opened 2026-12-02)
**Score**: 3/5 (A1 2/3, A2 1/2; sealed at `9755fd58`). A3 is scored under M16 (exp_01: 1/4).
**Founding document**: [`journals/2026-12-02_founding_document.md`](journals/2026-12-02_founding_document.md) (Peter Groom, filed verbatim)

---

## The claim

> **PAC/SEC is the thread, not the fabric.** Structure produced by earlier collapses is not
> erased with the step that made it. It persists and becomes a boundary condition on later
> collapse and reinjection. The process acts on a medium it has already partly shaped, and its
> outputs become its own constraints.

Under Landauer, information that survives a cycle unerased is retained information about prior
states, which is memory. Seen through time it is memory; seen through space it is shape. **Memory, history and
shape are one quantity.** Collapse is two operations in one: it erases, and it inscribes.

What follows from that, if it holds:

- dynamics that are non-Markovian in the visible state, with hysteresis;
- **obfuscation layers**: each round of structure coarse-grains the one below, so a collapse at
  layer *n* never meets bare entropy;
- identity that is **scope-relative** (a coherent tree is one node at the next scope up), with
  influence that follows **coherence, not size**;
- conservation read as **inherited bounds**: what looks like law is constraint laid down by a
  primitive identity that no descendant can break and remain coherent;
- **selection as a byproduct of erasure**: what is retained becomes a future cause, what is
  erased ends its lineage;
- **eras**: each era's dominant structure compresses, and its low-influence byproducts become the
  foundations of the next.

## Why this milestone, and how it relates to M16

M16 diagnosed why the engine clumps but does not web. Its relation graph is close to complete and
every relation is recomputed globally each tick, so "nothing ever becomes anyone's parent — and a
hierarchy is precisely a persistent asymmetric relation." M19 is the positive programme for
the same fact. If retained structure is what makes relations persistent and asymmetric, then
history is the missing ingredient. M16 exp_01 (an accumulating local refractory) is one concrete
instance, and it runs as **Block A3**, with its result recorded under M16.

The engine already has a ledger-resident memory field. `reality-engine/src/v3/operators/memory.py`
writes M from E−I disequilibrium, drains it from E and I, and lets it fade only below γ = 1/φ.
`phi_cascade.py` carries a two-step Fibonacci history. M feeds back through RBF, gravity and
fusion. So the thread model's "M as a partition of the ledger" is the engine's existing design,
and the retention dial is DFT-native (`deactualization_rate`, the 1/φ gate) rather than a new
free coupling. M19 asks whether the history the engine **already writes** constrains its future. It
does not ask whether an inserted bias does, which would be true by construction.

## The places

Each block states its mode (STANDARDS §2.7.8: map before bit). A block gets a scored, sealed bar
only where the outcome is not fixed by construction.

| block | place | mode | instrument |
|---|---|---|---|
| **A** | **The engine remembers.** A1: matched present, different past (clone, swap in M from another history, compare futures with the seed-noise baseline). A2: hysteresis (up/down sweep, loop area against retention). A3: M16 exp_01. | predict | reality-engine `Engine.clone`, `harness.updown_sweep` |
| **B** | **Obfuscation layers.** Effective entropy against coarse-graining depth L ∈ {1, 2, 3, 5, 8}: functional form, saturation depth, relation to PhiCascade's shelves. | explore | `structure.coarse_grain_stack` |
| **C** | **Does the loop close?** Does entropy returned from M to potential (Landauer reinjection, deactualization) carry M's spatial imprint? MI against site-shuffled M. | explore → predict | `normalization.py` reinjection events |
| **D** | **The invariant core.** Segment long runs into eras; which relations hold in every era (the part of the thread that never sediments) and which drift (inherited bounds)? | explore | `law_detector.conservation_scan` |
| **E** | **Multi-scope identity.** Graph model: confluence when internal binding exceeds boundary binding (coherence via M13 identity-as-complement), referential injection, cross-scope edges. Coherence against size, load against internal coherence (one variable?), cross-scope cycles, emergent foundational nodes, lesions. Null: rich-get-richer without coherence. | explore → predict | `core/` (to build), M13 `identity_complement.py` |
| **F** | **Selection and eras.** (Pruning by future projection, founding doc §16.1, also applies to Block A's engine now: see imperfections item 6.) Lineage on every structure. Does coherence predict survival with no selection rule? Do post-transition hubs come from the pre-transition low-influence tail (H11)? | predict | graph model + lineage |
| **G** | **Theory of connection.** DFT as a common description of how structure forms and relates across fields, delivered as an engine of adapters. Conversation first: no code until scoped. | — | — |

Block E reduces to Block A dynamics when there is one scope and no confluence. That reduction is required.

## Instruments (reality-engine `feat/structural-memory-instruments`)

`.spec/structural-memory-instruments.spec.md`: per-engine noise generator, `Engine.snapshot/
restore/clone` (deep-copies operator history), `harness.updown_sweep/loop_area`,
`structure.coarse_grain/coarse_grain_stack`. 14 tests, each able to fail (mutation-checked).

**Found while building them:** thermal noise drew from the global torch RNG, so `durability()`'s
lockstep twins consumed alternate draws and diverged before any perturbation (max|ΔE| ≈ 0.043
after 50 ticks at 64×16; exactly 0 with noise off). A1 would have measured RNG skew as
history. This is fixed: engines given a seed own their generator.

## Predictions registry

| id | block | prediction | status |
|---|---|---|---|
| A1 | A | Matched (E, I, T, P) with M from different histories gives futures that diverge beyond the seed-noise baseline | **2/3** (T1, T3 pass; T2 fail): [outcomes](journals/2026-12-03_blockA1_outcomes.md) |
| A2 | A | Up/down control sweeps do not retrace; loop area is ordered by retention | **1/2** (T4 pass; T5 fail): [outcomes](journals/2026-12-03_blockA2_outcomes.md) |
| A3 | A | M16 exp_01 as registered 2026-08-14 | **M16 1/4**: a local refractory with no global term runs away and saturates into uniformity; M's geometry is set by tick ~100. Points to a globally conserved refractory budget and to erasure: [outcomes](../milestone16/journals/2026-12-03_exp01_outcomes.md) |
| H11 | F | Post-transition hubs come disproportionately from the pre-transition low-influence tail | to register |

## Dependencies

- **M16**: the diagnosis; exp_01 runs here as A3.
- **M13**: identity as complement (`milestone13/core/identity_complement.py`); the coherence reading for Block E.
- **M14**: orbit quotient (`milestone14/core/quantum_complement.py`).
- **`studies/landauer_erasure_structure`**: P = A + ξ + Θ, with Θ reinjected as fuel. This is the loop and byproduct idea in embryo (Blocks C and F).
- **reality-engine v3**, canonical 16-operator pipeline only.

## Explorations (maps, not scored)

| exp | what it showed | journal |
|---|---|---|
| 03 | A swapped present sediments into memory, toward the donor history's M | [present sediments](journals/2026-12-03_exp03_present_sediments.md) |
| 04 | A global suppression budget makes firing coherent and history faithful; M does not move | [global budget](journals/2026-12-03_exp04_global_budget_refractory.md) |
| 05 | **Pruning by productivity** (a collapse's effect must project forward or be erased) gives M geometry; the earlier noise was unpruned genealogy | [pruning](journals/2026-12-03_exp05_pruning_by_productivity.md) |
| 06, 06b | Two scales: meso-scale structure peaks at rate 2.5, cell scale at rate 10 | [pruning map](journals/2026-12-07_exp06_pruning_map.md) |
| 07 | Horizon is a second dial: structure peaks at horizon 2; horizon 3 concentrates M (top 1% holds 24%) with no hub rule | [horizon](journals/2026-12-07_exp07_horizon.md) |
| 08 | The horizon-3 hubs persist and consolidate; erasing them removes 63% of large-scale structure (the same mass erased diffusely costs ~nothing), and the damage grows forward. In the unpruned control the top cells are stores, not supports | [hotspot lesion](journals/2026-12-07_exp08_hotspot_lesion.md) |
| 09 | **The potential of pruned lineages, returned.** Returning erased memory as potential (new imbalance) where the lineage was pruned bounds concentration (top 1% holds 11%, steady, against 25% and climbing), keeps 2.3× the memory, and makes the structure robust (hub lesion costs a quarter as much). Spreading it through the PAC tree concentrates further: a neighbourhood spread feeds the nearest winners. The shock (noise ×4) did not bite: an instrument limit | [pruning return](journals/2026-12-07_exp09_pruning_return.md) |
| 10 | **Hierarchical return** (cell → 4×4 → 16×16 → field, 1/φ per scope): gentler washing than proximity but no better than the plain local return; the return wants to stay where the difference is. A present-swap shock bites: concentrated fields are rigid (keep shape, lose least mass), distributed fields are plastic (lose mass, re-form and re-concentrate). Parent correlation at matched distance: null at the cell level | [hierarchical return](journals/2026-12-07_exp10_hierarchical_return.md) |
| 11 | No engine change. Over 3000 ticks the concentrated baseline is not stable (keeps consolidating, drifts); the potential-return field is stationary. After a new present the baseline's large-scale structure erodes (×0.71, all seeds below the potential field), the potential-return field lets go of memory and rebuilds (×0.94). The emergent-scope nudge test was confounded: the field's sign domains percolate | [emergent scopes](journals/2026-12-07_exp11_emergent_scopes.md) |
| 12–14 | **exp_13: the concentrated field ratchets.** One new present erodes its structure to ×0.73 and it plateaus; a second takes another quarter (×0.57 of its twin, all seeds). The potential-return field absorbs both (×0.95 of its twin after two). exp_12: paired nudge on emergent M clusters, no relational channel (exp_11's lead was the percolation confound). exp_14: the potential return on deactualization and the M cap changes little; pruning carries ~all erasure flux | [scopes, erosion, erasure](journals/2026-12-07_exp12_14_scopes_erosion_erasure.md) |

| 15–16 | **exp_15: the ratchet has a floor.** Five new presents: the baseline loses a quarter to each of the first two, then settles near half its twin's structure (×0.48), not geometric. The potential-return field holds through all five (×1.00–1.13), though it forgets its old memory as fast. It keeps the capacity to re-form, not its contents. exp_16: no relational channel at block level (response follows distance, not kinship). Under pruning a block-sized collapse reaches the whole field within ~1000 ticks, where the unpruned engine keeps it local | [presents and blocks](journals/2026-12-07_exp15_16_presents_and_blocks.md) |
| 17–18 | **exp_17: the floor is the present, not a core.** Fields from one start driven through different regimes barely share structure (0.06), while different starts driven through the same regimes converge (0.45, top-10% overlap 0.57). The baseline writes the present only at fine scale; the potential field writes it at every scale, which is why its large-scale structure holds. **exp_18: no front, no memory medium.** Pruning makes the field chaotic (a small difference grows everywhere, e-fold ~100 ticks). Global terms seed every cell at once, including the pruning law's own mean (freezing it delays the spread; RE #21). Hubs, long-range forces and path memory do not carry it. Corrects exp_16's "front" | [floor and front](journals/2026-12-07_exp17_18_floor_and_front.md) |
| 19 | **Map: rate × return form.** Sensitivity is a switch: any pruning (rate 0.5–25, both forms) makes a small difference grow at ~0.011/tick against 0.0014 unpruned, though erasure flux varies sixty-fold. Post-shift resilience has three regions: low rates gain from new presents (×1.1–1.2, both forms), rate 2.5 is where the return form decides (×0.58 vs ×1.09), high rates lose either way. The regions line up with concentration (gainers ≤ 0.11 top-1% share, losers ≥ 0.17). exp_18's "potential field more chaotic" does not hold up as a growth rate | [rate map](journals/2026-12-07_exp19_rate_map.md) |
| 20 | **Balance map.** The regions sit either side of I ≈ E: every field that gains from new presents has mean\|I\|/mean\|E\| 0.97–0.997, every pruned field that loses 1.006–1.047 (RBF's frozen side); at rate 2.5 the two return forms straddle 1. Resilient fields keep the most live imbalance and collapse 2–3× as often; losing fields hold unworked potential. All quantities co-vary with rate here (\|ρ\| ≈ 0.7–0.8), so they are not yet separated | [balance map](journals/2026-12-07_exp20_balance_map.md) |
| 21 | **Balance v2 on the engine** (`fracton.balance`, weight-free P = H(next\|context), A = I(context;next)). All fields well on the determined side (b −0.70 to −0.85). The gainers are the more determined (−0.80 to −0.85), the losers carry more unresolved potential per tick (−0.70 to −0.75), and the potential return makes the field more determined at every rate. Scope barely matters at lag 1. Same rate confound as exp_20, and not yet separated from the global dt clock | [balance v2 engine](journals/2026-12-07_exp21_balance_v2_engine.md) |

## Registered failure conditions met, and what they taught

- **A1 T2**: past and present are comparable in effect, with different time profiles. Memory is a boundary
  condition on collapse, not a replacement for it.
- **A2 T5**: loop size does not track retention.
- **A3 (M16 exp_01)**: a local refractory runs away; cascades need a global convergence term. That led to the
  global budget (exp_04) and to pruning (exp_05).

## Forward path

1. Mapping (exp_19–21): separate balance, collapse rate and concentration at fixed rate (horizon); v2 at longer lags and
   matched physical time (clear of the dt clock); balance over time after a new present; the low-rate region.
2. The P/A calc (CA exp_14, fracton.balance): intermediate observer scopes and co-moving frames (v2.1).
3. The SCBF bridge (Peter: "next gen SCBF"), a conversation first (dawn-models groundwork read 2026-12-07).
4. Concentration converging under repeated regimes (exp_15); the imprint by recency (exp_17); what seeds the field
   at tick 10 (exp_18, float64).
5. Coherence versus early lead (the rich-get-richer null); H11 in engine variables; rate × horizon; filaments.
6. Blocks B, C, D maps; the Block E model and its reduction test, then F.
7. Block G whenever Peter opens the conversation.

Method (2026-12-07): implement laws, measure structure; global means one conserved quantity, not a bigger
neighbourhood ([exp_11 preamble](journals/2026-12-07_exp11_emergent_scopes.md)).

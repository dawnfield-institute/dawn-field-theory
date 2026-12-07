# exp_10: the pruned potential returned through a hierarchy of scopes (exploration)

**Mode**: explore. No thresholds, no scores. The parent-correlation measurement is a first look, not a test of
quantum behaviour.

## Preamble: corpus first (STANDARDS §2.0)

**What exists.**
- *exp_09* (`2026-12-07_exp09_pruning_return.md`): returning pruned potential as new imbalance at the pruned site
  bounds concentration and makes the structure robust; spreading it through the engine's PAC tree concentrates
  further.
- *Why the spread failed (measured after exp_09, 256×64, h3, tick 2000, seeds 1–2, recorded here).* Returning
  potential in place doubles the imbalance gradient |∇(E−I)|² (2.07–2.13 against 0.95–0.99) and the collapse rate
  (410–450 per tick against 190–250). Spreading the same potential through the tree brings both back to the
  baseline (0.97–0.98; 200–215) and lowers M's neighbour contrast (1.37–1.39 against 1.42–1.44). Memory is
  written from (E−I)² in bulk and |∇(E−I)|² at boundaries; diffusion is what kills gradients. Peter: unique
  identity in a neighbourhood is value, identity in other neighbourhoods adds value, and function spread within
  a neighbourhood is washing.
- *A butterfly check (same date, recorded here).* A 10⁻⁶ nudge to one cell at tick 2000, against an exact twin for
  500 ticks: no return mode amplified it (difference 10⁻⁶–10⁻⁴, reach ≤ 3% of cells; the share beyond 10 cells
  0.3–0.6 in every arm, the unpruned control included; seeds disagree on which arm grows most). At the cell level
  the return modes do not propagate a small perturbation differently. A 10⁻⁶ nudge rarely tips a collapse.
- *Peter (2026-12-07).* Local placement with global gating gives a deeper redistribution, closer to a butterfly
  effect; the distribution happens at more abstract recursions; we have speculated this is quantum behaviour.
- *Confluent identity, scoped mediation* (Lore `confluent-identity`, Phase 29): coupling propagates level by level,
  each level a recursive closure (transformed, not just attenuated); no skip connections (two-hop coupling is not
  the product of one-hop couplings, 72% error); per-hop attenuation 0.730 ≈ 1/φ.
- *M14* (`milestone14/SYNTHESIS.md`): "C doesn't depend on spatial separation because conservation is algebraic
  (connections), not metric (distances)". Entanglement = correlated orbits on product graphs; gauge-invariant
  entanglement requires a nontrivial automorphism group (exp_09, 4/4).
- *Legacy Quantum Validation* (`archive/era1-symbolic/quantum_validation/symbolic_entanglement`): controls, five
  seeds, sweeps, a good template. Its entanglement was imposed: mirrored pairs wired with a coupling strength, and
  the measured correlation equalled the coupling (1.0 / 0.8 / 0.5; control 0.50). CHSH ≈ 1.0 everywhere, below
  even the classical bound of 2, which suggests a normalisation problem in that implementation. Bell-level results
  in the corpus come only from algebraic constructions (M14 exp_09, exp_30 level 0, M6's neutrino completion),
  never from a dynamical simulation.
- *bidirectional SEC on PAC trees* (Lore `bidirectional-sec-pac-fluid`, confidence 0.35 after the 2026-07-17
  audit): a real f(parent) = Σ f(children) exchange; conservation by construction and bidirectional flow hold,
  the turbulence claims were withdrawn.

**The gap.** The engine's "PAC tree" is a proximity diffusion: it flattens f(parent) = Σ f(children) into
distance, which is M16's diagnosis again (the cell and the box, nothing persistent between). No dynamical engine
in the corpus redistributes through the relation structure itself. reality-engine `feat/m19-hierarchical-return`
(#19) adds it: pruned potential pools up cell → 4×4 → 16×16 → field (bounded depth, as MED expects; exp_06b found
a real meso scale of 10–20 cells), placing 1/φ at each scope and passing 1/φ² up (confluent identity's per-hop
attenuation, not fitted). Pooling and returning by contribution would be the local return exactly, so placement
is weighted otherwise: uniform (the washing contrast at block scale), distinct (|E−I minus the scope's mean|,
identity as complement), or equilibrium (cells with least imbalance). A new form, amplify, adds the return to
the larger of E and I so |E−I| grows.

**Expected shape.** If the redistribution is relational, cells sharing a parent block should be more correlated
than cells at the same distance that do not, in the hierarchy arms and not in the others. With distinct
placement the field should keep exp_09's bounded concentration and robustness. Uniform placement within blocks
should wash, as the tree did.

**Local or global.** Placement is local (SEC); the scopes and the field-level pool carry the global term (PAC).

**What is looked at.** Field at tick 2000 (concentration, structure, imbalance gradient, collapse rate, cluster
count); the exp_08 hub lesion; a **shock that should bite**: the present (E, I, T, P) swapped in from another
history at the same tick (A1's instrument turned around), memory kept, ledger corrected uniformly; and the
**parent correlation**: correlation of (E−I) increments over 300 ticks for cell pairs at exactly the same distance
(10 for 16-blocks, 3 for 4-blocks, along u and v) that do or do not share a parent block. The arms without a
hierarchy, with the same partition, are the null. No pairing is wired in.

## What the engine showed

**Results**: `results/exp_10_hierarchical_return_20261207_125003.json` (+ `.png`; sha256 `b57f9699…`).
reality-engine `feat/m19-hierarchical-return` (merged as #19). 256×64, h3, seeds 1–3, medians. The control,
local-equal and local-potential arms reproduce exp_08/09 exactly.

**1. The field at tick 2000.**

| arm | top 1% | ΣM | ξ_u | large-scale | \|∇(E−I)\|² | (E−I)² | collapses/tick | clusters (top 10%) |
|---|---|---|---|---|---|---|---|---|
| control | 0.030 | 20 948 | 0.624 | 0.022 | 3.60 | 1.45 | 816 | 1061 |
| local, equal | 0.167 | 3 113 | 0.717 | 0.080 | 0.95 | 0.33 | 220 | 1039 |
| local, potential | **0.111** | **5 541** | **0.771** | 0.082 | **2.08** | 0.92 | **413** | 848 |
| local, amplify | 0.114 | 5 376 | 0.763 | 0.082 | 2.06 | 0.89 | 402 | 841 |
| hierarchy, uniform, potential | 0.125 | 4 873 | 0.763 | 0.083 | 1.82 | 0.79 | 353 | 780 |
| hierarchy, distinct, amplify | 0.126 | 4 839 | 0.745 | 0.069 | 1.83 | 0.77 | 364 | 873 |
| hierarchy, equilibrium, amplify | 0.137 | 4 411 | 0.753 | 0.080 | 1.62 | 0.67 | 314 | 806 |

- **The hierarchy does not beat the plain local return.** Every hierarchy arm sits between local-potential and the
  baseline: less imbalance gradient, fewer collapses, a little more concentration. Moving 38% of each return off
  the cell, however it is placed, costs some of the local difference. Washing, in Peter's word, is milder through
  scopes than through proximity (exp_09's tree-potential reached top 1% 30% by tick 3000), but it is still washing.
- **Distinct placement keeps more separate clusters** (873 against 780 for uniform), as identity-as-complement
  would want, at the cost of large-scale share (0.069). **Equilibrium placement is the weakest** of the three.
- **Amplify ≈ potential.** In this field E < I in ~73% of cells, so "all to I" already grows |E−I| almost
  everywhere; amplify adds little.

**2. The lesion.** All return arms are far more robust than the baseline (correlation with the twin after a hub
lesion 0.83–0.90 against 0.59). Local-potential remains the most robust (0.904); hierarchy arms 0.83–0.88.

**3. The shock bites, and it separates rigid from plastic, not surviving from extinct.** The present (E, I, T, P)
swapped in from another history at tick 2000, memory kept, +1000 ticks:

| arm | memory kept (twin) | kept / twin | ΣM vs twin | large-scale vs twin | top 1%: shocked (twin) |
|---|---|---|---|---|---|
| control | 0.937 (0.983) | 0.95 | ×1.02 | ×0.95 | 0.029 (0.030) |
| local, equal | 0.693 (0.907) | 0.76 | **×0.76** | ×0.96 | 0.242 (0.245) |
| local, potential | 0.721 (0.964) | 0.75 | ×0.66 | ×1.11 | **0.170 (0.114)** |
| local, amplify | 0.724 (0.965) | 0.75 | ×0.67 | ×1.16 | 0.179 (0.119) |
| hierarchy, uniform | 0.765 (0.954) | 0.80 | ×0.61 | ×1.14 | 0.227 (0.141) |
| hierarchy, distinct | 0.704 (0.968) | 0.73 | ×0.64 | **×1.21** | 0.209 (0.142) |
| hierarchy, equilibrium | 0.758 (0.944) | 0.80 | ×0.61 | ×1.10 | 0.273 (0.170) |

- **No field goes extinct within 1000 ticks**, and the pruned arms keep a similar share of their old memory's
  shape (0.73–0.80 of the twin's). The unpruned control barely notices (its memory is inert to the present).
- **The concentrated baseline is rigid.** It loses the least mass, its structure and concentration do not move:
  the consolidated hubs (exp_08) hold through the new present.
- **The distributed fields are plastic.** They lose more mass (×0.61–0.67), and then build new structure (large-
  scale share ×1.10–1.21) and re-concentrate (top 1% up 50–60%). Facing a new present, pruning selects again, and
  the lineages productive in the new landscape take over.
- **What this does not yet say** is which response fits the new present. Peter's overfit-then-extinct is about
  memory being out of shape for new entropy. Rigidity is the precondition for that, but extinction needs either a
  longer horizon or a measure of fit. The natural measure is already in the corpus: exp_03 showed a swapped
  present sediments toward the donor history's memory. Does the shocked field move toward the shape the donor's
  present would build, and how fast, rigid against plastic?

**4. Parent correlation: null at the cell level.** The same-parent minus cross-parent correlation of (E−I)
increments at matched distance is −0.004 to +0.003 in every arm, the null arms included. Signs are inconsistent
across seeds, or consistent at the same size in null arms (local-amplify u10: −0.0016, all three seeds negative).
There is no relational signature at this sensitivity. Two reasons are plausible and neither is tested: the
hierarchical part of the return is small at the cell (38% leaves the cell, spread over 16–16 384 cells), and cell
increments are dominated by local collapse and thermal noise. As with the butterfly check, the cell is likely
the wrong level to look.

## Reading

Two things the round settles. First, **the return wants to stay where the difference is.** Every way of moving it
off the pruned cell, by proximity (exp_09) or by scope (here), loses some of the new imbalance that makes things
selectable, and the plain local potential return remains the best on concentration, robustness and activity. The
hierarchy is the gentler of the two non-local routes, and distinct placement preserves separate clusters, but
neither adds what local placement already gives.

Second, **the shock reframes the extinction question.** Concentration makes a field rigid: it holds its old shape
through a new present. Distribution makes it plastic: it lets go and re-forms. Whether rigidity becomes
extinction is a question of fit and time, and this round measured neither.

The quantum speculation is not touched by a null at the cell level. What is now clear is how it would have to be
looked for: in block-level quantities (block-summed increments, block identities), on longer windows, with a
nudge that tips collapses rather than one that never does.

## Where this points

- **Fit after the shock.** Track the shocked field's memory against the donor history's memory over time (exp_03's
  instrument), and run longer (3000+ ticks), rigid against plastic. That is the extinction test proper.
- **Parent correlation at block level.** Correlate block-summed (E−I) and M increments for blocks at matched
  distance that share a parent scope; nudge a block's account (one collapse's worth), not a cell by 10⁻⁶.
- **A global gate that does not move the return.** Every non-local placement has cost difference. The global
  term may belong on the amount (how much is returned versus held, against a field-wide budget), not on where it
  lands.

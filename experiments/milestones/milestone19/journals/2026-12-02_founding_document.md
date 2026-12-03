> Filed verbatim 2026-12-02 from Peter Groom's milestone document (`Structural Memory Milestone.md`). Sole author: Peter Groom. Unedited; the program as adopted is in this milestone's README.

# Milestone: Structural Memory in PAC/SEC

**Author:** Peter Groom
**Date:** 2026-12-02
**Status:** Proposed
**Handoff target:** Claude Code (implementation and experiments)

---

## 0. How to Use This Document

This document is both a research brief and an implementation handoff. Sections 1–6 state the theory and hypotheses. Sections 7–12 specify the experiments, code layout, metrics, and task breakdown for an agent working in the Dawn Field Theory repositories.

An agent picking this up should:

1. Read sections 1–6 for context.
2. Complete **Task 0** (section 11) before writing any new code. The existing repositories already contain PAC/SEC operators, field representations, and Landauer bookkeeping. This milestone extends them. It does not replace them.
3. Treat the specifications in section 8 as a reference design. Where the existing codebase already has an equivalent component, use the existing one and record the mapping.
4. Section 15 is an extension (multi-scope identity). Its experiments depend on the core milestone. Do not start section 15 tasks until Tasks 0–4 are complete.
5. Section 16 is an extension (selection and eras). It depends on section 15.
6. Section 17 proposes a change of direction for the repository: from a theory of everything framing to a theory of connection, delivered as a program (a universal engine of adapters between existing domain libraries). Section 17 is a planning document. It does not block sections 1–16.

---

## 1. Summary

The current PAC/SEC model treats collapse and entropy reinjection as clean phase transitions governed by fixed rules that depend only on the current state of the field. This milestone tests a different hypothesis: structure produced by earlier collapses persists, and that persistent structure acts as a boundary condition on later collapses and reinjections.

Under this hypothesis PAC/SEC is not the fabric of reality. It is the thread. Accumulated structure is the tapestry, and the tapestry constrains where each new pass of the thread can go. The process is self-referential: its outputs become its own constraints.

If the hypothesis holds, the model becomes non-Markovian, gains hysteresis, and acquires a layered internal structure (obfuscation layers) that changes the effective entropy seen at each level. All three are measurable in simulation.

---

## 2. Background: PAC/SEC as Currently Framed

### 2.1 The two phase transitions

PAC/SEC describes a cycle between two extremes:

- **Unstructured extreme:** noise, chaos, high entropy, open possibility.
- **Structured extreme:** definite state, low entropy, resolved form.

Two phase transitions move the system between them:

1. **Collapse (SEC — symbolic entropy collapse).** Superposition resolves into a definite state. The system moves from unstructured toward structured. Most prior work has focused here, because superposition is the point at which entropy collapses.
2. **Reinjection.** New possibility enters the system and moves it back toward the unstructured extreme. This is the second phase transition in the recursive model. Landauer's principle governs its thermodynamic side: erasing information has a minimum cost of *k*T ln 2 per bit, and reinjection is bound up with what gets erased and what gets kept.

Reinjection has received less attention than collapse. This milestone gives both equal weight.

### 2.2 Recursion and topology

Repeated collapse–reinjection cycles form a recursion. The recursion spirals outward rather than closing on itself, which matches the Fibonacci / Möbius topology used elsewhere in the framework. Each turn of the spiral is a phase transition pair.

### 2.3 What the current model assumes

The current model implicitly assumes that the rules for collapse and reinjection are the same at every turn of the spiral, and that they depend only on the present state. This milestone questions that assumption.

---

## 3. The Core Idea

### 3.1 It is not as clean as the model assumes

As structure forms, it does not exit the process. It stays in the system and influences later collapses and reinjections. The process is acting on a medium that it has already partly shaped.

### 3.2 Structure is memory

Under Landauer, information that survives a cycle without being erased is retained information. Retained information about prior states is, by definition, memory. Structure is therefore the system's record of its own past.

Structure is also shape. The same quantity is memory when viewed through time and shape when viewed through space. This is the central identification of the milestone: **memory, history, and shape are one quantity.**

### 3.3 Thread, not fabric

| | Fabric model (current) | Thread model (proposed) |
|---|---|---|
| Role of PAC/SEC | Fixed substrate of reality | Process that does the weaving |
| What persists | Nothing beyond current state | Accumulated structure (the tapestry) |
| Collapse rules | Identical at every step | Modified by retained structure |
| State dependence | Current state only (Markovian) | Current state plus history (non-Markovian) |
| Reinjection | Uniform, structure-blind | Filtered by existing structure |
| Matched current states | Identical future behavior | Divergent behavior if histories differ |
| Forward vs. reverse path | Retrace each other | Hysteresis |

The distinction matters because the thread model makes predictions that the fabric model forbids. That makes it testable.

### 3.4 Obfuscation layers

Retained structure is not a single layer. Each round of structure formation coarse-grains what lies beneath it. A higher layer sees lower layers only through their aggregate effect. These layers correspond to structure and identity: they are what makes a system *this* system rather than a generic one.

Consequence: a collapse event at layer *n* does not operate on bare entropy. It operates on effective entropy that has already been filtered through layers 0 to *n*−1. The deeper the stack, the further the effective entropy departs from the bare value.

---

## 4. Hypotheses

**H1 — Structure is memory.** Persistent structure is unerased information about prior states. It can be quantified in bits and tracked through cycles.

**H2 — Structure feeds back.** Retained structure enters later collapse and reinjection events as a boundary condition. The dynamics are non-Markovian in the visible state.

**H3 — Obfuscation layers.** Structure accumulates in layers. Each layer coarse-grains the one below. Effective entropy at layer *n* differs from bare entropy, and the difference grows with depth.

**H4 — Reinjection is not neutral.** New possibility entering a structured system is shaped by that structure. Identical entropy injected into systems with different structural histories produces systematically different outcomes.

**H0 — Null (fabric model).** Retained structure has no measurable effect on collapse or reinjection beyond what the current visible state already determines.

---

## 5. Illustrative Case: People as Informational Nodes

People can be treated as nodes in informational networks. As informational systems they follow the same dynamics. This is an analogy in description, but within the framework's scope it is also a literal case.

Example: a researcher whose personal life was dominated by severe disorder (for instance, an addiction that cost him his home and his relationships) who went to work each day and produced studies of the human mind that remain influential. The disorder is high internal entropy. The studies are durable structure. The researcher understood the disorder by living inside it, and that understanding became the structure.

Three points map onto the hypotheses:

- **H4:** The entropy did not produce the output by itself. It passed through structure already present in the person: training, prior knowledge, identity. The same input into a different person yields a different result, or none.
- **H1:** What the person produced is retained structure that has outlasted the disorder and now constrains how others in the network think about the same subject.
- **H3:** The person's identity is a stack of obfuscation layers. The disorder was processed through those layers, not at the bare level.

The same pattern appears in art. Deep emotional understanding is often produced through struggle. Entropy is injected, it is collapsed through existing structure, and new structure results. Whether the artist is visible in the art is a separate question. The process that produced it is a phase transition in an informational system.

---

## 6. Predictions

| ID | Prediction | Supports | Contradicts H0 if |
|---|---|---|---|
| P1 | Two fields with identical visible state but different retained structure collapse to different outcomes | H2 | Outcome divergence exceeds seed-noise baseline |
| P2 | Collapse-then-reinject and reinject-then-collapse paths do not retrace; loop area grows with retention strength | H1, H2 | Loop area > 0 and increasing in retention |
| P3 | Effective entropy at layer *n* departs from bare entropy, increasing with *n* | H3 | Deviation is monotone in depth |
| P4 | Post-reinjection outcomes carry mutual information with pre-existing structure | H4 | MI exceeds shuffled-structure baseline |
| P5 | At retention = 0 the thread model reduces exactly to the fabric model | Consistency check | Any divergence at retention = 0 indicates an implementation bug |

P5 is a required sanity check, not a scientific result. If P5 fails, all other results are invalid.

---

## 7. Formalism Candidates

The milestone does not commit to a formalism in advance. The experiments in section 8 are designed to discriminate between candidates. Three are proposed.

### 7.1 Memory kernel (non-Markovian dynamics)

Visible field *S*, update with history:

```
S(t+1) = F(S(t)) + Σ_{τ ≤ t} K(t − τ) · G(S(τ))
```

- *F* is the existing PAC/SEC step.
- *K* is a memory kernel. Candidate forms: exponential decay `K(Δ) = λ e^{−Δ/T}`, power law `K(Δ) = λ Δ^{−α}`, or Fibonacci-weighted to match the framework's topology.
- *λ* is retention strength. *λ* = 0 recovers the fabric model.

Strength: direct and easy to fit. Weakness: memory has no spatial form, so it does not represent "shape."

### 7.2 Hidden structure field (modified potential)

Introduce a second field *M* that holds retained structure. *M* is updated by collapses and acts as a bias on later collapses.

```
S(t+1) = SEC(S(t) ; bias = λ · M(t))
M(t+1) = (1 − ε) · M(t) + η · Retained(S(t), S(t+1))
```

- *Retained(·)* is the information that survives the step without erasure (the complement of what Landauer accounting records as erased).
- *ε* is structural decay. *η* is structural write rate.
- Reinjection draws from a distribution modulated by *M*, not a uniform one.

Strength: memory and shape are literally the same object, which matches section 3.2. This is the **recommended reference design** for the experiments.

### 7.3 Topological constraint

Retained structure restricts which branches of the recursion are reachable. Each structure layer removes or reweights paths in the spiral.

Strength: closest to the Möbius / Fibonacci picture. Weakness: hardest to implement and measure. Defer until 7.1 and 7.2 results are in.

### 7.4 Layers

For H3, stack structure fields `M_0, M_1, …, M_L`. Each `M_{k+1}` is written from a coarse-grained view of `M_k`:

```
M_{k+1}(t+1) = (1 − ε_{k+1}) · M_{k+1}(t) + η_{k+1} · CoarseGrain(M_k(t+1))
```

Collapse at layer *k* uses bias from `M_k` only. Higher layers never see bare *S*.

---

## 8. Experiments

All experiments use the hidden structure field design (7.2) unless noted. Each experiment must also be runnable with *λ* = 0 to confirm P5.

### E1 — Matched visible state, divergent history (tests P1 / H2)

**Setup**
1. Run the model from many random initial conditions until a target visible state *S\** is reached, or construct *S\** directly and pair it with structure fields *M_A* and *M_B* produced by different histories.
2. The hidden field design makes this straightforward: same *S*, different *M*.
3. Variant A: (*S\**, *M_A*). Variant B: (*S\**, *M_B*). Variant C (control): (*S\**, *M* = 0).

**Run**
- From each variant, run *k* collapse–reinjection cycles across *N* seeds.

**Measure**
- Distribution of outcome states per variant.
- Divergence between distributions: Jensen–Shannon divergence, plus Hamming or Earth Mover's distance on final fields.
- Baseline: divergence between two independent seed sets of the *same* variant.

**Pass condition for H2**
- Between-variant divergence exceeds within-variant baseline, with a bootstrap 95% CI that excludes zero excess.
- Effect size grows with *λ*.

### E2 — Hysteresis sweep (tests P2 / H1, H2)

**Setup**
- Define an order parameter for structure (e.g., 1 − normalized Shannon entropy of the field) and a control parameter (e.g., reinjection rate or effective temperature).

**Run**
- Sweep the control parameter up, then down, with collapse and reinjection active.
- Repeat for *λ* ∈ {0, 0.1, 0.25, 0.5, 0.75, 1.0} and for several decay rates *ε*.

**Measure**
- Loop area in the (control, order) plane.
- Loop area vs. *λ* and vs. *ε*.

**Pass condition**
- Loop area ≈ 0 at *λ* = 0 (P5).
- Loop area > 0 and increasing in *λ* for *λ* > 0.

### E3 — Layered coarse-graining (tests P3 / H3)

**Setup**
- Layer stack per 7.4, depth *L* ∈ {1, 2, 3, 5, 8}. Fibonacci-spaced depths are chosen deliberately to check for any relation to the spiral.
- Coarse-graining operator: block averaging or majority rule over 2×2 or 3×3 cells. Record which is used.

**Measure**
- Bare entropy *H_bare* of *S*.
- Effective entropy *H_eff(k)* at each layer: entropy of the outcome distribution of collapses biased by `M_k`.
- Deviation `D(k) = |H_eff(k) − H_bare|`.

**Pass condition**
- *D(k)* increases monotonically with *k*.
- Record functional form (linear, logarithmic, saturating). Saturation would suggest a capacity bound and is a lead for MED.

### E4 — Reinjection into structured fields (tests P4 / H4)

**Setup**
- Prepare fields with identical *S* and a range of different *M*.
- Apply an identical reinjection event (same seed, same entropy budget in bits).

**Measure**
- Mutual information between *M* (pre-reinjection) and *S* (post-reinjection, after one collapse).
- Baseline: same calculation with *M* spatially shuffled.

**Pass condition**
- MI significantly exceeds the shuffled baseline.

### E5 — Landauer accounting under structure (exploratory)

**Question**
- Does the erasure cost of a reinjection event change when it happens inside a structured field?

**Measure**
- Bits erased per reinjection event, with and without retained structure, for matched entropy input.
- Convert to *k*T ln 2 units for comparison.

**No pass condition.** This is exploratory and feeds the formalism decision.

---

## 9. Metrics and Statistics

| Metric | Definition | Used in |
|---|---|---|
| Shannon entropy *H* | Over local symbol / value distribution of the field, in bits | All |
| Structure order parameter | 1 − *H* / *H_max* | E2 |
| Jensen–Shannon divergence | Between outcome distributions | E1 |
| Field distance | Hamming (discrete) or L2 / EMD (continuous) | E1 |
| Loop area | Signed area of up/down sweep in (control, order) plane | E2 |
| Effective entropy *H_eff(k)* | Entropy of collapse outcomes at layer *k* | E3 |
| Mutual information | Between pre-structure *M* and post-reinjection *S* | E4 |
| Bits erased | Per Landauer bookkeeping in the existing codebase | E5 |

**Statistical requirements**
- Minimum *N* = 100 seeds per condition for E1, E4; minimum 30 sweeps per condition for E2.
- Bootstrap 95% confidence intervals on every reported effect.
- All seeds logged. Every run reproducible from config plus seed.
- Pass conditions in section 8 are fixed before running. Do not adjust thresholds after viewing results. Record any deviation from this plan in the results log with a reason.

---

## 10. Implementation Specification

### 10.1 Suggested layout

Adapt to existing repository conventions found in Task 0. If the repo already has a different structure, follow the repo.

```
structural_memory/
├── README.md                 # Points to this milestone document
├── config/
│   ├── base.yaml             # Field size, symbol alphabet, seeds, default λ, ε, η
│   ├── e1_matched_state.yaml
│   ├── e2_hysteresis.yaml
│   ├── e3_layers.yaml
│   ├── e4_reinjection.yaml
│   └── e5_landauer.yaml
├── src/
│   ├── fields.py             # S and M field containers (wrap existing types if present)
│   ├── operators.py          # SEC with bias, structured reinjection, retention, decay
│   ├── layers.py             # Layer stack and coarse-graining
│   ├── kernels.py            # Memory kernel variants (formalism 7.1)
│   ├── metrics.py            # Entropy, JSD, MI, loop area, field distance
│   ├── landauer.py           # Erasure accounting (wrap existing if present)
│   └── runner.py             # Config-driven experiment runner, seeded, logged
├── experiments/
│   ├── e1_matched_state.py
│   ├── e2_hysteresis.py
│   ├── e3_layers.py
│   ├── e4_reinjection.py
│   └── e5_landauer.py
├── tests/
│   ├── test_reduction.py     # λ = 0 reproduces fabric model exactly (P5)
│   ├── test_metrics.py       # Known-value checks for entropy, JSD, MI
│   ├── test_determinism.py   # Same config + seed → identical output
│   └── test_operators.py
└── results/
    ├── RESULTS.md            # Running log: what was run, when, outcome, deviations
    └── <experiment>/<run_id>/ # Raw outputs, figures, config snapshot
```

### 10.2 Operator interfaces (reference)

```python
def sec_step(S, bias=None, rng=None) -> tuple[Field, ErasureRecord]:
    """One symbolic entropy collapse step.
    bias: optional structure field; None or zero bias must equal the existing SEC exactly."""

def reinject(S, entropy_bits, structure=None, rng=None) -> tuple[Field, ErasureRecord]:
    """Inject entropy_bits of new possibility.
    structure: optional M field that modulates the injection distribution.
    None must equal existing uniform reinjection exactly."""

def retained(S_before, S_after, erasure: ErasureRecord) -> Field:
    """Information that survived the step without erasure."""

def update_structure(M, retained_info, eta, eps) -> Field:
    """M(t+1) = (1 - eps) * M(t) + eta * retained_info"""

def coarse_grain(M, block=2, rule="majority") -> Field:
    """Coarse-grain one layer for the layer stack."""
```

### 10.3 Hard requirements

- **Reduction guarantee.** With *λ* = 0 (or bias / structure = None), every operator must reproduce the existing PAC/SEC operators bit-for-bit given the same seed. `test_reduction.py` enforces this and must pass before any experiment runs.
- **Determinism.** All randomness flows from a single seeded RNG passed explicitly.
- **Config snapshot.** Every run writes its full resolved config and git commit hash into its results directory.
- **No silent constant reuse.** Older DFT constants and figures (for example the 15.56× amplification factor) are deprecated. Do not import or hard-code any legacy constant without confirming its current status and recording that in `RESULTS.md`.
- **Authorship.** Any document, figure caption, or write-up produced from this milestone lists Peter Groom as sole author.

---

## 11. Task Breakdown

### Task 0 — Survey the existing codebase (required first)
- Locate existing implementations of: field representation, SEC / collapse operator, reinjection operator, Landauer / erasure accounting, entropy metrics, recursion / spiral driver.
- Produce `structural_memory/MAPPING.md` listing each component in section 10.2, the existing file and function it maps to, and whether it needs extension or replacement.
- Flag any existing constants used by these components and their status.
- **Done when:** `MAPPING.md` exists and has been reviewed by Peter before Task 2 begins.

### Task 1 — Scaffolding and tests
- Create the layout from 10.1, adapted to repo conventions.
- Implement `test_reduction.py`, `test_metrics.py`, `test_determinism.py` against the existing operators first.
- **Done when:** tests pass against existing code with no new behavior added.

### Task 2 — Structure field and biased operators (formalism 7.2)
- Implement `M` field, `retained`, `update_structure`, biased `sec_step`, structured `reinject`.
- **Done when:** reduction test passes at *λ* = 0; unit tests cover each operator.

### Task 3 — E1 matched-state experiment
- Implement and run E1 at default parameters, then sweep *λ*.
- **Done when:** results, figures, and pass/fail against section 8 recorded in `RESULTS.md`.

### Task 4 — E2 hysteresis sweep
- **Done when:** loop-area-vs-*λ* figure and table recorded.

### Task 5 — Layer stack and E3
- Implement `layers.py`, run E3 at Fibonacci depths.
- **Done when:** *D(k)* curve recorded with functional-form fit.

### Task 6 — E4 structured reinjection
- **Done when:** MI vs. shuffled baseline recorded.

### Task 7 — E5 Landauer exploratory
- **Done when:** erasure comparison recorded with notes.

### Task 8 — Memory kernel comparison (formalism 7.1)
- Implement `kernels.py`. Rerun E1 and E2 with kernel dynamics in place of the hidden field.
- Compare which formalism better reproduces the observed effects.
- **Done when:** comparison table in `RESULTS.md`.

### Task 9 — Results write-up
- Markdown summary: hypotheses, what passed, what failed, effect sizes, recommended formalism, open leads.
- Sole author: Peter Groom.

---

## 12. Exit Criteria

The milestone is complete when:

1. Task 0 mapping is reviewed and approved.
2. The reduction test passes: the thread model at *λ* = 0 equals the current model exactly.
3. E1 and E2 are complete with reproducible runs and a clear outcome on H2: either confirmed with a stated effect size, or bounded to show the effect is negligible at realistic retention strengths.
4. E3 and E4 are complete or explicitly deferred with a reason.
5. A formalism is selected (7.1, 7.2, or a hybrid), justified by the results.
6. `RESULTS.md` contains the full run log, deviations, and the write-up from Task 9.

A negative result on H2 is a valid completion. It would confirm the fabric model at the tested scales and set limits on how much structural memory the framework can carry.

---

## 13. Open Questions

- What is the right formal object for retained structure: kernel, hidden field, topological constraint, or a combination?
- Is there a retention threshold below which the clean fabric model is an adequate approximation?
- Does obfuscation-layer depth correspond to the stage of the Fibonacci spiral?
- How does Landauer cost change when erasure happens inside an already-structured system?
- If *D(k)* saturates in E3, does the saturation depth correspond to MED's complexity bound?
- Does the Möbius topology imply that sufficiently deep structure eventually feeds back into the unstructured side, closing the loop between memory and new possibility?
- In networks of informational nodes, does structure retained in one node act as a boundary condition on neighbors, and does that produce the same hysteresis at network scale?

---

## 15. Extension: Multi-Scope Identity

**Status:** Exploratory. Higher level than sections 1–12. Expect refinement before implementation.
**Depends on:** Tasks 0–4 complete (structure field, reduction test, E1, E2).

### 15.1 Summary

The core milestone treats retained structure inside a single cascade. This extension removes that restriction. It treats PAC/SEC as a network of threads at many scopes, where a coherent tree at one scope acts as a single node at the next scope up, and where coherent trees can inject their structure into other trees regardless of size. Under this view, the fabric model is recovered as an emergent result: what looks like a fixed substrate is the set of constraints imposed by highly coherent, primitive identities that every later node must stay consistent with.

### 15.2 Core Ideas

#### 15.2.1 Node or tree depends on scope

Each thread is a node in a PAC tree. A full tree that holds together coherently is a single node at a higher scope. Whether something is a node or a tree depends on the scope it is read at. There is no absolute level.

The **confluence** is the point at which a cluster of principles becomes a single identity at a given scope. The confluence is the parent node at that scope.

This is relativity applied to identity: what a structure is depends on the frame it is read from. It extends the existing locality / globality distinction from two frames to many coupled frames.

#### 15.2.2 Trees as referential entropy injections

A coherent tree can enter another tree as a single unit. It does so as an injection whose content is the tree's identity: the conditions that must hold for it to exist. Those conditions act on the receiving tree as constraints.

Not every tree qualifies. The injecting tree must be a **high-coherence parent node**. Low-coherence structures do not carry a stable identity and do not impose consistent constraints.

#### 15.2.3 Influence follows coherence, not size

The effect of an injected identity on later nodes does not depend on matching scope. A small structure that is highly coherent and primitive (near the root of what later structure is built on) can have a large effect on much larger later structures. The reverse also holds: a small later node can be bound by a large primitive structure. The governing quantity is coherence, not size.

#### 15.2.4 Conservation as inherited bounds

Later nodes must remain coherent with the structures their parents put in place. They cannot go out of the bounds those structures set. This is where the conservation in PAC operates in this extension: actualization moves forward, but only inside the constraints inherited from parent identities. Rules that appear to be physical laws are, under this view, inherited bounds that no descendant can violate while remaining coherent.

#### 15.2.5 Constraint load and internal density

Effective constants are not fixed. They depend on the constraint environment a node sits in. Two aspects of the same principle apply:

| Aspect | Physical analogue | Tree analogue |
|---|---|---|
| External load | Pressure from the weight of material above (deep ocean) | Constraint load from parent structure across scopes |
| Internal density | Mass packed within a region | Local coherence within the node |

In the physical case, boiling point responds to external pressure, and gravitational effects, including the rate of time, respond to mass density. They are different expressions of the same underlying quantity, seen from different aspects. In the tree case, a node's effective transition points are set by both its constraint load and its internal coherence.

These constraints form **moving windows of limitation**. As the structure around a node changes, the window changes, and the effective laws the node experiences change with it.

#### 15.2.6 Multiple concurrent cascades and weaving

An identity at any moment can have many cascades running at different times and rates. The geometry multiplies. The cascades are not strictly top-down. They cross scopes: a global identity at one scope constrains locals at another, those locals form confluences that become parents at a third scope, and influence can return to the original scope.

The result is not a tree. It is a woven graph with cycles. There is no absolute up or down. Each node is defined by its identity: the set of coherence conditions it must satisfy. The Fibonacci spiral remains as one strand within the weave, not as the whole geometry.

#### 15.2.7 Foundational and common nodes

The woven structure is expected to have two classes of node:

- **Foundational nodes:** few in number, primitive, highly coherent, with constraints that propagate across many scopes.
- **Common identities:** the majority, with high mutual coherence among themselves, bound by foundational constraints but not themselves broadly constraining.

This is a specific network shape: a small core with heavy-tailed influence, surrounded by dense, cohesive clusters. A single linear cascade does not produce this shape. That makes it testable.

### 15.3 Hypotheses

**H5 — Coherence governs influence.** The downstream influence of an injected identity scales with its coherence, not its size.

**H6 — Effective constants depend on constraint load.** Transition points inside a node shift as parent constraint load increases, and separately as internal coherence increases.

**H7 — Cross-scope weaving.** When nodes may bind across scopes, the influence structure forms persistent cycles. It is a graph, not a tree.

**H8 — Foundational nodes emerge.** Without hubs built in, a small set of nodes comes to carry a disproportionate share of downstream coherence, and the remainder form dense, mutually coherent clusters.

**H9 — Asymmetric fragility.** Removing a foundational node causes a large loss of system coherence. Removing a common node causes a small loss.

**H0′ — Null (single cascade).** Influence scales with size, effective constants are fixed, the influence structure is acyclic, influence is not heavy-tailed, and node removal effects are roughly uniform.

### 15.4 Predictions

| ID | Prediction | Supports | Contradicts H0′ if |
|---|---|---|---|
| P6 | A small, high-coherence injected tree has greater downstream reach than a large, low-coherence one | H5 | Reach ranks by coherence rather than size |
| P7 | A child node's transition point shifts monotonically with stacked parent constraint load | H6 | Transition point moves beyond seed noise as load increases |
| P8 | Influence graph contains persistent cycles across scopes | H7 | Cycle count > 0 and stable across runs |
| P9 | Influence distribution is heavy-tailed; network shows core–periphery structure | H8 | Tail heavier than the matched random-graph baseline |
| P10 | Coherence loss on removing top-influence nodes greatly exceeds loss on removing typical nodes | H9 | Ratio of losses significantly > 1 |

### 15.5 Model Additions

The core milestone uses a single field with a hidden structure field. This extension needs a multi-scope representation. Reference design:

- **Scope stack.** Levels `0 … L`. Each level holds a set of nodes.
- **Node.** Has a state, a structure field (as in 7.2), and a **coherence score** `C ∈ [0, 1]`.
- **Confluence operator.** Groups a cluster of nodes at level *k* into a single node at level *k+1* when the cluster's mutual coherence exceeds a threshold `θ_conf`. The new node's identity is the set of constraints the cluster jointly satisfies.
- **Referential injection operator.** Injects a node (any level) into a target node (any level) as a constraint set, weighted by the injecting node's coherence. Must reduce to the core `reinject` when the injected identity is empty.
- **Cross-scope edges.** Edges may connect any two levels. Edge direction is the direction of constraint, not of level.
- **Constraint load.** For a node, the sum of constraint weights acting on it from all incoming edges.
- **Coherence measure.** Candidate definitions, to be selected in Task 10:
  - Mutual information between a node's components, normalized.
  - Fraction of inherited constraints the node satisfies.
  - Stability of the node's identity under perturbation (fraction of perturbations after which it returns to the same constraint set).

Hard requirement: with one scope level, no confluence, and no cross-scope edges, the model must reduce exactly to the core milestone model.

### 15.6 Experiments

#### E6 — Coherence vs. size (tests P6 / H5)

**Setup**
- Build injectable trees on a 2×2 grid of conditions: {small, large} × {high coherence, low coherence}.
- Inject each into identical target networks.

**Measure**
- Downstream reach: number of nodes, and scopes, whose constraint set changes after injection, tracked over *k* cycles.
- Persistence: how long the change lasts.

**Pass condition**
- Two-way analysis shows coherence as the dominant factor in reach; small/high-coherence exceeds large/low-coherence.

#### E7 — Effective constants under constraint load (tests P7 / H6)

**Setup**
- Define a transition point inside a child node: the control-parameter value at which the node's order parameter crosses a fixed threshold (the tree analogue of boiling point).
- Increase the number and weight of parent constraints acting on the node. Separately, vary the node's internal coherence with load held fixed.

**Measure**
- Transition point as a function of constraint load.
- Transition point as a function of internal coherence.

**Pass condition**
- Transition point shifts monotonically with load, beyond seed noise.
- Report whether load and internal coherence act as independent variables or collapse onto a single combined variable. A collapse onto one variable would support the "same principle, different aspects" reading in 15.2.5.

#### E8 — Cross-scope cycles (tests P8 / H7)

**Setup**
- Run the multi-scope model with cross-scope edges enabled, and with them disabled as control.

**Measure**
- Directed cycle count in the influence graph, by cycle length and number of scopes spanned.
- Cycle persistence across time windows.

**Pass condition**
- Control (edges disabled) shows zero cycles. Enabled shows persistent cycles spanning two or more scopes.

#### E9 — Emergence of foundational nodes (tests P9 / H8)

**Setup**
- Initialize with no hubs: uniform coherence and uniform degree.
- Run many cycles with confluence and referential injection active.

**Measure**
- Distribution of downstream influence per node.
- Core–periphery score and clustering coefficient.
- Baseline: degree-matched random graphs.

**Pass condition**
- Influence distribution has a heavier tail than baseline; core–periphery score and clustering exceed baseline.

#### E10 — Lesion test (tests P10 / H9)

**Setup**
- From the end state of E9, rank nodes by downstream influence.
- Remove the top-*k* nodes in one condition; remove *k* randomly sampled typical nodes in another.

**Measure**
- System coherence before and after removal.
- Recovery: whether and how fast coherence returns.

**Pass condition**
- Coherence loss from removing foundational nodes is significantly greater than from removing typical nodes (bootstrap CI on the ratio excludes 1).
- Methodology should align with the existing gradient-pressure lesioning work. Reuse its tooling where possible.

### 15.7 Tasks

#### Task 10 — Multi-scope representation
- Implement scope stack, node coherence score, confluence operator, referential injection, cross-scope edges, constraint load.
- Select a coherence measure from 15.5 and record the reason.
- **Done when:** single-scope reduction test passes against the core model.

#### Task 11 — E6 and E7
- **Done when:** reach table for E6 and transition-point curves for E7 recorded in `RESULTS.md`.

#### Task 12 — E8 and E9
- **Done when:** cycle statistics and influence distributions recorded against baselines.

#### Task 13 — E10 lesion test
- **Done when:** lesion comparison and recovery curves recorded, with methodology cross-referenced to the gradient-pressure lesioning work.

#### Task 14 — Extension write-up
- Markdown summary of H5–H9 outcomes and the network shape that emerged.
- Sole author: Peter Groom.

### 15.8 Open Questions

- What is the correct coherence measure, and does the choice change which nodes are identified as foundational?
- Does the confluence threshold `θ_conf` have a natural value, or does the model behave the same across a range?
- Do constraint load and internal coherence reduce to a single variable (E7)? If so, what is that variable in PAC terms?
- Do foundational nodes tend to originate early (near the root) or can they emerge late?
- Does the weave retain a Fibonacci signature anywhere: in cycle lengths, scope spacing, or influence ratios?
- Is there a maximum number of concurrent cascades a node can sustain before coherence fails, and does that relate to MED's complexity bound?
- How do moving windows of limitation evolve over time: smoothly, or in discrete phase transitions?

---

## 16. Extension: Selection and Eras

**Status:** Exploratory.
**Depends on:** Section 15 model (Task 10 complete).

### 16.1 Selection as a byproduct of erasure

Selection does not need a separate mechanism in PAC/SEC. It follows from Landauer accounting and structural retention:

- Each cycle erases some information and retains some.
- Retained structure is memory and acts as a boundary condition on later cycles (H1, H2).
- An effect that is retained becomes a future cause. Its lineage continues.
- An effect that is erased does not become a future cause. Its lineage ends.

Erasure prunes. Retention propagates. The set of lineages that persist is the selected set.

Coherence acts as fitness. Coherent structures hold together through erasure, so they persist as causes, and over time they become foundational nodes (H8).

Known optimization processes are instances of this loop with different filters:

| Process | Thread | Filter | Retained structure |
|---|---|---|---|
| Natural selection | Organism / gene lineage | Survival and reproduction | Genome |
| Neuroplasticity | Synaptic pathway | Repeated co-activation | Connection weights |
| Gradient descent | Parameter update | Explicit loss function | Model weights |

Gradient descent is the case where the filter is explicit and tuned toward a single objective. Under this view, optimization is not the purpose of the process. It is what a mature, primitive identity does when it acts repeatedly on its own retained output.

### 16.2 Eras and byproducts

Large-scale structure develops in eras. In each era a dominant structure class does most of the compression. Its byproducts, which have low influence during that era, become the foundational nodes of the next era.

Cosmological example:

1. Early era: high temperature, no stable structure.
2. Gas clusters and light.
3. Stars compress matter and produce heavier elements. Stars are the dominant structure class.
4. Heavier elements, released by supernovae, cluster into rocks, comets, and planets. These are byproducts of stellar compression and have little influence on the stellar era.
5. Life forms on planets. A byproduct of the previous era becomes the base of a new kind of structure that could not have been predicted from inside the stellar era.

Technological example (from earlier work on language and technology):

1. Language is the first technology: a system for encoding and passing on information across generations.
2. Technology is language instantiated in matter.
3. Model weights trained by gradient descent are a third round of the same loop, running on the stored output of the first two.

Each layer is a byproduct of the previous layer, and then becomes the new frame.

### 16.3 Hypotheses

**H10 — Selection from erasure.** In the structure-field model, lineage survival is predicted by coherence more strongly than by size or age, with no selection rule added.

**H11 — Foundational nodes of a new era originate as low-influence byproducts of the previous era.** When the dominant structure class changes, the new hubs trace back to elements that had low influence before the transition.

### 16.4 Experiments

#### E11 — Lineage survival

**Setup**
- Tag every structural element with a lineage ID at creation. Children inherit the parent lineage ID with a branch suffix.
- Run the section 15 model for many cycles.

**Measure**
- Survival time per lineage.
- Predictors: coherence at creation, size at creation, age, initial constraint load.

**Pass condition**
- Coherence is the strongest predictor of survival (compare standardized coefficients or feature importance across models; bootstrap CIs).

#### E12 — Era transitions

**Setup**
- Run long simulations. Detect era transitions as changes in the dominant structure class, for example by a change point in the distribution of influence across structure types.

**Measure**
- For hubs after a transition, their influence rank before the transition.

**Pass condition**
- Post-transition hubs come disproportionately from the low-influence tail of the pre-transition distribution, compared with a random draw from the pre-transition population.

### 16.5 Tasks

#### Task 15 — Lineage tagging
- Add lineage IDs to the section 15 model.
- **Done when:** lineage trees can be reconstructed for any run.

#### Task 16 — E11 and E12
- **Done when:** survival predictor table and era-transition origin analysis recorded in `RESULTS.md`.

---

## 17. Program Direction: Theory of Connection and Universal Engine

**Status:** Proposed direction for the repository.

### 17.1 Reframing

Dawn Field Theory is not a theory of everything. Observation from Earth is a small, delayed sample of the universe, and there is not enough information to define what "everything" includes. The framework is a **theory of connection**: a common description of how structure forms, persists, and relates across disparate fields (physics, biology, cognition, language, technology).

This framing is more defensible. It also turns the theory into a program that can be built, used, and tested.

### 17.2 Universal engine

The program is a communication layer between existing domain libraries.

- **Shared representation.** An identity schema: a typed structure, the constraint set it must satisfy, and a coherence score. This is the representation used in section 15.
- **Adapters.** One adapter per existing library. Each adapter translates the library's native objects into the identity schema and back.
- **Engine.** Handles translation and constraint checking between identities. It does not reimplement any domain mathematics. Existing libraries continue to do the computation.

Candidate first libraries (to be confirmed): SymPy (symbolic math), NetworkX (graphs), SciPy (numerics), RDKit (chemistry; links to the structure-language work).

Related work to review before finalizing the schema: applied category theory (for example Catlab.jl), OpenMath, and the Wolfram ecosystem.

### 17.3 Agent tooling

Expose the engine through MCP. Agents pass an identity in and receive a checked result. This removes multi-turn translation and planning work from the agent's context, so more of the context window is available for reasoning. It applies the language-as-compression principle directly: invariant-carrying building blocks replace mechanical context. This benefits both small and large models.

### 17.4 Data from Git history

The open-source repository is itself the dataset. No usage telemetry is required.

| Repository event | Interpretation |
|---|---|
| New adapter or bridge commit | New structure (actualization) |
| Commit parentage | Lineage |
| Reverted or deleted code | Erasure |
| Code that survives and is built on | Retained structure |
| Modules with many dependents | Foundational nodes |
| Dependencies crossing domain adapters | Cross-scope bridges |

This allows the section 15–16 predictions to be tested on real data:

- E8: cross-scope cycles in the dependency graph.
- E9: heavy-tailed influence and core–periphery structure among modules.
- E10: impact of removing high-dependency modules (simulated by dependency-graph analysis, not by deleting code).
- E11: whether coherence (for example test coverage, interface stability) predicts module survival.
- E12: whether new hub modules originate from previously low-influence code.

Optional later addition: opt-in, anonymized runtime usage data, to measure what is used rather than only what is built. Not required for the experiments above.

### 17.5 Tests for the engine

| Test | Definition | Purpose |
|---|---|---|
| Round-trip fidelity | Object → identity → object returns an equivalent object | Adapter correctness |
| Cross-domain consistency | A result translated between domains satisfies the target domain's constraints | Schema validity |
| Cross-domain prediction | A result translated into a distant domain predicts a checkable result there that was not encoded in the input | Main test of the theory of connection |

Round-trip fidelity is required for every adapter. Cross-domain prediction is the result that would show the framework adds information rather than only relabeling it.

### 17.6 Value independent of the full theory

A working translation layer is useful infrastructure even if parts of the theory are wrong. Researchers routinely translate by hand between tools and fields. Each working adapter removes that work. Each failing adapter identifies where the theory needs revision. The program produces value incrementally rather than depending on a single result.

### 17.7 Contribution model

- Small, stable core schema (the foundational node of the project).
- Reference adapters for two to four libraries.
- Clear schema specification and adapter template.
- Domain experts contribute adapters for their own fields.
- Open-source license, public repository, public data.

### 17.8 First steps

1. Survey related work (17.2) and record what the identity schema must do differently.
2. Draft the identity schema specification.
3. Build two adapters for libraries in distant domains (for example NetworkX and RDKit).
4. Implement round-trip and cross-domain consistency tests.
5. Attempt one cross-domain prediction and record the result.
6. Wrap the engine in a minimal MCP server.
7. Publish the repository and adapter template.

### 17.9 Tasks

#### Task 17 — Program charter
- Markdown charter for the repository pivot: scope, schema principles, contribution model, license.
- Sole author: Peter Groom.

#### Task 18 — Schema and first two adapters
- **Done when:** round-trip tests pass for both adapters.

#### Task 19 — Cross-domain prediction attempt
- **Done when:** one prediction attempted and recorded, pass or fail.

#### Task 20 — MCP server
- **Done when:** an agent can call the engine to translate and check an identity between the two adapters.

#### Task 21 — Git-history analysis pipeline
- Extract lineage, erasure, and dependency graphs from the repository history.
- **Done when:** E8–E12 metrics can be computed on the repository itself.

---

## 18. Glossary

| Term | Meaning in this document |
|---|---|
| PAC | Potential Actualization Conservation |
| SEC | Symbolic Entropy Collapse: resolution of superposition into a definite state |
| Reinjection | Introduction of new possibility; the second phase transition in the cycle |
| Retention (*λ*) | Strength with which retained structure biases later steps |
| Structure field (*M*) | Hidden field holding retained, unerased information |
| Obfuscation layer | A level of structure that coarse-grains the level beneath it |
| Effective entropy | Entropy as seen by a collapse at a given layer, after filtering by lower layers |
| Fabric model | Current model: fixed rules, current-state only |
| Thread model | Proposed model: the process weaves, and the woven structure constrains later passes |
| MED | Macro Emergence Dynamics: the DFT component concerned with complexity bounds |
| Scope | The level at which a structure is read; determines whether it is a node or a tree |
| Confluence | The point at which a coherent cluster becomes a single identity at a higher scope |
| Referential injection | Entry of a coherent tree into another tree as a constraint set |
| Coherence (*C*) | Degree to which a node holds together as a single identity |
| Constraint load | Total constraint weight acting on a node from parent structures across scopes |
| Window of limitation | The constraint environment that sets a node's effective laws at a given time |
| Foundational node | Primitive, highly coherent node whose constraints propagate across many scopes |
| Common identity | Node bound by foundational constraints and coherent with peers, but not broadly constraining |
| Lineage | Chain of structure in which retained effects become later causes |
| Era | Period in which one structure class dominates compression |
| Theory of connection | Framing of DFT as a common description of how structure relates across fields, not a theory of everything |
| Universal engine | Program of adapters that translate between existing domain libraries through a shared identity schema |
| Identity schema | Shared representation: typed structure, constraint set, coherence score |
| Adapter | Translator between one library's native objects and the identity schema |

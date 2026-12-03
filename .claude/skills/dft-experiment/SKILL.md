---
name: dft-experiment
description: Create or modify an experiment in dawn-field-theory so it starts from what the corpus already ran, passes the structure validator, and records results honestly. Use when planning a test or exploration, adding an experiment, adding scripts or results to one, writing a journal entry, or pre-registering a claim before running it.
---

# Working on a dawn-field-theory experiment

`STANDARDS.md` is canonical; this is the operational subset plus the traps that have
actually cost time here.

## Before anything: corpus first (STANDARDS §2.0)

**Do not design a test until you know what already ran.** Search, in this order:

```text
lore_search("<the question>")                        # graph: experiments, milestones, pillars
grep -i "<topic>" experiments/EXPERIMENTS.md         # every experiment, generated index
grep -i "<topic>" THEORY_MAP.md theory/corrections.md
```

and read the pillar that governs the question's *shape*: PAC (conservation), SEC (local
collapse), RBF (geometry), MED (bounded emergence: depth ≤ 2 in 2D planes, 3 dimensionally;
emergent structure converges, it does not deepen without bound).

Then write a short preamble at the top of the round's first journal:

- **What exists**: the runs and derivations that touch this question, by path.
- **What they established**, including their failures, which are usually the more informative part.
- **The expected shape**: what the pillars say a correct result looks like.
- **The gap**: the one thing this round adds. If an earlier run is too weak, the round
  *hardens that run* instead of starting fresh.
- **Local or global**: which side the mechanism sits on. A local mechanism with no global
  ledger is expected to run away or flatten. That is a reading, not a refutation.

*Earned by* M16 exp_01 (run 2026-12-03 as M19 Block A3). It registered "≥ 3 levels and
growing", which MED's bounded depth already contradicts, and tested a purely local
refractory with no global term. The refractory saturated everywhere, and the outcome was
written up as a failure of the idea. Both answers were already in the corpus.

## Mode: exploring or predicting

**Default to exploring.** Panels, sweeps, renders; no thresholds and no scores. Write
outcomes as maps: what the system showed, how it fits the previous rounds, what it
suggests next. A formal prediction is a milestone you build into once the room is mapped
(STANDARDS §2.7.8), not the purpose of every round. Failures are registered and kept;
they are where this programme learns the most. Never describe one as the end of a line.

## Where experiments live

`experiments/{milestones,sidecars,studies}/` — the validator covers these three.
`experiments/spikes/` is **exempt by definition** (STANDARDS §3): exploratory, no
structure required, may be promoted later. Do not "fix" a spike into an experiment
unless you are deliberately promoting it.

Never create an experiment outside those four directories.

## Required structure

```
experiment_name/
├── meta.yaml        REQUIRED — experiment root ONLY
├── README.md        REQUIRED — thesis, status, score, key results, FDO link
├── SYNTHESIS.md     recommended — cross-connections
├── core/            reusable modules imported by scripts
├── scripts/         exp_NN_name.py
├── results/         exp_NN_name_YYYYMMDD_HHMMSS.json
└── journals/        YYYY-MM-DD_slug.md
```

**`meta.yaml` goes at the experiment root and nowhere else.** Not in `core/`, `scripts/`,
`results/` or `journals/`. 429 subdirectory copies were a CIP artifact and were removed;
recreating them re-breaks `git log` as a staleness signal.

## meta.yaml has two zones

```yaml
schema_version: "2.1"
directory_name: milestone15
description: "What this directory contains."
title: "Milestone 15: The Representative Problem"   # experiment roots
status: active                                      # active|completed|archived|falsified
era: era4-milestone-stack-2026q2
```

`files:` and `child_directories:` are the **generated zone** — owned by
`tools/update_meta_yamls.py`. Never hand-edit them; the updater round-trips the document
and rewrites only that zone, so your authored fields survive.

## Results are append-only

`results/exp_NN_name_YYYYMMDD_HHMMSS.json`. The timestamp makes every run addressable and
**nothing overwrites a prior run**. If you find yourself replacing a result file, stop —
that is how a disagreeing earlier run disappears.

## Scores are `N/M`, and hardening may lower them

Put the score in the README as `Score: 34/40`. A test that passes for a reason unrelated
to what it guards is tautological and gets **replaced, not counted** — which is why
hardening cycles sometimes reduce a score. M11 went 52 → 49 → 52 and the dip was the
process working. Never tune a test to pass.

A failed experiment is a result. Record it; `theory/corrections.md` is a first-class
artifact.

## Pre-registration (STANDARDS §2.7), only when the round is confirmatory

When a round is deliberately confirmatory, before running: commit hypothesis, quantified
thresholds, and the failure condition, with the next move it names.
Commit outcomes separately, citing the registration hash. **Thresholds are never relaxed
after seeing results.**

**Register invariants, never absolute coordinates.** Registered relations survive;
registered coordinates die. This rule came from Midnight and now governs the whole corpus
— a prediction of "the peak sits at x = 4.2" is worthless where "the ratio of the two
peaks is φ" is testable.

## Silent-failure trap

Two milestone1 scripts once built import paths as expressions, resolved them to
directories that no longer existed, caught the `ImportError`, printed a warning, and
**exited 0 with transcribed values** — a green run reporting numbers nothing had computed.
If a script has a fallback path, make the fallback fail loudly. An undetected failure is
itself a bug.

## Before committing

```bash
python tools/validate_experiment_structure.py    # must print "No errors."
```

Then follow the `dft-repo-gates` skill for the regeneration order — the generators read
the git index, so running them before `git add` produces files that fail CI.

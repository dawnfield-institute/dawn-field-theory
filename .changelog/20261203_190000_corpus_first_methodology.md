# Corpus first; exploration as the default; failure conditions replace kill sentences

**Date**: 2026-12-03
**Type**: documentation

## Summary
Methodology update from Peter after M19 Block A / M16 exp_01. Every round starts from what the corpus
already ran and fills a stated gap; exploration is the default mode and formal prediction is a milestone
to build into; failures are registered and teach, and the "kill sentence" term is retired.

## Changes
### Added
- STANDARDS §2.0 "Corpus before map": search what exists, write the preamble (what exists, what it
  established, expected shape, the gap), harden earlier runs rather than re-running them, declare
  local vs global.
- `dft-experiment` skill: "Before anything: corpus first" and "Mode: exploring or predicting".
### Changed
- STANDARDS §2.7: exploration-default preamble; items 5, 9, 11 reworded as registered failure
  conditions that teach and name the next move.
- MISSION.md, README.md, ROADMAP.md, THEORY_MAP.md, CLAUDE.md: "kill-sentence" → "failure condition"
  in forward-facing text. Sealed registrations and experiment journals are lineage and are unchanged.
- `dft-lore-sync` skill: points its search-first line at the preamble.

## Related
Stacked on `docs/standards-27-registration-lessons` (PR #195). Earned by M16 exp_01 / M19 A3
(2026-12-03).

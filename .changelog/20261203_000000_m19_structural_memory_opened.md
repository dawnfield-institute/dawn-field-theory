# Milestone 19 opened: Structural Memory, the thread model

**Date:** 2026-12-03
**Branch:** `exp/m19-structural-memory`

- `experiments/milestones/milestone19/` opened (Peter's call, 2026-12-02). The founding document
  by Peter Groom is filed verbatim as `journals/2026-12-02_founding_document.md`.
- The README lays out seven blocks (A–G) with modes, the predictions registry and dependencies (M16, M13,
  M14, `landauer_erasure_structure`).
- Calibration (null arms only): `exp_00_instrument_floors`, `exp_00b_sweep_floor`.
- **Block A registration sealed by this commit**: `journals/2026-12-02_blockA_registration.md`
  covers A1 (T1–T3), A2 (T4–T5), and the A3 addendum registering M16 exp_01's previously
  unregistered damping range. Scripts `exp_01_matched_present.py` and `exp_02_hysteresis.py` hold the
  constants byte-equal to §4. Smoke runs had their verdicts withheld.
- The engine is reality-engine `feat/structural-memory-instruments` @ `ed60c1a`.

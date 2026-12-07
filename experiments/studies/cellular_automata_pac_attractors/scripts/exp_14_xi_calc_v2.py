"""Experiment 14: the balance calculation v2 across all 88 inequivalent elementary CA (MAP, no thresholds)

v1 (this study's PACEmbedder: hand-weighted A = 0.5 MI + 0.3 structure + 0.2 blockH, P + A forced to 1) put Rule 110
at P/A = 1.0579; exp_13 found that clustering metric-dependent (theory/corrections.md: the constant is the existence
of a boundary, not its numerical label). v2 is the weight-free information split in fracton.balance (fracton 2.2.0,
spec .spec/balance.spec.md):

    H(next) = H(next | context) + I(context ; next),  P = H(next | context),  A = I(context ; next)

This maps where every rule sits under v2. No target value, no thresholds. All 88 inequivalent rules
(mirror/complement deduplicated; exp_12's Class IV n = 6 was n_eff ~ 3). Random initial condition, width 1000,
1200 steps, the first 200 discarded, 3 seeds.

  v2 at scope 0 (each cell's own past), lag 1      the main reading: b = (P - A)/(P + A)
  v2 at scope 1 (the rule's own neighbourhood)      the degenerate case: P = 0 for every deterministic rule
  damage spreading                                  label-free order/chaos axis: one cell flipped at step 200,
                                                    Hamming fraction to the unflipped run after 300 steps
  v1 under the paper's settings                     beside, for lineage
  Wolfram labels                                    the two tables in this study (ca_simulator and exp_13), as given;
                                                    they disagree on some rules

Needs FRACTON_ROOT at a fracton checkout carrying fracton.balance (2.2.0).
"""
from __future__ import annotations

import hashlib
import json
import os
import statistics
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[4].parent
FRACTON_ROOT = Path(os.environ.get("FRACTON_ROOT", WORKSPACE / "fracton"))
sys.path.insert(0, str(FRACTON_ROOT))
try:
    from fracton.balance import BALANCE_VERSION, balance_reading
    from fracton.balance import eca
    from fracton.balance.legacy import pa_ratio_v1_rule
except ImportError as exc:  # fail loudly: no fallback numbers
    raise SystemExit(f"fracton.balance not importable from {FRACTON_ROOT} ({exc}); set FRACTON_ROOT to fracton >= 2.2.0")

sys.path.insert(0, str(HERE.parent / "core"))
from ca_simulator import RULE_CLASSIFICATIONS  # noqa: E402

EXP13_CLASSES = {
    1: [0, 8, 32, 40, 64, 96, 128, 136, 160, 168, 192, 224, 4, 12, 36, 44, 68, 76, 100, 108, 132, 140, 164, 172, 196,
        204, 228, 236],
    2: [1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15, 19, 23, 24, 25, 26, 27, 28, 29, 33, 34, 35, 37, 38, 42, 43, 46, 50,
        51, 56, 57, 58, 62, 72, 73, 74, 77, 78, 94, 104, 130, 138, 152, 154, 162, 170, 178, 184, 200, 232],
    3: [18, 22, 30, 45, 60, 90, 105, 122, 126, 146, 150, 182],
    4: [41, 54, 106, 110, 124],
}
WIDTH, STEPS, BURN, SEEDS = 1000, 1200, 200, [1, 2, 3]
DAMAGE_AT, DAMAGE_RUN = 200, 300


def equivalents(rule):
    return {rule, eca.mirror(rule), eca.complement(rule), eca.mirror(eca.complement(rule))}


def label(table, rule):
    for r in equivalents(rule):
        if table == "sim" and r in RULE_CLASSIFICATIONS:
            return int(RULE_CLASSIFICATIONS[r])
        if table == "exp13":
            for c, rs in EXP13_CLASSES.items():
                if r in rs:
                    return c
    return None


def damage(rule, seed):
    h = eca.evolve(rule, WIDTH, DAMAGE_AT + 1, init="random", seed=seed)
    a = h[-1].copy(); b = a.copy(); b[WIDTH // 2] ^= 1
    ha = eca.evolve(rule, WIDTH, DAMAGE_RUN, init=a); hb = eca.evolve(rule, WIDTH, DAMAGE_RUN, init=b)
    return float((ha[-1] != hb[-1]).mean())


def read_rule(rule):
    rows = []
    for s in SEEDS:
        h = eca.evolve(rule, WIDTH, STEPS, init="random", seed=1000 * s + rule)[BURN:]
        r0 = balance_reading(h, scope=0, seed=s)
        r1 = balance_reading(h, scope=1, seed=s, shuffle_floor=False)
        rows.append({"P0": r0.P, "A0": r0.A, "H0": r0.H, "b0": r0.b, "ratio0": r0.ratio, "A0_floor": r0.A_floor,
                     "P1": r1.P, "density": float(h.mean()), "damage": damage(rule, 1000 * s + rule)})
    med = {}
    for k in rows[0]:
        vals = [r[k] for r in rows if r[k] is not None and not (isinstance(r[k], float) and np.isnan(r[k]))]
        med[k] = statistics.median(vals) if vals else None
    return {"rule": rule, "equivalents": sorted(equivalents(rule)), "class_sim": label("sim", rule),
            "class_exp13": label("exp13", rule), "v1_pa_ratio": pa_ratio_v1_rule(rule), "seeds": rows, "median": med}


def main():
    rules = eca.inequivalent_rules()
    out = [read_rule(r) for r in rules]
    print(f"{'rule':>5} {'sim':>4} {'e13':>4} {'b0':>8} {'P0':>7} {'A0':>7} {'H0':>6} {'P1':>8} {'damage':>7} {'v1 P/A':>8}")
    for o in sorted(out, key=lambda o: (o["median"]["b0"] if o["median"]["b0"] is not None else -9)):
        m = o["median"]
        fmt = lambda v, f: (f % v) if v is not None else "  nan"  # noqa: E731
        print(f"{o['rule']:>5} {str(o['class_sim'] or '-'):>4} {str(o['class_exp13'] or '-'):>4} {fmt(m['b0'], '%+8.3f')} "
              f"{fmt(m['P0'], '%7.3f')} {fmt(m['A0'], '%7.3f')} {fmt(m['H0'], '%6.3f')} {fmt(m['P1'], '%8.1e')} "
              f"{fmt(m['damage'], '%7.3f')} {o['v1_pa_ratio']:8.3f}", flush=True)
    by_class = {}
    for table in ("class_sim", "class_exp13"):
        by_class[table] = {}
        for c in (1, 2, 3, 4):
            bs = [o["median"]["b0"] for o in out if o[table] == c and o["median"]["b0"] is not None]
            ds = [o["median"]["damage"] for o in out if o[table] == c]
            if bs:
                by_class[table][c] = {"n": len(bs), "b0_median": statistics.median(bs), "b0_min": min(bs),
                                      "b0_max": max(bs), "damage_median": statistics.median(ds)}
                print(f"{table:12} class {c}: n {len(bs):2} b0 median {statistics.median(bs):+.3f} "
                      f"[{min(bs):+.3f}, {max(bs):+.3f}] damage {statistics.median(ds):.3f}", flush=True)
    p1max = max(abs(o["median"]["P1"]) for o in out)
    print(f"scope-1 degeneracy: max |P| over all rules = {p1max:.2e}", flush=True)
    git = lambda p: subprocess.run(["git", "rev-parse", "HEAD"], cwd=p, capture_output=True).stdout.decode().strip()  # noqa: E731
    payload = json.dumps({"experiment": "CA exp_14 balance calc v2 across all 88 ECA (map)", "mode": "explore",
                          "balance_version": BALANCE_VERSION, "fracton_commit": git(FRACTON_ROOT), "fracton_root": str(FRACTON_ROOT),
                          "dft_commit": git(HERE), "width": WIDTH, "steps": STEPS, "burn": BURN, "seeds": SEEDS,
                          "damage": {"at": DAMAGE_AT, "run": DAMAGE_RUN}, "rules": out, "by_class": by_class,
                          "scope1_max_abs_P": p1max}, indent=1, default=float)
    out_p = HERE.parent / "results" / f"exp_14_xi_calc_v2_{datetime.now():%Y%m%d_%H%M%S}.json"
    out_p.write_text(payload)
    print(f"wrote {out_p}  sha256={hashlib.sha256(payload.encode()).hexdigest()}")


if __name__ == "__main__":
    main()

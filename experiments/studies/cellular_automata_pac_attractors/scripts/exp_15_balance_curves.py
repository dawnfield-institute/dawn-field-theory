"""Experiment 15: the balance as a curve over observers, across all 88 inequivalent elementary CA (MAP, no thresholds)

exp_14 read v2 at one point per rule. P at scope 0 (the cell's own past) separated stationary from moving, P at the
rule's own scope was 0 for every rule, and no scope put Class IV at a boundary that damage spreading shows is real.
Peter (2026-12-07): complexity is "not a dial", it is chaos encoded with structure. fracton.balance 2.1.0
(fracton 2.3.0) reads P for any space-time stencil, so the observer can be grown and P read as a curve:

  depth    own history k = 1..10: P(k), the conditional-entropy curve along the cell's own column. Descriptives:
           drop = P(1) - P(10); half depth (first k with P(k) <= P(1) - drop/2); E = sum_k (P(k) - P(10)), the
           weight-free excess-entropy reading over this depth range
  space    one-step stencils {0}, {-1}, {+1}, {-1,0}, {0,+1}, {-1,+1}, and {-1,0,+1} as the degeneracy check
  frame    own history depth 1..4 in frames v = -2..2 (stencil (j, v(j+1))); the frame that minimises P

  finite size  the depth curve again at width 4000 (seed 1). On a ring of width W a trajectory can hold far fewer
           independent bits than its W x T samples: a pure shift holds only ~W, so deep contexts repeat and P
           falls for that reason alone. Where P(k) at width 1000 and 4000 differ, the curve is the lattice's.
           Half depth is reported only where drop > 0.01 bits (a declared estimation guard, not a threshold).

Same simulation as exp_14 (width 1000, 1200 steps, first 200 discarded, seeds 1-3 with sim seed 1000 s + rule).
Determinism check: the depth-1 rest-frame reading reproduces exp_14's b0 exactly per seed. Damage spreading and the
two label tables are joined from exp_14's results. Needs FRACTON_ROOT at fracton >= 2.3.0.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import statistics
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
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
except ImportError as exc:  # fail loudly: no fallback numbers
    raise SystemExit(f"fracton.balance not importable from {FRACTON_ROOT} ({exc}); set FRACTON_ROOT to fracton >= 2.3.0")
if tuple(int(x) for x in BALANCE_VERSION.split(".")) < (2, 1, 0):
    raise SystemExit(f"fracton.balance {BALANCE_VERSION} at {FRACTON_ROOT} has no stencils; need >= 2.1.0")

spec = importlib.util.spec_from_file_location("e14", HERE / "exp_14_xi_calc_v2.py")
e14 = importlib.util.module_from_spec(spec); spec.loader.exec_module(e14)
WIDTH, STEPS, BURN, SEEDS = e14.WIDTH, e14.STEPS, e14.BURN, e14.SEEDS
EXP14 = HERE.parent / "results" / "exp_14_xi_calc_v2_20261207_185409.json"

DEPTHS = list(range(1, 11))
SPACE = {"0": [(0, 0)], "-1": [(0, -1)], "+1": [(0, 1)], "-1,0": [(0, -1), (0, 0)], "0,+1": [(0, 0), (0, 1)],
         "-1,+1": [(0, -1), (0, 1)], "-1,0,+1": [(0, -1), (0, 0), (0, 1)]}
FRAMES, FRAME_DEPTHS = [-2, -1, 0, 1, 2], [1, 2, 3, 4]
WIDE, DROP_GUARD = 4000, 0.01


def _nan(x):
    return x is None or (isinstance(x, float) and math.isnan(x))


def _read(h, stencil, seed):
    r = balance_reading(h, stencil=stencil, seed=seed)
    return {"P": r.P, "A": r.A, "H": r.H, "b": r.b, "A_floor": r.A_floor, "n_contexts": r.n_contexts_seen,
            "n_samples": r.n_samples}


def curve_stats(P):
    drop = P[0] - P[-1]
    E = float(sum(p - P[-1] for p in P))
    half = next((k for k, p in zip(DEPTHS, P) if p <= P[0] - drop / 2), None) if drop > DROP_GUARD else None
    return {"drop": float(drop), "E": E, "half_depth": half}


def read_rule(rule):
    seeds = []
    for s in SEEDS:
        h = eca.evolve(rule, WIDTH, STEPS, init="random", seed=1000 * s + rule)[BURN:]
        depth = [_read(h, [(j, 0) for j in range(k)], s) for k in DEPTHS]
        space = {name: _read(h, st, s) for name, st in SPACE.items()}
        frame = {str(v): [_read(h, [(j, v * (j + 1)) for j in range(d)], s) for d in FRAME_DEPTHS] for v in FRAMES}
        P = [d["P"] for d in depth]
        best = []
        for i, d in enumerate(FRAME_DEPTHS):
            v_best = min(FRAMES, key=lambda v: (frame[str(v)][i]["P"], abs(v)))
            best.append({"depth": d, "v": v_best, "P": frame[str(v_best)][i]["P"], "P_rest": frame["0"][i]["P"]})
        seeds.append({"seed": s, "depth": depth, "space": space, "frame": frame, "frame_best": best,
                      "curve": curve_stats(P), "b0": depth[0]["b"],
                      "deepest_contexts_per_sample": depth[-1]["n_contexts"] / depth[-1]["n_samples"]})
    hw = eca.evolve(rule, WIDE, STEPS, init="random", seed=1000 * SEEDS[0] + rule)[BURN:]
    wide = [_read(hw, [(j, 0) for j in range(k)], SEEDS[0]) for k in DEPTHS]
    seeds[0]["depth_wide"] = wide
    print(f"rule {rule:3d}: P(k) {' '.join(f'{p:.3f}' for p in [d['P'] for d in seeds[0]['depth']])}", flush=True)
    return rule, seeds


def med(xs):
    xs = [x for x in xs if not _nan(x)]
    return statistics.median(xs) if xs else None


def main():
    e14res = {o["rule"]: o for o in json.loads(EXP14.read_text())["rules"]}
    rules = eca.inequivalent_rules()
    with ProcessPoolExecutor(max_workers=8) as ex:
        out = dict(ex.map(read_rule, rules))
    mism = []
    for rule, seeds in out.items():
        for row, ref in zip(seeds, e14res[rule]["seeds"]):
            a, b = row["b0"], ref["b0"]
            if not ((_nan(a) and _nan(b)) or a == b):
                mism.append((rule, row["seed"], a, b))
    if mism:
        raise SystemExit(f"determinism check failed: depth-1 b0 differs from exp_14 for {mism[:5]}")
    print("determinism check: depth-1 b0 equals exp_14 for every rule and seed", flush=True)

    rows = []
    for rule in rules:
        seeds, ref = out[rule], e14res[rule]
        m = {"P_depth": [med(s["depth"][i]["P"] for s in seeds) for i in range(len(DEPTHS))],
             "H": med(s["depth"][0]["H"] for s in seeds),
             "drop": med(s["curve"]["drop"] for s in seeds), "E": med(s["curve"]["E"] for s in seeds),
             "half_depth": med(s["curve"]["half_depth"] for s in seeds),
             "P_space": {n: med(s["space"][n]["P"] for s in seeds) for n in SPACE},
             "frame_best_P": [med(s["frame_best"][i]["P"] for s in seeds) for i in range(len(FRAME_DEPTHS))],
             "frame_best_v": [statistics.mode(s["frame_best"][i]["v"] for s in seeds) for i in range(len(FRAME_DEPTHS))],
             "deepest_contexts_per_sample": max(s["deepest_contexts_per_sample"] for s in seeds),
             "P_depth_wide_seed1": [d["P"] for d in seeds[0]["depth_wide"]],
             "P_depth_seed1": [d["P"] for d in seeds[0]["depth"]],
             "damage": ref["median"]["damage"]}
        rows.append({"rule": rule, "class_sim": ref["class_sim"], "class_exp13": ref["class_exp13"], "seeds": seeds,
                     "median": m})

    print(f"\n{'rule':>4} {'e13':>3} {'dmg':>6} {'H':>5} {'P1':>6} {'P2':>6} {'P4':>6} {'P10':>6} {'drop':>6} {'E':>6} "
          f"{'half':>4} {'P10w':>6} {'P-1':>6} {'P+1':>6} {'P-1+1':>6} {'Pfr4':>6} {'v4':>3}")
    for r in sorted(rows, key=lambda r: (r["class_exp13"] or 9, r["median"]["damage"])):
        m = r["median"]; P = m["P_depth"]
        f = lambda v, w=6, p=3: f"{v:{w}.{p}f}" if v is not None else " " * (w - 3) + "nan"  # noqa: E731
        print(f"{r['rule']:4d} {str(r['class_exp13'] or '-'):>3} {f(m['damage'])} {f(m['H'], 5, 2)} {f(P[0])} {f(P[1])} "
              f"{f(P[3])} {f(P[9])} {f(m['drop'])} {f(m['E'])} {str(m['half_depth'] or '-'):>4} {f(m['P_depth_wide_seed1'][9])} "
              f"{f(m['P_space']['-1'])} {f(m['P_space']['+1'])} {f(m['P_space']['-1,+1'])} {f(m['frame_best_P'][3])} "
              f"{m['frame_best_v'][3]:>3d}", flush=True)
    by_class = {}
    for c in (1, 2, 3, 4):
        rs = [r["median"] for r in rows if r["class_exp13"] == c]
        if not rs:
            continue
        q = lambda key: med(x[key] for x in rs)  # noqa: E731
        by_class[c] = {"n": len(rs), "drop": q("drop"), "E": q("E"), "half_depth": q("half_depth"),
                       "P1": med(x["P_depth"][0] for x in rs), "P10": med(x["P_depth"][9] for x in rs),
                       "frame_best_P4": med(x["frame_best_P"][3] for x in rs), "damage": q("damage")}
        print(f"class {c}: {by_class[c]}", flush=True)
    p_deg = max(abs(s["space"]["-1,0,+1"]["P"]) for r in rows for s in r["seeds"])
    print(f"degeneracy check: max |P| at {{-1,0,+1}} = {p_deg:.2e}", flush=True)

    git = lambda p: subprocess.run(["git", "rev-parse", "HEAD"], cwd=p, capture_output=True).stdout.decode().strip()  # noqa: E731
    payload = json.dumps({"experiment": "CA exp_15 balance curves over observers, 88 ECA (map)", "mode": "explore",
                          "balance_version": BALANCE_VERSION, "fracton_commit": git(FRACTON_ROOT),
                          "dft_commit": git(HERE), "width": WIDTH, "steps": STEPS, "burn": BURN, "seeds": SEEDS,
                          "depths": DEPTHS, "wide": WIDE, "drop_guard": DROP_GUARD, "space": SPACE, "frames": FRAMES, "frame_depths": FRAME_DEPTHS,
                          "joined_from": EXP14.name, "rules": rows, "by_class": by_class,
                          "degeneracy_max_abs_P": p_deg}, indent=1, default=float)
    out_p = HERE.parent / "results" / f"exp_15_balance_curves_{datetime.now():%Y%m%d_%H%M%S}.json"
    out_p.write_text(payload)
    print(f"wrote {out_p}  sha256={hashlib.sha256(payload.encode()).hexdigest()}")


if __name__ == "__main__":
    main()

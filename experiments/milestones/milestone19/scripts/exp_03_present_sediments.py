"""M19 exp_03: does the present sediment into memory? (EXPLORATION, not a scored bar)

Follow-up to A1 T2 (journals/2026-12-03_blockA1_outcomes.md, "Reading"). The present's influence
on the future E-I grew over 4000 ticks while the past's held flat. The reading: a swapped present
keeps writing, and what it writes becomes memory. Stated before running:

  - present-swap arm: rms(M_present - M_own) / rms(M_own) grows steadily with t;
  - past-swap arm:    rms(M_past - M_own) / rms(M_own) stays flat (A1 T3: 0.94 retained).

Also recorded: whether the present arm's M drifts toward history B's own M (the donor of the
present), i.e. whether the present writes B's memory into A.

Uses A1's machinery (exp_01_matched_present.py) unchanged: same bases, swaps and paired noise.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import statistics
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("a1", HERE / "exp_01_matched_present.py")
a1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(a1)
torch = a1.torch

PAIRS = [(1, 2), (2, 3), (3, 4), (4, 5)]
NSEEDS = 3
EVERY = 400


def corr(x, y) -> float:
    x = x - x.mean()
    y = y - y.mean()
    return float((x * y).sum() / (x.pow(2).sum().sqrt() * y.pow(2).sum().sqrt()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    nu, nv = a1.GRID
    T, K, pairs, nseeds = a1.A1_T, a1.A1_K, PAIRS, NSEEDS
    if args.smoke:
        nu, nv, T, K, pairs, nseeds = 32, 8, 100, 800, [(1, 2)], 1

    hist = sorted({h for p in pairs for h in p})
    bases = {}
    for s in hist:
        e = a1.make(s, nu, nv)
        e.run(T)
        bases[s] = e

    out_pairs = []
    for a, b in pairs:
        A, B = bases[a], bases[b]
        runs = []
        for k in range(nseeds):
            seed = 30_000 + 100 * a + k  # A1's seed scheme
            eng = {"own": A.clone(), "past": a1.past_swap(A, B), "present": a1.present_swap(A, B),
                   "B": B.clone()}
            for e in eng.values():
                e.config.rng.manual_seed(seed)
            traj = []
            for t in range(1, K + 1):
                for e in eng.values():
                    e.tick()
                if t % EVERY == 0 or t == K:
                    Mo = eng["own"].state.M
                    traj.append({
                        "t": t,
                        "imp_M_past": a1.rms(eng["past"].state.M - Mo) / a1.rms(Mo),
                        "imp_M_present": a1.rms(eng["present"].state.M - Mo) / a1.rms(Mo),
                        "corr_Mpresent_minus_own_vs_B_minus_own": corr(
                            eng["present"].state.M - Mo, eng["B"].state.M - Mo),
                        "imp_diseq_present": a1.rms(
                            (eng["present"].state.E - eng["present"].state.I)
                            - (eng["own"].state.E - eng["own"].state.I))
                        / a1.rms(eng["own"].state.E - eng["own"].state.I),
                    })
            runs.append({"seed": seed, "traj": traj})
            print(f"pair {a}->{b} seed {k} done", flush=True)
        out_pairs.append({"A": a, "B": b, "runs": runs})

    ts = [r["t"] for r in out_pairs[0]["runs"][0]["traj"]]
    summary = []
    for i, t in enumerate(ts):
        row = {"t": t}
        for key in ("imp_M_past", "imp_M_present", "corr_Mpresent_minus_own_vs_B_minus_own",
                    "imp_diseq_present"):
            row[key] = statistics.median(r["traj"][i][key] for p in out_pairs for r in p["runs"])
        summary.append(row)
        print(" ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()))

    if args.smoke:
        print("smoke OK")
        return
    out = {"experiment": "M19 exp_03 present sediments (exploration)", "mode": "explore",
           "re_commit": a1.git_rev(a1.RE_ROOT), "dft_commit": a1.git_rev(HERE),
           "torch": torch.__version__, "grid": [nu, nv], "T": T, "K": K, "pairs": pairs,
           "noise_seeds": nseeds, "summary": summary, "per_pair": out_pairs}
    payload = json.dumps(out, indent=1)
    res = HERE.parent / "results" / f"exp_03_present_sediments_{datetime.now():%Y%m%d_%H%M%S}.json"
    res.write_text(payload)
    print(f"wrote {res}  sha256={hashlib.sha256(payload.encode()).hexdigest()}")


if __name__ == "__main__":
    main()

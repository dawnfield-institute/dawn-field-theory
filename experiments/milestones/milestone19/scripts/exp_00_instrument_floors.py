"""M19 exp_00 — instrument floors for Block A (STANDARDS §2.7.10: measure before setting a bar).

Mode: CALIBRATION. This script measures the null arms only. It never runs a memory swap
forward, so it cannot leak A1's effect into A1's bar.

Measured:
  1. Exactness: a same-seed clone of a running engine continues bit-identically.
  2. Noise floor D_noise(t): two clones of ONE engine at tick T, reseeded with different
     noise seeds, run forward. RMS distance of E−I (and of M) against ticks since the split.
     Any A1 effect must be read against this curve.
  3. Swap size: how different M is between two independent histories at tick T, once
     rescaled to the same total (so a swap changes the SHAPE of memory, not its amount, and
     the PAC ledger is untouched). Reported as RMS(M_A − M_B_rescaled) / RMS(M_A).
  4. Cost: seconds per tick on this machine, for sizing N.

Canonical 16-operator pipeline, CPU, float64. Reality-engine is imported from RE_ROOT
(default: the structural-memory instruments worktree). A missing engine fails loudly.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[5]  # .../core_workspace (scripts→m19→milestones→experiments→repo→worktrees)
RE_ROOT = Path(os.environ.get("RE_ROOT", WORKSPACE / "worktrees" / "re-structural-memory"))
if not (RE_ROOT / "src" / "v3" / "engine" / "engine.py").exists():
    raise SystemExit(f"reality-engine not found at {RE_ROOT} — set RE_ROOT")
sys.path.insert(0, str(RE_ROOT))

import torch  # noqa: E402

from src.v3.engine.config import SimulationConfig  # noqa: E402
from src.v3.engine.engine import Engine  # noqa: E402
from src.v3.engine.pipelines import build_canonical_pipeline  # noqa: E402

if not hasattr(Engine, "clone"):
    raise SystemExit("this reality-engine has no Engine.clone — needs feat/structural-memory-instruments")

CPU = torch.device("cpu")


def make(seed: int, nu: int, nv: int) -> Engine:
    torch.manual_seed(seed)
    eng = Engine(config=SimulationConfig(nu=nu, nv=nv, device=CPU, seed=seed),
                 pipeline=build_canonical_pipeline())
    eng.initialize("big_bang")
    return eng


def rms(x: torch.Tensor) -> float:
    return float(x.pow(2).mean().sqrt())


def git_rev(path: Path) -> str:
    r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=path, capture_output=True, text=True)
    return r.stdout.strip() or "unknown"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nu", type=int, default=128)
    ap.add_argument("--nv", type=int, default=32)
    ap.add_argument("--T", type=int, default=2000, help="history length before the split")
    ap.add_argument("--K", type=int, default=2000, help="ticks observed after the split")
    ap.add_argument("--every", type=int, default=100)
    ap.add_argument("--hist-seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--noise-pairs", type=int, default=4)
    args = ap.parse_args()

    out: dict = {"config": vars(args), "re_root": str(RE_ROOT), "re_commit": git_rev(RE_ROOT),
                 "dft_commit": git_rev(HERE), "torch": torch.__version__, "per_history": []}

    t0 = time.perf_counter()
    engines = {}
    for s in args.hist_seeds:
        e = make(s, args.nu, args.nv)
        e.run(args.T)
        engines[s] = e
    sec_per_tick = (time.perf_counter() - t0) / (args.T * len(args.hist_seeds))
    out["sec_per_tick"] = sec_per_tick

    for s, base in engines.items():
        rec: dict = {"history_seed": s}

        # 1. exactness
        a, b = base.clone(), base.clone()
        a.run(50)
        b.run(50)
        rec["clone_exact"] = bool(torch.equal(a.state.M, b.state.M) and torch.equal(a.state.E, b.state.E))

        # 2. noise floor
        curves = []
        for k in range(args.noise_pairs):
            x, y = base.clone(), base.clone()
            x.config.rng.manual_seed(10_000 + 2 * k)
            y.config.rng.manual_seed(10_000 + 2 * k + 1)
            c = {"t": [], "d_diseq": [], "d_M": [], "rms_diseq": [], "rms_M": []}
            for t in range(1, args.K + 1):
                x.tick()
                y.tick()
                if t % args.every == 0:
                    dx = x.state.E - x.state.I
                    dy = y.state.E - y.state.I
                    c["t"].append(t)
                    c["d_diseq"].append(rms(dx - dy))
                    c["d_M"].append(rms(x.state.M - y.state.M))
                    c["rms_diseq"].append(rms(dx))
                    c["rms_M"].append(rms(x.state.M))
            curves.append(c)
        rec["noise_floor"] = curves

        # 3. swap size against every other history
        sizes = {}
        Ma = base.state.M
        for s2, other in engines.items():
            if s2 == s:
                continue
            Mb = other.state.M * (Ma.sum() / other.state.M.sum())
            sizes[str(s2)] = rms(Ma - Mb) / rms(Ma)
        rec["swap_rel_rms"] = sizes
        rec["M_total"] = float(Ma.sum())
        out["per_history"].append(rec)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    res = HERE.parent / "results" / f"exp_00_instrument_floors_{stamp}.json"
    payload = json.dumps(out, indent=1)
    res.write_text(payload)
    print(f"wrote {res}  sha256={hashlib.sha256(payload.encode()).hexdigest()[:16]}")
    print(f"sec/tick {sec_per_tick:.4f}")
    for rec in out["per_history"]:
        c = rec["noise_floor"]
        last = [(ci["d_diseq"][-1] / max(ci["rms_diseq"][-1], 1e-30), ci["d_M"][-1] / max(ci["rms_M"][-1], 1e-30)) for ci in c]
        first = [(ci["d_diseq"][0] / max(ci["rms_diseq"][0], 1e-30), ci["d_M"][0] / max(ci["rms_M"][0], 1e-30)) for ci in c]
        print(f"hist {rec['history_seed']}: clone_exact={rec['clone_exact']}  "
              f"noise rel-dist diseq/M  @t={c[0]['t'][0]}: {[f'{a:.3g}/{b:.3g}' for a, b in first]}  "
              f"@t={c[0]['t'][-1]}: {[f'{a:.3g}/{b:.3g}' for a, b in last]}  "
              f"swap rel-rms {{{', '.join(f'{k}: {v:.3g}' for k, v in rec['swap_rel_rms'].items())}}}")


if __name__ == "__main__":
    main()

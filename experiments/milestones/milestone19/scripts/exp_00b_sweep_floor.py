"""M19 exp_00b — resolution floor for A2's loop area (STANDARDS §2.7.10).

Mode: CALIBRATION, null arm only. Two clones of one settled engine, reseeded differently,
each ramped UP the same control schedule. Direction is identical, so any 'area' between
them is noise. The up/down effect arm is never run here.

Control: config.noise_scale. Order parameter: 1 − H(M)/H_max, with H the Shannon entropy of
M (structure.shannon_entropy, selftested) and H_max = log2(cells). Repeated across the
retention dial (deactualization_rate), since the floor may depend on it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[5]
RE_ROOT = Path(os.environ.get("RE_ROOT", WORKSPACE / "worktrees" / "re-structural-memory"))
if not (RE_ROOT / "src" / "v3" / "engine" / "engine.py").exists():
    raise SystemExit(f"reality-engine not found at {RE_ROOT} — set RE_ROOT")
sys.path.insert(0, str(RE_ROOT))
sys.path.insert(0, str(RE_ROOT / "proof_of_concepts" / "v4"))

import torch  # noqa: E402

from src.v3.engine.config import SimulationConfig  # noqa: E402
from src.v3.engine.engine import Engine  # noqa: E402
from src.v3.engine.pipelines import build_canonical_pipeline  # noqa: E402
from harness import loop_area  # noqa: E402
from structure import shannon_entropy  # noqa: E402

CPU = torch.device("cpu")


def order(eng) -> float:
    n = eng.state.M.numel()
    return 1.0 - shannon_entropy(eng.state.M) / math.log2(n)


def ramp(eng, values, settle):
    out = []
    for v in values:
        eng.config.noise_scale = v
        eng.run(settle)
        out.append(order(eng))
    return out


def git_rev(path: Path) -> str:
    r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=path, capture_output=True, text=True)
    return r.stdout.strip() or "unknown"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nu", type=int, default=128)
    ap.add_argument("--nv", type=int, default=32)
    ap.add_argument("--T", type=int, default=2000)
    ap.add_argument("--settle", type=int, default=200)
    ap.add_argument("--values", type=float, nargs="+",
                    default=[0.0, 0.005, 0.01, 0.02, 0.04, 0.08])
    ap.add_argument("--deact", type=float, nargs="+", default=[0.25, 0.025, 0.0025])
    ap.add_argument("--hist-seeds", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--pairs", type=int, default=3)
    args = ap.parse_args()

    out = {"config": vars(args), "re_commit": git_rev(RE_ROOT), "dft_commit": git_rev(HERE),
           "rows": []}
    for d in args.deact:
        for s in args.hist_seeds:
            torch.manual_seed(s)
            base = Engine(config=SimulationConfig(nu=args.nu, nv=args.nv, device=CPU, seed=s,
                                                  deactualization_rate=d),
                          pipeline=build_canonical_pipeline())
            base.initialize("big_bang")
            base.run(args.T)
            for k in range(args.pairs):
                x, y = base.clone(), base.clone()
                x.config.rng.manual_seed(20_000 + 2 * k)
                y.config.rng.manual_seed(20_000 + 2 * k + 1)
                a = ramp(x, args.values, args.settle)
                b = ramp(y, args.values, args.settle)
                area = loop_area(args.values, a, b)
                out["rows"].append({"deact": d, "hist": s, "pair": k, "up_a": a, "up_b": b,
                                    "null_area": area})
                print(f"deact={d:<7} hist={s} pair={k}  null area {area:+.3e}  "
                      f"order range {min(a):.4f}..{max(a):.4f}", flush=True)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    res = HERE.parent / "results" / f"exp_00b_sweep_floor_{stamp}.json"
    payload = json.dumps(out, indent=1)
    res.write_text(payload)
    print(f"wrote {res}  sha256={hashlib.sha256(payload.encode()).hexdigest()[:16]}")


if __name__ == "__main__":
    main()

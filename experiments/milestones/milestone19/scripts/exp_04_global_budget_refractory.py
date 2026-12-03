"""M19 exp_04: a refractory held by a global budget (EXPLORATION — no thresholds, no scores).

Preamble and reasoning: journals/2026-12-03_exp04_global_budget_refractory.md.

Arms (128x32, 3000 ticks, seeds 1-3, the A3 operator's Xi growth):
  control            refractory pipeline at damping 0 (bit-identical to canonical)
  local_d{1,3}       the A3 local refractory, cap 2.0, damping {1, 3} x 0.05
  budget_k{..}_d{..} no cap; field-wide excess sum(R-1) held to kappa*cells by rescaling,
                     kappa in {0.1, 0.25, 0.5, 1.0}, damping {1, 3} x 0.05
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

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[5]
RE_ROOT = Path(os.environ.get("RE_ROOT", WORKSPACE / "worktrees" / "re-structural-memory"))
sys.path.insert(0, str(RE_ROOT))
sys.path.insert(0, str(RE_ROOT / "proof_of_concepts" / "v4"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from src.v3.engine.config import SimulationConfig  # noqa: E402
from src.v3.engine.engine import Engine  # noqa: E402
from src.v3.engine.pipelines import build_refractory_pipeline  # noqa: E402
from structure import coarse_grain_stack, correlation_length, percolation, web_metrics  # noqa: E402

if not hasattr(SimulationConfig, "__dataclass_fields__") or \
        "refractory_budget" not in SimulationConfig.__dataclass_fields__:
    raise SystemExit("reality-engine lacks refractory_budget — needs feat/structural-memory-instruments")

GRID = (128, 32); TICKS = 3000; SEEDS = [1, 2, 3]; THR = 0.05
CPU = torch.device("cpu")
ARMS = {"control": dict(refractory_damping=0.0),
        "local_d1": dict(refractory_damping=1 * THR),
        "local_d3": dict(refractory_damping=3 * THR)}
for k in (0.1, 0.25, 0.5, 1.0):
    for d in (1, 3):
        ARMS[f"budget_k{k}_d{d}"] = dict(refractory_damping=d * THR, refractory_budget=k,
                                         refractory_cap=float("inf"))


def connectivity_at_occupancy(F, q):
    """exp_31's instrument (reality-engine 5f5d690), inlined: largest component of the densest q."""
    m = np.asarray(F, float).ravel()
    k = int(np.floor(q * m.size))
    order = np.argsort(-m, kind="stable")[:k]
    mask = np.zeros(m.size); mask[order] = 1.0
    return percolation(mask.reshape(np.asarray(F).shape), overdensity=0.5)


def xi_by_depth(F, depth=3):
    return [correlation_length(L, axis=0, periodic=True) for L in coarse_grain_stack(F, depth)]


def corr(a, b):
    a = a - a.mean(); b = b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def confluence_image(F):
    nu = F.shape[0]
    return np.roll(F, -nu // 2, axis=0)[:, ::-1]


def measure(M):
    w = web_metrics(M)
    return {"void": w["void"], "cv": w["cv"], "xi_u": w["xi_u"], "percolation": w["percolation"],
            "conn_q05": connectivity_at_occupancy(M, 0.05), "conn_q20": connectivity_at_occupancy(M, 0.20),
            "xi_by_depth": xi_by_depth(M), "corr_confluence": corr(M, confluence_image(M))}


def run(seed, cfg):
    torch.manual_seed(seed)
    e = Engine(config=SimulationConfig(nu=GRID[0], nv=GRID[1], device=CPU, seed=seed, **cfg),
               pipeline=build_refractory_pipeline())
    e.initialize("big_bang")
    M100 = None
    for t in range(1, TICKS + 1):
        e.tick()
        if t == 100:
            M100 = e.state.M.numpy().astype(float).copy()
    s = e.state
    M, R, n = (x.numpy().astype(float) for x in (s.M, s.R, s.n))
    return {"M": M, "M100": M100, "R": R, "n": n,
            "finite": bool(np.isfinite(M).all()),
            "R_cv": float(R.std() / R.mean()), "R_excess_mean": float((R - 1).mean()),
            "R_max": float(R.max()), "budget_scale": float(s.metrics.get("refractory_budget_scale", 1.0)),
            "n_median": float(np.median(n)), "pac_total": float(s.pac_total)}


def main():
    st = subprocess.run([sys.executable, str(RE_ROOT / "proof_of_concepts" / "v4" / "structure.py")],
                        cwd=RE_ROOT, capture_output=True)
    if st.returncode != 0:
        raise SystemExit("structure.py selftest failed")
    rng = np.random.default_rng(0)
    white = [measure(np.abs(rng.standard_normal(GRID))) for _ in range(20)]
    white_ref = {k: statistics.mean(w[k] for w in white) for k in ("void", "cv", "xi_u", "conn_q05", "conn_q20")}
    white_ref["xi_by_depth"] = [statistics.mean(w["xi_by_depth"][i] for w in white) for i in range(4)]

    runs, keep = {}, {}
    for name, cfg in ARMS.items():
        runs[name] = []
        for s in SEEDS:
            r = run(s, cfg)
            keep[(name, s)] = r
            runs[name].append({"seed": s, **{k: v for k, v in r.items() if k not in ("M", "M100", "R", "n")},
                               **measure(r["M"])})
            print(f"{name} seed {s}", flush=True)
    for name in ARMS:
        for row in runs[name]:
            c, a = keep[("control", row["seed"])], keep[(name, row["seed"])]
            row["corr_M_vs_control_t100"] = corr(a["M100"], c["M100"])
            row["corr_M_vs_control_t3000"] = corr(a["M"], c["M"])

    summary = {}
    keys = ["void", "cv", "xi_u", "conn_q05", "conn_q20", "corr_confluence", "R_cv", "R_excess_mean",
            "budget_scale", "n_median", "corr_M_vs_control_t100", "corr_M_vs_control_t3000"]
    for name in ARMS:
        summary[name] = {k: statistics.median(r[k] for r in runs[name]) for k in keys}
        summary[name]["xi_by_depth"] = [statistics.median(r["xi_by_depth"][i] for r in runs[name]) for i in range(4)]
    print("white", {k: (round(v, 3) if isinstance(v, float) else [round(x, 3) for x in v]) for k, v in white_ref.items()})
    for name, sm in summary.items():
        print(f"{name:18} " + " ".join(f"{k}={sm[k]:.3f}" for k in keys) +
              " xi_depth=" + ",".join(f"{x:.2f}" for x in sm["xi_by_depth"]))

    fig, axes = plt.subplots(len(ARMS), 2, figsize=(9, 1.6 * len(ARMS)))
    for i, name in enumerate(ARMS):
        r = keep[(name, SEEDS[0])]
        for j, (lab, F, cm) in enumerate([("M", r["M"], "magma"), ("R", r["R"], "viridis")]):
            ax = axes[i, j]
            ax.imshow(F.T, origin="lower", aspect="auto", cmap=cm, interpolation="nearest")
            ax.set_title(f"{name}: {lab}", fontsize=7); ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout()

    git = lambda p: subprocess.run(["git", "rev-parse", "HEAD"], cwd=p, capture_output=True).stdout.decode().strip()  # noqa: E731
    out = {"experiment": "M19 exp_04 global-budget refractory (exploration)", "mode": "explore",
           "re_commit": git(RE_ROOT), "re_dirty": bool(subprocess.run(["git", "status", "--porcelain"], cwd=RE_ROOT,
                                                                       capture_output=True).stdout.strip()),
           "dft_commit": git(HERE), "grid": list(GRID), "ticks": TICKS, "seeds": SEEDS,
           "arms": {k: {kk: (str(vv) if vv == float("inf") else vv) for kk, vv in v.items()} for k, v in ARMS.items()},
           "white_reference": white_ref, "summary": summary, "runs": runs}
    payload = json.dumps(out, indent=1, default=float)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    res = HERE.parent / "results" / f"exp_04_global_budget_refractory_{stamp}.json"
    res.write_text(payload)
    fig.savefig(res.with_suffix(".png"), dpi=100, bbox_inches="tight")
    print(f"wrote {res}  sha256={hashlib.sha256(payload.encode()).hexdigest()}")


if __name__ == "__main__":
    main()

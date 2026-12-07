"""M19 exp_06: pruning by productivity with more room and more time (EXPLORATION).

Preamble: journals/2026-12-07_exp06_pruning_map.md. Reuses exp_04's measurement functions.
"""
from __future__ import annotations
import hashlib, importlib.util, json, statistics, subprocess, sys
from datetime import datetime
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("e4", HERE / "exp_04_global_budget_refractory.py")
e4 = importlib.util.module_from_spec(spec); spec.loader.exec_module(e4)
torch = e4.torch
from src.v3.engine.pipelines import build_pruning_pipeline  # noqa: E402

TICKS = 6000; SAMPLE = 1500; SEEDS = [1, 2, 3]
GRIDS = [(128, 32), (256, 64)]
ARMS = {"control": dict()}
for r in (2.5, 5, 10, 25):
    ARMS[f"prune_{r}"] = dict(pruning_rate=r)
DEACT = {"deact_5": dict(deactualization_rate=5.0), "deact_10": dict(deactualization_rate=10.0)}  # small grid only


def light(M):
    w = e4.web_metrics(M)
    return {"xi_u": w["xi_u"], "void": w["void"], "cv": w["cv"],
            "conn_q05": e4.connectivity_at_occupancy(M, 0.05), "conn_q20": e4.connectivity_at_occupancy(M, 0.20)}


def run(seed, grid, cfg):
    torch.manual_seed(seed)
    e = e4.Engine(config=e4.SimulationConfig(nu=grid[0], nv=grid[1], device=e4.CPU, seed=seed, **cfg),
                  pipeline=build_pruning_pipeline())
    e.initialize("big_bang")
    traj = []
    for t in range(1, TICKS + 1):
        e.tick()
        if t % SAMPLE == 0:
            M = e.state.M.numpy().astype(float)
            traj.append({"t": t, "sumM": float(M.sum()), **light(M)})
    return traj, e.state.M.numpy().astype(float)


def main():
    smoke = "--smoke" in sys.argv
    global TICKS, SAMPLE
    grids, seeds = GRIDS, SEEDS
    if smoke:
        TICKS, SAMPLE, grids, seeds = 300, 150, [(64, 16)], [1]
    out, finals = {}, {}
    for grid in grids:
        g = f"{grid[0]}x{grid[1]}"
        rng = np.random.default_rng(0)
        white = [light(np.abs(rng.standard_normal(grid))) for _ in range(10)]
        out[g] = {"white": {k: statistics.mean(w[k] for w in white) for k in white[0]}, "arms": {}}
        arms = dict(ARMS, **(DEACT if grid == GRIDS[0] else {}))
        for name, cfg in arms.items():
            runs = []
            for s in seeds:
                traj, M = run(s, grid, cfg)
                runs.append({"seed": s, "traj": traj}); finals[(g, name, s)] = M
                print(f"{g} {name} seed {s}: " + " | ".join(
                    f"t{r['t']} xi={r['xi_u']:.3f} c05={r['conn_q05']:.3f} c20={r['conn_q20']:.3f} M={r['sumM']:.0f}"
                    for r in traj), flush=True)
            med = []
            for i in range(len(runs[0]["traj"])):
                med.append({k: statistics.median(r["traj"][i][k] for r in runs) for k in runs[0]["traj"][i]})
            out[g]["arms"][name] = {"runs": runs, "median": med}
    print("\nSUMMARY (median over seeds, final sample)")
    for g, d in out.items():
        print(g, "white", {k: round(v, 3) for k, v in d["white"].items()})
        for name, a in d["arms"].items():
            m = a["median"][-1]
            print(f"  {name:10} " + " ".join(f"{k}={v:.3f}" for k, v in m.items()))
    if smoke:
        print("smoke OK"); return
    big = GRIDS[1]; gb = f"{big[0]}x{big[1]}"
    names = list(out[gb]["arms"])
    fig, axes = e4.plt.subplots(len(names), 1, figsize=(10, 2.6 * len(names)))
    for ax, name in zip(axes, names):
        ax.imshow(finals[(gb, name, 1)].T, origin="lower", aspect="auto", cmap="magma", interpolation="nearest")
        ax.set_title(f"{gb} {name}: M at t={TICKS}", fontsize=8); ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout()
    git = lambda p: subprocess.run(["git", "rev-parse", "HEAD"], cwd=p, capture_output=True).stdout.decode().strip()  # noqa: E731
    payload = json.dumps({"experiment": "M19 exp_06 pruning map (exploration)", "mode": "explore",
                          "re_commit": git(e4.RE_ROOT), "dft_commit": git(HERE), "ticks": TICKS,
                          "sample": SAMPLE, "seeds": SEEDS, "results": out}, indent=1, default=float)
    res = HERE.parent / "results" / f"exp_06_pruning_map_{datetime.now():%Y%m%d_%H%M%S}.json"
    res.write_text(payload); fig.savefig(res.with_suffix(".png"), dpi=100, bbox_inches="tight")
    print(f"wrote {res}  sha256={hashlib.sha256(payload.encode()).hexdigest()}")


if __name__ == "__main__":
    main()

"""M19 exp_05: memory that does not project into the future is pruned (EXPLORATION).

Preamble: journals/2026-12-03_exp05_pruning_by_productivity.md. Reuses exp_04's measurement functions.
"""
from __future__ import annotations
import hashlib, importlib.util, json, statistics, subprocess
from datetime import datetime
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("e4", HERE / "exp_04_global_budget_refractory.py")
e4 = importlib.util.module_from_spec(spec); spec.loader.exec_module(e4)
torch = e4.torch
from src.v3.engine.pipelines import build_pruning_pipeline  # noqa: E402

THR = 0.05
ARMS = {"control": (dict(), False)}
for r in (0.25, 2.5, 25, 250):
    ARMS[f"prune_{r}"] = (dict(pruning_rate=r), False)
ARMS["deact_2.5"] = (dict(deactualization_rate=2.5), False)
ARMS["prune_25+budget"] = (dict(pruning_rate=25, refractory_damping=THR, refractory_budget=0.5,
                                refractory_cap=float("inf")), True)


def run(seed, cfg, refr):
    torch.manual_seed(seed)
    e = e4.Engine(config=e4.SimulationConfig(nu=e4.GRID[0], nv=e4.GRID[1], device=e4.CPU, seed=seed, **cfg),
                  pipeline=build_pruning_pipeline(refractory=refr))
    e.initialize("big_bang")
    M100 = None
    for t in range(1, e4.TICKS + 1):
        e.tick()
        if t == 100:
            M100 = e.state.M.numpy().astype(float).copy()
    s = e.state
    prod = s.prod.numpy().astype(float) if s.prod is not None else np.zeros(e4.GRID)
    return {"M": s.M.numpy().astype(float), "M100": M100, "prod": prod, "sumM": float(s.M.sum()),
            "finite": bool(torch.isfinite(s.M).all()), "pac_total": float(s.pac_total),
            "unprod_frac": float(s.metrics.get("pruning_unproductive_frac", float("nan")))}


def main():
    rng = np.random.default_rng(0)
    white = [e4.measure(np.abs(rng.standard_normal(e4.GRID))) for _ in range(20)]
    wref = {k: statistics.mean(w[k] for w in white) for k in ("void", "cv", "xi_u", "conn_q05", "conn_q20")}
    wref["xi_by_depth"] = [statistics.mean(w["xi_by_depth"][i] for w in white) for i in range(4)]
    keep, rows = {}, {}
    for name, (cfg, refr) in ARMS.items():
        rows[name] = []
        for s in e4.SEEDS:
            r = run(s, cfg, refr); keep[(name, s)] = r
            row = {"seed": s, "sumM": r["sumM"], "finite": r["finite"], "unprod_frac": r["unprod_frac"],
                   **e4.measure(r["M"])}
            if r["prod"].any():
                pm = e4.measure(r["prod"])
                row.update({"prod_xi": pm["xi_u"], "prod_conn20": pm["conn_q20"], "corr_prod_M": e4.corr(r["prod"], r["M"])})
            rows[name].append(row)
            print(f"{name} seed {s}", flush=True)
    for name in ARMS:
        for row in rows[name]:
            c, a = keep[("control", row["seed"])], keep[(name, row["seed"])]
            row["corr_M_vs_control_t100"] = e4.corr(a["M100"], c["M100"])
            row["corr_M_vs_control_t3000"] = e4.corr(a["M"], c["M"])
    keys = ["sumM", "void", "cv", "xi_u", "conn_q05", "conn_q20", "corr_confluence",
            "corr_M_vs_control_t100", "corr_M_vs_control_t3000", "unprod_frac", "prod_xi", "prod_conn20", "corr_prod_M"]
    summary = {}
    for name in ARMS:
        summary[name] = {k: statistics.median([r[k] for r in rows[name] if k in r and r[k] == r[k]] or [float("nan")]) for k in keys}
        summary[name]["xi_by_depth"] = [statistics.median(r["xi_by_depth"][i] for r in rows[name]) for i in range(4)]
    print("white", {k: (round(v, 3) if isinstance(v, float) else [round(x, 3) for x in v]) for k, v in wref.items()})
    for name, sm in summary.items():
        print(f"{name:16} " + " ".join(f"{k}={sm[k]:.3f}" for k in keys) +
              " xi_depth=" + ",".join(f"{x:.2f}" for x in sm["xi_by_depth"]), flush=True)
    fig, axes = e4.plt.subplots(len(ARMS), 2, figsize=(9, 1.6 * len(ARMS)))
    for i, name in enumerate(ARMS):
        r = keep[(name, e4.SEEDS[0])]
        for j, (lab, F, cm) in enumerate([("M", r["M"], "magma"), ("prod", r["prod"], "viridis")]):
            ax = axes[i, j]; ax.imshow(F.T, origin="lower", aspect="auto", cmap=cm, interpolation="nearest")
            ax.set_title(f"{name}: {lab}", fontsize=7); ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout()
    git = lambda p: subprocess.run(["git", "rev-parse", "HEAD"], cwd=p, capture_output=True).stdout.decode().strip()  # noqa: E731
    payload = json.dumps({"experiment": "M19 exp_05 pruning by productivity (exploration)", "mode": "explore",
                          "re_commit": git(e4.RE_ROOT), "dft_commit": git(HERE), "grid": list(e4.GRID),
                          "ticks": e4.TICKS, "seeds": e4.SEEDS,
                          "arms": {k: {kk: str(vv) for kk, vv in v[0].items()} for k, v in ARMS.items()},
                          "white_reference": wref, "summary": summary, "runs": rows}, indent=1, default=float)
    res = HERE.parent / "results" / f"exp_05_pruning_by_productivity_{datetime.now():%Y%m%d_%H%M%S}.json"
    res.write_text(payload); fig.savefig(res.with_suffix(".png"), dpi=100, bbox_inches="tight")
    print(f"wrote {res}  sha256={hashlib.sha256(payload.encode()).hexdigest()}")


if __name__ == "__main__":
    main()

"""M19 exp_07: productivity horizon on a fair (log) scale, at the meso-scale (EXPLORATION).

exp_06b flagged horizon-3 concentration as possibly the raw path-count score meeting the mean-relative
criterion. This reruns horizons 1, 2, 3, 5 at rate 2.5 with pruning_score="log" (engine 1ac513f), beside raw
horizon 1 and 3 as references. Derived from exp_06b_mesoscale.py (same metrics).

Original exp_06b docstring follows.

exp_06's 256x64 render at rate 2.5 shows clusters grouping into regions with voids ~10-20 cells across, a
scale the per-cell metrics (xi_u, connectivity at fixed occupancy) cannot see. This measures M after block
coarse-graining (4x4, 8x8) and the radially averaged power spectrum, against white noise, for lower rates
and for the horizon-3 productivity. 256x64, 3000 ticks (exp_06: steady by ~1500), seeds 1-2.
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
from structure import coarse_grain  # noqa: E402

GRID = (256, 64); TICKS = 3000; SEEDS = [1, 2]
ARMS = {"control": {}, "raw_h1": dict(pruning_rate=2.5), "raw_h3": dict(pruning_rate=2.5, pruning_horizon=3)}
for h in (1, 2, 3, 5):
    ARMS[f"log_h{h}"] = dict(pruning_rate=2.5, pruning_horizon=h, pruning_score="log")


def spectrum(F):
    F = F - F.mean()
    P = np.abs(np.fft.fft2(F)) ** 2
    ku = np.fft.fftfreq(F.shape[0])[:, None]; kv = np.fft.fftfreq(F.shape[1])[None, :]
    k = np.sqrt(ku ** 2 + kv ** 2)
    bands = [(0.0, 0.03), (0.03, 0.08), (0.08, 0.2), (0.2, 0.71)]
    tot = P.sum()
    return [float(P[(k > a) & (k <= b)].sum() / tot) for a, b in bands]  # fraction of variance per band


def meso(M):
    out = {"spec_bands": spectrum(M)}
    for b in (4, 8):
        C = coarse_grain(M, block=b, rule="mean")
        w = e4.web_metrics(C)
        out[f"b{b}_xi"] = w["xi_u"]; out[f"b{b}_cv"] = w["cv"]
        out[f"b{b}_void"] = w["void"]; out[f"b{b}_conn20"] = e4.connectivity_at_occupancy(C, 0.20)
    return out


def main():
    rng = np.random.default_rng(0)
    white = [meso(np.abs(rng.standard_normal(GRID))) for _ in range(10)]
    wref = {k: (statistics.mean(w[k] for w in white) if k != "spec_bands" else
                [statistics.mean(w[k][i] for w in white) for i in range(4)]) for k in white[0]}
    res, finals = {}, {}
    for name, cfg in ARMS.items():
        rows = []
        for s in SEEDS:
            torch.manual_seed(s)
            e = e4.Engine(config=e4.SimulationConfig(nu=GRID[0], nv=GRID[1], device=e4.CPU, seed=s, **cfg),
                          pipeline=build_pruning_pipeline())
            e.initialize("big_bang"); e.run(TICKS)
            M = e.state.M.numpy().astype(float); finals[(name, s)] = M
            rows.append({"seed": s, "sumM": float(M.sum()), "xi_u": e4.web_metrics(M)["xi_u"],
                         "top1pct_share": float(np.sort(M.ravel())[-M.size // 100:].sum() / M.sum()), **meso(M)})
        med = {k: (statistics.median(r[k] for r in rows) if k != "spec_bands" else
                   [statistics.median(r[k][i] for r in rows) for i in range(4)]) for k in rows[0] if k != "seed"}
        res[name] = {"rows": rows, "median": med}
        print(f"{name:13} sumM={med['sumM']:.0f} top1%={med['top1pct_share']:.3f} xi={med['xi_u']:.3f} b4: xi={med['b4_xi']:.3f} cv={med['b4_cv']:.2f} "
              f"void={med['b4_void']:.2f} c20={med['b4_conn20']:.3f} | b8: xi={med['b8_xi']:.3f} cv={med['b8_cv']:.2f} "
              f"c20={med['b8_conn20']:.3f} | spec={','.join(f'{x:.3f}' for x in med['spec_bands'])}", flush=True)
    print("white", {k: (round(v, 3) if isinstance(v, float) else [round(x, 3) for x in v]) for k, v in wref.items()})
    fig, axes = e4.plt.subplots(len(ARMS), 2, figsize=(14, 2.2 * len(ARMS)))
    for i, name in enumerate(ARMS):
        M = finals[(name, 1)]
        axes[i, 0].imshow(M.T, origin="lower", aspect="auto", cmap="magma", interpolation="nearest")
        axes[i, 1].imshow(coarse_grain(M, block=8).T, origin="lower", aspect="auto", cmap="magma", interpolation="nearest")
        axes[i, 0].set_title(f"{name}: M", fontsize=8); axes[i, 1].set_title(f"{name}: M, 8x8 blocks", fontsize=8)
        for a in axes[i]: a.set_xticks([]); a.set_yticks([])
    fig.tight_layout()
    git = lambda p: subprocess.run(["git", "rev-parse", "HEAD"], cwd=p, capture_output=True).stdout.decode().strip()  # noqa: E731
    payload = json.dumps({"experiment": "M19 exp_07 horizon on a log scale (exploration)", "mode": "explore",
                          "re_commit": git(e4.RE_ROOT), "dft_commit": git(HERE), "grid": list(GRID), "ticks": TICKS,
                          "seeds": SEEDS, "spec_bands_k": [[0, 0.03], [0.03, 0.08], [0.08, 0.2], [0.2, 0.71]],
                          "white_reference": wref, "arms": res}, indent=1, default=float)
    out = HERE.parent / "results" / f"exp_07_horizon_log_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(payload); fig.savefig(out.with_suffix(".png"), dpi=90, bbox_inches="tight")
    print(f"wrote {out}  sha256={hashlib.sha256(payload.encode()).hexdigest()}")


if __name__ == "__main__":
    main()

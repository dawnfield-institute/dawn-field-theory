"""M19 exp_09: the potential of pruned lineages, redistributed (EXPLORATION).

exp_08: under pruning the horizon-3 hubs carry the field's large-scale structure, erased memory does not regrow,
and the concentration looks rich-get-richer. The engine's pruning returned erased memory to E and I equally at
the erasing cell, which leaves E - I (what Memory writes from) unchanged: the freed potential creates nothing new
to be selected. Peter (2026-12-07): the potential of pruned lineages needs distributing; it is part of the cycle.

reality-engine feat/m19-pruning-return adds two switches to the PruningOperator: spread (local | tree, the PAC
tree collapse uses) and form (equal | potential, all to I). This maps all four at horizon 3 (rate 2.5, log), and
the baseline and tree-potential at horizon 2, beside the unpruned control.

Per arm (256x64, seeds 1-3):
  field     at tick 2000 (and the twin at 3000): sum M, top-1% share, xi_u, spectrum bands, 4x4 metrics
  lesion    at tick 2000, exp_08's hub_M and diffuse (mass-matched) lesions beside an exact twin, +1000 ticks
  shock     at tick 2000 a clone's thermal noise steps 0.01 -> 0.04 (a new entropy-injection regime, inside A2's
            range) and holds; +1000 ticks against the twin: does the memory survive, does structure re-form
"""
from __future__ import annotations
import hashlib, importlib.util, json, statistics, subprocess
from datetime import datetime
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("e8", HERE / "exp_08_hotspot_lesion.py")
e8 = importlib.util.module_from_spec(spec); spec.loader.exec_module(e8)
e4, e7, torch = e8.e4, e8.e7, e8.torch
from src.v3.engine.pipelines import build_pruning_pipeline  # noqa: E402
from structure import coarse_grain  # noqa: E402

if "pruning_return_spread" not in e4.SimulationConfig.__dataclass_fields__:
    raise SystemExit("reality-engine lacks pruning_return_spread — needs feat/m19-pruning-return")

GRID = (256, 64); T0 = 2000; AFTER = 1000; SEEDS = [1, 2, 3]
SHOCK_NOISE = 0.04
H3 = dict(pruning_rate=2.5, pruning_horizon=3, pruning_score="log")
H2 = dict(pruning_rate=2.5, pruning_horizon=2, pruning_score="log")
ARMS = {"control": {},
        "h3_local_equal": {**H3},
        "h3_local_potential": {**H3, "pruning_return_form": "potential"},
        "h3_tree_equal": {**H3, "pruning_return_spread": "tree"},
        "h3_tree_potential": {**H3, "pruning_return_spread": "tree", "pruning_return_form": "potential"},
        "h2_local_equal": {**H2},
        "h2_tree_potential": {**H2, "pruning_return_spread": "tree", "pruning_return_form": "potential"}}


def field(M):
    c = e8.coherence(M)
    C = coarse_grain(M, block=4, rule="mean"); w = e4.web_metrics(C)
    c.update({"spec": e7.spectrum(M), "b4_cv": w["cv"], "b4_void": w["void"],
              "b4_conn20": e4.connectivity_at_occupancy(C, 0.20), "conn20": e4.connectivity_at_occupancy(M, 0.20)})
    return c


def run_seed(cfg, seed):
    torch.manual_seed(seed)
    e = e4.Engine(config=e4.SimulationConfig(nu=GRID[0], nv=GRID[1], device=e4.CPU, seed=seed, **cfg),
                  pipeline=build_pruning_pipeline())
    e.initialize("big_bang"); e.run(T0)
    M0 = e.state.M.numpy().astype(float)
    hub = e8.top_mask(M0)
    twin, les_hub, les_dif, shock = e.clone(), e.clone(), e.clone(), e.clone()
    erased_hub = e8.erase(les_hub, M0 * hub)
    erased_dif = e8.erase(les_dif, M0 * (erased_hub / M0.sum()))
    shock.config.noise_scale = SHOCK_NOISE
    for _ in range(AFTER):
        for x in (twin, les_hub, les_dif, shock):
            x.tick()
    Mt, Mh, Md, Ms = (x.state.M.numpy().astype(float) for x in (twin, les_hub, les_dif, shock))
    ft, fh, fd, fs = field(Mt), field(Mh), field(Md), field(Ms)
    return {"seed": seed, "at_T0": field(M0), "twin_end": ft,
            "lesion": {"erased": erased_hub,
                       "hub": {"corr_twin": e4.corr(Mh, Mt), "d_spec_large": fh["spec_large"] - ft["spec_large"],
                               "d_xi_u": fh["xi_u"] - ft["xi_u"],
                               "regrown_frac": 1 + (fh["sumM"] - ft["sumM"]) / erased_hub,
                               "site_twin_ratio": float(Mh[hub].sum() / max(1e-12, Mt[hub].sum()))},
                       "diffuse": {"corr_twin": e4.corr(Md, Mt), "d_spec_large": fd["spec_large"] - ft["spec_large"],
                                   "d_xi_u": fd["xi_u"] - ft["xi_u"],
                                   "regrown_frac": 1 + (fd["sumM"] - ft["sumM"]) / erased_dif}},
            "shock": {"memory_kept": e4.corr(Ms, M0), "twin_memory_kept": e4.corr(Mt, M0),
                      "corr_twin": e4.corr(Ms, Mt), "sumM_ratio": fs["sumM"] / ft["sumM"],
                      "spec_large_ratio": fs["spec_large"] / ft["spec_large"], "xi_u": fs["xi_u"],
                      "twin_xi_u": ft["xi_u"], "top1_share": fs["top1_share"], "field": fs}}, (M0, Mt, Mh, Ms)


def med(rows, path):
    def get(r):
        for k in path:
            r = r[k]
        return r
    return statistics.median(get(r) for r in rows)


def main():
    res, keep = {}, {}
    for name, cfg in ARMS.items():
        rows = []
        for s in SEEDS:
            r, f = run_seed(cfg, s); rows.append(r); keep[(name, s)] = f
        S = {"T0_sumM": med(rows, ["at_T0", "sumM"]), "T0_top1": med(rows, ["at_T0", "top1_share"]),
             "T0_xi_u": med(rows, ["at_T0", "xi_u"]), "T0_spec_large": med(rows, ["at_T0", "spec_large"]),
             "T0_b4_cv": med(rows, ["at_T0", "b4_cv"]), "T0_b4_void": med(rows, ["at_T0", "b4_void"]),
             "T0_conn20": med(rows, ["at_T0", "conn20"]), "T0_b4_conn20": med(rows, ["at_T0", "b4_conn20"]),
             "end_sumM": med(rows, ["twin_end", "sumM"]), "end_top1": med(rows, ["twin_end", "top1_share"]),
             "end_spec_large": med(rows, ["twin_end", "spec_large"]), "end_xi_u": med(rows, ["twin_end", "xi_u"])}
        for L in ("hub", "diffuse"):
            for k in rows[0]["lesion"][L]:
                S[f"lesion_{L}_{k}"] = med(rows, ["lesion", L, k])
        for k in ("memory_kept", "twin_memory_kept", "corr_twin", "sumM_ratio", "spec_large_ratio", "xi_u", "top1_share"):
            S[f"shock_{k}"] = med(rows, ["shock", k])
        res[name] = {"rows": rows, "median": S}
        print(f"{name:19} T0: sumM={S['T0_sumM']:.0f} top1={S['T0_top1']:.3f} xi={S['T0_xi_u']:.3f} specL={S['T0_spec_large']:.3f} "
              f"b4cv={S['T0_b4_cv']:.2f} void={S['T0_b4_void']:.2f} c20={S['T0_conn20']:.3f} b4c20={S['T0_b4_conn20']:.3f} | "
              f"end: sumM={S['end_sumM']:.0f} top1={S['end_top1']:.3f} specL={S['end_spec_large']:.3f}", flush=True)
        print(f"{'':19} lesion hub: corr={S['lesion_hub_corr_twin']:.3f} dSpecL={S['lesion_hub_d_spec_large']:+.4f} "
              f"dXi={S['lesion_hub_d_xi_u']:+.3f} regrown={S['lesion_hub_regrown_frac']:.2f} site/twin={S['lesion_hub_site_twin_ratio']:.2f} | "
              f"diffuse: corr={S['lesion_diffuse_corr_twin']:.3f} dSpecL={S['lesion_diffuse_d_spec_large']:+.4f} regrown={S['lesion_diffuse_regrown_frac']:.2f}", flush=True)
        print(f"{'':19} shock: kept={S['shock_memory_kept']:.3f} (twin {S['shock_twin_memory_kept']:.3f}) corr_twin={S['shock_corr_twin']:.3f} "
              f"sumM x{S['shock_sumM_ratio']:.2f} specL x{S['shock_spec_large_ratio']:.2f} xi={S['shock_xi_u']:.3f} top1={S['shock_top1_share']:.3f}", flush=True)

    fig, axes = e4.plt.subplots(len(ARMS), 4, figsize=(16, 2.2 * len(ARMS)))
    for i, name in enumerate(ARMS):
        for j, (lab, F) in enumerate(zip(("M at 2000", "twin at 3000", "hub lesion at 3000", "shock at 3000"),
                                          keep[(name, 1)])):
            ax = axes[i, j]; ax.imshow(F.T, origin="lower", aspect="auto", cmap="magma", interpolation="nearest")
            ax.set_title(f"{name}: {lab}", fontsize=8); ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout()
    git = lambda p: subprocess.run(["git", "rev-parse", "HEAD"], cwd=p, capture_output=True).stdout.decode().strip()  # noqa: E731
    payload = json.dumps({"experiment": "M19 exp_09 pruning return (exploration)", "mode": "explore",
                          "re_commit": git(e4.RE_ROOT), "dft_commit": git(HERE), "grid": list(GRID), "t0": T0,
                          "after": AFTER, "shock_noise": SHOCK_NOISE, "seeds": SEEDS, "arms": ARMS, "results": res},
                         indent=1, default=float)
    out = HERE.parent / "results" / f"exp_09_pruning_return_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(payload); fig.savefig(out.with_suffix(".png"), dpi=90, bbox_inches="tight")
    print(f"wrote {out}  sha256={hashlib.sha256(payload.encode()).hexdigest()}")


if __name__ == "__main__":
    main()

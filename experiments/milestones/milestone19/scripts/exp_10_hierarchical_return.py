"""M19 exp_10: the pruned potential returned through a hierarchy of scopes (EXPLORATION).

exp_09: returning pruned potential as new imbalance at the pruned site bounds concentration; spreading it by
proximity (the engine's PAC tree, a diffusion) washes local difference and concentrates. Peter: the deep
redistribution happens at more abstract recursions, closer to a butterfly effect, and we have speculated this is
quantum behaviour. M14 SYNTHESIS: "conservation is algebraic (connections), not metric (distances)".

reality-engine feat/m19-hierarchical-return: spread "hierarchy" pools pruned potential cell -> 4x4 -> 16x16 ->
field, placing 1/phi at each scope (weights uniform | distinct | equilibrium), form "amplify" (to the larger of
E, I). Horizon 3, rate 2.5, log score, 256x64, seeds 1-3.

Per arm:
  field     at tick 2000: concentration, xi_u, spectrum, |grad(E-I)|^2, (E-I)^2, collapses per tick, clusters
  lesion    exp_08's hub lesion beside an exact twin, +1000
  shock     the present (E, I, T, P) swapped in from another history (seed + 100, same arm, same tick), memory
            kept, ledger corrected uniformly; +1000 against the twin: memory kept, structure, concentration
  parents   from the twin's first 300 ticks after 2000: correlation of (E-I) increments for cell pairs at the
            SAME distance that do or do not share a parent block (d = 10 for 16-blocks, d = 3 for 4-blocks),
            along u and along v. Under a proximity relation the difference is ~0; the arms without a hierarchy,
            with the same partition, are the null. No pairing is wired in (the legacy suite's trap).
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
from scipy import ndimage  # noqa: E402
from src.v3.engine.pipelines import build_pruning_pipeline  # noqa: E402
from structure import coarse_grain  # noqa: E402

if "pruning_return_weight" not in e4.SimulationConfig.__dataclass_fields__:
    raise SystemExit("reality-engine lacks pruning_return_weight — needs feat/m19-hierarchical-return")

GRID = (256, 64); T0 = 2000; AFTER = 1000; REC = 300; SEEDS = [1, 2, 3]; DONOR = 100
H3 = dict(pruning_rate=2.5, pruning_horizon=3, pruning_score="log")
HIER = dict(pruning_return_spread="hierarchy", pruning_return_levels=(4, 16))
ARMS = {"control": {},
        "local_equal": {**H3},
        "local_potential": {**H3, "pruning_return_form": "potential"},
        "local_amplify": {**H3, "pruning_return_form": "amplify"},
        "hier_uniform_potential": {**H3, **HIER, "pruning_return_weight": "uniform", "pruning_return_form": "potential"},
        "hier_distinct_amplify": {**H3, **HIER, "pruning_return_weight": "distinct", "pruning_return_form": "amplify"},
        "hier_equilibrium_amplify": {**H3, **HIER, "pruning_return_weight": "equilibrium", "pruning_return_form": "amplify"}}
PAIRS = [("u", 10, 16), ("v", 10, 16), ("u", 3, 4), ("v", 3, 4)]


def make(cfg, seed):
    torch.manual_seed(seed)
    e = e4.Engine(config=e4.SimulationConfig(nu=GRID[0], nv=GRID[1], device=e4.CPU, seed=seed, **cfg),
                  pipeline=build_pruning_pipeline())
    e.initialize("big_bang")
    return e


def field(e):
    s = e.state
    M = s.M.numpy().astype(float); D = (s.E - s.I).numpy().astype(float)
    c = e8.coherence(M)
    C = coarse_grain(M, block=4, rule="mean"); w = e4.web_metrics(C)
    gu = D - np.roll(D, 1, 0); gv = D - np.roll(D, 1, 1)
    top = M >= np.quantile(M, 0.9)
    c.update({"b4_cv": w["cv"], "imb2": float(np.mean(D ** 2)), "grad2": float(np.mean(gu ** 2 + gv ** 2)),
              "clusters_top10": int(ndimage.label(top)[1])})
    return c


def parent_corr(X):
    """X: (T, nu, nv) increments. Mean pair correlation for same-parent minus cross-parent pairs at fixed d."""
    Z = X - X.mean(0); Z = Z / (Z.std(0) + 1e-300)
    T, nu, nv = Z.shape
    out = {}
    for axis, d, b in PAIRS:
        if axis == "u":
            A, B = Z[:, :nu - d, :], Z[:, d:, :]
            idx = np.arange(nu - d)[:, None] * np.ones((1, nv), int)
        else:
            A, B = Z[:, :, :nv - d], Z[:, :, d:]
            idx = np.ones((nu, 1), int) * np.arange(nv - d)[None, :]
        r = (A * B).mean(0)
        same = (idx // b) == ((idx + d) // b)
        out[f"{axis}{d}_b{b}"] = {"same": float(r[same].mean()), "cross": float(r[~same].mean()),
                                  "diff": float(r[same].mean() - r[~same].mean())}
    return out


def swap_present(target, donor):
    s, d = target.state, donor.state
    before = float((s.E + s.I + s.M).sum())
    E, I = d.E.clone(), d.I.clone()
    c = (before - float((E + I + s.M).sum())) / (2 * E.numel())
    target.state = s.replace(E=E + c, I=I + c, T=d.T.clone(), P=d.P.clone())


def run_seed(cfg, seed):
    e = make(cfg, seed); counts = []
    for t in range(T0):
        e.tick()
        if t >= T0 - 50:
            counts.append(float(e.state.metrics.get("actualization_count", 0)))
    donor = make(cfg, seed + DONOR); donor.run(T0)
    f0 = field(e); f0["collapses_per_tick"] = statistics.mean(counts)
    M0 = e.state.M.numpy().astype(float); hub = e8.top_mask(M0)
    twin, les, shock = e.clone(), e.clone(), e.clone()
    erased = e8.erase(les, M0 * hub)
    swap_present(shock, donor)
    rec = np.empty((REC + 1,) + GRID)
    rec[0] = (twin.state.E - twin.state.I).numpy()
    for k in range(1, AFTER + 1):
        for x in (twin, les, shock):
            x.tick()
        if k <= REC:
            rec[k] = (twin.state.E - twin.state.I).numpy()
    Mt, Ml, Ms = (x.state.M.numpy().astype(float) for x in (twin, les, shock))
    ft, fl, fs = field(twin), field(les), field(shock)
    return {"seed": seed, "at_T0": f0, "twin_end": ft,
            "lesion": {"erased": erased, "corr_twin": e4.corr(Ml, Mt), "d_spec_large": fl["spec_large"] - ft["spec_large"],
                       "d_xi_u": fl["xi_u"] - ft["xi_u"], "regrown_frac": 1 + (fl["sumM"] - ft["sumM"]) / erased},
            "shock": {"memory_kept": e4.corr(Ms, M0), "twin_memory_kept": e4.corr(Mt, M0), "corr_twin": e4.corr(Ms, Mt),
                      "sumM_ratio": fs["sumM"] / ft["sumM"], "spec_large_ratio": fs["spec_large"] / ft["spec_large"],
                      "top1": fs["top1_share"], "twin_top1": ft["top1_share"], "xi_u": fs["xi_u"], "twin_xi_u": ft["xi_u"]},
            "parents": parent_corr(np.diff(rec, axis=0))}, (M0, Mt, Ml, Ms)


def med(rows, *path):
    vals = []
    for r in rows:
        for k in path:
            r = r[k]
        vals.append(r)
    return statistics.median(vals)


def main():
    res, keep = {}, {}
    for name, cfg in ARMS.items():
        rows = []
        for s in SEEDS:
            r, f = run_seed(cfg, s); rows.append(r); keep[(name, s)] = f
        S = {k: med(rows, "at_T0", k) for k in rows[0]["at_T0"]}
        S.update({f"lesion_{k}": med(rows, "lesion", k) for k in rows[0]["lesion"]})
        S.update({f"shock_{k}": med(rows, "shock", k) for k in rows[0]["shock"]})
        P = {p: {k: med(rows, "parents", p, k) for k in ("same", "cross", "diff")} for p in rows[0]["parents"]}
        signs = {p: [np.sign(r["parents"][p]["diff"]) for r in rows] for p in rows[0]["parents"]}
        res[name] = {"rows": rows, "median": S, "parents_median": P,
                     "parents_sign_by_seed": {p: [int(x) for x in v] for p, v in signs.items()}}
        print(f"{name:25} T0 sumM={S['sumM']:.0f} top1={S['top1_share']:.3f} xi={S['xi_u']:.3f} specL={S['spec_large']:.3f} "
              f"grad2={S['grad2']:.3f} imb2={S['imb2']:.3f} coll/tick={S['collapses_per_tick']:.0f} clusters={S['clusters_top10']:.0f}", flush=True)
        print(f"{'':25} lesion corr={S['lesion_corr_twin']:.3f} dSpecL={S['lesion_d_spec_large']:+.4f} dXi={S['lesion_d_xi_u']:+.3f} "
              f"regrown={S['lesion_regrown_frac']:.2f} | shock kept={S['shock_memory_kept']:.3f} (twin {S['shock_twin_memory_kept']:.3f}) "
              f"sumM x{S['shock_sumM_ratio']:.2f} specL x{S['shock_spec_large_ratio']:.2f} top1={S['shock_top1']:.3f} (twin {S['shock_twin_top1']:.3f})", flush=True)
        print(f"{'':25} parents " + " ".join(f"{p}: {v['same']:.4f}/{v['cross']:.4f} d={v['diff']:+.4f} {res[name]['parents_sign_by_seed'][p]}"
                                           for p, v in P.items()), flush=True)

    fig, axes = e4.plt.subplots(len(ARMS), 4, figsize=(16, 2.2 * len(ARMS)))
    for i, name in enumerate(ARMS):
        for j, (lab, F) in enumerate(zip(("M at 2000", "twin at 3000", "hub lesion at 3000", "shock at 3000"), keep[(name, 1)])):
            ax = axes[i, j]; ax.imshow(F.T, origin="lower", aspect="auto", cmap="magma", interpolation="nearest")
            ax.set_title(f"{name}: {lab}", fontsize=8); ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout()
    git = lambda p: subprocess.run(["git", "rev-parse", "HEAD"], cwd=p, capture_output=True).stdout.decode().strip()  # noqa: E731
    payload = json.dumps({"experiment": "M19 exp_10 hierarchical return (exploration)", "mode": "explore",
                          "re_commit": git(e4.RE_ROOT), "dft_commit": git(HERE), "grid": list(GRID), "t0": T0, "after": AFTER,
                          "rec": REC, "donor_offset": DONOR, "pairs": PAIRS, "seeds": SEEDS,
                          "arms": {k: {kk: (list(vv) if isinstance(vv, tuple) else vv) for kk, vv in v.items()} for k, v in ARMS.items()},
                          "results": res}, indent=1, default=float)
    out = HERE.parent / "results" / f"exp_10_hierarchical_return_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(payload); fig.savefig(out.with_suffix(".png"), dpi=90, bbox_inches="tight")
    print(f"wrote {out}  sha256={hashlib.sha256(payload.encode()).hexdigest()}")


if __name__ == "__main__":
    main()

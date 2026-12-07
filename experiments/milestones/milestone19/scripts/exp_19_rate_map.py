"""M19 exp_19: map sensitivity and post-shift structure across pruning rate x return form (EXPLORATION, MAP)

exp_18 found pruning makes the field chaotic (a small difference grows everywhere) and the potential-return field
the more chaotic and the more resilient. Peter: pruning is an entropy injection, and the returned potential still has
to be worked elsewhere, so pruning should make the field subtly more chaotic. This maps the ground around that,
with no expected outcome: how the field, its sensitivity and its response to new presents look across the pruning
rate (exp_06's range, including the 2.5-25 gap it left) for both return forms. No engine change.

Per (rate, form, seed), on 256x64, horizon 3, log score:
  field at 2000      coherence metrics (exp_08), pruning flux (erased memory per tick, last 50 ticks)
  sensitivity        one block-sized collapse at 2000 (exp_16) beside the unshocked twin; far-field (>= 40 cells)
                     median |delta(E - I)| every 50 ticks to 1000; growth rate = slope of ln(far field) over 300-1000;
                     median arrival tick at 1e-3 for cells >= 10 cells away
  new presents       swaps at 2000 and 4000 (donors seed + 100, seed + 200, each run to the swap tick); large-scale
                     share, mass and old-memory similarity against the twin at 4000 and 6000
"""
from __future__ import annotations
import hashlib, importlib.util, json, statistics, subprocess
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("e18", HERE / "exp_18_front_paths.py")
e18 = importlib.util.module_from_spec(spec); spec.loader.exec_module(e18)
e16, e10, e8, e4, torch = e18.e16, e18.e10, e18.e8, e18.e4, e18.torch

GRID = (256, 64); T0 = 2000; NUDGE_T = 1000; NUDGE_EVERY = 50; SWAPS = (2000, 4000); TEND = 6000; SEEDS = [1, 2, 3]
RATES = [0.0, 0.5, 1.0, 2.5, 5.0, 10.0, 25.0]; FORMS = ["equal", "potential"]
BASE = dict(pruning_horizon=3, pruning_score="log")
CONFIGS = {"rate_0": dict(BASE, pruning_rate=0.0)}
CONFIGS.update({f"rate_{r:g}_{f}": dict(BASE, pruning_rate=r, pruning_return_form=f) for r in RATES if r > 0 for f in FORMS})


def run(job):
    name, seed = job
    torch.set_num_threads(1)
    cfg = CONFIGS[name]
    rng = np.random.default_rng(1900 + seed)
    e = e10.make(cfg, seed)
    flux = []
    for t in range(T0):
        e.tick()
        if t >= T0 - 50:
            flux.append(float(e.state.metrics.get("pruning_erased", 0.0)))
    M0 = e.state.M.numpy().astype(float)
    field = e8.coherence(M0); field["pruning_flux_per_tick"] = statistics.mean(flux)
    field["pruning_flux_share"] = field["pruning_flux_per_tick"] / field["sumM"]
    nb = (GRID[0] // e16.B, GRID[1] // e16.B)
    f0 = int(rng.integers(nb[0] * nb[1])); b0 = (f0 // nb[1], f0 % nb[1])
    _, _, _, _, R = e18.geometry(b0); far = R >= 40; nearish = R >= 10
    nud = e.clone(); e16.block_collapse(nud, b0)
    twin, shocked = e.clone(), e.clone()
    d1 = e10.make(cfg, seed + 100); d1.run(SWAPS[0]); e10.swap_present(shocked, d1); del d1
    curve, arr = [], np.full(GRID, np.inf)
    post = []
    for k in range(1, TEND - T0 + 1):
        t = T0 + k
        twin.tick(); shocked.tick()
        if k <= NUDGE_T:
            nud.tick()
            if k % NUDGE_EVERY == 0 or k % 10 == 0:
                dd = np.abs((nud.state.E - nud.state.I).numpy().astype(float) - (twin.state.E - twin.state.I).numpy().astype(float))
                arr[(dd > 1e-3) & np.isinf(arr)] = k
                if k % NUDGE_EVERY == 0:
                    curve.append(float(np.median(dd[far])))
        if t == SWAPS[1]:
            Mt, Ms = twin.state.M.numpy().astype(float), shocked.state.M.numpy().astype(float)
            ct, cs = e8.coherence(Mt), e8.coherence(Ms)
            post.append({"t": t, "specL_ratio": cs["spec_large"] / ct["spec_large"], "sumM_ratio": cs["sumM"] / ct["sumM"],
                         "old_memory": e4.corr(Ms, M0), "twin_old_memory": e4.corr(Mt, M0)})
            d2 = e10.make(cfg, seed + 200); d2.run(SWAPS[1]); e10.swap_present(shocked, d2); del d2
    Mt, Ms = twin.state.M.numpy().astype(float), shocked.state.M.numpy().astype(float)
    ct, cs = e8.coherence(Mt), e8.coherence(Ms)
    post.append({"t": TEND, "specL_ratio": cs["spec_large"] / ct["spec_large"], "sumM_ratio": cs["sumM"] / ct["sumM"],
                 "old_memory": e4.corr(Ms, M0), "twin_old_memory": e4.corr(Mt, M0)})
    ts = np.arange(1, len(curve) + 1) * NUDGE_EVERY
    sel = (ts >= 300) & (ts <= 1000)
    lc = np.log(np.maximum(np.array(curve), 1e-300))
    growth = float(np.polyfit(ts[sel], lc[sel], 1)[0])
    A = np.where(np.isinf(arr), NUDGE_T + 10, arr)
    sens = {"far_curve": curve, "growth_per_tick": growth, "efold_ticks": (1 / growth) if growth > 0 else None,
            "median_arrival_1e-3": float(np.median(A[nearish])), "frac_arrived": float(np.isfinite(arr[nearish]).mean())}
    print(f"{name:20} seed {seed}: top1 {field['top1_share']:.3f} specL {field['spec_large']:.3f} sumM {field['sumM']:.0f} "
          f"flux {field['pruning_flux_share']:.4f}/tick | growth {growth:+.4f}/tick arrival {sens['median_arrival_1e-3']:.0f} "
          f"({sens['frac_arrived']:.2f}) far@1000 {curve[-1]:.1e} | specL vs twin @4000 {post[0]['specL_ratio']:.2f} @6000 {post[1]['specL_ratio']:.2f}",
          flush=True)
    return name, {"seed": seed, "field": field, "sensitivity": sens, "post": post}


def main():
    jobs = [(n, s) for n in CONFIGS for s in SEEDS]
    with ProcessPoolExecutor(max_workers=10) as ex:
        out = list(ex.map(run, jobs))
    res = {}
    for name in CONFIGS:
        rows = [r for n, r in out if n == name]
        med = lambda f: statistics.median(f(r) for r in rows)  # noqa: E731
        S = {"top1": med(lambda r: r["field"]["top1_share"]), "specL": med(lambda r: r["field"]["spec_large"]),
             "sumM": med(lambda r: r["field"]["sumM"]), "xi": med(lambda r: r["field"]["xi_u"]),
             "flux_share": med(lambda r: r["field"]["pruning_flux_share"]),
             "growth": med(lambda r: r["sensitivity"]["growth_per_tick"]),
             "arrival": med(lambda r: r["sensitivity"]["median_arrival_1e-3"]),
             "far1000": med(lambda r: r["sensitivity"]["far_curve"][-1]),
             "specL_4000": med(lambda r: r["post"][0]["specL_ratio"]), "specL_6000": med(lambda r: r["post"][1]["specL_ratio"]),
             "sumM_6000": med(lambda r: r["post"][1]["sumM_ratio"]), "old_6000": med(lambda r: r["post"][1]["old_memory"]),
             "twin_old_6000": med(lambda r: r["post"][1]["twin_old_memory"]),
             "specL_6000_per_seed": [round(r["post"][1]["specL_ratio"], 2) for r in rows],
             "growth_per_seed": [round(r["sensitivity"]["growth_per_tick"], 4) for r in rows]}
        res[name] = {"rows": rows, "median": S}
        print(f"{name:20} top1 {S['top1']:.3f} specL {S['specL']:.3f} sumM {S['sumM']:.0f} flux {S['flux_share']:.4f} | "
              f"growth {S['growth']:+.4f} {S['growth_per_seed']} arrival {S['arrival']:.0f} far@1000 {S['far1000']:.1e} | "
              f"specL vs twin @4000 {S['specL_4000']:.2f} @6000 {S['specL_6000']:.2f} {S['specL_6000_per_seed']} sumM {S['sumM_6000']:.2f} "
              f"old {S['old_6000']:.2f} (twin {S['twin_old_6000']:.2f})", flush=True)
    git = lambda p: subprocess.run(["git", "rev-parse", "HEAD"], cwd=p, capture_output=True).stdout.decode().strip()  # noqa: E731
    payload = json.dumps({"experiment": "M19 exp_19 sensitivity and post-shift structure across rate x return form (map)",
                          "mode": "explore", "re_commit": git(e4.RE_ROOT), "dft_commit": git(HERE), "grid": list(GRID),
                          "t0": T0, "swaps": SWAPS, "tend": TEND, "seeds": SEEDS, "configs": CONFIGS, "results": res},
                         indent=1, default=float)
    out_p = HERE.parent / "results" / f"exp_19_rate_map_{datetime.now():%Y%m%d_%H%M%S}.json"
    out_p.write_text(payload)
    print(f"wrote {out_p}  sha256={hashlib.sha256(payload.encode()).hexdigest()}")


if __name__ == "__main__":
    main()

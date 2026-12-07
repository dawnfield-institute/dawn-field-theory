"""M19 exp_15: five successive presents. Is the concentrated field's ratchet geometric? (EXPLORATION, no engine change)

exp_13: after one present swap the concentrated baseline's large-scale structure plateaued at x0.73 of its unshocked
twin; a second swap took another quarter (x0.75 against its once-shocked self, x0.57 against the twin). The
potential-return field absorbed both (x0.95). If each new entropy regime takes a fixed share, the baseline's loss is
geometric (about x0.75 per regime) and its structure goes toward zero, while the potential field holds.

Here each shocked field gets a new present every SPACING ticks, five in all (ticks 2000, 4000, 6000, 8000, 10000),
each from its own history (donor seed + 100 k, run to the swap tick, so every present has the age of the one it
replaces), memory kept, ledger corrected uniformly (exp_10's swap_present). It runs to 12000 beside the unshocked
twin. Every 500 ticks: large-scale share, mass, concentration, xi_u and old-memory similarity, against the twin.
The per-regime factor is the ratio-to-twin just before swap k+1 over the ratio just before swap k.
"""
from __future__ import annotations
import hashlib, importlib.util, json, statistics, subprocess
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("e11", HERE / "exp_11_emergent_scopes.py")
e11 = importlib.util.module_from_spec(spec); spec.loader.exec_module(e11)
e10, e8, e4, torch = e11.e10, e11.e8, e11.e4, e11.torch

GRID = (256, 64); T0 = 2000; SPACING = 2000; N_PRESENTS = 5; EVERY = 500; SEEDS = [1, 2, 3]
SWAPS = [T0 + k * SPACING for k in range(N_PRESENTS)]
TEND = SWAPS[-1] + SPACING
ARMS = {"local_equal": e11.ARMS["local_equal"], "local_potential": e11.ARMS["local_potential"]}


def snap(x):
    M = x.state.M.numpy().astype(float)
    return M, e8.coherence(M)


def run_seed(job):
    name, seed = job
    torch.set_num_threads(1)
    cfg = ARMS[name]
    e = e10.make(cfg, seed); e.run(T0)
    M0 = e.state.M.numpy().astype(float)
    twin, shocked = e.clone(), e.clone()
    traj, at_swap = [], []
    for t in range(T0, TEND + 1):
        if t > T0:
            twin.tick(); shocked.tick()
        if t in SWAPS:
            (Mt, ct), (Ms, cs) = snap(twin), snap(shocked)
            at_swap.append({"t": t, "specL_ratio": cs["spec_large"] / ct["spec_large"], "sumM_ratio": cs["sumM"] / ct["sumM"]})
            k = SWAPS.index(t)
            donor = e10.make(cfg, seed + 100 * (k + 1)); donor.run(t)
            e10.swap_present(shocked, donor)
            del donor
        if t > T0 and t % EVERY == 0:
            (Mt, ct), (Ms, cs) = snap(twin), snap(shocked)
            traj.append({"t": t, "specL_ratio": cs["spec_large"] / ct["spec_large"], "sumM_ratio": cs["sumM"] / ct["sumM"],
                         "top1": cs["top1_share"], "twin_top1": ct["top1_share"], "xi": cs["xi_u"], "twin_xi": ct["xi_u"],
                         "old_memory": e4.corr(Ms, M0), "twin_old_memory": e4.corr(Mt, M0),
                         "specL": cs["spec_large"], "twin_specL": ct["spec_large"]})
    Mt, ct = snap(twin); Ms, cs = snap(shocked)
    at_swap.append({"t": TEND, "specL_ratio": cs["spec_large"] / ct["spec_large"], "sumM_ratio": cs["sumM"] / ct["sumM"]})
    factors = [at_swap[i + 1]["specL_ratio"] / at_swap[i]["specL_ratio"] for i in range(1, len(at_swap) - 1)]
    factors.insert(0, at_swap[1]["specL_ratio"] / at_swap[0]["specL_ratio"])
    print(f"{name:16} seed {seed}: ratio before each swap + end {[round(a['specL_ratio'], 3) for a in at_swap]} "
          f"per-regime {[round(f, 2) for f in factors]}", flush=True)
    return name, {"seed": seed, "traj": traj, "at_swap": at_swap, "per_regime": factors}


def main():
    jobs = [(n, s) for n in ARMS for s in SEEDS]
    with ProcessPoolExecutor(max_workers=len(jobs)) as ex:
        out = list(ex.map(run_seed, jobs))
    res = {}
    for name in ARMS:
        seeds = [r for n, r in out if n == name]
        med = [{k: statistics.median(s["traj"][i][k] for s in seeds) for k in seeds[0]["traj"][i]} for i in range(len(seeds[0]["traj"]))]
        swap_med = [statistics.median(s["at_swap"][i]["specL_ratio"] for s in seeds) for i in range(len(seeds[0]["at_swap"]))]
        reg_med = [statistics.median(s["per_regime"][i] for s in seeds) for i in range(len(seeds[0]["per_regime"]))]
        res[name] = {"seeds": seeds, "median": med, "at_swap_median": swap_med, "per_regime_median": reg_med}
        print(f"{name:16} median ratio-to-twin at swaps {SWAPS} and end: {[round(x, 3) for x in swap_med]}", flush=True)
        print(f"{name:16} median per-regime factor: {[round(x, 2) for x in reg_med]}", flush=True)
        for r in med:
            print(f"{name:16} t={r['t']:.0f} specL x{r['specL_ratio']:.2f} sumM x{r['sumM_ratio']:.2f} top1 {r['top1']:.3f} "
                  f"(twin {r['twin_top1']:.3f}) old {r['old_memory']:.3f} (twin {r['twin_old_memory']:.3f})", flush=True)
    git = lambda p: subprocess.run(["git", "rev-parse", "HEAD"], cwd=p, capture_output=True).stdout.decode().strip()  # noqa: E731
    payload = json.dumps({"experiment": "M19 exp_15 five successive presents (exploration)", "mode": "explore",
                          "re_commit": git(e4.RE_ROOT), "dft_commit": git(HERE), "grid": list(GRID), "swaps": SWAPS,
                          "tend": TEND, "seeds": SEEDS, "arms": ARMS, "results": res}, indent=1, default=float)
    out_p = HERE.parent / "results" / f"exp_15_successive_presents_{datetime.now():%Y%m%d_%H%M%S}.json"
    out_p.write_text(payload)
    print(f"wrote {out_p}  sha256={hashlib.sha256(payload.encode()).hexdigest()}")


if __name__ == "__main__":
    main()

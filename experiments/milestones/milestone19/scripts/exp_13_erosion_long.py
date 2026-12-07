"""M19 exp_13: does the concentrated field's erosion level off or run on, and does the rebuilt field rebuild again?
(EXPLORATION, no engine change)

exp_11: after a present swap at tick 2000 the concentrated baseline's large-scale structure eroded to x0.71 of its
twin by 5000 (still edging down); the potential-return field let go of memory and rebuilt to x0.94. This runs the
same shock to tick 10000, and gives each shocked field a second present swap at tick 5000 (from a second history,
seed + 200, at the same tick), tracked to 10000 beside the once-shocked field.

Every 500 ticks: large-scale share, mass, concentration, xi_u and the old-memory similarity, each against the
unshocked twin; the twice-shocked field against the once-shocked one.
"""
from __future__ import annotations
import hashlib, importlib.util, json, statistics, subprocess
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("e11", HERE / "exp_11_emergent_scopes.py")
e11 = importlib.util.module_from_spec(spec); spec.loader.exec_module(e11)
e10, e8, e4 = e11.e10, e11.e8, e11.e4

GRID = (256, 64); T0 = 2000; T1 = 5000; TEND = 10000; EVERY = 500; SEEDS = [1, 2, 3]
ARMS = {"local_equal": e11.ARMS["local_equal"], "local_potential": e11.ARMS["local_potential"]}


def snap(x):
    M = x.state.M.numpy().astype(float)
    return M, e8.coherence(M)


def run_seed(cfg, seed):
    e = e10.make(cfg, seed); e.run(T0)
    d1 = e10.make(cfg, seed + 100); d1.run(T0)
    d2 = e10.make(cfg, seed + 200); d2.run(T1)
    M0 = e.state.M.numpy().astype(float)
    twin, once = e.clone(), e.clone()
    e10.swap_present(once, d1)
    twice = None
    traj = []
    for t in range(T0 + 1, TEND + 1):
        twin.tick(); once.tick()
        if twice is not None:
            twice.tick()
        if t == T1:
            twice = once.clone(); M_T1 = once.state.M.numpy().astype(float)
            e10.swap_present(twice, d2)
        if t % EVERY == 0:
            (Mt, ct), (Mo, co) = snap(twin), snap(once)
            row = {"t": t, "once_specL_ratio": co["spec_large"] / ct["spec_large"], "once_sumM_ratio": co["sumM"] / ct["sumM"],
                   "once_top1": co["top1_share"], "twin_top1": ct["top1_share"], "once_xi": co["xi_u"], "twin_xi": ct["xi_u"],
                   "once_old_memory": e4.corr(Mo, M0), "twin_old_memory": e4.corr(Mt, M0),
                   "twin_specL": ct["spec_large"], "once_specL": co["spec_large"]}
            if twice is not None and t > T1:
                Mw, cw = snap(twice)
                row.update({"twice_specL_ratio_vs_twin": cw["spec_large"] / ct["spec_large"],
                            "twice_specL_ratio_vs_once": cw["spec_large"] / co["spec_large"],
                            "twice_sumM_ratio_vs_once": cw["sumM"] / co["sumM"], "twice_top1": cw["top1_share"],
                            "twice_kept_T1_memory": e4.corr(Mw, M_T1), "once_kept_T1_memory": e4.corr(Mo, M_T1)})
            traj.append(row)
    return {"seed": seed, "traj": traj}


def main():
    res = {}
    for name, cfg in ARMS.items():
        seeds = [run_seed(cfg, s) for s in SEEDS]
        med = []
        for i in range(len(seeds[0]["traj"])):
            keys = seeds[0]["traj"][i].keys()
            med.append({k: statistics.median(s["traj"][i][k] for s in seeds) for k in keys})
        res[name] = {"seeds": seeds, "median": med}
        for r in med:
            line = (f"{name:16} t={r['t']:.0f} once: specL x{r['once_specL_ratio']:.2f} sumM x{r['once_sumM_ratio']:.2f} "
                    f"top1 {r['once_top1']:.3f} (twin {r['twin_top1']:.3f}) old {r['once_old_memory']:.3f} (twin {r['twin_old_memory']:.3f})")
            if "twice_specL_ratio_vs_once" in r:
                line += (f" | twice: specL x{r['twice_specL_ratio_vs_once']:.2f} vs once (x{r['twice_specL_ratio_vs_twin']:.2f} vs twin) "
                         f"sumM x{r['twice_sumM_ratio_vs_once']:.2f} top1 {r['twice_top1']:.3f} keptT1 {r['twice_kept_T1_memory']:.3f}")
            print(line, flush=True)
        print(f"{name} per-seed once specL at {TEND}: " + str([round(s["traj"][-1]["once_specL_ratio"], 2) for s in seeds]) +
              " twice-vs-once: " + str([round(s["traj"][-1]["twice_specL_ratio_vs_once"], 2) for s in seeds]), flush=True)
    git = lambda p: subprocess.run(["git", "rev-parse", "HEAD"], cwd=p, capture_output=True).stdout.decode().strip()  # noqa: E731
    payload = json.dumps({"experiment": "M19 exp_13 long erosion and second shock (exploration)", "mode": "explore",
                          "re_commit": git(e4.RE_ROOT), "dft_commit": git(HERE), "grid": list(GRID), "t0": T0, "t1": T1,
                          "tend": TEND, "seeds": SEEDS, "arms": ARMS, "results": res}, indent=1, default=float)
    out = HERE.parent / "results" / f"exp_13_erosion_long_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(payload)
    print(f"wrote {out}  sha256={hashlib.sha256(payload.encode()).hexdigest()}")


if __name__ == "__main__":
    main()

"""M19 exp_18: does the disturbance front travel through memory? (EXPLORATION, no engine change)

exp_16: in the unpruned engine a block-sized collapse stays local for 3000 ticks; under pruning it reaches the whole
field within about 1000. One reading: the memory hubs act as a faster medium (M feeds back into collapse through RBF,
gravity and fusion), so redistribution runs through the memory layer. This measures it.

  nudge     at 2000 every cell of one 8x8 block gets a forced collapse (exp_16's block_collapse), beside an exact
            twin (shared per seed). |delta(E - I)| sampled every 10 ticks to 1500.
  arrival   per cell, the first sample at which |delta(E - I)| exceeds theta (1e-4, 1e-3, 1e-2); never = censored.
  path M    per cell, the mean of the tick-2000 memory along the straight (periodic) segment from the nudged block's
            centre to the cell, over 25-90% of its length; endpoint M = mean memory in the cell's 3x3.
  test      within distance bins, Spearman(arrival, path M), Spearman(arrival, endpoint M), and the partial with the
            endpoint ranked out. Null: path M through the memory map rolled by half the grid (statistics kept,
            alignment destroyed). Alternative medium: path |E - I|.
  far field the median |delta(E - I)| beyond 40 cells, every 10 ticks, for the block nudge; and, once per seed, for a
            UNIFORM nudge (E + d, I - d everywhere, no local event, 2d = the block nudge's far-field median at 10 ticks).
            If the far-field growth curves coincide, the distant response is the global correction amplified locally,
            not a front.
            Also the early far-field response map against local M and local |E - I| (Spearman, t = 10-300): a global
            algebraic coupling (e.g. the pruning law's mean-relative score) acting in proportion to local memory
            would show as response tracking M before any front could arrive.
  ablation  which law carries the distant response: gravity and charge are solved over the whole grid each tick
            (FFT Poisson; in 2D the Green's function is logarithmic, nearly flat in distance). Arms with gravity,
            charge, or both removed from tick 2000 on (in twin and nudged alike; same starting field). Diagnosis
            only: the engine is unchanged. Also the CLOCK: time_emergence sets one dt for every cell from the
            grid's max disequilibrium (its docstring: "There are no regions"), and adaptive retunes dt and damping
            globally. Fixed-clock arms remove both from 2000 on (dt held at its tick-2000 value). And the pruning
            law's one global term, the field mean its score is judged against: frozen-mean arms hold it at its
            tick-2000 value (reality-engine #21, pruning_mean_fixed), alone and with the fixed clock.
  lesion    the top-1% memory hubs erased (exp_08) before the nudge, in both twin and nudged clone; control: the same
            mass erased diffusely (a uniform fraction everywhere). If the front rides the hubs, the hub lesion slows it
            more than the diffuse one.
"""
from __future__ import annotations
import hashlib, importlib.util, json, statistics, subprocess
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("e16", HERE / "exp_16_block_relational.py")
e16 = importlib.util.module_from_spec(spec); spec.loader.exec_module(e16)
e11, e10, e4, torch = e16.e11, e16.e10, e16.e4, e16.torch
e8 = e10.e8
from scipy import stats  # noqa: E402

GRID = (256, 64); B = 8; T0 = 2000; TMAX = 1500; EVERY = 10; NUDGES_PER_SEED = 4; SEEDS = [1, 2, 3]
THETAS = (1e-4, 1e-3, 1e-2); RBINS = [(10, 20), (20, 40), (40, 80), (80, 140)]; FRACS = np.linspace(0.25, 0.9, 14)
H3 = e11.H3
LONG = ("gravity", "charge_dynamics")
CLOCK = ("time_emergence", "adaptive")  # the engine's single global dt (and global damping), from max disequilibrium
ARMS = {"control": {"cfg": {}, "lesion": None},
        "local_equal": {"cfg": {**H3}, "lesion": None},
        "local_potential": {"cfg": {**H3, "pruning_return_form": "potential"}, "lesion": None},
        "local_equal_hub_lesion": {"cfg": {**H3}, "lesion": "hub"},
        "local_equal_diffuse_lesion": {"cfg": {**H3}, "lesion": "diffuse"},
        "local_equal_no_longrange": {"cfg": {**H3}, "lesion": None, "remove": LONG},
        "control_no_longrange": {"cfg": {}, "lesion": None, "remove": LONG},
        "local_equal_fixed_clock": {"cfg": {**H3}, "lesion": None, "remove": CLOCK},
        "control_fixed_clock": {"cfg": {}, "lesion": None, "remove": CLOCK},
        "local_equal_frozen_mean": {"cfg": {**H3}, "lesion": None, "freeze_mean": True},
        "local_equal_frozen_mean_fixed_clock": {"cfg": {**H3}, "lesion": None, "remove": CLOCK, "freeze_mean": True},
        "local_potential_frozen_mean_fixed_clock": {"cfg": {**H3, "pruning_return_form": "potential"}, "lesion": None,
                                                    "remove": CLOCK, "freeze_mean": True}}


def displacement(c, n):
    d = (np.arange(n) - c) % n
    return np.where(d > n / 2, d - n, d)


def geometry(b0):
    nu, nv = GRID
    cu, cv = b0[0] * B + B / 2 - 0.5, b0[1] * B + B / 2 - 0.5
    du = displacement(cu, nu)[:, None] * np.ones((1, nv)); dv = np.ones((nu, 1)) * displacement(cv, nv)[None, :]
    return cu, cv, du, dv, np.sqrt(du ** 2 + dv ** 2)


def path_mean(F, cu, cv, du, dv):
    nu, nv = F.shape
    acc = np.zeros_like(du)
    for f in FRACS:
        acc += F[np.rint(cu + f * du).astype(int) % nu, np.rint(cv + f * dv).astype(int) % nv]
    return acc / len(FRACS)


def local3(F):
    return sum(np.roll(np.roll(F, a, 0), b, 1) for a in (-1, 0, 1) for b in (-1, 0, 1)) / 9.0


def rank_partial(y, x, z):
    ry, rx, rz = (stats.rankdata(a) for a in (y, x, z))
    res = lambda a: a - np.polyval(np.polyfit(rz, a, 1), rz)  # noqa: E731
    return float(np.corrcoef(res(ry), res(rx))[0, 1])


def apply_lesion(e, kind):
    M = e.state.M.numpy().astype(float)
    hub = e8.top_mask(M)
    if kind == "hub":
        return e8.erase(e, M * hub)
    frac = float((M * hub).sum() / M.sum())
    return e8.erase(e, M * frac)


def run_seed(job):
    name, seed = job
    torch.set_num_threads(1)
    arm = ARMS[name]
    rng = np.random.default_rng(1800 + seed)
    e = e10.make(arm["cfg"], seed); e.run(T0)
    erased = apply_lesion(e, arm["lesion"]) if arm["lesion"] else 0.0
    for op_name in arm.get("remove", ()):
        e.pipeline.remove(op_name)  # diagnosis: the law is removed from T0 on, in twin and nudged alike
    if arm.get("freeze_mean"):
        # diagnosis: the pruning score's reference held at its tick-2000 field mean (reality-engine #21)
        e.config.pruning_mean_fixed = float(torch.log1p(e.state.prod).mean()) if e.config.pruning_score == "log" else float(e.state.prod.mean())
    M = e.state.M.numpy().astype(float); D = np.abs((e.state.E - e.state.I).numpy().astype(float))
    Mroll = np.roll(np.roll(M, GRID[0] // 2, 0), GRID[1] // 2, 1)
    tw = e.clone(); twin = []
    for k in range(1, TMAX + 1):
        tw.tick()
        if k % EVERY == 0:
            twin.append((tw.state.E - tw.state.I).numpy().astype(float))
    nb = (GRID[0] // B, GRID[1] // B)
    flat = rng.choice(nb[0] * nb[1], size=NUDGES_PER_SEED, replace=False)
    recs = []; curves = {}
    for f in flat:
        b0 = (int(f // nb[1]), int(f % nb[1]))
        x = e.clone(); e16.block_collapse(x, b0)
        arr = {th: np.full(GRID, np.inf) for th in THETAS}
        cu, cv, du, dv, R = geometry(b0); far = R >= 40; far_curve = []; far_vs = {}
        i = 0
        for k in range(1, TMAX + 1):
            x.tick()
            if k % EVERY == 0:
                dd = np.abs((x.state.E - x.state.I).numpy().astype(float) - twin[i]); i += 1
                far_curve.append(float(np.median(dd[far])))
                if k in (10, 50, 100, 300):
                    far_vs[k] = {"rho_M": float(stats.spearmanr(dd[far], M[far]).statistic),
                                 "rho_absD": float(stats.spearmanr(dd[far], D[far]).statistic)}
                for th in THETAS:
                    a = arr[th]; a[(dd > th) & np.isinf(a)] = k
        if not curves:
            curves["block_far"] = far_curve
            d = far_curve[0] / 2
            u = e.clone(); su = u.state; u.state = su.replace(E=su.E + d, I=su.I - d)
            uc, j = [], 0
            for k in range(1, TMAX + 1):
                u.tick()
                if k % EVERY == 0:
                    uc.append(float(np.median(np.abs((u.state.E - u.state.I).numpy().astype(float) - twin[j])[far]))); j += 1
            curves["uniform_far"] = uc; curves["uniform_delta"] = d
            print(f"{name:28} seed {seed} far-field curve block vs uniform at t=10,100,300,1000,1500: " +
                  " ".join(f"{far_curve[t//EVERY-1]:.1e}/{uc[t//EVERY-1]:.1e}" for t in (10, 100, 300, 1000, TMAX) if t <= TMAX), flush=True)
        rec_far = far_curve
        pM, pMr, pD, endM = path_mean(M, cu, cv, du, dv), path_mean(Mroll, cu, cv, du, dv), path_mean(D, cu, cv, du, dv), local3(M)
        rec = {"b0": list(b0), "far_curve": rec_far, "far_vs": far_vs}
        for th in THETAS:
            A = np.where(np.isinf(arr[th]), TMAX + EVERY, arr[th])
            prof, tests = {}, {}
            for lo, hi in RBINS:
                m = (R >= lo) & (R < hi)
                frac_arr = float(np.isfinite(arr[th][m]).mean())
                prof[f"{lo}-{hi}"] = {"median_arrival": float(np.median(A[m])), "frac_arrived": frac_arr}
                if frac_arr > 0.05 and frac_arr < 0.999 or (frac_arr >= 0.999 and np.std(A[m]) > 0):
                    y = A[m]
                    tests[f"{lo}-{hi}"] = {"rho_pathM": float(stats.spearmanr(y, pM[m]).statistic),
                                           "rho_pathM_rolled": float(stats.spearmanr(y, pMr[m]).statistic),
                                           "rho_endM": float(stats.spearmanr(y, endM[m]).statistic),
                                           "rho_pathD": float(stats.spearmanr(y, pD[m]).statistic),
                                           "partial_pathM_given_endM": rank_partial(y, pM[m], endM[m]),
                                           "n": int(m.sum())}
            rec[f"{th:g}"] = {"profile": prof, "tests": tests}
        recs.append(rec)
        p = rec["0.001"]["profile"]
        print(f"{name:28} seed {seed} b0 {b0}: arrival@1e-3 by r " +
              " ".join(f"{k}:{v['median_arrival']:.0f}({v['frac_arrived']:.2f})" for k, v in p.items()) +
              " | " + " ".join(f"{k}: pM {v['rho_pathM']:+.2f} roll {v['rho_pathM_rolled']:+.2f} part {v['partial_pathM_given_endM']:+.2f}"
                               for k, v in rec["0.001"]["tests"].items()), flush=True)
    return name, {"seed": seed, "erased": erased, "nudges": recs, "curves": curves}


def main():
    jobs = [(n, s) for n in ARMS for s in SEEDS]
    with ProcessPoolExecutor(max_workers=9) as ex:
        out = list(ex.map(run_seed, jobs))
    res = {}
    for name in ARMS:
        seeds = [r for n, r in out if n == name]
        recs = [nd for s in seeds for nd in s["nudges"]]
        summ = {}
        for th in THETAS:
            key = f"{th:g}"
            prof = {b: {"median_arrival": statistics.median(r[key]["profile"][b]["median_arrival"] for r in recs),
                        "frac_arrived": statistics.median(r[key]["profile"][b]["frac_arrived"] for r in recs)}
                    for b in recs[0][key]["profile"]}
            tests = {}
            for b in prof:
                rows = [r[key]["tests"][b] for r in recs if b in r[key]["tests"]]
                if len(rows) >= 3:
                    tests[b] = {k: statistics.median(x[k] for x in rows) for k in rows[0] if k != "n"}
                    tests[b]["share_partial_negative"] = sum(x["partial_pathM_given_endM"] < 0 for x in rows) / len(rows)
                    tests[b]["n_nudges"] = len(rows)
            summ[key] = {"profile": prof, "tests": tests}
            print(f"{name:28} theta {key}: arrival " + " ".join(f"{b}:{v['median_arrival']:.0f}({v['frac_arrived']:.2f})" for b, v in prof.items()), flush=True)
            for b, v in tests.items():
                print(f"{'':28}   {b}: rho pathM {v['rho_pathM']:+.3f} rolled {v['rho_pathM_rolled']:+.3f} endM {v['rho_endM']:+.3f} "
                      f"pathD {v['rho_pathD']:+.3f} partial {v['partial_pathM_given_endM']:+.3f} (neg {v['share_partial_negative']:.2f}, n {v['n_nudges']})", flush=True)
        ts = [t for t in (10, 50, 100, 300, 600, 1000, 1500) if t <= TMAX]
        cb = {t: statistics.median(s["curves"]["block_far"][t // EVERY - 1] for s in seeds) for t in ts}
        cu_ = {t: statistics.median(s["curves"]["uniform_far"][t // EVERY - 1] for s in seeds) for t in ts}
        summ["far_curves"] = {"t": ts, "block": [cb[t] for t in ts], "uniform": [cu_[t] for t in ts]}
        fv = {k: {q: statistics.median(r["far_vs"][k][q] for r in recs) for q in ("rho_M", "rho_absD")} for k in recs[0]["far_vs"]}
        summ["far_vs_local"] = fv
        print(f"{name:28} early far-field response vs local M / |E-I| (Spearman): " +
              " ".join(f"t{k}:{v['rho_M']:+.2f}/{v['rho_absD']:+.2f}" for k, v in fv.items()), flush=True)
        print(f"{name:28} far-field median block/uniform: " + " ".join(f"t{t}:{cb[t]:.1e}/{cu_[t]:.1e}" for t in ts), flush=True)
        res[name] = {"seeds": seeds, "summary": summ}
    git = lambda p: subprocess.run(["git", "rev-parse", "HEAD"], cwd=p, capture_output=True).stdout.decode().strip()  # noqa: E731
    payload = json.dumps({"experiment": "M19 exp_18 does the disturbance front travel through memory (exploration)", "mode": "explore",
                          "re_commit": git(e4.RE_ROOT), "dft_commit": git(HERE), "grid": list(GRID), "block": B, "t0": T0,
                          "tmax": TMAX, "thetas": THETAS, "rbins": RBINS, "seeds": SEEDS,
                          "arms": {k: {"cfg": v["cfg"], "lesion": v["lesion"], "remove": list(v.get("remove", ())), "freeze_mean": bool(v.get("freeze_mean"))} for k, v in ARMS.items()}, "results": res},
                         indent=1, default=float)
    out_p = HERE.parent / "results" / f"exp_18_front_paths_{datetime.now():%Y%m%d_%H%M%S}.json"
    out_p.write_text(payload)
    print(f"wrote {out_p}  sha256={hashlib.sha256(payload.encode()).hexdigest()}")


if __name__ == "__main__":
    main()

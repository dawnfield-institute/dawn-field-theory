"""M19 exp_16: the relational question at block level (EXPLORATION, no engine change)

exp_10 asked the "quantum" question (does a disturbance reach regions related to it beyond what distance explains?)
at the cell level and on an imposed grid: null. exp_12 asked it on the field's own M clusters with single-cell
nudges over 300 ticks: no channel. The butterfly check (1e-6) was null. Peter's speculation is that deep
redistribution happens at more abstract recursions, so the cell is the wrong level. This asks it at the block level,
with a collapse-sized nudge at that level, over longer windows, and with relatedness the field writes itself.

  blocks    8x8 cells (32 x 8 blocks on 256 x 64). Nothing is imposed on the engine; blocks are only how we read it.
  kinship   over ticks 1500-2000 the block means of E - I are sampled every 5 ticks; kinship between two blocks is
            the correlation of their increments (how much they have moved together). Written by the dynamics.
  nudge     at 2000, every cell of one block gets a forced collapse (P set to 1.5x its local threshold; P is outside
            the ledger), in a clone beside an exact twin (one shared twin per seed; clones are exact).
  response  per block, mean |delta(E - I)| and mean |delta M| against the twin at 100, 300, 1000, 3000 ticks.
  test      within block-distance bins (the nudged block and its ring excluded), Spearman of response against
            kinship with the nudged block, against a within-bin permutation null. Paired control: the same
            response against kinship with ANOTHER nudged block of the same seed (a block's general responsiveness
            or activity would correlate with both; a relational channel only with its own).
Also the response-vs-distance profile per window: how the disturbance front moves.
"""
from __future__ import annotations
import hashlib, importlib.util, json, math, statistics, subprocess
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("e11", HERE / "exp_11_emergent_scopes.py")
e11 = importlib.util.module_from_spec(spec); spec.loader.exec_module(e11)
e10, e4, torch = e11.e10, e11.e4, e11.torch
from scipy import stats  # noqa: E402

GRID = (256, 64); B = 8; T0 = 2000; HIST = 500; HIST_EVERY = 5; WINDOWS = (100, 300, 1000, 3000)
NUDGES_PER_SEED = 6; SEEDS = [1, 2, 3]; PERMS = 2000
DBINS = [(1.5, 3), (3, 6), (6, 12), (12, 99)]
ARMS = dict(e11.ARMS)  # control, local_equal, local_potential


def blocks(X):
    nu, nv = X.shape
    return X.reshape(nu // B, B, nv // B, B).mean(axis=(1, 3))


def block_dist(b0, shape):
    nbu, nbv = shape
    u = np.arange(nbu)[:, None]; v = np.arange(nbv)[None, :]
    du = np.minimum(np.abs(u - b0[0]), nbu - np.abs(u - b0[0])); dv = np.minimum(np.abs(v - b0[1]), nbv - np.abs(v - b0[1]))
    return np.sqrt(du ** 2 + dv ** 2)


def block_collapse(engine, b0):
    s = engine.state
    thr = torch.full_like(s.P, engine.config.actualization_threshold)
    depth = s.metrics.get("cascade_depth")
    if isinstance(depth, torch.Tensor):
        thr = thr * (math.pi / 2) ** (depth.to(thr.dtype) / 4.0)
    P = s.P.clone()
    sl = (slice(b0[0] * B, (b0[0] + 1) * B), slice(b0[1] * B, (b0[1] + 1) * B))
    sign = torch.where(P[sl] >= 0, 1.0, -1.0).to(P.dtype)
    P[sl] = sign * thr[sl] * 1.5
    engine.state = s.replace(P=P)


def fields(e):
    return (e.state.E - e.state.I).numpy().astype(float), e.state.M.numpy().astype(float)


def run_windows(e):
    out = {}
    for k in range(1, WINDOWS[-1] + 1):
        e.tick()
        if k in WINDOWS:
            out[k] = fields(e)
    return out


def binned_spearman(R, K, D, rng, perms=PERMS):
    """Weighted mean within-bin Spearman of R vs K, and its permutation z (K shuffled within bins)."""
    idx = [np.nonzero((D >= lo) & (D < hi))[0] for lo, hi in DBINS]
    idx = [i for i in idx if len(i) >= 6]
    def stat(Kx):
        rs, ws = [], []
        for i in idx:
            r = stats.spearmanr(R[i], Kx[i]).statistic
            if np.isfinite(r):
                rs.append(r); ws.append(len(i))
        return float(np.average(rs, weights=ws)) if rs else float("nan")
    obs = stat(K)
    null = []
    for _ in range(perms):
        Kp = K.copy()
        for i in idx:
            Kp[i] = K[rng.permutation(i)]
        null.append(stat(Kp))
    null = np.array(null)
    return obs, float((obs - null.mean()) / (null.std() + 1e-300)), {f"{lo}-{hi}": float(stats.spearmanr(R[i], K[i]).statistic)
                                                                    for (lo, hi) in DBINS for i in [np.nonzero((D >= lo) & (D < hi))[0]] if len(i) >= 6}


def run_seed(job):
    name, seed = job
    torch.set_num_threads(1)
    rng = np.random.default_rng(1600 + seed)
    e = e10.make(ARMS[name], seed); e.run(T0 - HIST)
    series = []
    for k in range(HIST):
        e.tick()
        if k % HIST_EVERY == 0:
            series.append(blocks(fields(e)[0]).ravel())
    S = np.diff(np.array(series), axis=0)
    K_all = np.corrcoef(S.T)  # (nblocks, nblocks)
    nb = blocks(fields(e)[0]).shape
    twin = run_windows(e.clone())
    flat = rng.choice(nb[0] * nb[1], size=NUDGES_PER_SEED, replace=False)
    b0s = [(int(f // nb[1]), int(f % nb[1])) for f in flat]
    nudges = []
    for j, b0 in enumerate(b0s):
        x = e.clone(); block_collapse(x, b0)
        nud = run_windows(x)
        other = b0s[(j + 1) % len(b0s)]
        D = block_dist(b0, nb).ravel(); Do = block_dist(other, nb).ravel()
        keep = (D >= DBINS[0][0]) & (Do >= DBINS[0][0])
        K = K_all[b0[0] * nb[1] + b0[1]][keep]; Ko = K_all[other[0] * nb[1] + other[1]][keep]
        rec = {"b0": list(b0), "other": list(other)}
        for w in WINDOWS:
            for qi, q in enumerate(("dD", "dM")):
                R = blocks(np.abs(nud[w][qi] - twin[w][qi])).ravel()
                prof = {f"{lo}-{hi}": float(np.median(R[(D >= lo) & (D < hi)])) for lo, hi in [(0, 0.5), (0.5, 1.5)] + DBINS}
                Rk = R[keep]; Dk = D[keep]
                own, own_z, own_bins = binned_spearman(Rk, K, Dk, rng)
                oth, oth_z, _ = binned_spearman(Rk, Ko, Dk, rng, perms=200)
                rec[f"{w}_{q}"] = {"profile": prof, "own_rho": own, "own_z": own_z, "own_bins": own_bins,
                                   "other_rho": oth, "other_z": oth_z}
        nudges.append(rec)
        r3 = rec[f"{WINDOWS[-1]}_dD"]
        print(f"{name:16} seed {seed} b0 {b0}: dD@{WINDOWS[-1]} own rho {r3['own_rho']:+.3f} (z {r3['own_z']:+.1f}) "
              f"other {r3['other_rho']:+.3f} | profile {[round(v, 4) for v in r3['profile'].values()]}", flush=True)
    return name, {"seed": seed, "kinship_vs_distance": {f"{lo}-{hi}": float(np.mean(K_all[0][(block_dist((0, 0), nb).ravel() >= lo) &
                                                                                         (block_dist((0, 0), nb).ravel() < hi)]))
                                                         for lo, hi in DBINS},
                  "nudges": nudges}


def main():
    jobs = [(n, s) for n in ARMS for s in SEEDS]
    with ProcessPoolExecutor(max_workers=len(jobs)) as ex:
        out = list(ex.map(run_seed, jobs))
    res = {}
    for name in ARMS:
        seeds = [r for n, r in out if n == name]
        recs = [nd for s in seeds for nd in s["nudges"]]
        summ = {}
        for w in WINDOWS:
            for q in ("dD", "dM"):
                own = [r[f"{w}_{q}"]["own_rho"] for r in recs]; oth = [r[f"{w}_{q}"]["other_rho"] for r in recs]
                zs = [r[f"{w}_{q}"]["own_z"] for r in recs]
                prof = {k: statistics.median(r[f"{w}_{q}"]["profile"][k] for r in recs) for k in recs[0][f"{w}_{q}"]["profile"]}
                diff = [a - b for a, b in zip(own, oth)]
                summ[f"{w}_{q}"] = {"own_rho_median": statistics.median(own), "other_rho_median": statistics.median(oth),
                                    "own_minus_other_median": statistics.median(diff),
                                    "share_own_gt_other": sum(d > 0 for d in diff) / len(diff),
                                    "own_z_median": statistics.median(zs), "stouffer_z": float(sum(zs) / math.sqrt(len(zs))),
                                    "profile_median": prof}
                s = summ[f"{w}_{q}"]
                print(f"{name:16} {q}@{w:>4}: own rho {s['own_rho_median']:+.3f} other {s['other_rho_median']:+.3f} "
                      f"own>other {s['share_own_gt_other']:.2f} stouffer z {s['stouffer_z']:+.1f} | "
                      f"profile {[f'{v:.2e}' for v in prof.values()]}", flush=True)
        res[name] = {"seeds": seeds, "summary": summ}
    git = lambda p: subprocess.run(["git", "rev-parse", "HEAD"], cwd=p, capture_output=True).stdout.decode().strip()  # noqa: E731
    payload = json.dumps({"experiment": "M19 exp_16 relational question at block level (exploration)", "mode": "explore",
                          "re_commit": git(e4.RE_ROOT), "dft_commit": git(HERE), "grid": list(GRID), "block": B, "t0": T0,
                          "windows": WINDOWS, "dbins": DBINS, "seeds": SEEDS, "arms": ARMS, "results": res},
                         indent=1, default=float)
    out_p = HERE.parent / "results" / f"exp_16_block_relational_{datetime.now():%Y%m%d_%H%M%S}.json"
    out_p.write_text(payload)
    print(f"wrote {out_p}  sha256={hashlib.sha256(payload.encode()).hexdigest()}")


if __name__ == "__main__":
    main()

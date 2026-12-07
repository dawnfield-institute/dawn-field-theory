"""M19 exp_11: does redistribution follow the scopes the field forms itself? (EXPLORATION, no engine change)

Peter (2026-12-07), after exp_10: are we forgetting locality vs globality, and enforcing the emergent behaviour we
are looking for instead of letting it emerge? Yes: exp_10 imposed a 4x4/16x16 scope grid and then tested along it.
This round adds nothing to the engine (reality-engine main). It runs the exp_09 local potential return (local
placement = SEC; exact total and mean-relative pruning = PAC) beside the baseline and the control, and looks for
structure the field makes on its own.

  scopes   emergent domains: connected regions of the same sign of E - I (the field's own variable, no threshold),
           with M clusters (top 20%) as a cross-check
  nudge    at tick 2000, NUDGES random cells each get one forced collapse (P set just past the local threshold;
           P is outside the ledger), each in its own clone beside an exact twin. At matched distance from the
           nudge, is the twin difference larger in cells of the nudged cell's own domain than in other cells?
  fit      at tick 2000 the present (E, I, T, P) is swapped in from another history (seed + 100), memory kept,
           ledger corrected uniformly; run to 5000 beside the unshocked twin and the donor's own continuation.
           Every 250 ticks: similarity to the old memory, to the donor's memory, mass, concentration, structure.
"""
from __future__ import annotations
import hashlib, importlib.util, json, math, statistics, subprocess
from datetime import datetime
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("e10", HERE / "exp_10_hierarchical_return.py")
e10 = importlib.util.module_from_spec(spec); spec.loader.exec_module(e10)
e8, e4, torch = e10.e8, e10.e4, e10.torch
from scipy import ndimage  # noqa: E402

GRID = (256, 64); T0 = 2000; NUDGE_AFTER = 300; FIT_AFTER = 3000; EVERY = 250; NUDGES = 12
SEEDS = [1, 2, 3]; DONOR = 100
H3 = dict(pruning_rate=2.5, pruning_horizon=3, pruning_score="log")
ARMS = {"control": {}, "local_equal": {**H3}, "local_potential": {**H3, "pruning_return_form": "potential"}}
BINS = [(2, 4), (5, 8), (9, 16), (17, 32)]
SNAP = (50, 150, 300)


def periodic_dist(u0, v0):
    nu, nv = GRID
    du = np.minimum(np.abs(np.arange(nu) - u0), nu - np.abs(np.arange(nu) - u0))[:, None]
    dv = np.minimum(np.abs(np.arange(nv) - v0), nv - np.abs(np.arange(nv) - v0))[None, :]
    return np.sqrt(du ** 2 + dv ** 2)


def domain_of(mask, u, v):
    lab, _ = ndimage.label(mask)
    return lab == lab[u, v] if lab[u, v] > 0 else np.zeros_like(mask)


def force_collapse(engine, u, v):
    s = engine.state
    thr = engine.config.actualization_threshold
    depth = s.metrics.get("cascade_depth")
    if isinstance(depth, torch.Tensor):
        thr = thr * (math.pi / 2) ** (float(depth[u, v]) / 4.0)
    P = s.P.clone()
    sign = 1.0 if float(P[u, v]) >= 0 else -1.0
    P[u, v] = sign * thr * 1.5
    engine.state = s.replace(P=P)


def nudge_study(e, rng):
    D0 = (e.state.E - e.state.I).numpy(); M0 = e.state.M.numpy()
    pos = D0 > 0
    rows = []
    sites = [(int(rng.integers(GRID[0])), int(rng.integers(GRID[1]))) for _ in range(NUDGES)]
    for (u, v) in sites:
        twin, nud = e.clone(), e.clone()
        force_collapse(nud, u, v)
        dist = periodic_dist(u, v)
        dom_sign = domain_of(pos if pos[u, v] else ~pos, u, v)
        top = M0 >= np.quantile(M0, 0.8)
        dom_m = domain_of(top, u, v) if top[u, v] else None
        rec = {"site": [u, v], "domain_size": int(dom_sign.sum()), "in_M_cluster": bool(top[u, v])}
        for k in range(1, NUDGE_AFTER + 1):
            twin.tick(); nud.tick()
            if k == 1:
                rec["fired"] = bool(float((nud.state.E - twin.state.E).abs()[u, v]) > 0)
            if k in SNAP:
                dD = np.abs((nud.state.E - nud.state.I).numpy() - (twin.state.E - twin.state.I).numpy())
                dM = np.abs(nud.state.M.numpy() - twin.state.M.numpy())
                snap = {"total_dD": float(dD.sum()), "total_dM": float(dM.sum()),
                        "reach": float((dD > 1e-9 * max(dD.max(), 1e-300)).mean())}
                for lo, hi in BINS:
                    ring = (dist >= lo) & (dist <= hi)
                    for name, dom in (("sign", dom_sign), ("Mclust", dom_m)):
                        if dom is None:
                            continue
                        a, b = ring & dom, ring & ~dom
                        if a.sum() >= 3 and b.sum() >= 3:
                            snap[f"{name}_{lo}-{hi}_ratio_dD"] = float(dD[a].mean() / max(dD[b].mean(), 1e-300))
                            snap[f"{name}_{lo}-{hi}_ratio_dM"] = float(dM[a].mean() / max(dM[b].mean(), 1e-300))
                rec[f"+{k}"] = snap
        rows.append(rec)
    return rows


def fit_study(e, donor):
    M0 = e.state.M.numpy().astype(float)
    twin, shock = e.clone(), e.clone()
    e10.swap_present(shock, donor)
    traj = []
    for k in range(1, FIT_AFTER + 1):
        for x in (twin, shock, donor):
            x.tick()
        if k % EVERY == 0:
            Ms, Mt, Md = (x.state.M.numpy().astype(float) for x in (shock, twin, donor))
            cs, ct = e8.coherence(Ms), e8.coherence(Mt)
            traj.append({"t": T0 + k, "old_memory": e4.corr(Ms, M0), "twin_old_memory": e4.corr(Mt, M0),
                         "donor_memory": e4.corr(Ms, Md), "twin_donor_memory": e4.corr(Mt, Md),
                         "sumM_ratio": cs["sumM"] / ct["sumM"], "top1": cs["top1_share"], "twin_top1": ct["top1_share"],
                         "spec_large_ratio": cs["spec_large"] / ct["spec_large"]})
    return traj


def run_seed(cfg, seed):
    e = e10.make(cfg, seed); e.run(T0)
    donor = e10.make(cfg, seed + DONOR); donor.run(T0)
    D = (e.state.E - e.state.I).numpy()
    lab_p, n_p = ndimage.label(D > 0); lab_n, n_n = ndimage.label(D <= 0)
    sizes = np.concatenate([np.bincount(lab_p.ravel())[1:], np.bincount(lab_n.ravel())[1:]])
    scopes = {"n_domains": int(n_p + n_n), "largest_domain_frac": float(sizes.max() / D.size),
              "median_domain": float(np.median(sizes)), "mean_domain": float(sizes.mean())}
    nud = nudge_study(e, np.random.default_rng(500 + seed))
    fit = fit_study(e, donor)
    return {"seed": seed, "scopes": scopes, "nudges": nud, "fit": fit}


def summarise(rows):
    out = {"scopes": {k: statistics.median(r["scopes"][k] for r in rows) for k in rows[0]["scopes"]}}
    allnud = [n for r in rows for n in r["nudges"]]
    out["fired_frac"] = float(np.mean([n["fired"] for n in allnud]))
    for k in SNAP:
        key = f"+{k}"
        S = {"total_dD": statistics.median(n[key]["total_dD"] for n in allnud),
             "total_dM": statistics.median(n[key]["total_dM"] for n in allnud),
             "reach": statistics.median(n[key]["reach"] for n in allnud)}
        for name in ("sign", "Mclust"):
            for lo, hi in BINS:
                for q in ("dD", "dM"):
                    vals = [n[key][f"{name}_{lo}-{hi}_ratio_{q}"] for n in allnud if f"{name}_{lo}-{hi}_ratio_{q}" in n[key]]
                    if vals:
                        S[f"{name}_{lo}-{hi}_{q}"] = {"median": statistics.median(vals), "n": len(vals),
                                                     "frac_gt1": float(np.mean([x > 1 for x in vals]))}
        out[key] = S
    out["fit"] = [{k: statistics.median(r["fit"][i][k] for r in rows) for k in rows[0]["fit"][i]}
                  for i in range(len(rows[0]["fit"]))]
    return out


def main():
    res = {}
    for name, cfg in ARMS.items():
        rows = [run_seed(cfg, s) for s in SEEDS]
        S = summarise(rows); res[name] = {"rows": rows, "summary": S}
        sc = S["scopes"]
        print(f"{name:16} domains={sc['n_domains']:.0f} largest={sc['largest_domain_frac']:.3f} median={sc['median_domain']:.0f} "
              f"| nudge fired={S['fired_frac']:.2f}", flush=True)
        for k in SNAP:
            s = S[f"+{k}"]
            ratios = " ".join(f"{b[0]}-{b[1]}:{s[f'sign_{b[0]}-{b[1]}_dD']['median']:.2f}({s[f'sign_{b[0]}-{b[1]}_dD']['frac_gt1']:.2f})"
                              for b in BINS if f"sign_{b[0]}-{b[1]}_dD" in s)
            print(f"{'':16} +{k}: dD={s['total_dD']:.2e} dM={s['total_dM']:.2e} reach={s['reach']:.3f} | same/other-domain dD by dist {ratios}", flush=True)
        for f in S["fit"][::2] + [S["fit"][-1]]:
            print(f"{'':16} t={f['t']:.0f} old={f['old_memory']:.3f} (twin {f['twin_old_memory']:.3f}) donor={f['donor_memory']:.3f} "
                  f"(twin {f['twin_donor_memory']:.3f}) sumM x{f['sumM_ratio']:.2f} top1={f['top1']:.3f} (twin {f['twin_top1']:.3f}) "
                  f"specL x{f['spec_large_ratio']:.2f}", flush=True)
    git = lambda p: subprocess.run(["git", "rev-parse", "HEAD"], cwd=p, capture_output=True).stdout.decode().strip()  # noqa: E731
    payload = json.dumps({"experiment": "M19 exp_11 emergent scopes (exploration)", "mode": "explore",
                          "re_commit": git(e4.RE_ROOT), "dft_commit": git(HERE), "grid": list(GRID), "t0": T0,
                          "nudge_after": NUDGE_AFTER, "fit_after": FIT_AFTER, "nudges": NUDGES, "bins": BINS,
                          "seeds": SEEDS, "arms": ARMS, "results": res}, indent=1, default=float)
    out = HERE.parent / "results" / f"exp_11_emergent_scopes_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(payload)
    print(f"wrote {out}  sha256={hashlib.sha256(payload.encode()).hexdigest()}")


if __name__ == "__main__":
    main()

"""M19 exp_12: does a cluster respond more to a collapse inside it than to one outside it? (EXPLORATION)

exp_11's emergent-scope test was confounded: the field's sign domains percolate, so "same domain against other"
compared the majority side with islands. This pairs the nudges instead. For each emergent M cluster (connected
top-20% M cells, 8+ cells; the field's own structure, nothing imposed), one forced collapse lands at a random cell
inside it and one at a random non-cluster cell 2-3 cells from the cluster's edge, each in its own clone beside an
exact twin. For each nudge, at matched distance d from that nudge: the cluster's cells' mean response over the
background (non-top-20%) cells' mean response, the "cluster ratio". The cells' own responsiveness is in both
nudges' ratios; a relational channel shows as a higher cluster ratio for the inside nudge than the outside one.
(First design compared the same cells at matched distance from both nudges; clusters are compact, so the bands
never overlapped. Caught in the smoke test.) No engine change (reality-engine main).
"""
from __future__ import annotations
import hashlib, importlib.util, json, statistics, subprocess
from datetime import datetime
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("e11", HERE / "exp_11_emergent_scopes.py")
e11 = importlib.util.module_from_spec(spec); spec.loader.exec_module(e11)
e10, e4, torch = e11.e10, e11.e4, e11.torch
from scipy import ndimage  # noqa: E402

GRID = (256, 64); T0 = 2000; AFTER = 300; SNAP = (50, 150, 300); SEEDS = [1, 2, 3]
CLUSTERS_PER_SEED = 15; MIN_CLUSTER = 8
ARMS = {"local_equal": e11.ARMS["local_equal"], "local_potential": e11.ARMS["local_potential"]}
BINS = [(1, 2), (3, 4), (5, 8)]


def respond(e, site):
    twin, nud = e.clone(), e.clone()
    e11.force_collapse(nud, *site)
    out = {}
    for k in range(1, AFTER + 1):
        twin.tick(); nud.tick()
        if k in SNAP:
            out[k] = (np.abs((nud.state.E - nud.state.I).numpy() - (twin.state.E - twin.state.I).numpy()),
                      np.abs(nud.state.M.numpy() - twin.state.M.numpy()))
    return out


def run_seed(cfg, seed):
    e = e10.make(cfg, seed); e.run(T0)
    M = e.state.M.numpy()
    top = M >= np.quantile(M, 0.8)
    lab, n = ndimage.label(top)
    sizes = np.bincount(lab.ravel())[1:]
    scope = {"n_clusters": int(n), "largest_frac": float(sizes.max() / M.size), "median_size": float(np.median(sizes)),
             "n_eligible": int((sizes >= MIN_CLUSTER).sum())}
    rng = np.random.default_rng(700 + seed)
    eligible = [i + 1 for i in np.nonzero(sizes >= MIN_CLUSTER)[0]]
    chosen = list(rng.choice(eligible, size=min(CLUSTERS_PER_SEED, len(eligible)), replace=False))
    rows = []
    for c in chosen:
        C = lab == c
        cu, cv = np.nonzero(C)
        k = int(rng.integers(len(cu))); inside = (int(cu[k]), int(cv[k]))
        din = e11.periodic_dist(*inside)
        edge = ndimage.distance_transform_edt(~C)
        cand = np.argwhere((~top) & (edge >= 2) & (edge <= 3))
        if len(cand) == 0:
            continue
        outside = tuple(int(x) for x in cand[int(rng.integers(len(cand)))])
        dout = e11.periodic_dist(*outside)
        ri, ro = respond(e, inside), respond(e, outside)
        rec = {"cluster_size": int(C.sum()), "inside": list(inside), "outside": list(outside)}
        for snap in SNAP:
            for qi, q in enumerate(("dD", "dM")):
                for which, R, dist in (("in", ri[snap][qi], din), ("out", ro[snap][qi], dout)):
                    for lo, hi in BINS:
                        ring = (dist >= lo) & (dist <= hi)
                        cl, bg = ring & C, ring & (~top)
                        if cl.sum() >= 2 and bg.sum() >= 2:
                            rec[f"+{snap}_{q}_{which}_{lo}-{hi}"] = float(R[cl].mean() / max(R[bg].mean(), 1e-300))
        rows.append(rec)
    return {"seed": seed, "scope": scope, "pairs": rows}


def main():
    res = {}
    for name, cfg in ARMS.items():
        seeds = [run_seed(cfg, s) for s in SEEDS]
        pairs = [p for s in seeds for p in s["pairs"]]
        summ = {"scope": {k: statistics.median(s["scope"][k] for s in seeds) for k in seeds[0]["scope"]}, "n_pairs": len(pairs)}
        for snap in SNAP:
            for q in ("dD", "dM"):
                for lo, hi in BINS:
                    cl = [p.get(f"+{snap}_{q}_in_{lo}-{hi}") for p in pairs]
                    bg = [p.get(f"+{snap}_{q}_out_{lo}-{hi}") for p in pairs]
                    both = [(a, b) for a, b in zip(cl, bg) if a is not None and b is not None]
                    if both:
                        rel = [np.log(a / b) for a, b in both]
                        summ[f"+{snap}_{q}_{lo}-{hi}"] = {"n": len(both), "cluster_med": statistics.median(a for a, _ in both),
                                                         "background_med": statistics.median(b for _, b in both),
                                                         "log_rel_med": statistics.median(rel),
                                                         "frac_cluster_gt_background": float(np.mean([r > 0 for r in rel]))}
        res[name] = {"seeds": seeds, "summary": summ}
        sc = summ["scope"]
        print(f"{name:16} clusters={sc['n_clusters']:.0f} largest={sc['largest_frac']:.3f} median={sc['median_size']:.0f} "
              f"eligible={sc['n_eligible']:.0f} pairs={summ['n_pairs']}", flush=True)
        for snap in SNAP:
            for q in ("dD", "dM"):
                parts = []
                for lo, hi in BINS:
                    s = summ.get(f"+{snap}_{q}_{lo}-{hi}")
                    if s:
                        parts.append(f"{lo}-{hi}: in {s['cluster_med']:.2f} out {s['background_med']:.2f} "
                                     f"rel x{np.exp(s['log_rel_med']):.2f} ({s['frac_cluster_gt_background']:.2f}, n{s['n']})")
                print(f"{'':16} +{snap} {q}: " + " | ".join(parts), flush=True)
    git = lambda p: subprocess.run(["git", "rev-parse", "HEAD"], cwd=p, capture_output=True).stdout.decode().strip()  # noqa: E731
    payload = json.dumps({"experiment": "M19 exp_12 paired nudge on emergent clusters (exploration)", "mode": "explore",
                          "re_commit": git(e4.RE_ROOT), "dft_commit": git(HERE), "grid": list(GRID), "t0": T0, "after": AFTER,
                          "bins": BINS, "seeds": SEEDS, "arms": ARMS, "results": res}, indent=1, default=float)
    out = HERE.parent / "results" / f"exp_12_paired_nudge_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(payload)
    print(f"wrote {out}  sha256={hashlib.sha256(payload.encode()).hexdigest()}")


if __name__ == "__main__":
    main()

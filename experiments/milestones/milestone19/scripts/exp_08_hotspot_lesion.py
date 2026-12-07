"""M19 exp_08: do the pruned field's hotspots persist, and do they matter? (EXPLORATION)

exp_07 found that at productivity horizon 3 the top 1% of cells hold ~24% of M, with no hub rule: candidate
foundational nodes (founding document H8). This follows them through time and lesions them (E10 / P10, run on
the engine itself rather than the Block E graph model). Mode: explore. No thresholds; the hub/random loss
ratio is reported with a bootstrap interval as a map, not scored.

Per arm (control, log_h2, log_h3; rate 2.5; 256x64; seeds 1-3):
  persistence  top-1% sets of M at ticks 1000..3000 every 500; Jaccard overlap between times (chance ~0.005)
  lesion       at tick LESION the engine is cloned into an unlesioned twin and four lesioned copies, all
               stepped in lockstep (seeded engine generator, so the twin gap is the lesion and nothing else):
                 hub_M      erase M in the top-1% cells by M
                 hub_prod   erase M in the top-1% cells by productivity (prod), the "influence" ranking
                 random     erase M in 1% of cells chosen at random
                 diffuse    remove the same total M as hub_M, proportionally from every cell
               Erasure returns M to E + I equally (ledger exact, as pruning and deactualization do).
  measured     coherence of M (spectral large-scale share, xi_u, 4x4 xi, top-1% share, sum M) and
               corr(M_lesioned, M_twin) every 50 ticks; regrowth of M at the lesioned sites.
"""
from __future__ import annotations
import hashlib, importlib.util, json, statistics, subprocess
from datetime import datetime
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("e4", HERE / "exp_04_global_budget_refractory.py")
e4 = importlib.util.module_from_spec(spec); spec.loader.exec_module(e4)
spec7 = importlib.util.spec_from_file_location("e7", HERE / "exp_07_horizon_log.py")
e7 = importlib.util.module_from_spec(spec7); spec7.loader.exec_module(e7)
torch = e4.torch
from src.v3.engine.pipelines import build_pruning_pipeline  # noqa: E402
from structure import coarse_grain  # noqa: E402

GRID = (256, 64); TICKS = 3000; LESION = 2000; EVERY = 50; SEEDS = [1, 2, 3]; Q = 0.01
PERSIST_T = [1000, 1500, 2000, 2500, 3000]
ARMS = {"control": {},
        "log_h2": dict(pruning_rate=2.5, pruning_horizon=2, pruning_score="log"),
        "log_h3": dict(pruning_rate=2.5, pruning_horizon=3, pruning_score="log")}
LESIONS = ["hub_M", "hub_prod", "random", "diffuse"]


def top_mask(F, q=Q):
    k = int(round(q * F.size)); idx = np.argsort(-F.ravel(), kind="stable")[:k]
    m = np.zeros(F.size, bool); m[idx] = True
    return m.reshape(F.shape)


def coherence(M):
    sb = e7.spectrum(M)
    return {"spec_large": sb[0] + sb[1], "xi_u": e4.web_metrics(M)["xi_u"],
            "b4_xi": e4.web_metrics(coarse_grain(M, block=4, rule="mean"))["xi_u"],
            "top1_share": float(np.sort(M.ravel())[-M.size // 100:].sum() / M.sum()), "sumM": float(M.sum())}


def erase(engine, dM):
    s = engine.state
    dM = torch.minimum(torch.as_tensor(dM, dtype=s.M.dtype), s.M)
    engine.state = s.replace(E=s.E + 0.5 * dM, I=s.I + 0.5 * dM, M=s.M - dM)
    return float(dM.sum())


def jaccard(a, b):
    return float((a & b).sum() / max(1, (a | b).sum()))


def run_seed(name, cfg, seed):
    torch.manual_seed(seed)
    e = e4.Engine(config=e4.SimulationConfig(nu=GRID[0], nv=GRID[1], device=e4.CPU, seed=seed, **cfg),
                  pipeline=build_pruning_pipeline())
    e.initialize("big_bang")
    snaps = {}
    for t in range(1, LESION + 1):
        e.tick()
        if t in PERSIST_T:
            snaps[t] = e.state.M.numpy().astype(float).copy()
    M0 = e.state.M.numpy().astype(float)
    prod0 = e.state.prod.numpy().astype(float) if e.state.prod is not None else np.zeros_like(M0)
    rng = np.random.default_rng(1000 + seed)
    masks = {"hub_M": top_mask(M0), "hub_prod": top_mask(prod0) if prod0.any() else None,
             "random": np.zeros(M0.size, bool)}
    masks["random"][rng.choice(M0.size, int(round(Q * M0.size)), replace=False)] = True
    masks["random"] = masks["random"].reshape(M0.shape)
    twin = e.clone()
    copies, erased = {}, {}
    for L in LESIONS:
        c = e.clone()
        if L == "diffuse":
            amount = float((M0 * masks["hub_M"]).sum())
            erased[L] = erase(c, M0 * (amount / M0.sum()))
        elif masks.get(L) is None:
            continue
        else:
            erased[L] = erase(c, M0 * masks[L])
        copies[L] = c
    curves = {L: [] for L in copies}
    pre = {L: coherence(copies[L].state.M.numpy().astype(float)) for L in copies}
    base = coherence(M0)
    twin_curve = []
    for t in range(LESION + 1, TICKS + 1):
        twin.tick()
        for c in copies.values():
            c.tick()
        if t in PERSIST_T:
            snaps[t] = twin.state.M.numpy().astype(float).copy()
        if (t - LESION) % EVERY == 0:
            Mt = twin.state.M.numpy().astype(float); ct = coherence(Mt)
            twin_curve.append({"t": t, **ct})
            for L, c in copies.items():
                Ml = c.state.M.numpy().astype(float); cl = coherence(Ml)
                row = {"t": t, "corr_twin": e4.corr(Ml, Mt), **cl}
                for k in ("spec_large", "xi_u", "b4_xi", "sumM"):
                    row[f"d_{k}"] = cl[k] - ct[k]
                if L in masks and masks[L] is not None:
                    site = masks[L]
                    row["site_regrowth"] = float(Ml[site].sum() / max(1e-12, M0[site].sum()))
                    row["site_twin_ratio"] = float(Ml[site].sum() / max(1e-12, Mt[site].sum()))
                curves[L].append(row)
    tops = {t: top_mask(snaps[t]) for t in PERSIST_T}
    persist = {f"{a}->{b}": jaccard(tops[a], tops[b]) for i, a in enumerate(PERSIST_T) for b in PERSIST_T[i + 1:]}
    hub_overlap = (jaccard(masks["hub_M"], masks["hub_prod"]) if masks["hub_prod"] is not None else None)
    return {"seed": seed, "base_coherence": base, "erased": erased, "pre_lesion_coherence": pre,
            "persistence_jaccard": persist, "hub_M_vs_hub_prod_jaccard": hub_overlap,
            "twin_curve": twin_curve, "curves": curves,
            "twin_clone_gap": None}, (M0, {L: copies[L].state.M.numpy().astype(float) for L in copies},
                                      twin.state.M.numpy().astype(float), masks["hub_M"])


def clone_gap_check(cfg, seed=1, ticks=200):
    """An unlesioned clone stepped beside its original must not diverge at all."""
    torch.manual_seed(seed)
    e = e4.Engine(config=e4.SimulationConfig(nu=64, nv=16, device=e4.CPU, seed=seed, **cfg),
                  pipeline=build_pruning_pipeline())
    e.initialize("big_bang"); e.run(100)
    c = e.clone()
    for _ in range(ticks):
        e.tick(); c.tick()
    return float((e.state.M - c.state.M).abs().max())


def boot_ratio(num, den, n=5000, seed=0):
    r = np.random.default_rng(seed); num = np.asarray(num); den = np.asarray(den)
    vals = []
    for _ in range(n):
        i = r.integers(0, len(num), len(num))
        d = den[i].mean()
        if d != 0:
            vals.append(num[i].mean() / d)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if vals else None


def main():
    gaps = {name: clone_gap_check(cfg) for name, cfg in ARMS.items()}
    print("clone gaps", gaps, flush=True)
    if max(gaps.values()) != 0.0:
        raise SystemExit("twin is not exact: lesion comparison would be meaningless")
    res, keep = {}, {}
    for name, cfg in ARMS.items():
        rows = []
        for s in SEEDS:
            r, fields = run_seed(name, cfg, s); rows.append(r); keep[(name, s)] = fields
            first = {L: r["curves"][L][0] for L in r["curves"]}
            last = {L: r["curves"][L][-1] for L in r["curves"]}
            print(f"{name} s{s} erased=" + ",".join(f"{L}:{v:.0f}" for L, v in r["erased"].items()) +
                  f" | hubM~prod J={r['hub_M_vs_hub_prod_jaccard']}" +
                  " | persist " + " ".join(f"{k}={v:.2f}" for k, v in r["persistence_jaccard"].items()), flush=True)
            for L in r["curves"]:
                print(f"    {L:9} t+50 corr={first[L]['corr_twin']:.3f} dSpec={first[L]['d_spec_large']:+.4f} "
                      f"dXi={first[L]['d_xi_u']:+.3f} | t+1000 corr={last[L]['corr_twin']:.3f} "
                      f"dSpec={last[L]['d_spec_large']:+.4f} dXi={last[L]['d_xi_u']:+.3f} dSumM={last[L]['d_sumM']:+.0f}"
                      + (f" regrow={last[L]['site_regrowth']:.2f} vsTwin={last[L]['site_twin_ratio']:.2f}"
                         if "site_regrowth" in last[L] else ""), flush=True)
        # loss = 1 - corr with twin, early (t+50) and late (t+1000); ratios hub / reference with bootstrap over seeds
        summ = {}
        for L in LESIONS:
            have = [r for r in rows if L in r["curves"]]
            if not have:
                continue
            summ[L] = {f"{when}_{k}": statistics.median(r["curves"][L][idx][k] for r in have)
                       for when, idx in (("early", 0), ("late", -1))
                       for k in ("corr_twin", "d_spec_large", "d_xi_u", "d_b4_xi", "d_sumM")}
        ratios = {}
        for ref in ("random", "diffuse"):
            for when, idx in (("early", 0), ("late", -1)):
                hub = [1 - r["curves"]["hub_M"][idx]["corr_twin"] for r in rows]
                den = [1 - r["curves"][ref][idx]["corr_twin"] for r in rows]
                ratios[f"hubM_over_{ref}_{when}"] = {"median": statistics.median(h / d for h, d in zip(hub, den) if d),
                                                     "ci95_seed_boot": boot_ratio(hub, den)}
        persist = {k: statistics.median(r["persistence_jaccard"][k] for r in rows) for k in rows[0]["persistence_jaccard"]}
        res[name] = {"rows": rows, "summary": summ, "loss_ratios": ratios, "persistence_median": persist}
        print(f"  {name} ratios " + " ".join(f"{k}={v['median']:.2f}{v['ci95_seed_boot']}" for k, v in ratios.items()), flush=True)

    fig, axes = e4.plt.subplots(len(ARMS), 4, figsize=(16, 2.4 * len(ARMS)))
    for i, name in enumerate(ARMS):
        M0, lesioned, Mt, hub = keep[(name, 1)]
        panels = [("M at lesion, hubs marked", M0), ("twin at +1000", Mt),
                  ("hub_M lesion at +1000", lesioned["hub_M"]), ("diffuse lesion at +1000", lesioned["diffuse"])]
        for j, (lab, F) in enumerate(panels):
            ax = axes[i, j]; ax.imshow(F.T, origin="lower", aspect="auto", cmap="magma", interpolation="nearest")
            if j == 0:
                u, v = np.nonzero(hub); ax.scatter(u, v, s=2, c="cyan")
            ax.set_title(f"{name}: {lab}", fontsize=8); ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout()
    git = lambda p: subprocess.run(["git", "rev-parse", "HEAD"], cwd=p, capture_output=True).stdout.decode().strip()  # noqa: E731
    payload = json.dumps({"experiment": "M19 exp_08 hotspot persistence and lesion (exploration)", "mode": "explore",
                          "re_commit": git(e4.RE_ROOT), "dft_commit": git(HERE), "grid": list(GRID), "ticks": TICKS,
                          "lesion_tick": LESION, "q": Q, "seeds": SEEDS, "arms": ARMS, "clone_gaps": gaps,
                          "results": res}, indent=1, default=float)
    out = HERE.parent / "results" / f"exp_08_hotspot_lesion_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(payload); fig.savefig(out.with_suffix(".png"), dpi=90, bbox_inches="tight")
    print(f"wrote {out}  sha256={hashlib.sha256(payload.encode()).hexdigest()}")


if __name__ == "__main__":
    main()

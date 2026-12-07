"""M19 exp_14: the potential return on every erasure channel (EXPLORATION). Run with RE_ROOT at the reality-engine
checkout carrying `erasure_return_form` (feat/m19-erasure-return, #20).

exp_09 found that returning pruned memory as potential (to I) closes the erasure half of the cycle: concentration
bounded, structure robust; exp_11 found that field convergent and plastic under a new present. The engine's two other
erasure channels, deactualization (memory fading where disequilibrium resolves) and the hard M cap, still returned
memory half to E and half to I. reality-engine #20 adds `erasure_return_form="potential"` for both. This applies the
law everywhere, and alone on the unpruned engine. It is a law, not an outcome: nothing is placed anywhere new.

Arms (h3, rate 2.5, log where pruning is on; 256x64; seeds 1-3):
  control            no pruning, equal return
  erasure_only       no pruning, deactualization + cap return potential
  local_equal        pruning, all returns equal (the baseline)
  local_potential    pruning returns potential, other channels equal (exp_09)
  full_potential     every erasure channel returns potential
Per arm: the field at 2000 (exp_10's field metrics); exp_08's hub lesion; exp_11's present-swap fit to 5000.
"""
from __future__ import annotations
import hashlib, importlib.util, json, statistics, subprocess
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("e11", HERE / "exp_11_emergent_scopes.py")
e11 = importlib.util.module_from_spec(spec); spec.loader.exec_module(e11)
e10, e8, e4 = e11.e10, e11.e8, e11.e4

if "erasure_return_form" not in e4.SimulationConfig.__dataclass_fields__:
    raise SystemExit("reality-engine lacks erasure_return_form — set RE_ROOT to feat/m19-erasure-return")

T0 = 2000; LESION_AFTER = 1000; SEEDS = [1, 2, 3]
H3 = dict(pruning_rate=2.5, pruning_horizon=3, pruning_score="log")
ARMS = {"control": {},
        "erasure_only": {"erasure_return_form": "potential"},
        "local_equal": {**H3},
        "local_potential": {**H3, "pruning_return_form": "potential"},
        "full_potential": {**H3, "pruning_return_form": "potential", "erasure_return_form": "potential"}}


def run_seed(cfg, seed):
    counts = []
    e = e10.make(cfg, seed)
    for t in range(T0):
        e.tick()
        if t >= T0 - 50:
            counts.append(float(e.state.metrics.get("actualization_count", 0)))
    f0 = e10.field(e); f0["collapses_per_tick"] = statistics.mean(counts)
    M0 = e.state.M.numpy().astype(float); hub = e8.top_mask(M0)
    twin, les = e.clone(), e.clone()
    erased = e8.erase(les, M0 * hub)
    for _ in range(LESION_AFTER):
        twin.tick(); les.tick()
    Mt, Ml = twin.state.M.numpy().astype(float), les.state.M.numpy().astype(float)
    ct, cl = e8.coherence(Mt), e8.coherence(Ml)
    lesion = {"erased": erased, "corr_twin": e4.corr(Ml, Mt), "d_spec_large": cl["spec_large"] - ct["spec_large"],
              "regrown_frac": 1 + (cl["sumM"] - ct["sumM"]) / erased}
    donor = e10.make(cfg, seed + 100); donor.run(T0)
    fit = e11.fit_study(e, donor)
    return {"seed": seed, "at_T0": f0, "lesion": lesion, "fit": fit}


def main():
    res = {}
    for name, cfg in ARMS.items():
        rows = [run_seed(cfg, s) for s in SEEDS]
        S = {k: statistics.median(r["at_T0"][k] for r in rows) for k in rows[0]["at_T0"]}
        S.update({f"lesion_{k}": statistics.median(r["lesion"][k] for r in rows) for k in rows[0]["lesion"]})
        fit_med = [{k: statistics.median(r["fit"][i][k] for r in rows) for k in rows[0]["fit"][i]} for i in range(len(rows[0]["fit"]))]
        res[name] = {"rows": rows, "median": S, "fit_median": fit_med}
        end = fit_med[-1]
        print(f"{name:16} T0 sumM={S['sumM']:.0f} top1={S['top1_share']:.3f} xi={S['xi_u']:.3f} specL={S['spec_large']:.3f} "
              f"grad2={S['grad2']:.3f} coll/tick={S['collapses_per_tick']:.0f} clusters={S['clusters_top10']:.0f} | "
              f"lesion corr={S['lesion_corr_twin']:.3f} dSpecL={S['lesion_d_spec_large']:+.4f} regrown={S['lesion_regrown_frac']:.2f}", flush=True)
        print(f"{'':16} fit@5000: twin kept own shape {end['twin_old_memory']:.3f}, twin top1 {end['twin_top1']:.3f}; shocked specL "
              f"x{end['spec_large_ratio']:.2f} per seed {[round(r['fit'][-1]['spec_large_ratio'], 2) for r in rows]}, "
              f"sumM x{end['sumM_ratio']:.2f}, donor {end['donor_memory']:.3f}", flush=True)
    git = lambda p: subprocess.run(["git", "rev-parse", "HEAD"], cwd=p, capture_output=True).stdout.decode().strip()  # noqa: E731
    payload = json.dumps({"experiment": "M19 exp_14 potential return on every erasure channel (exploration)", "mode": "explore",
                          "re_commit": git(e4.RE_ROOT), "re_root": str(e4.RE_ROOT), "dft_commit": git(HERE), "t0": T0,
                          "seeds": SEEDS, "arms": ARMS, "results": res}, indent=1, default=float)
    out = HERE.parent / "results" / f"exp_14_erasure_channels_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(payload)
    print(f"wrote {out}  sha256={hashlib.sha256(payload.encode()).hexdigest()}")


if __name__ == "__main__":
    main()

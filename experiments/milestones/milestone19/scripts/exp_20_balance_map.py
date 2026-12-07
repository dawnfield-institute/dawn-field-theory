"""M19 exp_20: the balance quantities across exp_19's map (EXPLORATION, MAP)

exp_19 laid out three regions of post-shift response across pruning rate x return form, lined up by memory
concentration. Read against RBF (E >> I dispersive, I >> E frozen, E ~ I alive, held by recursive feedback) and the
corpus's balance constant Xi (Class IV automata at P/A ~ 1.0571; reference grade), the natural next reading is the
balance itself. This re-runs exp_19's settings to tick 2000 (same seeds; the engine is deterministic, so these are
exp_19's fields) and reads, averaged over ticks 1800-2000 every 10 ticks:

  info_fraction     |I| / (|E| + |I|)            (SECTracking's metric)
  I_over_E          mean|I| / mean|E|            (P/A in the engine's SEC mapping, A = E, P = I)
  sumI_over_sumE    sum I / sum E                (signed)
  balance_mag       RBF's mean |B|
  imbalance         mean |E - I|
  potential_over_M  (sum|E| + sum|I|) / sum M    (unactualized against actualized memory)
  P_buffer          mean |P|
  collapses         actualizations per tick
  field_entropy, mass_entropy, collapse_fraction

and joins them to exp_19's post-shift outcome (large-scale share against the twin at 6000) per run. Descriptive only.
"""
from __future__ import annotations
import hashlib, importlib.util, json, statistics, subprocess
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("e19", HERE / "exp_19_rate_map.py")
e19 = importlib.util.module_from_spec(spec); spec.loader.exec_module(e19)
e10, e8, e4, torch = e19.e10, e19.e8, e19.e4, e19.torch
from scipy import stats  # noqa: E402

T0 = e19.T0; WINDOW = 200; EVERY = 10; SEEDS = e19.SEEDS; CONFIGS = e19.CONFIGS
EXP19 = HERE.parent / "results" / "exp_19_rate_map_20261207_170317.json"
XI = 1.0571  # reference-grade balance constant (1 + pi/55 ~ 1.05712); read off, not tested


def scalar(x):
    return float(x.item()) if isinstance(x, torch.Tensor) else float(x)


def run(job):
    name, seed = job
    torch.set_num_threads(1)
    e = e10.make(CONFIGS[name], seed)
    rows = []
    for t in range(T0):
        e.tick()
        if t >= T0 - WINDOW and t % EVERY == 0:
            s, m = e.state, e.state.metrics
            E, I, M, P = (x.double() for x in (s.E, s.I, s.M, s.P))
            rows.append({"info_fraction": scalar(m.get("info_fraction", float("nan"))),
                         "I_over_E": float(I.abs().mean() / E.abs().mean()),
                         "sumI_over_sumE": float(I.sum() / E.sum()),
                         "balance_mag": scalar(m.get("balance_magnitude", float("nan"))),
                         "imbalance": float((E - I).abs().mean()),
                         "potential_over_M": float((E.abs().sum() + I.abs().sum()) / M.sum()),
                         "P_buffer": float(P.abs().mean()),
                         "collapses": scalar(m.get("actualization_count", 0)),
                         "field_entropy": scalar(m.get("field_entropy", float("nan"))),
                         "mass_entropy": scalar(m.get("mass_entropy", float("nan"))),
                         "collapse_fraction": scalar(m.get("collapse_fraction", float("nan")))})
    out = {k: statistics.mean(r[k] for r in rows) for k in rows[0]}
    out["top1_here"] = e8.coherence(e.state.M.numpy().astype(float))["top1_share"]  # must equal exp_19's (determinism)
    print(f"{name:20} seed {seed}: " + " ".join(f"{k} {v:.4g}" for k, v in out.items()), flush=True)
    return name, seed, out


def main():
    jobs = [(n, s) for n in CONFIGS for s in SEEDS]
    with ProcessPoolExecutor(max_workers=10) as ex:
        out = list(ex.map(run, jobs))
    e19res = json.loads(EXP19.read_text())["results"]
    runs = []
    for name, seed, bal in out:
        row = next(r for r in e19res[name]["rows"] if r["seed"] == seed)
        if abs(bal["top1_here"] - row["field"]["top1_share"]) > 1e-9:
            raise SystemExit(f"{name} seed {seed}: field differs from exp_19 ({bal['top1_here']} vs {row['field']['top1_share']})")
        runs.append({"config": name, "seed": seed, **bal, "top1": row["field"]["top1_share"],
                     "post_specL_6000": row["post"][1]["specL_ratio"], "growth": row["sensitivity"]["growth_per_tick"]})
    keys = [k for k in out[0][2] if k != "top1_here"] + ["top1"]
    med = {}
    for name in CONFIGS:
        rs = [r for r in runs if r["config"] == name]
        med[name] = {k: statistics.median(r[k] for r in rs) for k in keys + ["post_specL_6000", "growth"]}
        m = med[name]
        print(f"{name:20} I/E {m['I_over_E']:.4f} infofrac {m['info_fraction']:.4f} sumI/sumE {m['sumI_over_sumE']:+.3f} "
              f"|B| {m['balance_mag']:.3g} |E-I| {m['imbalance']:.3g} (E+I)/M {m['potential_over_M']:.3g} |P| {m['P_buffer']:.3g} "
              f"coll {m['collapses']:.0f} Hf {m['field_entropy']:.3g} Hm {m['mass_entropy']:.3g} | top1 {m['top1']:.3f} "
              f"post x{m['post_specL_6000']:.2f}", flush=True)
    assoc = {}
    pruned = [r for r in runs if not r["config"].startswith("rate_0")]
    for k in keys:
        rho_all = stats.spearmanr([r[k] for r in runs], [r["post_specL_6000"] for r in runs]).statistic
        rho_pr = stats.spearmanr([r[k] for r in pruned], [r["post_specL_6000"] for r in pruned]).statistic
        assoc[k] = {"rho_post_all": float(rho_all), "rho_post_pruned": float(rho_pr)}
        print(f"  {k:18} Spearman with post-shift structure: all {rho_all:+.2f}  pruned only {rho_pr:+.2f}", flush=True)
    near_xi = sorted(med, key=lambda n: abs(med[n]["I_over_E"] - XI))[:4]
    print(f"configs with mean|I|/mean|E| nearest Xi={XI}: " + ", ".join(f"{n} ({med[n]['I_over_E']:.4f})" for n in near_xi), flush=True)
    git = lambda p: subprocess.run(["git", "rev-parse", "HEAD"], cwd=p, capture_output=True).stdout.decode().strip()  # noqa: E731
    payload = json.dumps({"experiment": "M19 exp_20 balance quantities across the rate x return-form map (map)", "mode": "explore",
                          "re_commit": git(e4.RE_ROOT), "dft_commit": git(HERE), "t0": T0, "window": WINDOW, "seeds": SEEDS,
                          "configs": CONFIGS, "joined_from": EXP19.name, "xi_reference": XI, "runs": runs, "median": med,
                          "association": assoc, "nearest_xi": near_xi}, indent=1, default=float)
    out_p = HERE.parent / "results" / f"exp_20_balance_map_{datetime.now():%Y%m%d_%H%M%S}.json"
    out_p.write_text(payload)
    print(f"wrote {out_p}  sha256={hashlib.sha256(payload.encode()).hexdigest()}")


if __name__ == "__main__":
    main()

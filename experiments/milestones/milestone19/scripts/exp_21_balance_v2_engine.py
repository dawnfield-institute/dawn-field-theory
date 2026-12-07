"""M19 exp_21: the balance calculation v2 across the rate x return-form map (EXPLORATION, MAP)

exp_20 read improvised balance quantities (mean|I|/mean|E| and others) across exp_19's 13 settings and found the
region that gains from new presents just on the E side of balance. Peter (2026-12-07): treat the math like software.
The corpus's P/A calc (v1) was hand-weighted; v2 is the weight-free information split in fracton.balance (fracton
2.2.0): H(next) = H(next | context) + I(context ; next), P = H(next | context), A = I(context ; next).

This applies v2 to the engine. For each of exp_19's settings and seeds, E - I in every cell is recorded every tick
over ticks 1801-2000 (the same seeds; the fields are checked against exp_19's exactly), and read:
  scope 0 (each cell's own past) and scope 1 (von Neumann neighbourhood), lag 1
  bins 2 (the sign of E - I) and 4 (quantiles)
and joined to exp_19's post-shift outcome. Descriptive only. Needs FRACTON_ROOT (fracton >= 2.2.0).
"""
from __future__ import annotations
import hashlib, importlib.util, json, os, statistics, subprocess, sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[4].parent
FRACTON_ROOT = Path(os.environ.get("FRACTON_ROOT", WORKSPACE / "fracton"))
sys.path.insert(0, str(FRACTON_ROOT))
try:
    from fracton.balance import BALANCE_VERSION, balance_reading
except ImportError as exc:
    raise SystemExit(f"fracton.balance not importable from {FRACTON_ROOT} ({exc}); set FRACTON_ROOT to fracton >= 2.2.0")

spec = importlib.util.spec_from_file_location("e19", HERE / "exp_19_rate_map.py")
e19 = importlib.util.module_from_spec(spec); spec.loader.exec_module(e19)
e10, e8, e4, torch = e19.e10, e19.e8, e19.e4, e19.torch
from scipy import stats  # noqa: E402

T0 = e19.T0; WINDOW = 200; SEEDS = e19.SEEDS; CONFIGS = e19.CONFIGS
EXP19 = HERE.parent / "results" / "exp_19_rate_map_20261207_170317.json"
READS = [(0, 2), (0, 4), (1, 2), (1, 4)]  # (scope, bins)


def run(job):
    name, seed = job
    torch.set_num_threads(1)
    e = e10.make(CONFIGS[name], seed)
    D = []
    for t in range(T0):
        e.tick()
        if t >= T0 - WINDOW:
            D.append((e.state.E - e.state.I).numpy().astype(np.float64))
    D = np.stack(D)
    top1 = e8.coherence(e.state.M.numpy().astype(float))["top1_share"]
    out = {"top1_here": top1}
    for scope, bins in READS:
        r = balance_reading(D, scope=scope, bins=bins, seed=seed)
        out[f"s{scope}_b{bins}"] = {"P": r.P, "A": r.A, "H": r.H, "b": r.b, "ratio": r.ratio, "A_floor": r.A_floor,
                                    "n_contexts": r.n_contexts_seen}
    print(f"{name:20} seed {seed}: " + " ".join(f"s{s}b{b} b={out[f's{s}_b{b}']['b']:+.3f}" for s, b in READS), flush=True)
    return name, seed, out


def main():
    jobs = [(n, s) for n in CONFIGS for s in SEEDS]
    with ProcessPoolExecutor(max_workers=10) as ex:
        out = list(ex.map(run, jobs))
    e19res = json.loads(EXP19.read_text())["results"]
    runs = []
    for name, seed, rd in out:
        row = next(r for r in e19res[name]["rows"] if r["seed"] == seed)
        if abs(rd["top1_here"] - row["field"]["top1_share"]) > 1e-9:
            raise SystemExit(f"{name} seed {seed}: field differs from exp_19")
        runs.append({"config": name, "seed": seed, **{k: v for k, v in rd.items() if k != "top1_here"},
                     "post": row["post"][1]["specL_ratio"], "top1": row["field"]["top1_share"]})
    med, assoc = {}, {}
    for name in CONFIGS:
        rs = [r for r in runs if r["config"] == name]
        med[name] = {f"s{s}_b{b}": {q: statistics.median(r[f"s{s}_b{b}"][q] for r in rs) for q in ("P", "A", "H", "b")}
                     for s, b in READS}
        med[name]["post"] = statistics.median(r["post"] for r in rs)
        med[name]["top1"] = statistics.median(r["top1"] for r in rs)
        m = med[name]
        print(f"{name:20} " + " ".join(f"s{s}b{b}: b {m[f's{s}_b{b}']['b']:+.3f} (P {m[f's{s}_b{b}']['P']:.3f} A {m[f's{s}_b{b}']['A']:.3f})"
                                         for s, b in READS) + f" | top1 {m['top1']:.3f} post x{m['post']:.2f}", flush=True)
    for s, b in READS:
        k = f"s{s}_b{b}"
        rho = stats.spearmanr([r[k]["b"] for r in runs], [r["post"] for r in runs]).statistic
        pr = [r for r in runs if r["config"] != "rate_0"]
        rho_p = stats.spearmanr([r[k]["b"] for r in pr], [r["post"] for r in pr]).statistic
        assoc[k] = {"rho_b_post_all": float(rho), "rho_b_post_pruned": float(rho_p)}
        print(f"  {k}: Spearman(b, post-shift) all {rho:+.2f} pruned {rho_p:+.2f}", flush=True)
    git = lambda p: subprocess.run(["git", "rev-parse", "HEAD"], cwd=p, capture_output=True).stdout.decode().strip()  # noqa: E731
    payload = json.dumps({"experiment": "M19 exp_21 balance v2 across the rate x return-form map (map)", "mode": "explore",
                          "balance_version": BALANCE_VERSION, "fracton_commit": git(FRACTON_ROOT), "re_commit": git(e4.RE_ROOT),
                          "dft_commit": git(HERE), "t0": T0, "window": WINDOW, "reads": READS, "seeds": SEEDS,
                          "configs": CONFIGS, "joined_from": EXP19.name, "runs": runs, "median": med, "association": assoc},
                         indent=1, default=float)
    out_p = HERE.parent / "results" / f"exp_21_balance_v2_engine_{datetime.now():%Y%m%d_%H%M%S}.json"
    out_p.write_text(payload)
    print(f"wrote {out_p}  sha256={hashlib.sha256(payload.encode()).hexdigest()}")


if __name__ == "__main__":
    main()

"""M19 exp_01 — A1: matched present, different past.

Registration: journals/2026-12-02_blockA_registration.md (§1, §2, §4). Constants below are
byte-equal to §4. Run only after the registration is sealed; pass the seal commit with
--seal so the result cites it.

Three variants cloned from history A at tick T, all paired on the same noise seed:
  own           A unchanged
  past-swap     M := M_B * (sum M_A / sum M_B)        (same amount of memory, other shape)
  present-swap  E+I, E-I := B's, uniformly shifted to A's sums   (other present, A's memory)
Floor: own vs own under a different noise seed, measured here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import statistics
import subprocess
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[5]
RE_ROOT = Path(os.environ.get("RE_ROOT", WORKSPACE / "worktrees" / "re-structural-memory"))
if not (RE_ROOT / "src" / "v3" / "engine" / "engine.py").exists():
    raise SystemExit(f"reality-engine not found at {RE_ROOT} — set RE_ROOT")
sys.path.insert(0, str(RE_ROOT))

import torch  # noqa: E402

from src.v3.engine.config import SimulationConfig  # noqa: E402
from src.v3.engine.engine import Engine  # noqa: E402
from src.v3.engine.pipelines import build_canonical_pipeline  # noqa: E402

if not hasattr(Engine, "clone"):
    raise SystemExit("this reality-engine has no Engine.clone — needs feat/structural-memory-instruments")

# --- §4, byte-equal ---------------------------------------------------------
A1_T = 2000; A1_K = 4000; A1_HIST = [1, 2, 3, 4, 5]; A1_NOISE_SEEDS = 10
A1_T1_RATIO = 2.0; A1_T3_RETAIN = 0.5; BOOT = 10000; CI = 0.95
GRID = (128, 32)
# -----------------------------------------------------------------------------

CPU = torch.device("cpu")
EVERY = 200


def rms(x: torch.Tensor) -> float:
    return float(x.pow(2).mean().sqrt())


def make(seed: int, nu: int, nv: int) -> Engine:
    torch.manual_seed(seed)
    eng = Engine(config=SimulationConfig(nu=nu, nv=nv, device=CPU, seed=seed),
                 pipeline=build_canonical_pipeline())
    eng.initialize("big_bang")
    return eng


def past_swap(a: Engine, b: Engine) -> Engine:
    c = a.clone()
    Mb = b.state.M * (a.state.M.sum() / b.state.M.sum())
    c.state = c.state.replace(M=Mb.clone())
    return c


def present_swap(a: Engine, b: Engine) -> Engine:
    c = a.clone()
    n = a.state.E.numel()
    Sa, Da = a.state.E + a.state.I, a.state.E - a.state.I
    Sb, Db = b.state.E + b.state.I, b.state.E - b.state.I
    S = Sb + (Sa.sum() - Sb.sum()) / n
    D = Db + (Da.sum() - Db.sum()) / n
    c.state = c.state.replace(E=(S + D) / 2, I=(S - D) / 2)
    return c


def run_paired(engines: dict, seed: int, K: int):
    for e in engines.values():
        e.config.rng.manual_seed(seed)
    rows = []
    for t in range(1, K + 1):
        for e in engines.values():
            e.tick()
        if t % EVERY == 0 or t == K:
            rows.append((t, {k: (e.state.E - e.state.I, e.state.M.clone()) for k, e in engines.items()}))
    return rows


def boot_ci(groups: list[list[float]], stat=statistics.median, n=BOOT, ci=CI, rng=None):
    """Resample groups (ordered pairs), pooling their per-seed values."""
    rng = rng or random.Random(0)
    vals = []
    for _ in range(n):
        pick = [groups[rng.randrange(len(groups))] for _ in groups]
        vals.append(stat([v for g in pick for v in g]))
    vals.sort()
    lo = vals[int((1 - ci) / 2 * n)]
    hi = vals[int((1 + ci) / 2 * n) - 1]
    return lo, hi


def git_rev(path: Path) -> str:
    r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=path, capture_output=True, text=True)
    return r.stdout.strip() or "unknown"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seal", required=True, help="commit hash of the sealed registration")
    ap.add_argument("--smoke", action="store_true", help="tiny grid, not a result")
    args = ap.parse_args()

    nu, nv = GRID
    T, K, hist, nseeds = A1_T, A1_K, A1_HIST, A1_NOISE_SEEDS
    if args.smoke:
        nu, nv, T, K, hist, nseeds = 32, 8, 100, 400, [1, 2, 3], 2

    bases = {}
    for s in hist:
        e = make(s, nu, nv)
        e.run(T)
        bases[s] = e

    per_pair = []
    for a in hist:
        for b in hist:
            if a == b:
                continue
            A, B = bases[a], bases[b]
            imp0_M = rms(past_swap(A, B).state.M - A.state.M) / rms(A.state.M)
            seeds_out = []
            for k in range(nseeds):
                seed = 30_000 + 100 * a + k
                eng = {"own": A.clone(), "past": past_swap(A, B), "present": present_swap(A, B)}
                rows = run_paired(eng, seed, K)
                # floor: own under a different seed
                fl = A.clone()
                fl.config.rng.manual_seed(seed + 50_000)
                floor_rows = []
                for t in range(1, K + 1):
                    fl.tick()
                    if t % EVERY == 0 or t == K:
                        floor_rows.append((fl.state.E - fl.state.I, fl.state.M.clone()))
                traj = []
                for (t, f), (fd, fm) in zip(rows, floor_rows):
                    od, om = f["own"]
                    traj.append({
                        "t": t,
                        "imp_diseq_past": rms(f["past"][0] - od) / rms(od),
                        "imp_diseq_present": rms(f["present"][0] - od) / rms(od),
                        "imp_M_past": rms(f["past"][1] - om) / rms(om),
                        "floor_diseq": rms(fd - od) / rms(od),
                        "floor_M": rms(fm - om) / rms(om),
                    })
                seeds_out.append({"seed": seed, "traj": traj})
            per_pair.append({"A": a, "B": b, "imp0_M": imp0_M, "seeds": seeds_out})
            print(f"pair {a}->{b} done", flush=True)

    def at_K(key_fn):
        return [[key_fn(p, s["traj"][-1]) for s in p["seeds"]] for p in per_pair]

    g1 = at_K(lambda p, r: r["imp_diseq_past"] / r["floor_diseq"])
    g2 = at_K(lambda p, r: r["imp_diseq_past"] / r["imp_diseq_present"])
    g3 = at_K(lambda p, r: r["imp_M_past"] / p["imp0_M"])
    flat = lambda g: [v for x in g for v in x]  # noqa: E731
    m1, m2, m3 = (statistics.median(flat(g)) for g in (g1, g2, g3))
    ci1, ci2, ci3 = boot_ci(g1), boot_ci(g2), boot_ci(g3)

    verdict = {
        "T1": {"median": m1, "ci": ci1, "pass": m1 >= A1_T1_RATIO and ci1[0] > 1.0},
        "T2": {"median": m2, "ci": ci2, "pass": m2 > 1.0 and ci2[0] > 1.0},
        "T3": {"median": m3, "ci": ci3, "pass": m3 >= A1_T3_RETAIN},
    }
    out = {"experiment": "M19 A1 exp_01", "seal": args.seal, "smoke": args.smoke,
           "re_commit": git_rev(RE_ROOT), "dft_commit": git_rev(HERE),
           "torch": torch.__version__, "grid": [nu, nv], "T": T, "K": K, "hist": hist,
           "noise_seeds": nseeds, "verdict": verdict, "per_pair": per_pair}
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    payload = json.dumps(out, indent=1)
    if args.smoke:
        # A smoke run exercises every code path before sealing (STANDARDS 2.7.11) but must
        # not show effect numbers to whoever is about to seal the bar: no verdict printed,
        # nothing written under results/.
        assert set(verdict) == {"T1", "T2", "T3"} and all(
            isinstance(v["pass"], bool) and len(v["ci"]) == 2 for v in verdict.values())
        print(f"smoke OK: {len(per_pair)} pairs, {nseeds} seeds, {len(per_pair[0]['seeds'][0]['traj'])} samples/run; verdicts withheld")
        return
    res = HERE.parent / "results" / f"exp_01_matched_present_{stamp}.json"
    res.write_text(payload)
    print(f"wrote {res}  sha256={hashlib.sha256(payload.encode()).hexdigest()}")
    for k, v in verdict.items():
        print(f"{k}: median {v['median']:.4g}  CI [{v['ci'][0]:.4g}, {v['ci'][1]:.4g}]  "
              f"{'PASS' if v['pass'] else 'FAIL'}")


if __name__ == "__main__":
    main()

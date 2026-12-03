"""M19 exp_02 — A2: hysteresis under a noise ramp, against measured memory time.

Registration: journals/2026-12-02_blockA_registration.md (§3, §4). Constants byte-equal to
§4. Run only after sealing; --seal records the commit.

Per settled engine (seed, deactualization_rate):
  C_M       corr(M - mean now, M - mean 4000 ticks later), on a clone (retention, measured)
  null      two clones under different noise seeds, both swept UP  -> null_area
  A_UD      clone swept UP then DOWN; A_DU clone swept DOWN then UP, same noise seed
            H = (A_UD + A_DU)/2 hysteresis (drift cancels); (A_UD - A_DU)/2 drift
Order parameter: 1 - H(M)/log2(cells).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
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
sys.path.insert(0, str(RE_ROOT / "proof_of_concepts" / "v4"))

import torch  # noqa: E402

from src.v3.engine.config import SimulationConfig  # noqa: E402
from src.v3.engine.engine import Engine  # noqa: E402
from src.v3.engine.pipelines import build_canonical_pipeline  # noqa: E402
from harness import loop_area, updown_sweep  # noqa: E402
from structure import shannon_entropy  # noqa: E402

# --- §4, byte-equal ---------------------------------------------------------
A1_T = 2000
A2_VALUES = [0.0, 0.005, 0.01, 0.02, 0.04, 0.08]; A2_SETTLE = 200
A2_DEACT = [0.025, 2.5]; A2_T4_MULT = 3.0; A2_T4_SIGN = 0.8
BOOT = 10000; CI = 0.95
GRID = (128, 32)
# -----------------------------------------------------------------------------
A2_HIST = [1, 2, 3, 4, 5]
A2_NOISE_SEEDS = 3
RETENTION_LAG = 4000
CPU = torch.device("cpu")


def order(eng) -> float:
    return 1.0 - shannon_entropy(eng.state.M) / math.log2(eng.state.M.numel())


def set_noise(eng, v):
    eng.config.noise_scale = v


def retention(base: Engine, lag: int) -> float:
    e = base.clone()
    m0 = e.state.M - e.state.M.mean()
    e.run(lag)
    m = e.state.M - e.state.M.mean()
    return float((m0 * m).sum()) / (float(m0.norm()) * float(m.norm()) + 1e-300)


def spearman(x, y):
    def ranks(v):
        order_ = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[order_[j + 1]] == v[order_[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order_[k]] = (i + j) / 2.0
            i = j + 1
        return r
    rx, ry = ranks(x), ranks(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den else float("nan")


def git_rev(path: Path) -> str:
    r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=path, capture_output=True, text=True)
    return r.stdout.strip() or "unknown"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seal", required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    nu, nv = GRID
    T, settle, hist, nseeds, lag = A1_T, A2_SETTLE, A2_HIST, A2_NOISE_SEEDS, RETENTION_LAG
    if args.smoke:
        nu, nv, T, settle, hist, nseeds, lag = 32, 8, 100, 10, [1, 2], 1, 200

    runs = []
    for d in A2_DEACT:
        for s in hist:
            torch.manual_seed(s)
            base = Engine(config=SimulationConfig(nu=nu, nv=nv, device=CPU, seed=s,
                                                  deactualization_rate=d),
                          pipeline=build_canonical_pipeline())
            base.initialize("big_bang")
            base.run(T)
            c_m = retention(base, lag)
            for k in range(nseeds):
                seed = 40_000 + 100 * s + k
                x, y, z, w = base.clone(), base.clone(), base.clone(), base.clone()
                x.config.rng.manual_seed(seed)
                y.config.rng.manual_seed(seed + 50_000)
                z.config.rng.manual_seed(seed)
                w.config.rng.manual_seed(seed)
                a, _ = updown_sweep(x, set_noise, A2_VALUES, settle=settle, measure=order)
                b, _ = updown_sweep(y, set_noise, A2_VALUES, settle=settle, measure=order)
                null = loop_area(A2_VALUES, a, b)
                up, down = updown_sweep(z, set_noise, A2_VALUES, settle=settle, measure=order)
                a_ud = loop_area(A2_VALUES, up, down)
                rev = list(reversed(A2_VALUES))
                first_down, then_up = updown_sweep(w, set_noise, rev, settle=settle, measure=order)
                a_du = loop_area(A2_VALUES, then_up[::-1], first_down[::-1])
                runs.append({"deact": d, "hist": s, "seed": seed, "C_M": c_m,
                             "null_area": null, "A_UD": a_ud, "A_DU": a_du,
                             "H": (a_ud + a_du) / 2, "drift": (a_ud - a_du) / 2,
                             "ud_up": up, "ud_down": down,
                             "du_down": first_down[::-1], "du_up": then_up[::-1]})
            print(f"deact={d} hist={s} done", flush=True)

    default = [r for r in runs if r["deact"] == A2_DEACT[0]]
    null_abs = sorted(abs(r["null_area"]) for r in default)
    p95 = null_abs[min(len(null_abs) - 1, int(0.95 * len(null_abs)))]
    areas = sorted(abs(r["H"]) for r in default)
    med = areas[len(areas) // 2] if len(areas) % 2 else 0.5 * (areas[len(areas) // 2 - 1] + areas[len(areas) // 2])
    signs = [1 if r["H"] > 0 else -1 for r in default if r["H"] != 0]
    sign_agree = max(signs.count(1), signs.count(-1)) / len(signs) if signs else 0.0
    t4 = med >= A2_T4_MULT * p95 and sign_agree >= A2_T4_SIGN

    taus = [r["C_M"] for r in runs]
    absa = [abs(r["H"]) for r in runs]
    rho = spearman(taus, absa)
    rng = random.Random(0)
    boots = []
    for _ in range(BOOT):
        idx = [rng.randrange(len(runs)) for _ in runs]
        boots.append(spearman([taus[i] for i in idx], [absa[i] for i in idx]))
    boots = sorted(b for b in boots if b == b)
    lo = boots[int((1 - CI) / 2 * len(boots))] if boots else float("nan")
    hi = boots[int((1 + CI) / 2 * len(boots)) - 1] if boots else float("nan")
    t5 = rho > 0 and lo > 0

    verdict = {
        "T4": {"median_abs_area": med, "null_p95": p95, "sign_agree": sign_agree, "pass": t4},
        "T5": {"spearman": rho, "ci": [lo, hi], "pass": t5},
    }
    out = {"experiment": "M19 A2 exp_02", "seal": args.seal, "re_commit": git_rev(RE_ROOT),
           "dft_commit": git_rev(HERE), "torch": torch.__version__, "grid": [nu, nv],
           "verdict": verdict, "runs": runs}
    payload = json.dumps(out, indent=1)
    if args.smoke:
        assert set(verdict) == {"T4", "T5"} and all(isinstance(v["pass"], bool) for v in verdict.values())
        print(f"smoke OK: {len(runs)} runs; verdicts withheld")
        return
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    res = HERE.parent / "results" / f"exp_02_hysteresis_{stamp}.json"
    res.write_text(payload)
    print(f"wrote {res}  sha256={hashlib.sha256(payload.encode()).hexdigest()}")
    for k, v in verdict.items():
        print(k, json.dumps(v))


if __name__ == "__main__":
    main()

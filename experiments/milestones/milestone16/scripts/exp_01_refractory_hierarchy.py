"""M16 exp_01: does an accumulating local refractory build a hierarchy? (run as M19 Block A3)

Registrations, all sealed before this script ran:
  - milestone16/journals/2026-08-14_exp01_prereg_v2.md  (T1-T4, kill sentence, operator shape)
  - milestone19/journals/2026-12-02_blockA_registration.md §5 (damping range, seeds, grid, ticks)
  - milestone19/journals/2026-12-03_blockA3_T3_addendum.md (T3 operationalized; sealed 0fdd250d)

Operator: reality-engine RefractoryOperator (fb36f94), Ξ = XI_ANALYTIC (γ + ln φ), cap 2.0.
Control: the refractory pipeline at damping 0, which is bit-identical to canonical
(tests/v3/test_refractory.py) and still counts events, so T3 can be reported for it.

Choices the registrations leave open, fixed here BEFORE any run and disclosed in the outcome:
  - Aggregation: each test's statistic is the median over the 5 seeds at each damping value.
    T1, T2, T4 pass if they pass at >= 1 registered damping value; the kill sentence fires if
    T2 fails at all four (registration §5). T3 follows the addendum.
  - T2 field: M (the mass/memory field), as in the control-arm measurement M16 disclosed
    (poc_05 explore_friction.py: web_metrics(M)). White-noise reference: |N(0,1)| on 128x32,
    n = 40, re-run here.
  - T3 per-seed level count: the median of its five sub-window counts. exp_05's `>` threshold
    is used as written (for continuous correlations it equals the addendum's >=). A constant
    rate series has undefined correlation; it converges with nothing.
  - T4 had no quantitative bar. Operationalized: saturation count s = ln 2 / ln Ξ (12.2).
    "Cells reach saturation": fraction with n >= s is >= 0.05. "A knee, not outrun":
    P(n >= 2s) / P(n >= s) < 0.5.
  - Diverging runs (M non-finite or |M| > 1e12) are excluded and reported (secondary cond. 2).
  - PAC (secondary cond. 1): |pac_total(3000) - pac_total(5)| / max(1, |pac_total(5)|) < 1e-8.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[5]
RE_ROOT = Path(os.environ.get("RE_ROOT", WORKSPACE / "worktrees" / "re-structural-memory"))
if not (RE_ROOT / "src" / "v3" / "operators" / "refractory.py").exists():
    raise SystemExit(f"reality-engine with RefractoryOperator not found at {RE_ROOT}")
sys.path.insert(0, str(RE_ROOT))
sys.path.insert(0, str(RE_ROOT / "proof_of_concepts" / "v4"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from src.v3.engine.config import SimulationConfig  # noqa: E402
from src.v3.engine.engine import Engine  # noqa: E402
from src.v3.engine.pipelines import build_refractory_pipeline  # noqa: E402
from src.v3.operators.refractory import XI_GROWTH  # noqa: E402
from structure import web_metrics  # noqa: E402

try:
    from fracton.core.constants import PHI  # type: ignore
except Exception:  # named derivation, never a bare literal
    PHI = (1 + 5 ** 0.5) / 2

# --- registered constants ------------------------------------------------------
GRID = (128, 32); TICKS = 3000; SEEDS = [1, 2, 3, 4, 5]
ACT_THRESHOLD = 0.05
DAMPING_MULT = [0.1, 0.3, 1.0, 3.0]               # × actualization_threshold (M19 §5)
CAP = 2.0
T1_CAP_FRAC = 0.05; T1_EVENT_CV = 0.5
T2_VOID = 0.30; T2_CV = 1.0; T2_XI_FLOOR = 0.632
T3_TILE = 8; T3_WIN = 50; T3_START = 1500; T3_SUB = 300; T3_THETA = 1 / PHI; T3_MIN_LEVELS = 3
T4_CELL_FRAC = 0.05; T4_TAIL_RATIO = 0.5
PAC_TOL = 1e-8
WHITE_N = 40
# -------------------------------------------------------------------------------

CPU = torch.device("cpu")
SAT = math.log(CAP) / math.log(XI_GROWTH)


def tile_sum(x: torch.Tensor, b: int) -> np.ndarray:
    nu, nv = x.shape
    return x[: nu - nu % b, : nv - nv % b].reshape(nu // b, b, nv // b, b).sum(dim=(1, 3)) \
        .flatten().numpy().astype(float)


def infer_levels(conv: np.ndarray, theta: float) -> int:
    """exp_05 `infer_hierarchy`, as written, returning the number of distinct levels."""
    n = conv.shape[0]
    conv = (conv + conv.T) / 2
    connectivity = (conv > theta).sum(axis=1)
    order = np.argsort(-connectivity, kind="stable")
    assigned, level = set(), 0
    for idx in order:
        if idx in assigned:
            continue
        assigned.add(idx)
        for j in range(n):
            if conv[idx, j] > theta and j not in assigned:
                assigned.add(j)
        level += 1
    return level


def level_counts(rates: np.ndarray) -> list[int]:
    """rates: (windows, tiles). Five 300-tick sub-windows of six 50-tick samples each."""
    per = T3_SUB // T3_WIN
    out = []
    for w in range(rates.shape[0] // per):
        seg = rates[w * per:(w + 1) * per]
        with np.errstate(invalid="ignore", divide="ignore"):
            c = np.corrcoef(seg.T)
        c = np.nan_to_num(c, nan=0.0)
        out.append(infer_levels(c, T3_THETA))
    return out


def run(seed: int, damping: float, nu: int, nv: int, ticks: int) -> dict:
    torch.manual_seed(seed)
    eng = Engine(config=SimulationConfig(nu=nu, nv=nv, device=CPU, seed=seed,
                                         refractory_damping=damping, refractory_cap=CAP),
                 pipeline=build_refractory_pipeline())
    eng.initialize("big_bang")
    pac0, diverged = None, None
    start = ticks // 2
    prev = None
    rates = []
    for t in range(1, ticks + 1):
        eng.tick()
        s = eng.state
        if t == 5:
            pac0 = s.pac_total
        if not torch.isfinite(s.M).all() or float(s.M.abs().max()) > 1e12:
            diverged = t
            break
        if t >= start and (t - start) % T3_WIN == 0:
            cur = tile_sum(s.n, T3_TILE)
            if prev is not None:
                rates.append((cur - prev) / T3_WIN)
            prev = cur
    s = eng.state
    pac_drift = abs(s.pac_total - pac0) / max(1.0, abs(pac0)) if pac0 is not None else float("nan")
    M = s.M.numpy().astype(float)
    n = s.n.numpy().astype(float)
    R = s.R.numpy().astype(float)
    return {
        "seed": seed, "damping": damping, "diverged_at": diverged, "pac_drift": pac_drift,
        "at_cap_frac": float((R >= CAP).mean()),
        "event_cv": float(n.std() / n.mean()) if n.mean() > 0 else 0.0,
        "n_mean": float(n.mean()), "n_median": float(np.median(n)), "n_max": float(n.max()),
        "frac_saturated": float((n >= SAT).mean()),
        "tail_ratio": float((n >= 2 * SAT).mean() / (n >= SAT).mean()) if (n >= SAT).any() else float("nan"),
        "n_hist": np.histogram(n, bins=40)[0].tolist(),
        "n_hist_edges": np.histogram(n, bins=40)[1].tolist(),
        "web": web_metrics(M),
        "levels": level_counts(np.array(rates)) if len(rates) >= 6 else [],
        "_fields": (M, R, n, torch.stack([s.E, s.I, s.M]).clone()),
    }


def lowk(M: np.ndarray, band: float = 0.25) -> np.ndarray:
    F = np.fft.fft2(M - M.mean())
    ku = np.abs(np.fft.fftfreq(M.shape[0]))[:, None]
    kv = np.abs(np.fft.fftfreq(M.shape[1]))[None, :]
    keep = (ku <= band * 0.5) & (kv <= band * 0.5)
    return np.real(np.fft.ifft2(F * keep))


def git_rev(path: Path) -> str:
    r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=path, capture_output=True)
    return r.stdout.decode().strip() or "unknown"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seal", required=True, help="commit sealing the T3 addendum")
    ap.add_argument("--smoke", action="store_true", help="tiny grid; verdicts withheld")
    args = ap.parse_args()

    st = subprocess.run([sys.executable, str(RE_ROOT / "proof_of_concepts" / "v4" / "structure.py")],
                        cwd=RE_ROOT, capture_output=True)
    if st.returncode != 0:
        raise SystemExit("structure.py selftest FAILED — metrics not trusted:\n" + st.stdout.decode()[-2000:])

    nu, nv = GRID
    ticks, seeds = TICKS, SEEDS
    if args.smoke:
        nu, nv, ticks, seeds = 64, 16, 900, [1, 2]

    rng = np.random.default_rng(0)
    white = [web_metrics(np.abs(rng.standard_normal((nu, nv)))) for _ in range(WHITE_N)]
    white_ref = {k: statistics.mean(w[k] for w in white) for k in ("void", "cv", "xi_u")}

    arms = {"control": 0.0, **{f"d{m}": m * ACT_THRESHOLD for m in DAMPING_MULT}}
    results, fields = {}, {}
    for name, d in arms.items():
        results[name] = []
        for s in seeds:
            r = run(s, d, nu, nv, ticks)
            fields[(name, s)] = r.pop("_fields")
            results[name].append(r)
            print(f"{name} seed {s} done (diverged={r['diverged_at']})", flush=True)

    # T1's third leg: disabling the operator changes the run (same seed vs control)
    for name in arms:
        for r in results[name]:
            r["identical_to_control"] = bool(torch.equal(fields[(name, r["seed"])][3],
                                                         fields[("control", r["seed"])][3]))

    def med(name, key, sub=None):
        vals = [(r[key][sub] if sub else r[key]) for r in results[name] if r["diverged_at"] is None]
        vals = [v for v in vals if v == v]
        return statistics.median(vals) if vals else float("nan")

    per_arm = {}
    for name in arms:
        ok = [r for r in results[name] if r["diverged_at"] is None]
        lv = [statistics.median(r["levels"]) for r in ok if r["levels"]]
        mono = [all(b >= a - 1 for a, b in zip(r["levels"], r["levels"][1:])) for r in ok if r["levels"]]
        a = {
            "excluded_diverged": len(results[name]) - len(ok),
            "pac_ok": all(r["pac_drift"] < PAC_TOL for r in ok),
            "at_cap_frac": med(name, "at_cap_frac"), "event_cv": med(name, "event_cv"),
            "changes_run": not any(r["identical_to_control"] for r in ok),
            "void": med(name, "web", "void"), "cv": med(name, "web", "cv"),
            "xi_u": med(name, "web", "xi_u"), "percolation": med(name, "web", "percolation"),
            "is_web_count": sum(r["web"]["is_web"] for r in ok),
            "levels_median": statistics.median(lv) if lv else float("nan"),
            "levels_nondecreasing_majority": (sum(mono) > len(mono) / 2) if mono else False,
            "frac_saturated": med(name, "frac_saturated"), "tail_ratio": med(name, "tail_ratio"),
            "n_median": med(name, "n_median"),
        }
        a["T1"] = (a["at_cap_frac"] >= T1_CAP_FRAC and a["event_cv"] >= T1_EVENT_CV and a["changes_run"])
        a["T2"] = (a["void"] >= T2_VOID and a["cv"] >= T2_CV and a["xi_u"] > T2_XI_FLOOR)
        a["T3_arm"] = (a["levels_median"] >= T3_MIN_LEVELS and a["levels_nondecreasing_majority"])
        a["T4"] = (a["frac_saturated"] >= T4_CELL_FRAC and a["tail_ratio"] < T4_TAIL_RATIO)
        per_arm[name] = a

    live = [k for k in arms if k != "control"]
    t1_arms = [k for k in live if per_arm[k]["T1"]]
    control_t3 = per_arm["control"]["T3_arm"]
    verdict = {
        "T1": any(per_arm[k]["T1"] for k in live),
        "T2": any(per_arm[k]["T2"] for k in live),
        "T3": bool(t1_arms) and all(per_arm[k]["T3_arm"] for k in t1_arms) and not control_t3,
        "T3_instrument_limit": control_t3,
        "T4": any(per_arm[k]["T4"] for k in live),
        "pac_ok": all(per_arm[k]["pac_ok"] for k in arms),
    }
    verdict["kill_sentence_fires"] = not verdict["T2"]

    # renders: seed 1 of every arm — M, isolated low-k M, R, n
    fig, axes = plt.subplots(len(arms), 4, figsize=(14, 2.0 * len(arms)))
    for i, name in enumerate(arms):
        M, R, n, _ = fields[(name, seeds[0])]
        for j, (title, F, cmap) in enumerate([("M", M, "magma"), ("M low-k", lowk(M), "coolwarm"),
                                              ("R", R, "viridis"), ("n (events)", n, "cividis")]):
            ax = axes[i, j]
            ax.imshow(F.T, origin="lower", aspect="auto", cmap=cmap, interpolation="nearest")
            ax.set_title(f"{name}: {title}", fontsize=8)
            ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout()

    out = {"experiment": "M16 exp_01 (M19 A3) refractory hierarchy", "seal": args.seal,
           "smoke": args.smoke, "re_commit": git_rev(RE_ROOT), "dft_commit": git_rev(HERE),
           "torch": torch.__version__, "xi": XI_GROWTH, "xi_name": "XI_ANALYTIC",
           "saturation_count": SAT, "grid": [nu, nv], "ticks": ticks, "seeds": seeds,
           "arms": arms, "white_reference": white_ref, "per_arm": per_arm, "verdict": verdict,
           "runs": results}
    payload = json.dumps(out, indent=1, default=float)
    if args.smoke:
        assert set(verdict) >= {"T1", "T2", "T3", "T4"}
        print(f"smoke OK: {len(arms)} arms x {len(seeds)} seeds; levels per run "
              f"{len(results['control'][0]['levels'])}; verdicts withheld")
        return
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    resdir = HERE.parent / "results"
    resdir.mkdir(exist_ok=True)
    res = resdir / f"exp_01_refractory_hierarchy_{stamp}.json"
    res.write_text(payload)
    fig.savefig(resdir / f"exp_01_refractory_hierarchy_{stamp}.png", dpi=110, bbox_inches="tight")
    print(f"wrote {res}  sha256={hashlib.sha256(payload.encode()).hexdigest()}")
    print(f"white noise: {white_ref}")
    for k, a in per_arm.items():
        print(f"{k:8} T1={a['T1']!s:5} T2={a['T2']!s:5} T3arm={a['T3_arm']!s:5} T4={a['T4']!s:5} "
              f"cap={a['at_cap_frac']:.3f} ecv={a['event_cv']:.2f} void={a['void']:.3f} "
              f"cv={a['cv']:.3f} xi={a['xi_u']:.3f} lv={a['levels_median']} "
              f"sat={a['frac_saturated']:.3f} tail={a['tail_ratio']:.3f} nmed={a['n_median']:.1f} "
              f"excl={a['excluded_diverged']} pac={a['pac_ok']}")
    print("verdict:", verdict)


if __name__ == "__main__":
    main()

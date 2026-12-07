"""M19 exp_17: is the ratchet's floor an invariant core? (EXPLORATION, no engine change)

exp_15: under five new presents the concentrated baseline lost a quarter of its large-scale structure to each of
the first two, then settled near half its twin's; the potential-return field held. One reading of the floor: what
survives is the part of the field no new regime can take away, which is Block D's invariant core turning up on its
own. If so, the surviving structure should sit in the same places, at the same scales, whatever the sequence of
regimes.

Design (two factors). Three sequences of five presents (A, B, C), each present from its own history of the same age
as the one it replaces (donor seeds 5000 + 1000 j + 100 k), are applied to each of three starting fields (seeds 1-3)
at ticks 2000, 4000, ..., 10000, memory kept, ledger corrected uniformly, run to 12000 beside the unshocked twin.
Final memory fields are compared pairwise:
  same start, different sequence   what the original field keeps  (the invariant core)
  different start, same sequence   what the regimes write in      (imprint)
  different start, different seq.  null
at cell scale and coarse-grained (4x4, 16x16 means), plus top-10% overlap, plus each against its own tick-2000 memory
and its unshocked twin. Fields saved to data/m19/ (npz).
"""
from __future__ import annotations
import hashlib, importlib.util, itertools, json, statistics, subprocess
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("e11", HERE / "exp_11_emergent_scopes.py")
e11 = importlib.util.module_from_spec(spec); spec.loader.exec_module(e11)
e10, e8, e4, torch = e11.e10, e11.e8, e11.e4, e11.torch
coarse_grain, e7 = e8.coarse_grain, e8.e7

GRID = (256, 64); T0 = 2000; SPACING = 2000; N_PRESENTS = 5; SEEDS = [1, 2, 3]; SEQS = ["A", "B", "C"]
SWAPS = [T0 + k * SPACING for k in range(N_PRESENTS)]; TEND = SWAPS[-1] + SPACING
ARMS = {"local_equal": e11.ARMS["local_equal"], "local_potential": e11.ARMS["local_potential"]}
SCALES = (1, 4, 16)
DATA = HERE.parents[4].parent / "data" / "m19"


def make_present(job):
    name, j, k = job
    torch.set_num_threads(1)
    d = e10.make(ARMS[name], 5000 + 1000 * j + 100 * k); d.run(SWAPS[k])
    s = d.state
    return job, tuple(x.numpy().copy() for x in (s.E, s.I, s.T, s.P))


def swap_from(target, present):
    s = target.state
    E, I, T, P = (torch.as_tensor(x, dtype=s.E.dtype) for x in present)
    before = float((s.E + s.I + s.M).sum())
    c = (before - float((E + I + s.M).sum())) / (2 * E.numel())
    target.state = s.replace(E=E + c, I=I + c, T=T.clone(), P=P.clone())


def M_of(x):
    return x.state.M.numpy().astype(float)


def run_main(job):
    name, seed, presents = job
    torch.set_num_threads(1)
    e = e10.make(ARMS[name], seed); e.run(T0)
    M0 = M_of(e)
    twin = e.clone(); shocked = {q: e.clone() for q in SEQS}
    ratios = {q: [] for q in SEQS}
    for t in range(T0, TEND + 1):
        if t > T0:
            twin.tick()
            for x in shocked.values():
                x.tick()
        if t in SWAPS or t == TEND:
            ct = e8.coherence(M_of(twin))["spec_large"]
            for q, x in shocked.items():
                ratios[q].append(e8.coherence(M_of(x))["spec_large"] / ct)
                if t in SWAPS:
                    swap_from(x, presents[(q, SWAPS.index(t))])
    out = {"M0": M0, "twin": M_of(twin), **{q: M_of(x) for q, x in shocked.items()}}
    print(f"{name:16} seed {seed}: ratio-to-twin at swaps+end " +
          " ".join(f"{q}:{[round(r, 2) for r in ratios[q]]}" for q in SEQS), flush=True)
    return name, seed, out, ratios


def corr_at(a, b, s):
    if s > 1:
        a, b = coarse_grain(a, block=s, rule="mean"), coarse_grain(b, block=s, rule="mean")
    return e4.corr(a, b)


def jacc(a, b, s=1):
    if s > 1:
        a, b = coarse_grain(a, block=s, rule="mean"), coarse_grain(b, block=s, rule="mean")
    return e8.jaccard(e8.top_mask(a, 0.1), e8.top_mask(b, 0.1))


def compare(F):
    """F[(seed, seq)] -> final M. Pairwise similarity by group."""
    groups = {"same_start": [], "same_seq": [], "null": []}
    for (k1, k2) in itertools.combinations(sorted(F), 2):
        g = "same_start" if k1[0] == k2[0] else ("same_seq" if k1[1] == k2[1] else "null")
        rec = {f"corr_s{s}": corr_at(F[k1], F[k2], s) for s in SCALES}
        rec.update({"jacc_top10_s1": jacc(F[k1], F[k2], 1), "jacc_top10_s4": jacc(F[k1], F[k2], 4)})
        groups[g].append(rec)
    return {g: {k: statistics.median(r[k] for r in rows) for k in rows[0]} | {"n": len(rows)} for g, rows in groups.items()}


def main():
    pjobs = [(n, j, k) for n in ARMS for j in range(len(SEQS)) for k in range(N_PRESENTS)]
    with ProcessPoolExecutor(max_workers=11) as ex:
        pres = dict(ex.map(make_present, pjobs))
    print(f"made {len(pres)} presents", flush=True)
    mjobs = [(n, s, {(SEQS[j], k): pres[(n, j, k)] for j in range(len(SEQS)) for k in range(N_PRESENTS)})
             for n in ARMS for s in SEEDS]
    with ProcessPoolExecutor(max_workers=len(mjobs)) as ex:
        runs = list(ex.map(run_main, mjobs))
    res, arrays = {}, {}
    for name in ARMS:
        rr = [(s, out, rat) for n, s, out, rat in runs if n == name]
        F = {(s, q): out[q] for s, out, _ in rr for q in SEQS}
        own = []
        for s, out, _ in rr:
            for q in SEQS:
                own.append({**{f"vsM0_s{sc}": corr_at(out[q], out["M0"], sc) for sc in SCALES},
                            **{f"vsTwin_s{sc}": corr_at(out[q], out["twin"], sc) for sc in SCALES},
                            "twin_vsM0_s1": corr_at(out["twin"], out["M0"], 1), "twin_vsM0_s16": corr_at(out["twin"], out["M0"], 16)})
        own_med = {k: statistics.median(r[k] for r in own) for k in own[0]}
        twins = {s: out["twin"] for s, out, _ in rr}
        twin_cross = statistics.median(corr_at(twins[a], twins[b], 1) for a, b in itertools.combinations(SEEDS, 2))
        bands = {f"{s}{q}": [float(x) for x in e7.spectrum(out[q])] for s, out, _ in rr for q in SEQS}
        bands.update({f"{s}twin": [float(x) for x in e7.spectrum(out["twin"])] for s, out, _ in rr})
        cmp = compare(F)
        res[name] = {"groups": cmp, "own": own_med, "twin_cross_seed_corr_s1": twin_cross, "spectra": bands,
                     "ratios": {f"{s}": rat for s, _, rat in rr}}
        for g, v in cmp.items():
            print(f"{name:16} {g:10} n={v['n']:2} corr s1 {v['corr_s1']:+.3f} s4 {v['corr_s4']:+.3f} s16 {v['corr_s16']:+.3f} "
                  f"| top10 jacc s1 {v['jacc_top10_s1']:.3f} s4 {v['jacc_top10_s4']:.3f}", flush=True)
        print(f"{name:16} own: vs M0 s1 {own_med['vsM0_s1']:+.3f} s4 {own_med['vsM0_s4']:+.3f} s16 {own_med['vsM0_s16']:+.3f}; "
              f"vs twin s1 {own_med['vsTwin_s1']:+.3f} s16 {own_med['vsTwin_s16']:+.3f}; twin vs M0 s1 {own_med['twin_vsM0_s1']:+.3f}; "
              f"twins across seeds {twin_cross:+.3f}", flush=True)
        for s, out, _ in rr:
            for k, v in out.items():
                arrays[f"{name}__{s}__{k}"] = v.astype(np.float32)
    stamp = f"{datetime.now():%Y%m%d_%H%M%S}"
    DATA.mkdir(parents=True, exist_ok=True)
    npz = DATA / f"exp_17_floor_core_fields_{stamp}.npz"
    np.savez_compressed(npz, **arrays)
    npz_sha = hashlib.sha256(npz.read_bytes()).hexdigest()
    git = lambda p: subprocess.run(["git", "rev-parse", "HEAD"], cwd=p, capture_output=True).stdout.decode().strip()  # noqa: E731
    payload = json.dumps({"experiment": "M19 exp_17 is the ratchet's floor an invariant core (exploration)", "mode": "explore",
                          "re_commit": git(e4.RE_ROOT), "dft_commit": git(HERE), "grid": list(GRID), "swaps": SWAPS, "tend": TEND,
                          "seeds": SEEDS, "seqs": SEQS, "arms": ARMS, "fields_npz": npz.name, "fields_sha256": npz_sha,
                          "results": res}, indent=1, default=float)
    out_p = HERE.parent / "results" / f"exp_17_floor_core_{stamp}.json"
    out_p.write_text(payload)
    print(f"wrote {out_p}  sha256={hashlib.sha256(payload.encode()).hexdigest()}  fields {npz}")


if __name__ == "__main__":
    main()

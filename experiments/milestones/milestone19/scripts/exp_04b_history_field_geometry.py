"""M19 exp_04b: the geometry of the HISTORY field under a global budget (EXPLORATION).

exp_04's render showed connected bands in R under the budget, while M did not move. exp_04 measured M
only. This measures R (suppression history) and n (event count) with the same instruments, against
white noise, for the control, the local refractory and three budgets. Reuses exp_04's run() unchanged.
"""
from __future__ import annotations
import hashlib, importlib.util, json, statistics
from datetime import datetime
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("e4", HERE / "exp_04_global_budget_refractory.py")
e4 = importlib.util.module_from_spec(spec); spec.loader.exec_module(e4)

ARMS = ["control", "local_d1", "local_d3", "budget_k0.25_d1", "budget_k0.5_d1", "budget_k1.0_d1",
        "budget_k0.5_d3"]

def geom(F):
    m = e4.measure(F)
    return {k: m[k] for k in ("xi_u", "conn_q05", "conn_q20", "xi_by_depth")}

def main():
    rng = np.random.default_rng(1)
    white = [geom(np.abs(rng.standard_normal(e4.GRID))) for _ in range(20)]
    wref = {k: statistics.mean(w[k] for w in white) for k in ("xi_u", "conn_q05", "conn_q20")}
    out = {}
    for name in ARMS:
        rows = []
        for s in e4.SEEDS:
            r = e4.run(s, e4.ARMS[name])
            rows.append({"seed": s, "R": geom(r["R"]), "n": geom(r["n"]),
                         "corr_R_M": e4.corr(r["R"], r["M"]), "corr_R_n": e4.corr(r["R"], r["n"])})
        med = lambda f: statistics.median(f(x) for x in rows)  # noqa: E731
        out[name] = {"rows": rows, "R_xi": med(lambda x: x["R"]["xi_u"]), "R_conn05": med(lambda x: x["R"]["conn_q05"]),
                     "R_conn20": med(lambda x: x["R"]["conn_q20"]), "n_xi": med(lambda x: x["n"]["xi_u"]),
                     "n_conn20": med(lambda x: x["n"]["conn_q20"]), "corr_R_M": med(lambda x: x["corr_R_M"]),
                     "corr_R_n": med(lambda x: x["corr_R_n"]),
                     "R_xi_by_depth": [statistics.median(x["R"]["xi_by_depth"][i] for x in rows) for i in range(4)]}
        o = out[name]
        print(f"{name:16} R: xi={o['R_xi']:.3f} conn05={o['R_conn05']:.3f} conn20={o['R_conn20']:.3f} "
              f"depth={','.join(f'{v:.2f}' for v in o['R_xi_by_depth'])} | n: xi={o['n_xi']:.3f} conn20={o['n_conn20']:.3f} "
              f"| corr(R,M)={o['corr_R_M']:.3f} corr(R,n)={o['corr_R_n']:.3f}", flush=True)
    print("white", {k: round(v, 3) for k, v in wref.items()})
    payload = json.dumps({"experiment": "M19 exp_04b history-field geometry (exploration)", "mode": "explore",
                          "white_reference": wref, "arms": out}, indent=1, default=float)
    res = HERE.parent / "results" / f"exp_04b_history_field_geometry_{datetime.now():%Y%m%d_%H%M%S}.json"
    res.write_text(payload)
    print(f"wrote {res}  sha256={hashlib.sha256(payload.encode()).hexdigest()}")

if __name__ == "__main__":
    main()

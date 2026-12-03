import sys, json, numpy as np
sys.path.insert(0, sys.argv[1])
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from jax_finance.fx import get_fx_market_data_for_calibration
from jax_finance.fx.data import atm, rrs, bfs, rates, spot, FWD_Points
from jax_finance.sabr import calibrate_sabr_surface_from_df, sabr_implied_vol
df = get_fx_market_data_for_calibration(atm, rrs, bfs, FWD_Points, spot, rates)
rows = list(df.iter_rows(named=True))
out = {"tenors": [r["tenor"] for r in rows], "T": [r["tenor_years"] for r in rows], "F": [r["forward"] for r in rows]}
cols_k = ["surface_10_delta_put_strike","surface_25_delta_put_strike","surface_atm_strike","surface_25_delta_call_strike","surface_10_delta_call_strike"]
cols_v = [c.replace("strike","vol") for c in cols_k]
out["K"] = [[r[c] for c in cols_k] for r in rows]; out["vol"] = [[r[c] for c in cols_v] for r in rows]
for beta in (1.0, 0.5):
    res = calibrate_sabr_surface_from_df(df, beta=beta)
    key = f"b{beta}"
    out[key] = [{k: res[i][k] for k in ("alpha","rho","nu","converged")} for i in range(len(rows))]
    # rmse in bp of vol
    rm = []
    curves = []
    for i, r in enumerate(rows):
        K = np.array([r[c] for c in cols_k]); v = np.array([r[c] for c in cols_v]) / 100
        p = res[i]
        mv = np.array(sabr_implied_vol(r["forward"], jnp.asarray(K), r["tenor_years"], p["alpha"], beta, p["rho"], p["nu"]))
        rm.append(float(np.sqrt(np.mean((mv - v) ** 2)) * 1e4))
        Kg = np.linspace(K.min()*0.995, K.max()*1.005, 121)
        cg = np.array(sabr_implied_vol(r["forward"], jnp.asarray(Kg), r["tenor_years"], p["alpha"], beta, p["rho"], p["nu"]))
        curves.append({"K": Kg.tolist(), "vol": (cg*100).tolist()})
    out[key+"_rmse"] = rm; out[key+"_curves"] = curves
json.dump(out, open("/home/claude/figs/calib.json", "w"))
print(out["tenors"]); print("T", [round(t,4) for t in out["T"]])
for b in ("b1.0","b0.5"):
    print(b, "conv", all(x["converged"] for x in out[b]), "rmse", [round(x,2) for x in out[b+"_rmse"]])
print("1y b1", out["b1.0"][out["tenors"].index("1y")]); print("1y b0.5", out["b0.5"][out["tenors"].index("1y")])

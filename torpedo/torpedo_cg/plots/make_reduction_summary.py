"""Reduction summary for torpedo_cg (same two figures as example1/plots/make_reduction_summary.py).

Run from MBAM/:  .venv/bin/python torpedo/torpedo_cg/plots/make_reduction_summary.py
Inputs : torpedo/torpedo_cg/results/geodesic_s0.npz (round 1), torpedo_cg_25__s0.npz (round 2), synthetic data
Outputs: plots/1_fim_spread.png, plots/2_reduction_cost.png, plots/reduction_summary.npz (cache of the fits)

Stages:
  torpedo_cg     26 params, FIM at nominal                       -> round 1 geodesic: Xud -> 0 (taken)
  torpedo_cg_25  25 params, FIM at parameters_25                 -> round 2 geodesic: Zw -> 0 (candidate)
  "24" candidate torpedo_cg_25 with Zw frozen at 0 (log -30), FIM at the round-2 endpoint without the Zw column
Costs (all in sigma units, realistic sensor sigma from the stat-config, 13 records, 25443 obs):
  tau        geodesic distance travelled in prediction space = cost of ONE step (added chi2 ~ tau^2)
  best fit   min ||f_reduced(theta) - f_full(nominal)||: reduced model refit to the full model's predictions
             (the example1 measure; cumulative cost of the chain)
  data       chi2 of each model's best fit to the noisy synthetic data, minus the full model's
             (what the reduction costs against real-looking data; ~1 per parameter removed is "free")
Use --refit to redo the least-squares fits instead of reading the cache.
"""
import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp
from scipy.optimize import least_squares
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

jax.config.update("jax_enable_x64", True)
HERE = Path(__file__).resolve().parent
MOD = HERE.parent
sys.path.insert(0, str(MOD))
from _paths import DATA as DATA_DIR, find  # noqa: E402
RES = MOD / "results"
_rel = types.ModuleType("relevon")
_rel.Parameters = lambda values, model_id, metadata: types.SimpleNamespace(values=values, model_id=model_id)
sys.modules.setdefault("relevon", _rel)


def load(name):
    spec = importlib.util.spec_from_file_location(name, find(name))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


full, red25, sc = load("torpedo_cg"), load("torpedo_cg_25"), load("statistical_configuration")
sigma = np.asarray(sc.kwargs["sigma"])
data = np.load(DATA_DIR / "torpedo_cg_data.npy")
names25 = red25.parameter_names
IZW = names25.index("Zw")
ZW_OFF = -30.0                                             # log Zw: exp(-30) ~ 1e-13, i.e. Zw = 0

g1, g2 = np.load(RES / "geodesic_s0.npz"), np.load(RES / "torpedo_cg_25__s0.npz")
th_full0 = np.asarray(load("parameters").parameters.values, float)
th25_0 = np.asarray(load("parameters_25").parameters.values, float)
th24_0 = np.delete(g2["theta"][-1], IZW)                   # round-2 endpoint, Zw removed


def pred_full(th):
    return jnp.concatenate([full.predict_record(th, r) for r in sc.records]) / sigma


def pred_25(th):
    return jnp.concatenate([red25.predict_record(th, r) for r in sc.records]) / sigma


def pred_24(th):
    return pred_25(jnp.insert(th, IZW, ZW_OFF))


PRED = {"torpedo_cg": pred_full, "torpedo_cg_25": pred_25, "24 (Zw = 0)": pred_24}
START = {"torpedo_cg": th_full0, "torpedo_cg_25": th25_0, "24 (Zw = 0)": th24_0}
NPAR = {"torpedo_cg": 26, "torpedo_cg_25": 25, "24 (Zw = 0)": 24}
TARGET = np.asarray(jax.jit(pred_full)(th_full0))         # full model at nominal, whitened
DATA_W = data / sigma


def fit(name, y):
    f, J = jax.jit(PRED[name]), jax.jit(jax.jacfwd(PRED[name]))
    sol = least_squares(lambda t: np.asarray(f(t)) - y, START[name], jac=lambda t: np.asarray(J(t)),
                        method="trf", x_scale="jac", ftol=1e-10, xtol=1e-10, gtol=1e-10, max_nfev=200)
    print(f"  {name:14s} {'model' if y is TARGET else 'data '} fit: ||r|| = {np.linalg.norm(sol.fun):.4f}, "
          f"chi2 = {sol.fun @ sol.fun:.1f}, nfev {sol.nfev}", flush=True)
    return float(sol.fun @ sol.fun)


cache = HERE / "reduction_summary.npz"
if cache.exists() and "--refit" not in sys.argv:
    c = np.load(cache)
    chi_model, chi_data, eig24 = dict(zip(PRED, c["chi_model"])), dict(zip(PRED, c["chi_data"])), c["eig24"]
else:
    print("fitting (a few minutes) ...", flush=True)
    chi_model = {k: (0.0 if k == "torpedo_cg" else fit(k, TARGET)) for k in PRED}
    chi_data = {k: fit(k, DATA_W) for k in PRED}
    J24 = np.asarray(jax.jit(jax.jacfwd(pred_24))(jnp.asarray(th24_0)))
    eig24 = np.linalg.eigvalsh(J24.T @ J24)
    np.savez(cache, chi_model=[chi_model[k] for k in PRED], chi_data=[chi_data[k] for k in PRED], eig24=eig24)

rows = [
    dict(name="torpedo_cg", n=26, eig=g1["eigenvalues"], tau=float(g1["tau"][-1]), limit="Xud → 0\n(taken)"),
    dict(name="torpedo_cg_25", n=25, eig=g2["eigenvalues"], tau=float(g2["tau"][-1]), limit="Zw → 0\n(candidate)"),
    dict(name="24 (Zw = 0)", n=24, eig=eig24, tau=None, limit=None),
]
for r in rows:
    r["resid"] = np.sqrt(chi_model[r["name"]])
    r["dchi"] = chi_data[r["name"]] - chi_data["torpedo_cg"]
    print(f"{r['name']:14s} n={r['n']}  min eig {r['eig'].min():.3g}  best-fit dist {r['resid']:.3f}  "
          f"data chi2 {chi_data[r['name']]:.1f} (Δ {r['dchi']:+.1f})"
          + (f"  tau {r['tau']:.3f}" if r["tau"] else ""))

ns = [r["n"] for r in rows]
CAND = "tab:orange"

# ---------------------------------------------------------------- Figure 1: FIM spread
fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw=dict(width_ratios=[1.35, 1]))
for r in rows:
    c = CAND if r["n"] == 24 else "tab:blue"
    a1.scatter([r["n"]] * len(r["eig"]), r["eig"], s=34, color=c, zorder=3, alpha=.85)
    a1.plot([r["n"] - .2, r["n"] + .2], [r["eig"].min()] * 2, color="tab:red", lw=2, zorder=4)
    a1.annotate(f"min {r['eig'].min():.2g}", (r["n"] - .24, r["eig"].min() * 1.6), fontsize=8, color="tab:red",
                va="bottom", ha="left")
a1.axhline(1.0, color="k", ls="--", lw=1)
a1.text(23.6, 1.15, "eigenvalue = 1", fontsize=8, ha="right")
a1.set_yscale("log"); a1.invert_xaxis(); a1.set_xlim(26.6, 23.4)
a1.set_xticks(ns); a1.set_xticklabels(["26\ntorpedo_cg", "25\ntorpedo_cg_25", "24\nZw = 0 (not taken)"])
a1.set_xlabel("number of parameters (more reduced →)"); a1.set_ylabel("FIM eigenvalue (realistic sigma)")
a1.set_title("FIM eigenvalue ladder at each stage (red = sloppiest)"); a1.grid(alpha=.3, which="both")

a2.plot(ns, [r["eig"].min() for r in rows], "o-", color="tab:red", label="smallest eigenvalue")
a2.plot(ns, [r["eig"].max() for r in rows], "o-", color="tab:green", label="largest eigenvalue")
a2.set_yscale("log"); a2.invert_xaxis(); a2.set_xticks(ns)
a2.set_xlabel("number of parameters"); a2.set_ylabel("eigenvalue")
a3 = a2.twinx()
a3.plot(ns, [r["eig"].max() / r["eig"].min() for r in rows], "s--", color="gray", label="spread (max/min)")
a3.set_ylabel("spread  max/min  (dashed)"); a3.set_yscale("log")
h1, l1 = a2.get_legend_handles_labels(); h2, l2 = a3.get_legend_handles_labels()
a2.legend(h1 + h2, l1 + l2, fontsize=8, loc="center right"); a2.set_title("Extremes and spread"); a2.grid(alpha=.3)
fig.text(0.5, 0.005, "26: at nominal.  25: at parameters_25 (round-1 endpoint mapped).  "
         "24: at the round-2 endpoint with Zw removed (candidate, orange).", ha="center", fontsize=8, color="gray")
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(HERE / "1_fim_spread.png", dpi=140); plt.close(fig)

# ---------------------------------------------------------------- Figure 2: reduction cost
fig, (b1, b2) = plt.subplots(1, 2, figsize=(13, 5.2))
b1.plot(ns, [r["resid"] for r in rows], "o-", color="tab:purple", lw=2,
        label="best-fit distance to the full model's predictions")
b1.plot(ns, [np.sqrt(max(r["dchi"], 0)) for r in rows], "s--", color="tab:brown", lw=1.5,
        label="√(Δχ² vs data) after refitting to the noisy data")
for r in rows:
    b1.annotate(f"{r['resid']:.2f}", (r["n"], r["resid"]), textcoords="offset points", xytext=(0, 8),
                ha="center", fontsize=9, color="tab:purple")
    if r["n"] == 26:
        continue
    b1.annotate(f"Δχ² = {r['dchi']:.1f}", (r["n"], np.sqrt(max(r["dchi"], 0))), textcoords="offset points",
                xytext=(-8, 4), ha="left", fontsize=8, color="tab:brown")
b1.axhline(1.0, color="gray", ls=":", lw=1); b1.text(24.05, 1.04, "1 sigma", fontsize=8, color="gray", ha="right")
b1.invert_xaxis(); b1.set_xticks(ns); b1.set_xticklabels(["26", "25", "24\n(candidate)"])
b1.set_xlabel("number of parameters (more reduced →)")
b1.set_ylabel("distance in prediction space (sigma units)")
b1.set_title("Cumulative cost of the chain"); b1.legend(fontsize=8, loc="upper left")
b1.grid(alpha=.3); b1.set_ylim(-0.1, 3.4)

steps = rows[:-1]
x = np.arange(len(steps))
bars = b2.bar(x, [r["tau"] for r in steps], color=["tab:blue", CAND], edgecolor="k")
for b, r in zip(bars, steps):
    b2.text(b.get_x() + b.get_width() / 2, r["tau"] / 2, f"τ = {r['tau']:.2f}\nτ² ≈ {r['tau']**2:.1f}",
            ha="center", va="center", fontsize=10, color="white", fontweight="bold")
b2.axhline(1.0, color="gray", ls=":", lw=1)
b2.set_xticks(x); b2.set_xticklabels([f"{r['n']}→{r['n'] - 1}\n{r['limit']}" for r in steps], fontsize=9)
b2.set_ylabel("tau (data-space distance travelled, sigma units)")
b2.set_ylim(0, max(r["tau"] for r in steps) * 1.3)
b2.set_title("Cost of each single geodesic step (local geodesic.py)"); b2.grid(alpha=.3, axis="y")
fig.tight_layout(); fig.savefig(HERE / "2_reduction_cost.png", dpi=140); plt.close(fig)
print("wrote 1_fim_spread.png and 2_reduction_cost.png")

"""
Local check of torpedo_cg against the synthetic data (no relevon needed).

  1. misfit at the nominal parameters (chi2/N per channel and per record)
  2. least-squares fit from the nominal values (scipy trf, jax Jacobian)
  3. misfit after the fit, fitted vs nominal values
  4. FIM at the fit: eigenvalues and the sloppiest directions
  5. prediction of the held-out maneuver with the fitted parameters

Run from MBAM/:  .venv/bin/python torpedo/torpedo_cg/check.py
Saves: torpedo/torpedo_cg/results/fit.npz
"""
import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _paths import DATA as DATA_DIR, PARAMS, RESULTS, SIM_DATA, find  # noqa: E402

# parameters.py imports relevon.Parameters; stand in for it locally
_rel = types.ModuleType("relevon")
_rel.Parameters = lambda values, model_id, metadata: types.SimpleNamespace(values=values, model_id=model_id)
sys.modules.setdefault("relevon", _rel)


def load(name):
    spec = importlib.util.spec_from_file_location(name, find(name))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


model = load("torpedo_cg")
sc = load("statistical_configuration")
prm = load("parameters")
names = model.parameter_names
data = np.load(DATA_DIR / "torpedo_cg_data.npy")
sigma = np.asarray(sc.kwargs["sigma"])
CH = sc.CHANNELS
NCH = len(CH)
rec_names = [line.split("#")[1].strip() for line in (DATA_DIR / "statistical_configuration.py").read_text().splitlines()
             if line.strip().startswith("dict(  #")]
th0 = np.asarray(prm.parameters.values, float)


def residual(th):
    return (jnp.concatenate([model.predict_record(th, r) for r in sc.records]) - data) / sigma


res_f, jac_f = jax.jit(residual), jax.jit(jax.jacfwd(residual))


def misfit_table(rw, title):
    print(f"\n{title}: chi2/N overall = {np.mean(rw**2):.2f}")
    print("   " + f"{'record':10s}" + "".join(f"{c:>7s}" for c in CH))
    i = 0
    for n, lay in zip(rec_names, sc.kwargs["prediction_layout"]):
        blk = rw[i:i + lay].reshape(-1, NCH)
        i += lay
        print("   " + f"{n:10s}" + "".join(f"{v:7.1f}" for v in np.mean(blk**2, axis=0)))


r0 = np.asarray(res_f(th0))
misfit_table(r0, "1) Nominal parameters")

print("\n2) Fitting from nominal ...", flush=True)
sol = least_squares(lambda t: np.asarray(res_f(t)), th0, jac=lambda t: np.asarray(jac_f(t)),
                    method="trf", x_scale="jac", ftol=1e-10, xtol=1e-10, gtol=1e-10, max_nfev=1000)
print(f"   status {sol.status}: {sol.message}  nfev={sol.nfev}")
misfit_table(sol.fun, "3) Fitted parameters")

J = sol.jac
F = J.T @ J
lam, V = np.linalg.eigh(F)
order = np.argsort(lam)[::-1]
lam, V = lam[order], V[:, order]
sd = np.sqrt(np.diag(np.linalg.pinv(F)))
is_log = np.array([t == "log" for t in model.parameter_transforms])
nat = lambda th: np.where(is_log, np.exp(th), th)  # noqa: E731
print(f"\n   {'param':6s} {'nominal':>11s} {'fit':>11s} {'sd':>9s}   (sd of log, or absolute in m for xg, yg)")
for i, p in enumerate(names):
    print(f"   {p:6s} {nat(th0)[i]:11.4g} {nat(sol.x)[i]:11.4g} {sd[i]:9.3g}")

print("\n4) FIM at the fit (log params; xg, yg in m)")
print("   eigenvalues: " + "  ".join(f"{v:.2g}" for v in lam))
print(f"   {(lam < 1).sum()} below 1, spanning {np.log10(lam[0] / lam[-1]):.1f} decades")
for j in range(1, 7):
    v = V[:, -j]
    top = np.argsort(np.abs(v))[::-1][:4]
    print(f"   sloppy #{j} (lam={lam[-j]:.2g}): " + ", ".join(f"{names[k]} {v[k]:+.2f}" for k in top if abs(v[k]) > 0.1))

# 5) holdout
z = np.load(SIM_DATA / "maneuvers.npz")
meta = json.loads((SIM_DATA / "maneuvers.json").read_text())
hold = dict(t=z["holdout__t_out"], t_in=z["holdout__t_in"], rpm_cmd=z["holdout__rpm_cmd"],
            fin_cmd=z["holdout__fin_cmd"], x0=np.append(z["holdout__x0"], z["holdout__rpm"][0]))
y_obs = np.column_stack([z["holdout__y_meas"], z["holdout__rpm_meas"]])
sig_ch = np.append(meta["sigma"], meta["sigma_rpm"])
for lbl, th in [("nominal", th0), ("fitted", sol.x)]:
    y = np.asarray(model.predict_record(th, hold)).reshape(-1, NCH)
    c2 = np.mean(((y - y_obs) / sig_ch) ** 2, axis=0)
    print(f"\n5) holdout, {lbl}: chi2/N = {c2.mean():.2f}  per channel: " +
          " ".join(f"{c}={v:.1f}" for c, v in zip(CH, c2)))

(RESULTS).mkdir(exist_ok=True)
np.savez(RESULTS / "fit.npz", theta_nominal=th0, theta_fit=sol.x, F=F, eigenvalues=lam,
         eigenvectors=V, parameter_names=np.array(names), residual=sol.fun)

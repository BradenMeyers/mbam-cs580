"""
Local preview of relevon's Fit Data: least squares (scipy trf, jax Jacobian) from
parameters_guess, on the generated dataset. Reports fitted vs. true in Cramer-Rao sigma.

Run from MBAM/:  .venv/bin/python torpedo/relevon/fit_local.py [model_name ...]
"""
import re
import sys
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp
from scipy.optimize import least_squares

jax.config.update("jax_enable_x64", True)
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from build import TARGETS          # noqa: E402
from verify import load            # noqa: E402


def read_values(path):
    txt = path.read_text()
    return np.array([float(v) for v in re.search(r"values=np\.array\(\[(.*?)\]\)", txt, re.S).group(1).split(",")])


def fit(model_name):
    d = HERE / model_name
    model = load(d / f"{model_name}.py", model_name)
    sc = load(d / "statistical_configuration.py", f"{model_name}_sc")
    data = np.load(d / f"{model_name}_data.npy")
    sigma = np.asarray(sc.kwargs["sigma"])
    th_true, th0 = read_values(d / "parameters_true.py"), read_values(d / "parameters_guess.py")

    def res(p):
        return (jnp.concatenate([model.predict_record(p, r) for r in sc.records]) - data) / sigma

    rj, jj = jax.jit(res), jax.jit(jax.jacfwd(res))
    sol = least_squares(lambda p: np.asarray(rj(p)), th0, jac=lambda p: np.asarray(jj(p)),
                        method="trf", x_scale="jac", ftol=1e-10, xtol=1e-10, gtol=1e-10)
    J = sol.jac
    cov = np.linalg.pinv(J.T @ J)
    sd = np.sqrt(np.diag(cov))
    chi2 = np.sum(sol.fun**2) / (len(data) - len(th0))
    print(f"== {model_name}: chi2/dof = {chi2:.3f}, nfev = {sol.nfev}")
    print(f"   {'param':6s} {'true':>10s} {'guess':>10s} {'fit':>10s} {'sd(log)':>9s} {'(fit-true)/sd':>13s}")
    for i, p in enumerate(model.parameter_names):
        print(f"   {p:6s} {np.exp(th_true[i]):10.4g} {np.exp(th0[i]):10.4g} {np.exp(sol.x[i]):10.4g} "
              f"{sd[i]:9.3g} {(sol.x[i] - th_true[i]) / sd[i]:13.2f}")


if __name__ == "__main__":
    for n in sys.argv[1:] or ["torpedo_surge", "torpedo_steering", "torpedo_diving"]:
        fit(n)

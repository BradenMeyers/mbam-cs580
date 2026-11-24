"""
Check the generated relevon files offline (no relevon needed):
  1. import <model>.py and statistical_configuration.py standalone, as the site would;
  2. predictions at the true parameters == numpy Subsystem.predict (same RK4) and
     prediction lengths == prediction_layout;
  3. whitened residual at the truth vs. the dataset: should be ~ N(0,1) (chi2/N ~ 1);
  4. autodiff (jax.jacfwd) FIM eigenvalues vs. the finite-difference FIM in analysis/results.

Run from MBAM/:  .venv/bin/python torpedo/relevon/verify.py [model_name ...]
"""
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
sys.path.insert(0, str(HERE))

from build import TARGETS                      # noqa: E402
from records import load_records               # noqa: E402
from subsystems import Subsystem               # noqa: E402


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def check(model_name):
    sub_name, drop = TARGETS[model_name]
    d = HERE / model_name
    model = load(d / f"{model_name}.py", model_name)
    sc = load(d / "statistical_configuration.py", f"{model_name}_sc")
    data = np.load(d / f"{model_name}_data.npy")
    sigma = np.asarray(sc.kwargs["sigma"])
    sub = Subsystem(sub_name)
    th_full = sub.theta_true()
    th = np.array([th_full[sub.free.index(p)] for p in model.parameter_names])
    recs, _ = load_records(sub.record_names)
    by = {r["name"]: r for r in recs}

    pred = jax.jit(model.predict_record)
    t0 = time.time()
    ys = [np.asarray(pred(th, r)) for r in sc.records]
    t_first = time.time() - t0
    lens_ok = [len(y) for y in ys] == list(sc.kwargs["prediction_layout"])
    err = max(np.max(np.abs(ys[i] - sub.predict(th_full, by[n]).ravel()))
              for i, n in enumerate(sub.record_names))
    y = np.concatenate(ys)
    chi2 = np.mean(((data - y) / sigma) ** 2)

    def whitened(p):
        return jnp.concatenate([model.predict_record(p, r) for r in sc.records]) / sigma

    t0 = time.time()
    J = np.asarray(jax.jit(jax.jacfwd(whitened))(th))
    t_jac = time.time() - t0
    lam = np.sort(np.linalg.eigvalsh(J.T @ J))[::-1]

    fd = HERE.parent / "analysis" / "results" / f"fim_{sub_name}.npz"
    fd_note = ""
    if fd.exists() and not drop:
        lam_fd = np.load(fd)["eigenvalues"]
        fd_note = f"max rel diff vs FD FIM eigenvalues: {np.max(np.abs(lam - lam_fd) / lam_fd):.1e}"
    print(f"== {model_name}: layout ok={lens_ok}  max|jax - numpy| = {err:.1e}  "
          f"chi2/N at truth = {chi2:.3f}  (first predict {t_first:.1f}s, jacobian {t_jac:.1f}s)")
    print("   FIM eigenvalues: " + "  ".join(f"{v:.3g}" for v in lam))
    if fd_note:
        print("   " + fd_note)


if __name__ == "__main__":
    for n in sys.argv[1:] or list(TARGETS):
        check(n)

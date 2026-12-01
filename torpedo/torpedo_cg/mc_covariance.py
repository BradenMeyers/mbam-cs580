"""
Monte Carlo check of a model's parameter covariance and of the prediction uncertainty it implies.

For k = 1..K:
  1. new training data = TRUE outputs of the 13 training maneuvers + fresh sensor noise (sigma per channel)
  2. least-squares fit of the model from its start parameters (scipy trf, jax Jacobian)
  3. covariance Sigma_k = (J^T J)^-1 at the fit (directions with eigenvalue < 1e-6, i.e. no effect at all, dropped)
  4. predict the unseen test maneuvers (holdout, test_dive_lowspeed, test_dive_speedramp) and the dead-reckoned
     position, with linearized 1-sigma bands sqrt(diag(J_test Sigma_k J_test^T))
Afterwards (summary): MC spread of the fitted parameters vs. the FIM standard deviations, and for the test
maneuvers: bias of the mean prediction vs. truth, MC spread, linearized sigma, and the normalized error
(pred - truth) / sigma (honest covariance: mean square ~1, about 95 % within 2 sigma).

Run from MBAM/:
    .venv/bin/python torpedo/torpedo_cg/mc_covariance.py --model torpedo_cg_25 --params parameters_25 -K 40
    .venv/bin/python torpedo/torpedo_cg/mc_covariance.py --model torpedo_cg_24 --params parameters_24 -K 40
    .venv/bin/python torpedo/torpedo_cg/mc_covariance.py --summary torpedo_cg_25 torpedo_cg_24
Truth from a model instead of the simulator (isolates the cost of a reduction from simulator/model mismatch):
    ... --model torpedo_cg_24 --params parameters_24 --truth-model torpedo_cg_25 --truth-params parameters_25
    ... --summary torpedo_cg_25__truth_torpedo_cg_25 torpedo_cg_24__truth_torpedo_cg_25
Saves (after every run) torpedo/torpedo_cg/results/mc_<model>.npz
"""
import argparse
import importlib.util
import json
import sys
import time
import types
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _paths import DATA as DATA_DIR, PARAMS, RESULTS, SIM_DATA, find  # noqa: E402
DATA = SIM_DATA
TESTS = ["holdout", "test_dive_lowspeed", "test_dive_speedramp"]
CH = ["u", "v", "w", "p", "q", "r", "phi", "theta", "psi", "z", "n"]
IN_STRIDE = 2            # 25 Hz inputs = RK4 step, as in export_data.py
OUT_DT = 0.2             # 5 Hz outputs

_rel = types.ModuleType("relevon")
_rel.Parameters = lambda values, model_id, metadata: types.SimpleNamespace(values=values, model_id=model_id)
sys.modules.setdefault("relevon", _rel)


def load(name):
    spec = importlib.util.spec_from_file_location(name, find(name))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


Z = np.load(DATA / "maneuvers.npz")
META = json.loads((DATA / "maneuvers.json").read_text())
SIGMA_CH = np.append(META["sigma"], META["sigma_rpm"])


def truth(name):
    """True outputs (T, 11): simulator states + true rpm at the 5 Hz output times."""
    y = Z[f"{name}__y_true"]
    return np.column_stack([y, Z[f"{name}__rpm"][::5 * IN_STRIDE][:len(y)]])


def record(name):
    g = lambda k: Z[f"{name}__{k}"]  # noqa: E731
    return dict(t=g("t_out"), t_in=g("t_in")[::IN_STRIDE], rpm_cmd=g("rpm_cmd")[::IN_STRIDE],
                fin_cmd=g("fin_cmd")[::IN_STRIDE], x0=np.append(g("x0"), g("rpm")[0]))


def position(y):
    """Dead-reckoned NED position (T, 3) from outputs y (T, 11): body velocity rotated by the Euler angles,
    trapezoid integration on the output grid (same kinematics for truth and prediction)."""
    u, v, w, phi, th, psi = y[:, 0], y[:, 1], y[:, 2], y[:, 6], y[:, 7], y[:, 8]
    cf, sf, ct, st, cp, sp = jnp.cos(phi), jnp.sin(phi), jnp.cos(th), jnp.sin(th), jnp.cos(psi), jnp.sin(psi)
    vn = cp * ct * u + (cp * st * sf - sp * cf) * v + (sp * sf + cp * cf * st) * w
    ve = sp * ct * u + (cf * cp + sf * st * sp) * v + (sp * st * cf - cp * sf) * w
    vd = -st * u + ct * sf * v + ct * cf * w
    vel = jnp.stack([vn, ve, vd], axis=1)
    inc = 0.5 * OUT_DT * (vel[1:] + vel[:-1])
    return jnp.concatenate([jnp.zeros((1, 3)), jnp.cumsum(inc, axis=0)])


def run(args):
    model = load(args.model)
    sc = load("statistical_configuration")
    th0 = np.asarray(load(args.params).parameters.values, float)
    names = model.parameter_names
    train_names = [n for n, r in META["records"].items() if r["purpose"] not in ("holdout", "test")]
    assert len(train_names) == len(sc.records)
    if args.truth_model:
        tm = load(args.truth_model)
        tp = jnp.asarray(load(args.truth_params).parameters.values, float)
        y_train = np.concatenate([np.asarray(tm.predict_record(tp, r)) for r in sc.records])
        truth_out = lambda n: np.asarray(tm.predict_record(tp, record(n))).reshape(-1, len(CH))  # noqa: E731
    else:
        y_train = np.concatenate([truth(n).ravel() for n in train_names])
        truth_out = truth
    sigma = np.asarray(sc.kwargs["sigma"])
    assert y_train.shape == sigma.shape

    def pred_train(th):
        return jnp.concatenate([model.predict_record(th, r) for r in sc.records])

    f_train, J_train = jax.jit(pred_train), jax.jit(jax.jacfwd(pred_train))
    test_recs = {n: record(n) for n in TESTS}

    def pred_test(th):  # outputs (T*11) and positions (T*3) for every test maneuver, concatenated
        parts = []
        for n in TESTS:
            y = model.predict_record(th, test_recs[n]).reshape(-1, len(CH))
            parts += [y.ravel(), position(y).ravel()]
        return jnp.concatenate(parts)

    f_test, J_test = jax.jit(pred_test), jax.jit(jax.jacfwd(pred_test))
    y_test_true = np.concatenate(sum([[truth_out(n).ravel(), np.asarray(position(truth_out(n))).ravel()]
                                      for n in TESTS], []))

    tag = args.model + (f"__truth_{args.truth_model}" if args.truth_model else "")
    out = RESULTS / f"mc_{tag}.npz"
    out.parent.mkdir(exist_ok=True)
    rng = np.random.default_rng(args.seed)
    TH, SD, PRED, PSD, CHI2, NFEV = [], [], [], [], [], []
    t0 = time.time()
    for k in range(args.K):
        data = y_train + rng.normal(size=y_train.shape) * sigma
        res = lambda th: (np.asarray(f_train(th)) - data) / sigma  # noqa: E731
        jac = lambda th: np.asarray(J_train(th)) / sigma[:, None]  # noqa: E731
        sol = least_squares(res, th0, jac=jac, method="trf", x_scale="jac", ftol=1e-10, xtol=1e-10,
                            gtol=1e-10, max_nfev=args.max_nfev)
        lam, V = np.linalg.eigh(sol.jac.T @ sol.jac)
        keep = lam > 1e-6
        Sig = (V[:, keep] / lam[keep]) @ V[:, keep].T
        Jt = np.asarray(J_test(sol.x))
        TH.append(sol.x); SD.append(np.sqrt(np.diag(Sig)))
        PRED.append(np.asarray(f_test(sol.x))); PSD.append(np.sqrt(np.einsum("ij,jk,ik->i", Jt, Sig, Jt)))
        CHI2.append(np.mean(sol.fun ** 2)); NFEV.append(sol.nfev)
        print(f"run {k + 1:3d}/{args.K}: chi2/N {CHI2[-1]:.3f}  nfev {sol.nfev:3d}  dropped dirs {np.sum(~keep)}  "
              f"[{time.time() - t0:.0f} s]", flush=True)
        np.savez(out, theta=np.array(TH), sd=np.array(SD), pred=np.array(PRED), pred_sd=np.array(PSD),
                 chi2=np.array(CHI2), nfev=np.array(NFEV), truth=y_test_true, theta0=th0,
                 parameter_names=np.array(names), tests=np.array(TESTS),
                 test_lengths=np.array([len(Z[f"{n}__t_out"]) for n in TESTS]), model=args.model)


def summary(models):
    R = {m: np.load(RESULTS / f"mc_{m}.npz") for m in models}
    for m, z in R.items():
        names = list(z["parameter_names"])
        is_log = np.array([nm not in ("xg", "yg") for nm in names])
        mc_sd, fim_sd = z["theta"].std(0, ddof=1), z["sd"].mean(0)
        print(f"\n=== {m}: {len(z['chi2'])} runs, training chi2/N {z['chi2'].mean():.3f} ===")
        print("  parameter    mean fit   MC sd   FIM sd   ratio   (sd of log, or absolute for xg, yg)")
        for i, nm in enumerate(names):
            mean = np.exp(z["theta"][:, i].mean()) if is_log[i] else z["theta"][:, i].mean()
            print(f"  {nm:9s} {mean:11.4g} {mc_sd[i]:8.3g} {fim_sd[i]:8.3g} {mc_sd[i] / fim_sd[i]:6.2f}")

    print("\n=== Test maneuvers (never used in fitting): prediction vs truth ===")
    print("  bias = |mean prediction - truth| (RMS over time),  MC = spread of predictions across runs,")
    print("  lin = linearized 1-sigma from each run's covariance,  NEES = mean((pred - truth)/lin)^2,")
    print("  in2 = fraction of (run, time) with |pred - truth| < 2 lin.  Honest covariance: NEES ~ 1, in2 ~ 0.95")
    shown = [("u", 0), ("v", 1), ("w", 2), ("q", 4), ("theta", 7), ("z", 9)]
    for ti, test in enumerate(R[models[0]]["tests"]):
        print(f"\n  {test}")
        print("    " + f"{'channel':10s}" + "".join(f"{m:>44s}" for m in models))
        print("    " + f"{'':10s}" + "".join(f"{'bias':>11s}{'MC':>9s}{'lin':>9s}{'NEES':>8s}{'in2':>7s}" for _ in models))
        rows = [(c, ("out", j)) for c, j in shown] + [(f"pos {a}", ("pos", j)) for j, a in enumerate("NED")] \
            + [(f"pos {a} end", ("end", j)) for j, a in enumerate("NED")]
        for label, (kind, j) in rows:
            line = "    " + f"{label:10s}"
            for m in models:
                z = R[m]
                L = z["test_lengths"]
                start = int(sum(Ln * (len(CH) + 3) for Ln in L[:ti]))
                T = int(L[ti])
                if kind == "out":
                    idx = start + np.arange(T) * len(CH) + j
                else:
                    idx = start + T * len(CH) + np.arange(T) * 3 + j
                    if kind == "end":
                        idx = idx[-1:]
                P, S, Y = z["pred"][:, idx], z["pred_sd"][:, idx], z["truth"][idx]
                ok = S > 0
                err = P - Y
                bias = np.sqrt(np.mean((P.mean(0) - Y) ** 2))
                mc = np.sqrt(np.mean(P.var(0, ddof=1)))
                lin = np.sqrt(np.mean(S ** 2))
                nees = np.mean((err[ok] / S[ok]) ** 2)
                in2 = np.mean(np.abs(err[ok]) < 2 * S[ok])
                line += f"{bias:11.3g}{mc:9.3g}{lin:9.3g}{nees:8.2f}{in2:7.2f}"
            print(line)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="torpedo_cg_25")
    ap.add_argument("--params", default="parameters_25")
    ap.add_argument("-K", type=int, default=40, help="number of Monte Carlo runs")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--max-nfev", type=int, default=100)
    ap.add_argument("--truth-model", help="generate the true outputs with this model instead of the simulator")
    ap.add_argument("--truth-params", default="parameters_25")
    ap.add_argument("--summary", nargs="+", metavar="MODEL", help="summarize saved runs instead of running")
    a = ap.parse_args()
    summary(a.summary) if a.summary else run(a)

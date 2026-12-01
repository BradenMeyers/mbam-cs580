"""
CG/CB position study for torpedo_cgb: which of the six positions (xg yg zg xb yb zb) does the data need?

For one data set (baseline or a make_data.py --tag scenario):
  1. FIM at the TRUE point (nominal values + the scenario's r_g, r_b): spectrum, condition number (structural check),
     eigenvectors in which a position loads > 0.2, FIM sd of each position, 6x6 position correlation.
  2. Fit all 29 parameters to the data, starting from parameters_cgb (CB at the origin: the start does not know
     the answer). chi2, fitted positions +- sd.
  3. Fix-at-0 reductions. The positions are signed (identity transform), so "-> 0" is an interior point, not a
     manifold boundary, and a geodesic cannot reduce it. The profile equivalent: refit with a group held at 0,
     report delta chi2 (= the cost of the reduction, sigma units squared) and which parameters compensate.
     The refit starts with r_g - r_b kept (a fixed CB component moves the CG with it), so the statics survive
     (shift in sd units). Next to it, the linear FIM prediction delta chi2 ~ theta_G^T (Sigma_GG)^-1 theta_G.

Log parameters are bounded to [start - 12, start + 6] in the fits (a parameter that runs to 0, like Xud or Yv,
stops at ~6e-6 of its start instead of wandering to 1e-70 and stalling the fit).

Run from MBAM/:
    .venv/bin/python torpedo/torpedo_cg/cb_study.py                 # baseline data (CB at the origin)
    .venv/bin/python torpedo/torpedo_cg/cb_study.py --tag cb_up2    # scenario from make_data.py --tag cb_up2
Writes parameters_cgb__<tag>.py (the scenario's true point, for geodesic.py) and results/cb_study__<tag>.npz.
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

_rel = types.ModuleType("relevon")
_rel.Parameters = lambda values, model_id, metadata: types.SimpleNamespace(values=values, model_id=model_id)
sys.modules.setdefault("relevon", _rel)


def load(name):
    spec = importlib.util.spec_from_file_location(name, find(name))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="", help="scenario tag (make_data.py --tag); empty = baseline data")
ap.add_argument("--model", default="torpedo_cgb")
ap.add_argument("--start", default="parameters_cgb", help="parameter file the fit starts from")
ap.add_argument("--max-nfev", type=int, default=150, help="full fit")
ap.add_argument("--group-nfev", type=int, default=150, help="each fix-at-0 refit")
ap.add_argument("--groups", default="", help="only these fix-at-0 groups (comma-separated substrings of the names)")
ap.add_argument("--out-suffix", default="", help="extra suffix for the results npz (e.g. a rerun of some groups)")
args = ap.parse_args()

sfx = f"__{args.tag}" if args.tag else ""
label = args.tag or "baseline"
model = load(args.model)
sc = load(f"statistical_configuration{sfx}")
start_mod = load(args.start)
data = np.load(DATA_DIR / f"torpedo_cg_data{sfx}.npy")
meta = json.loads((DATA / f"maneuvers{sfx}.json").read_text())
sigma = np.asarray(sc.kwargs["sigma"], float)
names = list(model.parameter_names)
n = len(names)
POS = ["xg", "yg", "zg", "xb", "yb", "zb"]
ipos = [names.index(p) for p in POS]
is_log = np.array([t == "log" for t in model.parameter_transforms])

# ---- true point: nominal + scenario geometry (simulator default: r_bb = 0, r_bg = [0, 0, 0.02])
th_start = np.asarray(start_mod.parameters.values, float)
r_b, r_g = meta.get("r_bb", [0.0, 0.0, 0.0]), meta.get("r_bg", [0.0, 0.0, 0.02])
th_true = th_start.copy()
th_true[ipos] = list(r_g) + list(r_b)
if args.tag:
    vals = ",\n".join(f"        {v!r}" for v in th_true)
    (PARAMS / f"parameters_cgb{sfx}.py").write_text(f'''import numpy as np
from relevon import Parameters

# torpedo_cgb at the TRUE geometry of scenario "{args.tag}" (written by cb_study.py): nominal values
# (parameters_cgb) with r_g = {list(r_g)}, r_b = {list(r_b)} (m, relative to the origin).
# Order: {", ".join(names)}
parameters = Parameters(
    values=np.array([
{vals},
    ]),
    model_id="torpedo_cgb",
    metadata={{"description": "torpedo_cgb nominal, scenario {args.tag} geometry", "source": "cb_study.py"}},
)
''')


def pred(th):
    return jnp.concatenate([model.predict_record(th, r) for r in sc.records])


f_pred, J_pred = jax.jit(pred), jax.jit(jax.jacfwd(pred))


def fim(th):
    J = np.asarray(J_pred(jnp.asarray(th))) / sigma[:, None]
    return J.T @ J


def pinv_sd(F):
    # ABSOLUTE cutoff (as mc_covariance.py): positions are in m, so the spectrum spans ~1e13 and a relative
    # cutoff would throw away the real sloppy directions (Xud, Zw, CD2, ...). Below 1e-6 = no effect at all.
    lam, V = np.linalg.eigh(F)
    keep = lam > 1e-6
    Sig = (V[:, keep] / lam[keep]) @ V[:, keep].T
    return Sig, np.sqrt(np.diag(Sig))


lo = np.where(is_log, th_start - 12, -np.inf)
hi = np.where(is_log, th_start + 6, np.inf)


def fit(x0, fixed=(), max_nfev=None):
    """Least squares over the free parameters; `fixed` indices are held at 0."""
    free = np.array([i for i in range(n) if i not in fixed])
    base = np.asarray(x0, float).copy()
    base[list(fixed)] = 0.0

    def full(xf):
        th = base.copy()
        th[free] = xf
        return th

    res = lambda xf: (np.asarray(f_pred(jnp.asarray(full(xf)))) - data) / sigma  # noqa: E731
    jac = lambda xf: np.asarray(J_pred(jnp.asarray(full(xf))))[:, free] / sigma[:, None]  # noqa: E731
    x0f = np.clip(base[free], lo[free] + 1e-9, hi[free] - 1e-9)
    sol = least_squares(res, x0f, jac=jac, bounds=(lo[free], hi[free]), method="trf", x_scale="jac",
                        ftol=1e-10, xtol=1e-10, gtol=1e-10, max_nfev=max_nfev or args.max_nfev)
    return full(sol.x), float(np.sum(sol.fun ** 2)), sol.nfev, sol.status


out = RESULTS / f"cb_study__{label}{args.out_suffix}.npz"
out.parent.mkdir(exist_ok=True)
R = dict(parameter_names=np.array(names), theta_true=th_true, theta_start=th_start, tag=label,
         r_b=np.array(r_b), r_g=np.array(r_g))
t0 = time.time()
print(f"=== {label}: r_g = {r_g}, r_b = {r_b} (m); {data.size} observations")

# ---- 1. FIM at the true point
F = fim(th_true)
lam, V = np.linalg.eigh(F)
Sig, sd = pinv_sd(F)
corr = Sig[np.ix_(ipos, ipos)] / np.outer(sd[ipos], sd[ipos])
print(f"\n1) FIM at the true point  [{time.time() - t0:.0f} s]")
print(f"   eigenvalues (ascending): {np.array2string(lam[:8], precision=3)} ... largest {lam[-1]:.3g}")
print(f"   condition number {lam[-1] / lam[0]:.3g}; smallest eigenvalue {lam[0]:.3g} (machine zero would be ~1e-10 or less)")
for k in range(n):
    v = V[:, k]
    if np.max(np.abs(v[ipos])) > 0.2:
        top = np.argsort(-np.abs(v))[:5]
        print(f"   eigenvalue {lam[k]:10.4g}: " + ", ".join(f"{names[i]} {v[i]:+.2f}" for i in top if abs(v[i]) > 0.05))
print("   FIM sd (mm): " + "  ".join(f"{p} {sd[i] * 1e3:.3f}" for p, i in zip(POS, ipos)))
print("   position correlation:\n" + "\n".join("     " + f"{p:3s}" + "".join(f"{c:+7.3f}" for c in row)
                                              for p, row in zip(POS, corr)))
R.update(fim_true=F, eigenvalues_true=lam, eigenvectors_true=V, sd_true=sd, corr_pos_true=corr)
np.savez(out, **R)

# ---- 2. full fit
r_true = np.sum(((np.asarray(f_pred(jnp.asarray(th_true))) - data) / sigma) ** 2)
print(f"\n2) fit all {n} from {args.start} ...  (chi2 at the true point {r_true:.1f}, N = {data.size})", flush=True)
th_fit, chi2_fit, nfev, status = fit(th_start)
F_fit = fim(th_fit)
Sig_fit, sd_fit = pinv_sd(F_fit)
print(f"   chi2 {chi2_fit:.1f} (chi2/N {chi2_fit / data.size:.3f}), nfev {nfev}, status {status}  [{time.time() - t0:.0f} s]")
print("   positions (mm):  " + "  ".join(f"{p} {th_fit[i] * 1e3:+.2f}+-{sd_fit[i] * 1e3:.2f} (true {th_true[i] * 1e3:+.0f})"
                                         for p, i in zip(POS, ipos)))
print("   log params moved > 0.2 from nominal: " + ", ".join(
    f"{names[i]} {th_fit[i] - th_start[i]:+.2f}" for i in range(n) if is_log[i] and abs(th_fit[i] - th_start[i]) > 0.2))
R.update(theta_fit=th_fit, chi2_fit=chi2_fit, chi2_true=r_true, fim_fit=F_fit, sd_fit=sd_fit)
np.savez(out, **R)

# ---- 3. fix-at-0 reductions
GROUPS = {
    "yb": ["yb"], "xb": ["xb"], "zb": ["zb"],
    "CB at origin (xb yb zb)": ["xb", "yb", "zb"],
    "no lateral (yg yb)": ["yg", "yb"],
    "no longitudinal (xg xb)": ["xg", "xb"],
    "centreline (xg yg xb yb zb)": ["xg", "yg", "xb", "yb", "zb"],
}
at_bound = (th_fit <= lo + 1e-3) | (th_fit >= hi - 1e-3)
print("   at a bound (excluded from compensation): " + (", ".join(np.array(names)[at_bound]) or "none"))
print(f"\n3) fix-at-0 reductions (refit from the full fit; delta chi2 vs the full fit)")
print(f"   {'group':30s} {'d chi2':>9s} {'linear':>9s}  compensation (shift / sd, largest 5)")
if args.groups:
    GROUPS = {k: v for k, v in GROUPS.items() if any(g.strip() in k for g in args.groups.split(","))}
rows = []
for gname, grp in GROUPS.items():
    gi = [names.index(p) for p in grp]
    # Start keeping the statics: where a CB component is fixed at 0 and the matching CG component is free, shift
    # the CG by the same amount (r_g - r_b unchanged), so the refit only has to absorb the lost lever arm.
    x0 = th_fit.copy()
    for ax in "xyz":
        ib, ig = names.index(ax + "b"), names.index(ax + "g")
        if ib in gi and ig not in gi:
            x0[ig] -= x0[ib]
    th_g, chi2_g, nfev, status = fit(x0, fixed=gi, max_nfev=args.group_nfev)
    tg = th_fit[gi]
    d_lin = float(tg @ np.linalg.solve(Sig_fit[np.ix_(gi, gi)], tg))
    shift = (th_g - th_fit) / sd_fit
    shift[gi] = 0.0
    shift[at_bound] = 0.0                     # parameters pinned at a bound (sd ~ 0): not compensation
    top = np.argsort(-np.abs(shift))[:5]
    comp = ", ".join(f"{names[i]} {shift[i]:+.1f}" for i in top)
    print(f"   {gname:30s} {chi2_g - chi2_fit:9.2f} {d_lin:9.2f}  {comp}   [nfev {nfev}, status {status}, {time.time() - t0:.0f} s]",
          flush=True)
    rows.append((gname, chi2_g - chi2_fit, d_lin, th_g))
    R[f"group__{gname}"] = th_g
    R["group_names"] = np.array([r[0] for r in rows])
    R["group_dchi2"] = np.array([r[1] for r in rows])
    R["group_dchi2_linear"] = np.array([r[2] for r in rows])
    np.savez(out, **R)
print(f"\nsaved {out}  [{time.time() - t0:.0f} s]")

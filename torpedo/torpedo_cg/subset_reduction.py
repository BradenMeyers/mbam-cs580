"""
Chained MBAM reduction of torpedo_cg for ONE subset of maneuvers (a reduced experiment design / operating profile).

Each round, on the parameters still free:
    FIM at the current point -> geodesic along the sloppiest eigenvector (same equations as geodesic.py) ->
    at the boundary, if exactly one log-parameter runs to -inf (parameter -> 0), accept the reduction when the
    round's data-space cost tau <= --tau-max: pin that parameter at log = PIN_LOG (value ~1e-17, i.e. 0) and start
    the next round at the geodesic endpoint (= "apply the parameter map to the extracted point").
Stops at the first round that is too expensive, that is not a single parameter -> 0 (ratio, -> inf, ...), that
would send a time constant (Tn, Tf) to 0 (stiff, needs a reformulated model), or that reaches no boundary.

The reduced model is torpedo_cg with the pinned parameters set to ~0, so no new model file is needed locally.
(For upload, write the matching torpedo_cg_<n>.py and parameter map by hand, as for torpedo_cg_25/24.)

Run from MBAM/:
    .venv/bin/python torpedo/torpedo_cg/subset_reduction.py --statconfig statistical_configuration__constant_rpm
Saves torpedo/torpedo_cg/results/subset_<statconfig suffix>.npz (rounds, pinned list, final point) after every round,
and each round's geodesic as results/subset_<suffix>__round<k>.npz.
"""
import argparse
import importlib.util
import sys
import time
import types
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp
from scipy.integrate import solve_ivp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _paths import RESULTS, find  # noqa: E402

_rel = types.ModuleType("relevon")
_rel.Parameters = lambda values, model_id, metadata: types.SimpleNamespace(values=values, model_id=model_id)
sys.modules.setdefault("relevon", _rel)

PIN_LOG = -40.0
TIME_CONSTANTS = ("Tn", "Tf")


def load(name):
    spec = importlib.util.spec_from_file_location(name, find(name))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ap = argparse.ArgumentParser()
ap.add_argument("--model", default="torpedo_cg")
ap.add_argument("--params", default="parameters")
ap.add_argument("--statconfig", required=True)
ap.add_argument("--tau-max", type=float, default=2.5, help="largest accepted data-space cost of ONE reduction (sigma)")
ap.add_argument("--fix", default="",
                help='hold parameters at a natural value and out of the free set, e.g. "Tn=0.02" for a parameter the '
                     'subset cannot see at all (exact zero eigenvalue: structural, not a geodesic case)')
ap.add_argument("--tag", default="", help="extra name for the output files (e.g. deep)")
ap.add_argument("--max-rounds", type=int, default=12)
ap.add_argument("--s-max", type=float, default=15.0)
ap.add_argument("--chunk", type=float, default=0.5)
ap.add_argument("--boundary-tol", type=float, default=1e-3)
args = ap.parse_args()

model = load(args.model)
sc = load(args.statconfig)
names = list(model.parameter_names)
transforms = list(model.parameter_transforms)
N = len(names)
sigma = jnp.asarray(np.asarray(sc.kwargs["sigma"], float))
suffix = args.statconfig.split("__", 1)[1] if "__" in args.statconfig else args.statconfig
suffix += f"__{args.tag}" if args.tag else ""
out = RESULTS / f"subset_{suffix}.npz"

theta = np.asarray(load(args.params).parameters.values, float).copy()
pinned = []                                   # names pinned at PIN_LOG, in order
fixed = {}                                    # structural: name -> natural value, held out of the free set
for item in filter(None, args.fix.split(",")):
    p, val = item.split("=")
    fixed[p.strip()] = float(val)
    i = names.index(p.strip())
    theta[i] = np.log(float(val)) if transforms[i] == "log" else float(val)
rounds = []                                   # dicts per round
levels = []                                   # theta after 0, 1, 2, ... accepted reductions


def geodesic(free, theta_full):
    """Unit-speed geodesic on the free parameters. Returns arrays and the stop reason."""
    idx = np.array(free)
    base = jnp.asarray(theta_full)

    def r(th):
        full = base.at[idx].set(th)
        return jnp.concatenate([model.predict_record(full, rec) for rec in sc.records]) / sigma

    jac = jax.jit(jax.jacfwd(r))
    avv = jax.jit(lambda th, u: jax.jvp(lambda s: jax.jvp(r, (s,), (u,))[1], (th,), (u,))[1])
    n = len(free)

    def accel(th, u):
        J = np.asarray(jac(jnp.asarray(th)))
        A = np.asarray(avv(jnp.asarray(th), jnp.asarray(u)))
        return -np.linalg.lstsq(J, A, rcond=None)[0], J

    def rhs(_, y):
        th, u = y[:n], y[n:2 * n]
        a, J = accel(th, u)
        return np.concatenate([u, a - u * (u @ a), [np.linalg.norm(J @ u)]])

    th0 = theta_full[idx]
    J0 = np.asarray(jac(jnp.asarray(th0)))
    lam, V = np.linalg.eigh(J0.T @ J0)
    u0 = V[:, 0].copy()
    u0 *= -np.sign(u0[np.argmax(np.abs(u0))])
    T, TAU, TH, VEL, SP = [0.0], [0.0], [th0], [u0], [np.linalg.norm(J0 @ u0)]
    reason = "s_max"
    while T[-1] < args.s_max:
        sol = solve_ivp(rhs, (T[-1], T[-1] + args.chunk), np.concatenate([TH[-1], VEL[-1], [TAU[-1]]]),
                        method="RK45", rtol=1e-3, atol=1e-4)
        if not sol.success:
            reason = f"integrator: {sol.message}"
            break
        for k in range(1, sol.t.size):
            u = sol.y[n:2 * n, k]
            T.append(sol.t[k]); TH.append(sol.y[:n, k]); VEL.append(u / np.linalg.norm(u)); TAU.append(sol.y[2 * n, k])
            SP.append(np.nan)
        _, J = accel(TH[-1], VEL[-1])
        SP[-1] = np.linalg.norm(J @ VEL[-1])
        top = np.argsort(-np.abs(VEL[-1]))[:3]
        print(f"    t {T[-1]:5.2f} tau {TAU[-1]:.3f} |Ju|/start {SP[-1] / SP[0]:.2e}  "
              + ", ".join(f"{names[free[k]]} v={VEL[-1][k]:+.2f}" for k in top), flush=True)
        if SP[-1] / SP[0] < args.boundary_tol:
            reason = "boundary"
            break
    return dict(t=np.array(T), tau=np.array(TAU), theta=np.array(TH), velocity=np.array(VEL), speed=np.array(SP),
                eigenvalues=lam, eigenvectors=V, free=np.array(free), reason=reason)


def save(final_reason):
    np.savez(out, parameter_names=np.array(names), theta=theta, pinned=np.array(pinned, dtype=object),
             fixed=np.array([f"{k}={v}" for k, v in fixed.items()], dtype=object),
             round_param=np.array([r["param"] for r in rounds], dtype=object),
             round_tau=np.array([r["tau"] for r in rounds]), round_lam=np.array([r["lam"] for r in rounds]),
             round_accepted=np.array([r["accepted"] for r in rounds]),
             round_note=np.array([r["note"] for r in rounds], dtype=object),
             theta_levels=np.array(levels), statconfig=args.statconfig, tau_max=args.tau_max, final_reason=final_reason, allow_pickle=True)


levels.append(theta.copy())
final = "max_rounds"
t_wall = time.time()
for k in range(args.max_rounds):
    free = [i for i in range(N) if names[i] not in pinned and names[i] not in fixed]
    print(f"round {k}: {len(free)} free parameters  [{time.time() - t_wall:.0f} s]", flush=True)
    g = geodesic(free, theta)
    np.savez(RESULTS / f"subset_{suffix}__round{k}.npz", parameter_names=np.array([names[i] for i in free]), **g)
    v = g["velocity"][-1]
    running = [(names[free[j]], v[j]) for j in np.argsort(-np.abs(v)) if abs(v[j]) > 0.3]
    tau = g["tau"][-1]
    lam0 = g["eigenvalues"][0]
    desc = ", ".join(f"{p} {x:+.2f}" for p, x in running)
    print(f"  -> {g['reason']}, tau {tau:.3f}, start lam {lam0:.3g}, running off: {desc}", flush=True)
    rec = dict(param=desc, tau=tau, lam=lam0, accepted=False, note="")
    if g["reason"] != "boundary":
        rec["note"] = f"no boundary ({g['reason']})"
    elif len(running) != 1 or running[0][1] > 0 or transforms[names.index(running[0][0])] != "log":
        rec["note"] = "not a single log-parameter -> 0; needs a hand-written limit"
    elif running[0][0] in TIME_CONSTANTS:
        rec["note"] = f"{running[0][0]} -> 0 is a quasi-steady limit; needs a reformulated model"
    elif tau > args.tau_max:
        rec["note"] = f"too expensive (tau {tau:.2f} > {args.tau_max})"
    else:
        rec["accepted"] = True
        p = running[0][0]
        theta = theta.copy()
        theta[g["free"]] = g["theta"][-1]
        theta[names.index(p)] = PIN_LOG
        pinned.append(p)
        levels.append(theta.copy())
        rec["param"] = p
    rounds.append(rec)
    print(f"  {'ACCEPT ' + rec['param'] if rec['accepted'] else 'STOP: ' + rec['note']}", flush=True)
    save("running")
    if not rec["accepted"]:
        final = rec["note"]
        break
save(final)
print(f"done: pinned {pinned}; {final}; saved {out}")

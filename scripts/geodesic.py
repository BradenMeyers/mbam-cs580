"""
Local MBAM geodesic (no relevon needed). Used for every reduction in this repository because the relevon
site's geodesic job timed out on the 29-parameter torpedo model.

Geodesic on the model manifold, written with unit Euclidean speed in parameter space (as relevon stores it):
    r(theta)  = predictions / sigma                       (whitened; the data cancel out)
    J         = dr/dtheta,  FIM = J^T J
    a(u)      = -(J^T J)^-1 J^T A_uu,   A_uu = d^2 r(theta + s u)/ds^2   (second directional derivative)
    theta'    = u
    u'        = a(u) - u (u . a(u))       (keeps |u| = 1; s = Euclidean arc length = relevon's "t")
    tau'      = |J u|                     (distance travelled in data space, sigma units)
Start: theta = parameters.py values, u = an FIM eigenvector (0 = sloppiest).
Boundary: the curve keeps moving in parameter space while |J u| (data-space speed) collapses, so tau plateaus.

Run from the repository root:
    python scripts/geodesic.py                                                     # round 1: torpedo_cgb, sloppiest
    python scripts/geodesic.py --model torpedo_cgb_28 --params parameters_cgb_28   # round 2
    python scripts/geodesic.py --model torpedo_cgb_27 --params parameters_cgb_27 --fim-only 3   # spectrum only
    python scripts/geodesic.py --direction 1      # next sloppiest direction
    python scripts/geodesic.py --reverse          # flip the starting sign
    python scripts/geodesic.py --resume           # continue a saved run
    python scripts/geodesic.py --model torpedo_cg_25 --params parameters_25 --sigma-scale "z=5" --tag depth_x5
                                                  # noise study (see noise_study/run_noise_study.sh)
Saves results/<model>__s<direction>[r][__<tag>].npz after every chunk:
    t (arc length), tau, theta (steps, n), velocity (steps, n), speed (|J u|), eigenvalues/eigenvectors at the start.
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

# parameters.py imports relevon.Parameters; stand in for it locally
_rel = types.ModuleType("relevon")
_rel.Parameters = lambda values, model_id, metadata: types.SimpleNamespace(values=values, model_id=model_id)
sys.modules.setdefault("relevon", _rel)


def load(name):
    spec = importlib.util.spec_from_file_location(name, find(name))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ap = argparse.ArgumentParser()
ap.add_argument("--model", default="torpedo_cgb", help="model file (without .py), found by _paths.find")
ap.add_argument("--params", default="parameters_cgb", help="parameter file (without .py) giving the start point")
ap.add_argument("--statconfig", default="statistical_configuration", help="stat-config file (without .py)")
ap.add_argument("--sigma-scale", default="",
                help='multiply channel sigmas, e.g. "u=5,v=5,w=5" or "n=1e4" (channels: u v w p q r phi theta psi z n)')
ap.add_argument("--tag", default="", help="extra name for the output file (e.g. the noise scenario)")
ap.add_argument("--direction", type=int, default=0, help="0 = sloppiest FIM eigenvector, 1 = next, ...")
ap.add_argument("--reverse", action="store_true", help="start along -eigenvector instead")
ap.add_argument("--resume", action="store_true", help="continue from the saved npz")
ap.add_argument("--s-max", type=float, default=25.0, help="maximum arc length in parameter space")
ap.add_argument("--chunk", type=float, default=0.5, help="arc length per saved chunk")
ap.add_argument("--rtol", type=float, default=1e-3)
ap.add_argument("--atol", type=float, default=1e-4)
ap.add_argument("--boundary-tol", type=float, default=1e-3,
                help="stop when data-space speed |J u| falls below this fraction of its starting value")
ap.add_argument("--fim-only", type=int, default=0, metavar="K",
                help="print the FIM spectrum at the start point and the K sloppiest eigenvectors, then exit")
args = ap.parse_args()

model = load(args.model)
sc = load(args.statconfig)
prm = load(args.params)
names = model.parameter_names
n = len(names)
sigma = np.asarray(sc.kwargs["sigma"], float)
if args.sigma_scale:
    # every record is time-major with len(CHANNELS) outputs per time, so the flat sigma reshapes per channel
    fac = np.ones(len(sc.CHANNELS))
    for item in args.sigma_scale.split(","):
        ch, val = item.split("=")
        fac[sc.CHANNELS.index(ch.strip())] = float(val)
    sigma = (sigma.reshape(-1, len(sc.CHANNELS)) * fac).ravel()
    print("sigma per channel:", dict(zip(sc.CHANNELS, (sigma[:len(fac)]).round(5).tolist())))
sigma = jnp.asarray(sigma)


def r(th):
    return jnp.concatenate([model.predict_record(th, rec) for rec in sc.records]) / sigma


jac = jax.jit(jax.jacfwd(r))
avv = jax.jit(lambda th, u: jax.jvp(lambda s: jax.jvp(r, (s,), (u,))[1], (th,), (u,))[1])


def accel(th, u):
    J = np.asarray(jac(th))
    A = np.asarray(avv(th, u))
    a = -np.linalg.lstsq(J, A, rcond=None)[0]
    return a, J


def rhs(_, y):
    th, u = y[:n], y[n:2 * n]
    a, J = accel(jnp.asarray(th), jnp.asarray(u))
    du = a - u * (u @ a)
    return np.concatenate([u, du, [np.linalg.norm(J @ u)]])


tag = f"s{args.direction}{'r' if args.reverse else ''}" + (f"__{args.tag}" if args.tag else "")
out = RESULTS / f"{args.model}__{tag}.npz"
out.parent.mkdir(exist_ok=True)

if args.resume:
    z = np.load(out)
    T, TAU, TH, V, SP = (list(z[k]) for k in ("t", "tau", "theta", "velocity", "speed"))
    lam0, V0 = z["eigenvalues"], z["eigenvectors"]
    print(f"resuming {out.name} at t = {T[-1]:.3f}, tau = {TAU[-1]:.4f}")
else:
    th0 = np.asarray(prm.parameters.values, float)
    J0 = np.asarray(jac(jnp.asarray(th0)))
    lam0, V0 = np.linalg.eigh(J0.T @ J0)                     # ascending: column 0 = sloppiest
    if args.fim_only:
        print(f"{len(sigma)} observations; eigenvalues (ascending):", " ".join(f"{l:.3g}" for l in lam0))
        for k in range(args.fim_only):
            v = V0[:, k]
            print(f"  dir {k}: lam {lam0[k]:.3g}  sd {1 / np.sqrt(max(lam0[k], 1e-300)):.3g}  " +
                  ", ".join(f"{names[i]} {v[i]:+.2f}" for i in np.argsort(-np.abs(v))[:5] if abs(v[i]) > 0.1))
        np.savez(RESULTS / f"fim_{args.model}__{args.statconfig}.npz", eigenvalues=lam0, eigenvectors=V0,
                 parameter_names=np.array(names), theta=th0)
        sys.exit(0)
    u0 = V0[:, args.direction].copy()
    u0 *= -np.sign(u0[np.argmax(np.abs(u0))])                # default: largest component negative (log param -> 0)
    if args.reverse:
        u0 = -u0
    print(f"start: direction {args.direction}, eigenvalue {lam0[args.direction]:.4g}; u0 = " +
          ", ".join(f"{names[k]} {u0[k]:+.2f}" for k in np.argsort(-np.abs(u0))[:4] if abs(u0[k]) > 0.05))
    T, TAU, TH, V, SP = [0.0], [0.0], [th0], [u0], [np.linalg.norm(J0 @ u0)]


def save(reason):
    np.savez(out, t=np.array(T), tau=np.array(TAU), theta=np.array(TH), velocity=np.array(V), speed=np.array(SP),
             eigenvalues=lam0, eigenvectors=V0, parameter_names=np.array(names), direction=args.direction,
             reverse=args.reverse, stopped_reason=reason, model=args.model, params=args.params,
             sigma_scale=args.sigma_scale, sigma_channel=np.asarray(sigma[:len(sc.CHANNELS)]))


speed0 = SP[0]
reason = "s_max"
t_wall = time.time()
while T[-1] < args.s_max:
    y0 = np.concatenate([TH[-1], V[-1], [TAU[-1]]])
    sol = solve_ivp(rhs, (T[-1], T[-1] + args.chunk), y0, method="RK45", rtol=args.rtol, atol=args.atol)
    if not sol.success:
        reason = f"integrator: {sol.message}"
        print(reason)
        break
    for k in range(1, sol.t.size):
        th, u = sol.y[:n, k], sol.y[n:2 * n, k]
        u = u / np.linalg.norm(u)
        T.append(sol.t[k]); TH.append(th); V.append(u); TAU.append(sol.y[2 * n, k])
        SP.append(np.nan)
    _, J = accel(jnp.asarray(TH[-1]), jnp.asarray(V[-1]))
    SP[-1] = np.linalg.norm(J @ V[-1])
    top = np.argsort(-np.abs(V[-1]))[:3]
    print(f"t {T[-1]:6.2f}  tau {TAU[-1]:.4f}  |Ju| {SP[-1]:.3g} ({SP[-1] / speed0:.2e} of start)  "
          + ", ".join(f"{names[k]} v={V[-1][k]:+.3f} th={TH[-1][k]:+.2f}" for k in top)
          + f"  [{time.time() - t_wall:.0f} s]", flush=True)
    save("running")
    if SP[-1] / speed0 < args.boundary_tol:
        reason = "boundary"
        break
save(reason)
print(f"stopped: {reason}; saved {out}")

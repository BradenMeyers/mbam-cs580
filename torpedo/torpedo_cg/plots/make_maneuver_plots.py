"""Paths and input commands of every maneuver in torpedo_cg's statistical configuration.

Run from MBAM/:  .venv/bin/python torpedo/torpedo_cg/plots/make_maneuver_plots.py
Inputs : torpedo_cg/statistical_configuration.py (records: t_in, rpm_cmd, fin_cmd, x0), torpedo_cg.py, parameters.py
Outputs: plots/3_maneuver_paths.png   top view (north-east) and side view (north-depth), all maneuvers
         plots/4_maneuver_inputs.png  rpm command and rudder / stern-plane commands per maneuver

The stat-config has no positions, so each record is simulated with the torpedo_cg model at the nominal
parameters (noise-free, same RK4 on the input grid as predict_record), and the NED position is integrated
from the body velocities: p_dot = R(phi, theta, psi) [u, v, w]. Every path starts at north = east = 0 and
the record's initial depth (10 m for every maneuver) and heading.
Fin commands are [top, bottom, starboard, port] = [dr, -dr, -ds, ds], so rudder = top fin, stern plane = port fin.
"""
import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

jax.config.update("jax_enable_x64", True)
HERE = Path(__file__).resolve().parent
MOD = HERE.parent
sys.path.insert(0, str(MOD))
from _paths import DATA as DATA_DIR, find  # noqa: E402
_rel = types.ModuleType("relevon")
_rel.Parameters = lambda values, model_id, metadata: types.SimpleNamespace(values=values, model_id=model_id)
sys.modules.setdefault("relevon", _rel)


def load(name):
    spec = importlib.util.spec_from_file_location(name, find(name))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


model = load("torpedo_cg")
sc = load("statistical_configuration")
prm = load("parameters")
names = [line.split("#")[1].strip() for line in (DATA_DIR / "statistical_configuration.py").read_text().splitlines()
         if line.strip().startswith("dict(  #")]


@jax.jit
def simulate(theta, x0, rpm_cmd, fin_cmd, h):
    """Full state trajectory on the input grid (same integrator as predict_record)."""
    p = model.Params(theta)

    def step(x, inputs):
        n_cmd, f_cmd = inputs
        k1 = model.rhs(x, p, n_cmd, f_cmd)
        k2 = model.rhs(x + 0.5 * h * k1, p, n_cmd, f_cmd)
        k3 = model.rhs(x + 0.5 * h * k2, p, n_cmd, f_cmd)
        k4 = model.rhs(x + h * k3, p, n_cmd, f_cmd)
        x_next = x + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        return x_next, x_next

    _, traj = jax.lax.scan(step, x0, (rpm_cmd[:-1], fin_cmd[:-1]))
    return jnp.concatenate([x0[None, :], traj])


def ned_path(X, h):
    """North, east from body velocities and Euler angles (trapezoid rule); depth from the state."""
    u, v, w, phi, th, psi = X[:, 0], X[:, 1], X[:, 2], X[:, 6], X[:, 7], X[:, 8]
    cf, sf, ct, st, cp, sp = np.cos(phi), np.sin(phi), np.cos(th), np.sin(th), np.cos(psi), np.sin(psi)
    n_dot = cp * ct * u + (cp * st * sf - sp * cf) * v + (sp * sf + cp * cf * st) * w
    e_dot = sp * ct * u + (cf * cp + sf * st * sp) * v + (sp * st * cf - cp * sf) * w
    integ = lambda f: np.concatenate([[0.0], np.cumsum(0.5 * h * (f[1:] + f[:-1]))])  # noqa: E731
    return integ(n_dot), integ(e_dot), X[:, 9]


theta = jnp.asarray(prm.parameters.values, float)
runs = []
for name, rec in zip(names, sc.records):
    t = np.asarray(rec["t_in"])
    h = float(t[1] - t[0])
    X = np.asarray(simulate(theta, jnp.asarray(rec["x0"]), jnp.asarray(rec["rpm_cmd"]),
                            jnp.asarray(rec["fin_cmd"]), h))
    north, east, depth = ned_path(X, h)
    runs.append(dict(name=name, t=t, north=north, east=east, depth=depth, rpm=np.asarray(rec["rpm_cmd"]),
                     rudder=np.rad2deg(np.asarray(rec["fin_cmd"])[:, 0]),
                     stern=np.rad2deg(np.asarray(rec["fin_cmd"])[:, 3])))
    print(f"{name:16s} {t[-1]:4.0f} s  north {north[-1]:6.1f} m  east {east[-1]:6.1f} m  "
          f"depth {depth.min():5.2f}-{depth.max():5.2f} m")

colors = plt.cm.tab20(np.linspace(0, 1, 20))[:len(runs)]

# ---- 3: paths
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 8), width_ratios=[1, 1.6], constrained_layout=True)
for r, c in zip(runs, colors):
    ax1.plot(r["east"], r["north"], color=c, lw=1.6, label=r["name"])
    ax1.plot(r["east"][-1], r["north"][-1], "o", color=c, ms=4)
    ax2.plot(r["north"], r["depth"], color=c, lw=1.6)
    ax2.plot(r["north"][-1], r["depth"][-1], "o", color=c, ms=4)
ax1.plot(0, 0, "k^", ms=8, label="start")
ax1.set(xlabel="east (m)", ylabel="north (m)", title="Top view (x-y), true scale\nstart at the origin, dot = end")
ax1.set_xlim(-10, 40)
ax1.set_aspect("equal", adjustable="box")
ax1.grid(alpha=0.3)
ax1.legend(loc="upper right", fontsize=8.5, frameon=True, framealpha=0.9)
ax2.invert_yaxis()
ax2.set(xlabel="north (m)", ylabel="depth z (m, down)", title="Side view (x-z), depth axis exaggerated\nstart at 10 m, dot = end")
ax2.grid(alpha=0.3)
fig.suptitle("torpedo_cg maneuvers, simulated at the nominal parameters", fontsize=13)
fig.savefig(HERE / "3_maneuver_paths.png", dpi=150)

# ---- 4: inputs
ncol = 3
nrow = int(np.ceil(len(runs) / ncol))
fig, axes = plt.subplots(nrow, ncol, figsize=(15, 2.6 * nrow), sharex=True, constrained_layout=True)
for ax, r in zip(axes.flat, runs):
    ax.step(r["t"], r["rpm"], where="post", color="0.25", lw=1.4)
    ax.set_ylim(-80, 1650)
    ax.set_ylabel("rpm cmd", color="0.25")
    ax.set_title(r["name"], fontsize=10, loc="left")
    ax.grid(alpha=0.3)
    ax2 = ax.twinx()
    ax2.step(r["t"], r["rudder"], where="post", color="tab:blue", lw=1.3, label="rudder (top fin)")
    ax2.step(r["t"], r["stern"], where="post", color="tab:orange", lw=1.3, label="stern plane (port fin)")
    ax2.set_ylim(-15, 15)
    ax2.set_ylabel("fin cmd (deg)")
for ax in axes.flat[len(runs):]:
    ax.axis("off")
for ax in axes[-1]:
    ax.set_xlabel("t (s)")
handles = [plt.Line2D([], [], color="0.25", lw=1.4, label="rpm command (left axis)"),
           plt.Line2D([], [], color="tab:blue", lw=1.3, label="rudder = top fin (right axis)"),
           plt.Line2D([], [], color="tab:orange", lw=1.3, label="stern plane = port fin (right axis)")]
fig.legend(handles=handles, loc="lower right", bbox_to_anchor=(0.98, 0.04), frameon=False, fontsize=10)
fig.suptitle("torpedo_cg maneuver inputs (commands held between samples)", fontsize=13)
fig.savefig(HERE / "4_maneuver_inputs.png", dpi=150)
print("saved", HERE / "3_maneuver_paths.png", "and", HERE / "4_maneuver_inputs.png")

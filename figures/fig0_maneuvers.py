"""Fig 0: representative training maneuvers, paths and input commands (4 of the 13).

(a) top view (east vs north, axes not equal; east positive downward so the plot reads like a map turned 90 deg clockwise),
(b) side view (depth vs north), sharing the north axis. From the simulator's true states: horizontal position
    integrated from body velocities rotated by the true Euler angles (5 Hz, trapezoid), depth taken directly.
    Every path starts at north = east = 0, 10 m depth, heading north.
(c) propeller rpm command, (d) rudder command, (e) stern-plane command (fin commands [top, bottom, stbd, port]
    = [dr, -dr, -ds, ds], so rudder = top fin, stern plane = port fin). Inputs that stay at 0 are not drawn.
Inputs: data/maneuvers.{npz,json} (simulator output from make_data.py on the practice branch). Change SHOW to pick other maneuvers.
Run from the repository root:  python figures/fig0_maneuvers.py
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from style import DATA, BLUE, VERMIL, GREEN, PURPLE, INK, INK2, grid, panel, save

plt.rcParams.update({"font.size": 13, "axes.labelsize": 13, "xtick.labelsize": 12, "ytick.labelsize": 12,
                     "legend.fontsize": 13})
SHOW = [("coast_hi", "surge / coast", BLUE), ("turn_fast", "turn", VERMIL),
        ("dive_fast", "dive", GREEN), ("combo", "combined", PURPLE)]
OUT_DT = 0.2
LW = 1.8


def horizontal(y):
    u, v, w, phi, th, psi = y[:, 0], y[:, 1], y[:, 2], y[:, 6], y[:, 7], y[:, 8]
    cf, sf, ct, st, cp, sp = np.cos(phi), np.sin(phi), np.cos(th), np.sin(th), np.cos(psi), np.sin(psi)
    vn = cp * ct * u + (cp * st * sf - sp * cf) * v + (sp * sf + cp * cf * st) * w
    ve = sp * ct * u + (cf * cp + sf * st * sp) * v + (sp * st * cf - cp * sf) * w
    vel = np.stack([vn, ve], axis=1)
    return np.vstack([np.zeros((1, 2)), np.cumsum(0.5 * OUT_DT * (vel[1:] + vel[:-1]), axis=0)])


Z = np.load(DATA / "maneuvers.npz")
fig = plt.figure(figsize=(10.0, 4.4))
gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.0], wspace=0.45)
gl = gs[0].subgridspec(2, 1, height_ratios=[1.15, 1.0], hspace=0.12)
ax_top = fig.add_subplot(gl[0])
ax_side = fig.add_subplot(gl[1], sharex=ax_top)
gi = gs[1].subgridspec(3, 1, hspace=0.15)
ax_rpm = fig.add_subplot(gi[0])
ax_dr = fig.add_subplot(gi[1], sharex=ax_rpm)
ax_ds = fig.add_subplot(gi[2], sharex=ax_rpm)

for name, label, col in SHOW:
    y = Z[f"{name}__y_true"]
    p = horizontal(y)
    ax_top.plot(p[:, 0], p[:, 1], color=col, lw=LW)
    ax_top.plot(p[-1, 0], p[-1, 1], "o", ms=4, color=col)
    ax_side.plot(p[:, 0], y[:, 9], color=col, lw=LW)
    t, rpm, fin = Z[f"{name}__t_in"], Z[f"{name}__rpm_cmd"], Z[f"{name}__fin_cmd"]
    # dive drawn dashed on top: it shares the turn's constant rpm
    ax_rpm.step(t, rpm, where="post", color=col, lw=LW,
                **(dict(dashes=(4, 3), zorder=3) if name == "dive_fast" else {}))
    for ax, k in ((ax_dr, 0), (ax_ds, 3)):
        if np.any(fin[:, k] != 0):
            ax.step(t, np.degrees(fin[:, k]), where="post", color=col, lw=LW)

ax_top.plot(0, 0, "o", ms=5, mfc="white", mec=INK, zorder=4)
ax_top.invert_yaxis()                                   # east down = map rotated 90 deg clockwise
ax_top.set_ylabel("east (m)")
ax_top.set_yticks([0, 20, 40])
ax_side.invert_yaxis()
ax_side.set_ylabel("depth (m)")
ax_side.set_xlabel("north (m)")
plt.setp(ax_top.get_xticklabels(), visible=False)
for ax in (ax_top, ax_side):
    grid(ax, "both")

ax_rpm.set_ylabel("rpm")
ax_rpm.set_yticks([0, 750, 1500])
ax_dr.set_ylabel(r"rudder ($^\circ$)")
ax_ds.set_ylabel(r"stern ($^\circ$)")
ax_ds.set_xlabel("time (s)")
for ax in (ax_rpm, ax_dr, ax_ds):
    grid(ax)
    ax.axhline(0, color=INK2, lw=0.5, zorder=1)
for ax in (ax_rpm, ax_dr):
    plt.setp(ax.get_xticklabels(), visible=False)
ax_rpm.set_xlim(0, 40)
for ax in (ax_top, ax_side):
    ax.yaxis.set_label_coords(-0.12, 0.5)
for ax in (ax_rpm, ax_dr, ax_ds):
    ax.yaxis.set_label_coords(-0.15, 0.5)

fig.legend(handles=[Line2D([], [], color=c, lw=2, label=lab) for _, lab, c in SHOW], loc="lower center",
           bbox_to_anchor=(0.5, 0.9), ncol=4, handlelength=1.6, columnspacing=1.5)
for ax, letter in ((ax_top, "a"), (ax_side, "b"), (ax_rpm, "c"), (ax_dr, "d"), (ax_ds, "e")):
    ax.text(-0.22 if ax in (ax_top, ax_side) else -0.33, 1.0, f"({letter})", transform=ax.transAxes, ha="left", va="top", fontsize=13,
            fontweight="bold", color=INK)
save(fig, "fig0_maneuvers")

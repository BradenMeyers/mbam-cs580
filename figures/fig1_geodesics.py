"""Fig 1: the first two MBAM geodesics on the full-data torpedo model.

Rows: round 1 (torpedo_cg, 26 params, Xud -> 0) and round 2 (torpedo_cg_25, Zw -> 0).
Columns: (a) FIM eigenvalue ladder at the start point; the sloppiest direction (followed) highlighted
         (b) tau, distance travelled in prediction space (sigma units) -> plateau = boundary
         (c) compensation: change of the other parameters (log) at the boundary, top 5 by size
Inputs: results/torpedo_cg__s0.npz, results/torpedo_cg_25__s0.npz (from geodesic.py)
Note: this is the torpedo_cg chain (CB fixed at the origin, 26 -> 25 -> 24), i.e. torpedo_cgb with the CB pinned;
the torpedo_cgb chain (29 -> 28 -> 27) reaches the same limits with tau 0.94 and 2.72.
Run from the repository root:  python figures/fig1_geodesics.py
"""
import numpy as np
import matplotlib.pyplot as plt
from style import RES, PARAM_COL, INK, INK2, LIGHT, GRAY, grid, panel, save

plt.rcParams.update({"font.size": 12, "axes.labelsize": 12, "xtick.labelsize": 11, "ytick.labelsize": 11})

ROUNDS = [("torpedo_cg__s0.npz", "Xud"), ("torpedo_cg_25__s0.npz", "Zw")]
LATEX = {"Xud": r"$X_{\dot u}$", "Zw": r"$Z_w$", "Xu": r"$X_u$", "Yv": r"$Y_v$", "CD1": r"$C_{D1}$",
         "CD2": r"$C_{D2}$", "CL_alpha": r"$C_{L\alpha}$", "T1": r"$T_1$", "T2n": r"$T_{2n}$", "zg": r"$z_g$",
         "K2n": r"$K_{2n}$", "Kp": r"$K_p$"}

fig, axes = plt.subplots(2, 3, figsize=(9.0, 5.0), gridspec_kw=dict(width_ratios=[0.45, 1, 0.9]))
for r, (fname, run) in enumerate(ROUNDS):
    g = np.load(RES / fname)
    names = list(g["parameter_names"])
    t, tau, th, vel = g["t"], g["tau"], g["theta"], g["velocity"]
    k = names.index(run)
    col = PARAM_COL[run]

    ax = axes[r, 0]
    lam = np.sort(g["eigenvalues"])
    for j, v in enumerate(lam):
        ax.plot([0.2, 0.8], [v, v], color=col if j == 0 else GRAY, lw=2.2 if j == 0 else 0.9)
    ax.text(0.85, lam[0], LATEX.get(run, run), color=INK, va="center", ha="left")
    ax.set_yscale("log")
    ax.set_xlim(0, 1.25)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.set_ylabel(r"FIM eigenvalue $\lambda$")
    grid(ax)

    ax = axes[r, 1]
    ax.plot(t, tau, color=col, lw=2)
    ax.set_ylabel(r"$\tau$ ($\sigma$ units)")
    ax.set_ylim(0, tau[-1] * 1.15)
    ax.text(t[-1], tau[-1] * 1.03, f"{tau[-1]:.2f}", ha="right", va="bottom", color=INK)
    grid(ax)

    ax = axes[r, 2]
    d = th[-1] - th[0]
    d[k] = 0
    top = np.argsort(-np.abs(d))[:5][::-1]
    ax.barh(np.arange(5), d[top], height=0.6, color=col, alpha=0.75, zorder=2)
    ax.set_yticks(np.arange(5), [LATEX.get(names[i], names[i]) for i in top])
    ax.axvline(0, color=INK2, lw=0.6)
    ax.set_xlabel(r"$\Delta\log\theta$ at boundary")
    grid(ax, "x")
    ax.xaxis.set_major_locator(plt.MaxNLocator(3))

for ax in axes[1, 1:2]:
    ax.set_xlabel("geodesic time $t$")
for j, letter in enumerate("abc"):
    panel(axes[0, j], letter, fontsize=13)
for r in range(2):
    axes[r, 0].text(-0.9, 0.5, f"round {r + 1}", transform=axes[r, 0].transAxes, rotation=90,
                    ha="center", va="center", color=INK, fontsize=12)
fig.tight_layout(w_pad=1.2, h_pad=1.0)
save(fig, "fig1_geodesics")

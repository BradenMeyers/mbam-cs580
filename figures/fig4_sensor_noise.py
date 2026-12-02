"""Fig 4: which sensor decides whether Zw can be dropped (round-2 geodesic, torpedo_cg_25, direction 0).

Each scenario multiplies one sensor group's sigma (geodesic.py --sigma-scale); every scenario reaches the same
Zw -> 0 boundary.
(a) FIM eigenvalue of the sloppiest direction (Zw) at the start point.
(b) tau at the boundary = cost of dropping Zw in sigma units (added chi2 ~ tau^2); dashed line tau = 1.
"Uniform x3" is a control: scaling every sigma equally only rescales lambda by 1/9 and tau by 1/3.
Inputs: results/torpedo_cg_25__s0[__<scenario>].npz
Run from the repository root:  python figures/fig4_sensor_noise.py
"""
import numpy as np
import matplotlib.pyplot as plt
from style import RES, ORANGE, GRAY, INK, INK2, grid, panel, save

plt.rcParams.update({"font.size": 12, "axes.labelsize": 12, "xtick.labelsize": 11, "ytick.labelsize": 11})

SCEN = [("", "nominal noise"), ("__depth_x5", r"depth $\sigma\times5$"), ("__dvl_x5", r"DVL $\sigma\times5$"),
        ("__imu_ahrs_x5", r"IMU+AHRS $\sigma\times5$"), ("__uniform_x3", r"all $\sigma\times3$ (control)")]

lam, tau = [], []
for suf, _ in SCEN:
    g = np.load(RES / f"torpedo_cg_25__s0{suf}.npz")
    assert str(g["stopped_reason"]) == "boundary"
    assert np.argmax(np.abs(g["velocity"][-1])) == list(g["parameter_names"]).index("Zw")
    lam.append(np.sort(g["eigenvalues"])[0])
    tau.append(g["tau"][-1])

y = np.arange(len(SCEN))[::-1]
cols = [ORANGE] * (len(SCEN) - 1) + [GRAY]
fig, axes = plt.subplots(1, 2, figsize=(8.0, 2.9), sharey=True)
for ax, vals, xl, fmt in ((axes[0], lam, r"$\lambda_{\min}$ (FIM, $Z_w$ direction)", "{:.2f}"),
                          (axes[1], tau, r"$\tau$ at boundary ($\sigma$ units)", "{:.2f}")):
    ax.barh(y, vals, height=0.6, color=cols, zorder=2)
    for yi, v in zip(y, vals):
        ax.text(v + max(vals) * 0.02, yi, fmt.format(v), va="center", ha="left", fontsize=10.5, color=INK, zorder=4,
                bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"))
    ax.set_xlabel(xl)
    ax.set_xlim(0, max(vals) * 1.25)
    grid(ax, "x")
axes[1].axvline(1, color=INK2, lw=0.8, ls="--", zorder=3)
axes[0].set_yticks(y, [s for _, s in SCEN])
for ax in axes:
    ax.tick_params(axis="y", length=0)
panel(axes[0], "a", x=-0.02, y=1.04, fontsize=13)
panel(axes[1], "b", x=-0.02, y=1.04, fontsize=13)
fig.tight_layout(w_pad=1.5)
save(fig, "fig4_sensor_noise")

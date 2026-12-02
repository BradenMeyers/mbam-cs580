"""
Figures for the README, from the committed geodesic results.

  figures/reduction.png    left: data-space cost tau along the two reduction geodesics (round 1 Xud -> 0,
                           round 2 Zw -> 0); right: the dropped log-parameter along each geodesic.
  figures/noise_study.png  tau of the Zw -> 0 geodesic (torpedo_cg_25) under each sensor-noise scenario.

Run from the repository root:  python scripts/make_figures.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES, FIG = ROOT / "results", ROOT / "figures"
BLUE, ORANGE, TEXT2, GRID = "#257de0", "#f47230", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": TEXT2, "axes.labelcolor": "#191919",
                     "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8})
FIG.mkdir(exist_ok=True)

# ---------------------------------------------------------------- reduction geodesics
rounds = [("torpedo_cgb__s0", "Xud", "Round 1: Xud → 0 (29 → 28)", BLUE),
          ("torpedo_cgb_28__s0", "Zw", "Round 2: Zw → 0 (28 → 27)", ORANGE)]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8))
for stem, par, label, c in rounds:
    z = np.load(RES / f"{stem}.npz")
    k = [str(s) for s in z["parameter_names"]].index(par)
    ax1.plot(z["t"], z["tau"], color=c, lw=2, marker="o", ms=3)
    ax1.annotate(f"{label}\nτ = {z['tau'][-1]:.2f}", (z["t"][-1], z["tau"][-1]), xytext=(-6, 8),
                 textcoords="offset points", ha="right", va="bottom", color="#191919")
    ax2.plot(z["t"], z["theta"][:, k], color=c, lw=2, marker="o", ms=3, label=label)
ax1.set(xlabel="geodesic arc length t (parameter space)", ylabel="τ  (data-space distance, σ units)",
        title="Cost of each reduction", ylim=(0, 3.3))
ax2.set(xlabel="geodesic arc length t (parameter space)", ylabel="log of the dropped parameter",
        title="Dropped parameter runs off to 0")
ax2.legend(frameon=False, loc="lower left")
fig.tight_layout()
fig.savefig(FIG / "reduction.png", dpi=150, facecolor="white")

# ---------------------------------------------------------------- noise study
scen = [("", "Nominal sensor σ"), ("__uniform_x3", "All sensors ×3"), ("__depth_x5", "Depth ×5"),
        ("__dvl_x5", "DVL ×5"), ("__imu_ahrs_x5", "Gyro + AHRS ×5")]
taus = [float(np.load(RES / f"torpedo_cg_25__s0{s}.npz")["tau"][-1]) for s, _ in scen]
fig, ax = plt.subplots(figsize=(7, 3))
y = np.arange(len(scen))[::-1]
ax.barh(y, taus, color=BLUE, height=0.6)
for yi, t in zip(y, taus):
    ax.text(t + 0.04, yi, f"{t:.2f}", va="center", color="#191919")
ax.set_yticks(y, [s[1] for s in scen])
ax.set(xlabel="τ of the Zw → 0 geodesic (σ units)", xlim=(0, 3.2),
       title="Cost of dropping Zw under different sensor noise")
ax.grid(axis="y", visible=False)
ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig(FIG / "noise_study.png", dpi=150, facecolor="white")
print("wrote", FIG / "reduction.png", FIG / "noise_study.png")

"""Predictions before/after the k10 -> 0 reduction.  usage: make_prediction_plot.py results_dir out_dir"""
import sys, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

R, OUT = sys.argv[1], sys.argv[2]
INK, ORANGE, GREY = "#222222", "#d9822b", "#b4b4b4"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#888", "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": INK, "ytick.color": INK, "figure.dpi": 130})

def sim(k, k10, te):
    k1,k2,k3,k4,k5,k6,k7,k8,k9 = k
    def f(_, x):
        C,P1,P2,P3,P4,P5 = x
        return [-(k1+k3+k5+k7+k9)*C+k2*P1+k4*P2+k6*P3+k8*P4+k10*P5,
                -k2*P1+k1*C, -k4*P2+k3*C, -k6*P3+k5*C, -k8*P4+k7*C, -k10*P5+k9*C]
    return solve_ivp(f, (0, te[-1]), [1,0,0,0,0,0], t_eval=te, method="LSODA", rtol=1e-10, atol=1e-12).y

# Parameters straight from the downloaded geodesic: start = full model, end = boundary point
th = np.load(f"{R}/parameters__s0.npz")["theta"]
start, end = np.exp(th[0]), np.exp(th[-1])           # k1..k10, C_0
T_obs = np.logspace(-2, 2, 25)                        # the 25 observation times in the stat-config
T = np.logspace(-2, 2, 300)

full_c = sim(start[:9], start[9], T)                  # full model, original parameters
full_o = sim(start[:9], start[9], T_obs)
red_c  = sim(end[:9], 0.0, T)                         # reduced model (k10 dropped) at the geodesic endpoint
red_o  = sim(end[:9], 0.0, T_obs)
naive  = sim(start[:9], 0.0, T)                       # reduced, but keeping the ORIGINAL k9 etc.

names = ["C (central)", "P1", "P2", "P3", "P4", "P5"]
fig, axes = plt.subplots(2, 3, figsize=(11, 6), sharex=True)
for i, ax in enumerate(axes.flat):
    ax.plot(T, full_c[i], color=INK, lw=2.4, label="full model (11 params)")
    ax.plot(T, red_c[i], color=ORANGE, lw=2.0, ls="--", label="reduced, k10 dropped (10 params), at geodesic endpoint")
    if i == 5:
        ax.plot(T, naive[i], color=GREY, lw=1.6, ls=":", label="reduced, but original k9 kept (no re-adjustment)")
    ax.plot(T_obs, full_o[i], "o", color=INK, ms=3.5)
    ax.set_xscale("log"); ax.set_title(names[i], loc="left", fontsize=10, fontweight="bold")
    if i >= 3: ax.set_xlabel("time t")
    if i % 3 == 0: ax.set_ylabel("concentration")
h, l = [], []
for a in (axes.flat[5],):
    h, l = a.get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.01))
fig.suptitle("Predictions before and after reducing k10 → 0 (dots = the 25 observation times)", x=0.01, ha="left", fontsize=12)
fig.tight_layout(rect=(0, 0.05, 1, 0.97)); fig.savefig(f"{OUT}/6_predictions_before_after.png"); plt.close(fig)

d = red_o - full_o
print("max |diff| per state:", np.abs(d).max(axis=1).round(4))
print("norm of whitened mismatch (sigma=1):", np.linalg.norm(d).round(4), "(geodesic tau was %.4f)" % np.load(f"{R}/parameters__s0.npz")["tau"][-1])
print("naive max |diff| P5:", np.abs(sim(start[:9], 0.0, T_obs)[5]-full_o[5]).max().round(3))

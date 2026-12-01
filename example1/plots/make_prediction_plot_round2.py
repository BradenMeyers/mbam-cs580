"""Round-2 predictions.  usage: make_prediction_plot_round2.py results_dir out_dir
Compares: full 11-param model | 10-param model (k10=0) at the round-2 start | 9-param model (k8=0 too) at the round-2 endpoint."""
import sys, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

R, OUT = sys.argv[1], sys.argv[2]
INK, ORANGE, GREY = "#222222", "#d9822b", "#8a8a8a"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#888", "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": INK, "ytick.color": INK, "figure.dpi": 130})

def sim(k, k8, k10, te):          # k = k1..k7, k9 passed explicitly below
    k1,k2,k3,k4,k5,k6,k7,k9 = k
    def f(_, x):
        C,P1,P2,P3,P4,P5 = x
        return [-(k1+k3+k5+k7+k9)*C+k2*P1+k4*P2+k6*P3+k8*P4+k10*P5,
                -k2*P1+k1*C, -k4*P2+k3*C, -k6*P3+k5*C, -k8*P4+k7*C, -k10*P5+k9*C]
    return solve_ivp(f, (0, te[-1]), [1,0,0,0,0,0], t_eval=te, method="LSODA", rtol=1e-10, atol=1e-12).y

# round-1 file gives the original 11-param start; round-2 file (10 params: k1..k9, C_0) gives the round-2 start/end
orig = np.exp(np.load(f"{R}/parameters__s0.npz")["theta"][0])           # k1..k10, C_0
g2 = np.load(f"{R}/example1_10__initial__s0.npz"); s2, e2 = np.exp(g2["theta"][0]), np.exp(g2["theta"][-1])   # k1..k9, C_0
pick = lambda p: np.r_[p[:7], p[8]]                                       # k1..k7, k9

T_obs, T = np.logspace(-2, 2, 25), np.logspace(-2, 2, 300)
full   = sim(pick(orig), orig[7], orig[9], T);  full_o = sim(pick(orig), orig[7], orig[9], T_obs)
r1     = sim(pick(s2), s2[7], 0.0, T);          r1_o   = sim(pick(s2), s2[7], 0.0, T_obs)   # 10-param model, round-2 start
r2     = sim(pick(e2), 0.0, 0.0, T);            r2_o   = sim(pick(e2), 0.0, 0.0, T_obs)     # 9-param model, round-2 endpoint

names = ["C (central)", "P1", "P2", "P3", "P4", "P5"]
fig, axes = plt.subplots(2, 3, figsize=(11, 6), sharex=True)
for i, ax in enumerate(axes.flat):
    ax.plot(T, full[i], color=INK, lw=2.4, label="original full model (11 params)")
    ax.plot(T, r1[i], color=GREY, lw=1.8, ls=":", label="after round 1: k10 dropped (10 params), at round-2 start")
    ax.plot(T, r2[i], color=ORANGE, lw=2.0, ls="--", label="after round 2: k8 also dropped (9 params), at round-2 endpoint")
    ax.plot(T_obs, full_o[i], "o", color=INK, ms=3.5)
    ax.set_xscale("log"); ax.set_title(names[i], loc="left", fontsize=10, fontweight="bold")
    if i >= 3: ax.set_xlabel("time t")
    if i % 3 == 0: ax.set_ylabel("concentration")
h, l = axes.flat[5].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=2, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.01))
fig.suptitle("Predictions after round 2 (k8 → 0, k7 compensates); dots = original model at the 25 observation times", x=0.01, ha="left", fontsize=11.5)
fig.tight_layout(rect=(0, 0.07, 1, 0.97)); fig.savefig(f"{OUT}/7_predictions_round2.png"); plt.close(fig)

nrm = lambda a, b: np.linalg.norm(a - b)
print("round-2 step  (10-param start -> 9-param end): %.4f   (geodesic tau %.4f)" % (nrm(r2_o, r1_o), g2["tau"][-1]))
print("cumulative    (full -> 9-param end):            %.4f" % nrm(r2_o, full_o))
print("round-1 gap   (full -> 10-param start):         %.4f" % nrm(r1_o, full_o))
print("max |diff| per state, 9-param vs full:", np.abs(r2_o - full_o).max(axis=1).round(3))
print("max |diff| per state, 9-param vs 10-param:", np.abs(r2_o - r1_o).max(axis=1).round(3))
print("round-2 endpoint k7, k9:", e2[6].round(4), e2[8].round(4), "| start k7, k9:", s2[6].round(4), s2[8].round(4))

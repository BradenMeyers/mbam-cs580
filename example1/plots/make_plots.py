import sys, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares

R = sys.argv[1]; OUT = sys.argv[2]
A, B, GREY, INK = "#2a6fb0", "#d9822b", "#b4b4b4", "#222222"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#888", "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": INK, "ytick.color": INK, "figure.dpi": 130})
names = ['k1','k2','k3','k4','k5','k6','k7','k8','k9','k10','C_0']

# ---------- 1. FIM spectrum: full vs round-2 (reduced) ----------
f0 = np.load(f"{R}/parameters.npz")["eigenvalues"]
f1 = np.load(f"{R}/example1_10__initial.npz")["eigenvalues"]
fig, ax = plt.subplots(figsize=(7.5, 4.2))
ax.plot(range(1, 12), f0, "o-", color=A, label="full model (11 params)")
ax.plot(range(1, 11), f1, "s--", color=B, mfc="white", label="after removing k10 (10 params)")
ax.axhline(1, color="#888", lw=1, ls=":"); ax.text(11.1, 1.08, "λ = 1", color="#666", ha="right", fontsize=9)
ax.set_yscale("log"); ax.set_xlabel("eigenvalue index (1 = stiffest)"); ax.set_ylabel("FIM eigenvalue (log scale)")
ax.set_title("FIM eigenvalues: a ladder with no gap, and removing k10 barely changes it", loc="left", fontsize=11)
ax.legend(frameon=False); ax.set_xticks(range(1, 12))
fig.tight_layout(); fig.savefig(f"{OUT}/1_fim_spectrum.png"); plt.close(fig)

# ---------- 2/3/4. Round-1 geodesic ----------
g = np.load(f"{R}/parameters__s0.npz"); t, tau, th, v = g["t"], g["tau"], g["theta"], g["velocity"]
hi = {9: (A, "k10"), 8: (B, "k9")}

fig, ax = plt.subplots(figsize=(7.5, 4.4))
for i in range(11):
    if i not in hi: ax.plot(t, th[:, i] - th[0, i], color=GREY, lw=1.3)
for i, (c, n) in hi.items():
    ax.plot(t, th[:, i] - th[0, i], color=c, lw=2.4)
    ax.text(t[-1] + 0.1, th[-1, i] - th[0, i], n, color=c, va="center", fontweight="bold")
ax.text(t[-1] + 0.1, 0.3, "other 9\nparameters", color="#777", va="center", fontsize=9)
ax.set_xlim(0, t[-1] + 1.2); ax.set_xlabel("geodesic time t"); ax.set_ylabel("change in log-parameter  (θ(t) − θ(0))")
ax.set_title("Round 1: only k10 runs away (to e⁻⁷·⁶ of its start); k9 dips to compensate", loc="left", fontsize=11)
fig.tight_layout(); fig.savefig(f"{OUT}/2_geodesic_parameters.png"); plt.close(fig)

fig, ax = plt.subplots(figsize=(7.5, 4.2))
for i in range(11):
    if i not in hi: ax.plot(t, v[:, i], color=GREY, lw=1.3)
for i, (c, n) in hi.items():
    ax.plot(t, v[:, i], color=c, lw=2.4)
    ax.text(t[-1] + 0.1, v[-1, i] + (0.07 if i == 8 else 0), n, color=c, va="center", fontweight="bold")
ax.axhline(0, color="#888", lw=0.8)
ax.set_xlim(0, t[-1] + 1.2); ax.set_xlabel("geodesic time t"); ax.set_ylabel("velocity  dθ/dt")
ax.set_title("Velocity: starts as the sloppiest eigenvector, ends as 'k10 only, speed 1'", loc="left", fontsize=11)
fig.tight_layout(); fig.savefig(f"{OUT}/3_velocity.png"); plt.close(fig)

dtau = np.gradient(tau, t); speed = np.linalg.norm(v, axis=1)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.5, 4), sharex=True)
a1.plot(t, tau, color=A, lw=2.4); a1.set_ylabel("τ: distance travelled in data space")
a1.set_xlabel("geodesic time t"); a1.set_title("τ plateaus", loc="left", fontsize=11)
a2.plot(t, speed, color=GREY, lw=2.4, label="speed in parameter space |dθ/dt|")
a2.plot(t, dtau, color=B, lw=2.4, label="speed in data space dτ/dt")
a2.set_yscale("log"); a2.set_xlabel("geodesic time t"); a2.legend(frameon=False, fontsize=9, loc="lower left", bbox_to_anchor=(0.0, 0.0))
a2.set_title("moving fast in θ, barely moving in data", loc="left", fontsize=11)
fig.tight_layout(); fig.savefig(f"{OUT}/4_boundary_signature.png"); plt.close(fig)

# ---------- 5. Why k9 absorbs k10 ----------
T = np.logspace(-2, 2, 25); tt = np.logspace(-2, 2, 200)
def sim(k, k10, te):
    k1,k2,k3,k4,k5,k6,k7,k8,k9 = k
    def f(_, x):
        C,P1,P2,P3,P4,P5 = x
        return [-(k1+k3+k5+k7+k9)*C+k2*P1+k4*P2+k6*P3+k8*P4+k10*P5,
                -k2*P1+k1*C, -k4*P2+k3*C, -k6*P3+k5*C, -k8*P4+k7*C, -k10*P5+k9*C]
    return solve_ivp(f, (0, te[-1]), [1,0,0,0,0,0], t_eval=te, method="LSODA", rtol=1e-10, atol=1e-12).y[4+1]
k0 = np.array([10,5,1,.5,.3,.2,.1,.05,.05])
k9fit = float(np.exp(least_squares(lambda lt: sim(np.r_[k0[:8], np.exp(lt[0])], 0.0, T) - sim(k0, .02, T),
                                   [np.log(.05)], xtol=1e-12, ftol=1e-12).x[0]))
fig, ax = plt.subplots(figsize=(7.5, 4.4))
ax.plot(tt, sim(k0, .02, tt), color=INK, lw=2.6, label="full model  (k10 = 0.02, k9 = 0.05)")
ax.plot(tt, sim(k0, 0.0, tt), color=GREY, lw=2.2, ls="--", label="k10 = 0, k9 unchanged (0.05): clearly wrong")
ax.plot(tt, sim(np.r_[k0[:8], k9fit], 0.0, tt), color=B, lw=2.2, label=f"k10 = 0, k9 refit to {k9fit:.3f}: much closer (max error ≈ 0.06)")
ax.set_xscale("log"); ax.set_xlabel("time t"); ax.set_ylabel("P5(t)  (concentration)")
ax.set_title("k9 absorbs most of k10: lowering k9 mimics part of the leak k10 provides", loc="left", fontsize=11)
ax.legend(frameon=False, fontsize=9, loc="upper left")
fig.tight_layout(); fig.savefig(f"{OUT}/5_k9_absorbs_k10.png"); plt.close(fig)
print("k9fit", k9fit)

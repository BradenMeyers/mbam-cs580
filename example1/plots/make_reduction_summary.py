"""Reduction summary for example1: how much each MBAM step costs, and how the
FIM spectrum changes. Run:  python3 -I plots/make_reduction_summary.py

Inputs : example1/results/*.npz  (artifacts downloaded from the relevon site)
Outputs: plots/8_fim_spread.png, plots/9_reduction_cost.png

Two different "cost" numbers are shown on purpose:
  * tau     = distance the geodesic travelled in prediction space (sigma = 1),
              read from each round's geodesic file. This is the cost of ONE step.
  * best-fit residual = smallest achievable ||f_reduced(theta) - f_full(theta0)||
              (sigma = 1) when the reduced model is refit to the full model's
              predictions. Monotone in the number of parameters; this is the
              cumulative cost of the whole chain. Computed here with scipy
              (all models are linear ODEs, so matrix exponentials are exact).
"""
import json
import pathlib
import numpy as np
from scipy.linalg import expm
from scipy.optimize import least_squares
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent
RES = HERE.parent / "results"
T = np.logspace(-2, 2, 25)          # same grid as statistical_configuration.py

# --------------------------------------------------------------------------
# Stages: (model, number of parameters, FIM file, geodesic file, limit taken
#          in the geodesic that starts from this model)
# --------------------------------------------------------------------------
STAGES = [
    ("example1",            11, "parameters",                   "k10 -> 0"),
    ("example1_10",         10, "example1_10__initial",         "k8 -> 0"),
    ("example1_9",           9, "example1_9__initial",          "k6 -> 0"),
    ("example1_8",           8, "example1_8__initial",          "k3,k4 -> inf\n(k3/k4 fixed)"),
    ("example1_8__reduced",  7, "example1_8__reduced__initial", "k1,k2 -> inf\n(k1/k2 fixed)"),
    ("example1_6",           6, "example1_6__initial",          "k9 -> 0"),
    ("example1_5",           5, "example1_5__statistical_configuration__example1__synthetic", None),
]
# tau of the k3/k4 round, read off the site's "tau vs t" plot (plateau just
# above 2.5) because the downloaded example1_8 geodesic file is stale.
TAU_SCREEN_ESTIMATE = {"example1_8": 2.55}


def load_fim(base):
    z = np.load(RES / f"{base}.npz")
    return z["eigenvalues"]


def load_tau(base):
    """Return (tau_final, ok). ok=False for a stale/failed geodesic."""
    p = RES / f"{base}__s0.npz"
    if not p.exists():
        return None, False
    j = json.load(open(RES / f"{base}__s0.json"))
    z = np.load(p)
    ok = j.get("stopped_reason") == "boundary" and j.get("n_steps", 0) > 0
    return float(z["tau"][-1]), ok


# --------------------------------------------------------------------------
# Linear-ODE replicas of every model in the chain (theta = log parameters)
# --------------------------------------------------------------------------
def full_A(r):
    """Full 6-state matrix. r: dict of rates (missing = 0)."""
    g = lambda k: r.get(k, 0.0)
    A = np.zeros((6, 6))
    A[0, 0] = -(g("k1") + g("k3") + g("k5") + g("k7") + g("k9"))
    A[0, 1], A[0, 2], A[0, 3], A[0, 4], A[0, 5] = g("k2"), g("k4"), g("k6"), g("k8"), g("k10")
    for row, (kin, kout) in enumerate([("k1", "k2"), ("k3", "k4"), ("k5", "k6"),
                                       ("k7", "k8"), ("k9", "k10")], start=1):
        A[row, 0] = g(kin)
        A[row, row] = -g(kout)
    return A


def predict_from_A(A, x0, obs):
    return np.concatenate([obs(expm(A * t) @ x0) for t in T])


def make_full(names):
    def f(theta):
        v = dict(zip(names, np.exp(theta)))
        C0 = v.pop("C_0")
        x0 = np.array([C0, 0, 0, 0, 0, 0.0])
        return predict_from_A(full_A(v), x0, lambda x: x)
    return f


def make_pooled(names, extra):
    """Models after the ratio limits. State starts as pooled amount(s).
    extra: 'k3k4' -> pool C+P2 (params k1,k2,s2,...);  'both' -> pool C+P1+P2."""
    def f(theta):
        v = dict(zip(names, np.exp(theta)))
        C0 = v["C_0"]
        k5, k7, k9 = v.get("k5", 0.0), v.get("k7", 0.0), v.get("k9", 0.0)
        s2 = v["s2"]
        if extra == "k3k4":                       # state (T, P1, P3, P4, P5)
            k1, k2 = v["k1"], v["k2"]
            f_ = 1.0 / (1.0 + s2)
            A = np.zeros((5, 5))
            A[0, 0] = -(k1 + k5 + k7 + k9) * f_
            A[0, 1] = k2
            A[1, 0] = k1 * f_
            A[1, 1] = -k2
            A[2, 0], A[3, 0], A[4, 0] = k5 * f_, k7 * f_, k9 * f_
            obs = lambda x: np.array([x[0] * f_, x[1], s2 * x[0] * f_, x[2], x[3], x[4]])
            return predict_from_A(A, np.array([C0, 0, 0, 0, 0.0]), obs)
        s1 = v["s1"]                              # state (A, P3, P4, P5)
        f_ = 1.0 / (1.0 + s1 + s2)
        A = np.zeros((4, 4))
        A[0, 0] = -(k5 + k7 + k9) * f_
        A[1, 0], A[2, 0], A[3, 0] = k5 * f_, k7 * f_, k9 * f_
        obs = lambda x: np.array([x[0] * f_, s1 * x[0] * f_, s2 * x[0] * f_, x[1], x[2], x[3]])
        return predict_from_A(A, np.array([C0, 0, 0, 0.0]), obs)
    return f


ORIG = dict(k1=10, k2=5, k3=1, k4=0.5, k5=0.3, k6=0.2, k7=0.1, k8=0.05, k9=0.05, k10=0.02, C_0=1.0)
S2, S1 = ORIG["k3"] / ORIG["k4"], ORIG["k1"] / ORIG["k2"]
ORIG["s2"], ORIG["s1"] = S2, S1

ALL = ["k1", "k2", "k3", "k4", "k5", "k6", "k7", "k8", "k9", "k10", "C_0"]
MODELS = {   # name -> (parameter names, predictor)
    "example1":            (ALL, make_full(ALL)),
    "example1_10":         ([n for n in ALL if n != "k10"], None),
    "example1_9":          ([n for n in ALL if n not in ("k10", "k8")], None),
    "example1_8":          ([n for n in ALL if n not in ("k10", "k8", "k6")], None),
    "example1_8__reduced": (["k1", "k2", "s2", "k5", "k7", "k9", "C_0"], None),
    "example1_6":          (["s1", "s2", "k5", "k7", "k9", "C_0"], None),
    "example1_5":          (["s1", "s2", "k5", "k7", "C_0"], None),
}
for nm in ("example1_10", "example1_9", "example1_8"):
    MODELS[nm] = (MODELS[nm][0], make_full(MODELS[nm][0]))
MODELS["example1_8__reduced"] = (MODELS["example1_8__reduced"][0],
                                 make_pooled(MODELS["example1_8__reduced"][0], "k3k4"))
MODELS["example1_6"] = (MODELS["example1_6"][0], make_pooled(MODELS["example1_6"][0], "both"))
MODELS["example1_5"] = (MODELS["example1_5"][0], make_pooled(MODELS["example1_5"][0], "both"))

TARGET = MODELS["example1"][1](np.log([ORIG[n] for n in ALL]))   # full model at its start values


def best_fit_residual(name, n_starts=24, seed=0):
    names, f = MODELS[name]
    th0 = np.log([ORIG[n] for n in names])
    rng = np.random.default_rng(seed)
    best = None
    for i in range(n_starts):
        start = th0 + (0 if i == 0 else rng.normal(0, 0.6, size=th0.size))
        try:
            sol = least_squares(lambda th: f(th) - TARGET, start,
                                bounds=(-14, 9), x_scale=1.0, xtol=1e-12, ftol=1e-12, gtol=1e-12)
        except Exception:
            continue
        r = np.linalg.norm(sol.fun)
        if best is None or r < best[0]:
            best = (r, sol.x)
    return best


# --------------------------------------------------------------------------
# Collect
# --------------------------------------------------------------------------
rows = []
for model, n, base, limit in STAGES:
    eig = load_fim(base)
    stale = bool(eig.min() < 1e-9)                # exact-zero eigenvalue = stale/bad file
    tau, tau_ok = load_tau(base)
    r, _ = best_fit_residual(model)
    rows.append(dict(model=model, n=n, eig=None if stale else eig, stale=stale,
                     tau=tau if tau_ok else None, tau_ok=tau_ok, limit=limit, resid=r))
    print(f"{model:22s} n={n:2d}  best-fit residual={r:8.4f}  tau={'%.3f' % tau if tau_ok else 'n/a (stale)'}"
          f"  FIM={'stale' if stale else 'ok'}")

# --------------------------------------------------------------------------
# Figure 1: FIM spread
# --------------------------------------------------------------------------
fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw=dict(width_ratios=[1.35, 1]))
for r in rows:
    if r["eig"] is None:
        a1.annotate("example1_8\nFIM file stale\n(re-download)", (r["n"], 1.0), ha="center", va="center",
                    fontsize=8, color="gray", bbox=dict(boxstyle="round", fc="white", ec="gray", ls="--"))
        continue
    a1.scatter([r["n"]] * len(r["eig"]), r["eig"], s=34, color="tab:blue", zorder=3)
    a1.plot([r["n"] - .25, r["n"] + .25], [r["eig"].min()] * 2, color="tab:red", lw=2, zorder=4)
a1.axhline(1.0, color="k", ls="--", lw=1)
a1.text(5.2, 1.08, "eigenvalue = 1", fontsize=8, ha="right")
a1.set_yscale("log"); a1.invert_xaxis()
a1.set_xticks([r["n"] for r in rows]); a1.set_xlabel("number of parameters (more reduced →)")
a1.set_ylabel("FIM eigenvalue"); a1.set_title("FIM eigenvalue ladder at each stage (red = sloppiest)")
a1.grid(alpha=.3, which="both")

good = [r for r in rows if r["eig"] is not None]
a2.plot([r["n"] for r in good], [r["eig"].min() for r in good], "o-", color="tab:red", label="smallest eigenvalue")
a2.plot([r["n"] for r in good], [r["eig"].max() for r in good], "o-", color="tab:green", label="largest eigenvalue")
a2.set_yscale("log"); a2.invert_xaxis(); a2.set_xticks([r["n"] for r in rows])
a2.set_xlabel("number of parameters"); a2.set_ylabel("eigenvalue")
a3 = a2.twinx()
a3.plot([r["n"] for r in good], [r["eig"].max() / r["eig"].min() for r in good], "s--", color="gray",
        label="spread (max/min)")
a3.set_ylabel("spread  max/min  (dashed)"); a3.set_yscale("log")
h1, l1 = a2.get_legend_handles_labels(); h2, l2 = a3.get_legend_handles_labels()
a2.legend(h1 + h2, l1 + l2, fontsize=8, loc="center right"); a2.set_title("Extremes and spread"); a2.grid(alpha=.3)
fig.text(0.5, 0.005, "example1_5 spectrum is from the fit artifact (fitted point), the others are at each stage's start point.",
         ha="center", fontsize=8, color="gray")
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(HERE / "8_fim_spread.png", dpi=140); plt.close(fig)

# --------------------------------------------------------------------------
# Figure 2: reduction cost
# --------------------------------------------------------------------------
fig, (b1, b2) = plt.subplots(1, 2, figsize=(13, 5.2))
ns = [r["n"] for r in rows]
b1.plot(ns, [r["resid"] for r in rows], "o-", color="tab:purple", lw=2)
for r in rows:
    b1.annotate(f"{r['resid']:.2f}", (r["n"], r["resid"]), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9)
b1.axhline(1.0, color="gray", ls=":", lw=1)
b1.invert_xaxis(); b1.set_xticks(ns); b1.set_ylim(-0.05, 1.9)
b1.set_xlabel("number of parameters (more reduced →)")
b1.set_ylabel("best achievable ||prediction − full model||   (sigma = 1)")
b1.set_title("Cumulative cost of the chain\n(each model refit to the full model's predictions)")
b1.grid(alpha=.3, which="both")

x = np.arange(len(rows) - 1)
vals, hatch, labels = [], [], []
for r in rows[:-1]:
    if r["tau_ok"]:
        vals.append(r["tau"]); hatch.append(False)
    else:
        vals.append(TAU_SCREEN_ESTIMATE.get(r["model"], 0.0)); hatch.append(True)
    labels.append(f"{r['n']}→{r['n'] - 1 if r['n'] != 8 else 7}\n{r['limit']}")
bars = b2.bar(x, vals, color=["lightsteelblue" if h else "tab:blue" for h in hatch], edgecolor="k")
for b, h, v in zip(bars, hatch, vals):
    if h:
        b.set_hatch("//")
    b2.text(b.get_x() + b.get_width() / 2, v, f"{'≈' if h else ''}{v:.2f}", ha="center", va="bottom", fontsize=9)
b2.set_xticks(x); b2.set_xticklabels(labels, fontsize=8)
b2.set_ylabel("tau (data-space distance travelled)")
b2.set_title("Cost of each single geodesic step\n(hatched: from the site plot, file stale)")
b2.grid(alpha=.3, axis="y")
fig.tight_layout(); fig.savefig(HERE / "9_reduction_cost.png", dpi=140); plt.close(fig)
print("wrote 8_fim_spread.png and 9_reduction_cost.png")

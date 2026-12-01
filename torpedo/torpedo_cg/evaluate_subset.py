"""
Does a model reduced for one subset of maneuvers still work there, and does it fail elsewhere?

Three models, evaluated on ALL 16 maneuvers (13 training, holdout, 2 test) against the measured outputs:
  full (all data)      torpedo_cg fitted to all 13 training maneuvers (cached in results/fit_all13.npz)
  full (subset fit)    torpedo_cg, least-squares fit to the subset's data only, started at nominal
  reduced (subset fit) torpedo_cg with subset_reduction.py's pinned parameters ~0, fitted to the subset's data,
                       started at the reduction chain's endpoint
Scores per maneuver: chi2/N (whitened residual mean square; ~1 = fits to the noise) and the dead-reckoning error
(horizontal position from integrating predicted u, v, w with predicted angles, vs the same from the true states)
at the end of the maneuver.

Run from MBAM/ after subset_reduction.py:
    .venv/bin/python torpedo/torpedo_cg/evaluate_subset.py constant_rpm
    .venv/bin/python torpedo/torpedo_cg/evaluate_subset.py constant_rpm__deep 4   # level 4 of a --tag deep chain
                                                                                    # (first 4 reductions)
    .venv/bin/python torpedo/torpedo_cg/evaluate_subset.py constant_rpm__deep ladder
        every level: fit to the subset, chi2/N on all maneuvers -> plots/subset_<tag>_ladder.png
Writes torpedo/torpedo_cg/results/eval_subset_<tag>.npz and plots/subset_<tag>_{scores,timeseries}.png
"""
import importlib.util
import json
import sys
import time
import types
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp
from scipy.optimize import least_squares
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _paths import DATA, RESULTS, SIM_DATA, find  # noqa: E402

_rel = types.ModuleType("relevon")
_rel.Parameters = lambda values, model_id, metadata: types.SimpleNamespace(values=values, model_id=model_id)
sys.modules.setdefault("relevon", _rel)

TAG = sys.argv[1]
SC_TAG = TAG.split("__")[0]                    # stat-config name without the chain's --tag
LEVEL = sys.argv[2] if len(sys.argv) > 2 else None
CH = ["u", "v", "w", "p", "q", "r", "phi", "theta", "psi", "z", "n"]
UNITS = dict(u="m/s", v="m/s", w="m/s", p="rad/s", q="rad/s", r="rad/s", phi="rad", theta="rad", psi="rad", z="m",
             n="rpm")
IN_STRIDE, OUT_DT = 2, 0.2
# default categorical palette, slots 1-3 in fixed order (validated set); measurements in neutral gray
COL = {"full (all data)": "#257de0", "reduced (subset fit)": "#f47230", "full (subset fit)": "#00b894"}
GRAY, INK, INK2, GRID = "#8a8a8a", "#1f1f1f", "#5c5c5c", "#e7e7e7"


def load(name):
    spec = importlib.util.spec_from_file_location(name, find(name))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


Z = np.load(SIM_DATA / "maneuvers.npz")
META = json.loads((SIM_DATA / "maneuvers.json").read_text())
SIG_CH = np.append(META["sigma"], META["sigma_rpm"])
model = load("torpedo_cg")
names = list(model.parameter_names)
sc = load(f"statistical_configuration__{SC_TAG}")
sub = np.load(RESULTS / f"subset_{TAG}.npz", allow_pickle=True)
pinned = list(sub["pinned"])
fixed = [f.split("=")[0] for f in sub["fixed"]] if "fixed" in sub.files else []
th_nom = np.asarray(load("parameters").parameters.values, float)
th_red0 = np.asarray(sub["theta"], float)
if LEVEL not in (None, "ladder"):
    pinned = pinned[:int(LEVEL)]
    th_red0 = np.asarray(sub["theta_levels"][int(LEVEL)], float)
    TAG = f"{TAG}_L{LEVEL}"
free_red = np.array([i for i, n in enumerate(names) if n not in pinned and n not in fixed])
data = np.load(DATA / f"torpedo_cg_data__{SC_TAG}.npy")
sigma = np.asarray(sc.kwargs["sigma"], float)

ALL = list(META["records"])
# export_data.py lists the record names in the stat-config docstring: "Records: a, b, c."
SUBSET = [n.strip() for n in sc.__doc__.split("Records:")[1].split(".")[0].split(",")]
assert len(SUBSET) == len(sc.records), SUBSET


def record(n):
    g = lambda k: Z[f"{n}__{k}"]  # noqa: E731
    return dict(t=g("t_out"), t_in=g("t_in")[::IN_STRIDE], rpm_cmd=g("rpm_cmd")[::IN_STRIDE],
                fin_cmd=g("fin_cmd")[::IN_STRIDE], x0=np.append(g("x0"), g("rpm")[0]))


def measured(n):
    return np.column_stack([Z[f"{n}__y_meas"], Z[f"{n}__rpm_meas"]])


def true_out(n):
    y = Z[f"{n}__y_true"]
    return np.column_stack([y, Z[f"{n}__rpm"][::5 * IN_STRIDE][:len(y)]])


def position(y):
    u, v, w, phi, th, psi = y[:, 0], y[:, 1], y[:, 2], y[:, 6], y[:, 7], y[:, 8]
    cf, sf, ct, st, cp, sp = np.cos(phi), np.sin(phi), np.cos(th), np.sin(th), np.cos(psi), np.sin(psi)
    vn = cp * ct * u + (cp * st * sf - sp * cf) * v + (sp * sf + cp * cf * st) * w
    ve = sp * ct * u + (cf * cp + sf * st * sp) * v + (sp * st * cf - cp * sf) * w
    vel = np.stack([vn, ve], axis=1)
    return np.vstack([np.zeros((1, 2)), np.cumsum(0.5 * OUT_DT * (vel[1:] + vel[:-1]), axis=0)])


def fit(free, th_start, sc=sc, data=data, sigma=sigma):
    free = np.asarray(free)
    base = jnp.asarray(th_start)

    def pred(th):
        full = base.at[free].set(th)
        return jnp.concatenate([model.predict_record(full, r) for r in sc.records])

    f, J = jax.jit(pred), jax.jit(jax.jacfwd(pred))
    t0 = time.time()
    sol = least_squares(lambda th: (np.asarray(f(th)) - data) / sigma, th_start[free],
                        jac=lambda th: np.asarray(J(th)) / sigma[:, None], method="trf", x_scale="jac",
                        ftol=1e-10, xtol=1e-10, gtol=1e-10, max_nfev=60)
    out = th_start.copy()
    out[free] = sol.x
    print(f"  fit {len(free)} params: chi2/N {np.mean(sol.fun ** 2):.4f}, nfev {sol.nfev}, {time.time() - t0:.0f} s")
    return out


print(f"subset {TAG}: {SUBSET}; pinned {pinned}")
pred_jit = jax.jit(model.predict_record)
cache = RESULTS / "fit_all13.npz"
d_all = DATA / "torpedo_cg_data.npy"
if cache.exists() and cache.stat().st_mtime > d_all.stat().st_mtime:
    th_all = np.load(cache)["theta"]
else:
    print("fitting the full model to all 13 training maneuvers (baseline)")
    sc_all = load("statistical_configuration")
    th_all = fit(np.arange(len(names)), th_nom, sc=sc_all, data=np.load(d_all),
                 sigma=np.asarray(sc_all.kwargs["sigma"], float))
    np.savez(cache, theta=th_all, parameter_names=np.array(names))
if LEVEL == "ladder":
    all_pinned = list(sub["pinned"])
    tau = [0.0] + [float(t) for t, a in zip(sub["round_tau"], sub["round_accepted"]) if a]
    L = np.zeros((len(all_pinned) + 1, len(ALL)))
    for k in range(len(all_pinned) + 1):
        fr = np.array([i for i, n in enumerate(names) if n not in all_pinned[:k] and n not in fixed])
        th = fit(fr, np.asarray(sub["theta_levels"][k], float))
        for j, n in enumerate(ALL):
            y = np.asarray(pred_jit(jnp.asarray(th), record(n))).reshape(-1, len(CH))
            L[k, j] = np.mean(((y - measured(n)) / SIG_CH) ** 2)
        print(f"level {k} ({'+' + all_pinned[k - 1] if k else 'full'}): subset chi2/N "
              + " ".join(f"{L[k, j]:.2f}" for j, n in enumerate(ALL) if n in SUBSET) + " | others max "
              + f"{max(L[k, j] for j, n in enumerate(ALL) if n not in SUBSET):.2f}", flush=True)
    base = np.array([np.mean(((np.asarray(pred_jit(jnp.asarray(th_all), record(n))).reshape(-1, len(CH))
                               - measured(n)) / SIG_CH) ** 2) for n in ALL])
    np.savez(RESULTS / f"ladder_subset_{TAG}.npz", chi2=L, maneuvers=np.array(ALL), subset=np.array(SUBSET),
             pinned=np.array(all_pinned), tau=np.array(tau), baseline=base)
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(10, 5.2))
    xs = np.arange(len(all_pinned) + 1)
    for j, n in enumerate(ALL):
        ins = n in SUBSET
        ax.plot(xs, L[:, j], "-o", ms=4, lw=2.2 if ins else 1.2, color=COL["reduced (subset fit)"] if ins
                else COL["full (all data)"], alpha=1 if ins else 0.55, zorder=3 if ins else 2)
    for j in np.argsort(-L[-1])[:4]:
        if ALL[j] not in SUBSET:
            ax.annotate(ALL[j], (xs[-1], L[-1, j]), xytext=(6, 0), textcoords="offset points", va="center",
                        fontsize=8, color=INK)
    ax.plot([], [], "-o", color=COL["reduced (subset fit)"], label=f"in subset ({', '.join(SUBSET)})")
    ax.plot([], [], "-o", color=COL["full (all data)"], alpha=0.55, label="other maneuvers")
    ax.axhline(1, color=INK2, lw=0.8, ls="--")
    ax.set_yscale("log")
    ax.set_xticks(xs, [f"full\n({26 - len(fixed)})"] + [f"{p} -> 0\n({26 - len(fixed) - k - 1}, tau {t:.2f})"
                                         for k, (p, t) in enumerate(zip(all_pinned, tau[1:]))], fontsize=8)
    ax.set_xlim(-0.3, xs[-1] + 1.3)
    ax.set_ylabel("chi2/N vs measured (1 = noise level)")
    ax.set_xlabel("reduction chain on the subset (free parameters, cost tau of that step)")
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.legend(frameon=False, loc="upper left")
    ax.set_title(f"Reduce on '{SC_TAG}', fit to it, predict everything"
                 + (f" (fixed: {', '.join(sub['fixed'])})" if fixed else ""), color=INK)
    fig.tight_layout()
    fig.savefig(HERE / "plots" / f"subset_{TAG}_ladder.png", dpi=150)
    print("plot:", HERE / "plots" / f"subset_{TAG}_ladder.png")
    sys.exit(0)

MODELS = {"full (all data)": th_all,
          "full (subset fit)": fit(np.arange(len(names)), th_nom),
          "reduced (subset fit)": fit(free_red, th_red0)}
chi2, chi2_ch, dr_err, preds = {}, {}, {}, {}
for m, th in MODELS.items():
    for n in ALL:
        y = np.asarray(pred_jit(jnp.asarray(th), record(n))).reshape(-1, len(CH))
        r = (y - measured(n)) / SIG_CH
        chi2[m, n], chi2_ch[m, n] = np.mean(r ** 2), np.mean(r ** 2, axis=0)
        dr_err[m, n] = np.linalg.norm(position(y)[-1] - position(true_out(n))[-1])
        preds[m, n] = y
print(f"{'maneuver':22s}" + "".join(f"{m:>24s}" for m in MODELS) + "   (chi2/N | final DR error m)")
for n in ALL:
    flag = "*" if n in SUBSET else " "
    print(f"{flag}{n:21s}" + "".join(f"{chi2[m, n]:12.2f} | {dr_err[m, n]:7.3f}" for m in MODELS))

np.savez(RESULTS / f"eval_subset_{TAG}.npz", maneuvers=np.array(ALL), subset=np.array(SUBSET),
         models=np.array(list(MODELS)), theta=np.array(list(MODELS.values())), pinned=np.array(pinned),
         chi2=np.array([[chi2[m, n] for n in ALL] for m in MODELS]),
         chi2_channel=np.array([[chi2_ch[m, n] for n in ALL] for m in MODELS]),
         dr_error=np.array([[dr_err[m, n] for n in ALL] for m in MODELS]))

# ------------------------------------------------------------------ plots
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
PLOTS = HERE / "plots"
PLOTS.mkdir(exist_ok=True)
order = SUBSET + [n for n in ALL if n not in SUBSET]
x = np.arange(len(order))
w = 0.26
fig, axes = plt.subplots(2, 1, figsize=(11, 6.8), sharex=True)
for ax, score, label in ((axes[0], chi2, "chi2/N vs measured (1 = noise level)"),
                         (axes[1], dr_err, "dead-reckoning error at end (m)")):
    ax.axvspan(-0.5, len(SUBSET) - 0.5, color="#f4f4f4", zorder=0)
    for k, m in enumerate(MODELS):
        ax.bar(x + (k - 1) * w, [max(score[m, n], 1e-3) for n in order], w * 0.92, color=COL[m], label=m, zorder=2)
    ax.set_yscale("log")
    ax.set_ylabel(label)
    ax.grid(axis="y", color=GRID, lw=0.6, zorder=1)
axes[0].axhline(1, color=INK2, lw=0.8, ls="--", zorder=3)
axes[0].text(-0.4, 1.0, "shaded: maneuvers used for fit + reduction", transform=axes[0].get_xaxis_transform(),
             ha="left", va="bottom", color=INK, fontsize=9)
axes[0].legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 1.0), ncol=3)
axes[1].set_xticks(x, order, rotation=40, ha="right")
fig.suptitle(f"Model reduced on '{TAG}' ({len(names) - len(pinned) - len(fixed)} of {len(names)} parameters free; "
             f"pinned to 0: {', '.join(pinned) or 'none'}"
             + (f"; fixed: {', '.join(sub['fixed'])}" if fixed else "") + ")", color=INK)
fig.tight_layout()
fig.savefig(PLOTS / f"subset_{TAG}_scores.png", dpi=150)

# time series: best-fitting subset maneuver + the two non-subset maneuvers where the reduced model is worst
red = "reduced (subset fit)"
others = sorted([n for n in ALL if n not in SUBSET], key=lambda n: -chi2[red, n])[:2]
show = [SUBSET[0]] + others
fig, axes = plt.subplots(len(show), 3, figsize=(11, 2.6 * len(show)), squeeze=False)
for i, n in enumerate(show):
    t = Z[f"{n}__t_out"]
    excess = chi2_ch[red, n] - chi2_ch["full (all data)", n]
    for j, c in enumerate(np.argsort(-excess)[:3]):
        ax = axes[i, j]
        ax.plot(t, measured(n)[:, c], ".", ms=2.5, color=GRAY, label="measured")
        for m in ("full (all data)", red):
            ax.plot(t, preds[m, n][:, c], lw=1.6, color=COL[m], label=m)
        ax.set_title(f"{n}{' (in subset)' if n in SUBSET else ''}: {CH[c]}", color=INK, fontsize=9)
        ax.set_ylabel(UNITS[CH[c]])
        ax.grid(color=GRID, lw=0.6)
        if i == len(show) - 1:
            ax.set_xlabel("t (s)")
axes[0, 0].legend(frameon=False, fontsize=8)
fig.suptitle(f"Reduced-on-'{TAG}' model vs full model: channels with the largest added misfit", color=INK)
fig.tight_layout()
fig.savefig(PLOTS / f"subset_{TAG}_timeseries.png", dpi=150)
print(f"plots: {PLOTS / f'subset_{TAG}_scores.png'}, {PLOTS / f'subset_{TAG}_timeseries.png'}")

"""
Offline Fisher information (log-parameters, per-channel sensor sigma) for each subsystem
and for the full coupled model, at the true parameters, by central finite differences.

  F = J^T J,  J = d(prediction / sigma) / d(log theta)

Answers, before anything is uploaded to relevon:
  * Is any subsystem structurally non-identifiable (eigenvalue ~ machine zero)?
  * Which directions are sloppy in each subsystem vs. in the full model?
  * Do the subsystem FIMs, stacked block-diagonally, agree with the full-model FIM?
    (Cramer-Rao std of each parameter both ways; cross-subsystem correlations.)

Run from MBAM/:  python3 torpedo/analysis/fim_offline.py   (~ a few min, uses all cores)
Out: torpedo/analysis/results/fim_<subsystem>.npz and fim_summary.txt
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))

import torpedo_model as TM               # noqa: E402
from records import load_records         # noqa: E402
from subsystems import SPECS, Subsystem  # noqa: E402

H = 1e-4
RES = HERE / "results"
RECS, META = load_records()
SIGMA = np.array(META["sigma"])
BY_NAME = {r["name"]: r for r in RECS}


ALL8 = SPECS["full"]["records"]


def _pred(args):
    name, theta, recs = args
    sub = Subsystem(name) if recs is None else Subsystem(name, records=recs)
    return np.concatenate([(sub.predict(theta, BY_NAME[r]) / SIGMA[sub.out_idx]).ravel()
                           for r in sub.record_names])


def fim(name, pool, recs=None):
    sub = Subsystem(name) if recs is None else Subsystem(name, records=recs)
    th = sub.theta_true()
    jobs = []
    for i in range(len(th)):
        for s in (+1, -1):
            t = th.copy()
            t[i] += s * H
            jobs.append((name, t, recs))
    preds = pool.map(_pred, jobs)
    J = np.stack([(preds[2 * i] - preds[2 * i + 1]) / (2 * H) for i in range(len(th))], axis=1)
    F = J.T @ J
    lam, V = np.linalg.eigh(F)
    order = np.argsort(lam)[::-1]
    return sub, F, lam[order], V[:, order], J.shape[0]


def describe(sub, lam, V, k_show=3):
    lines = [f"== {sub.name}: {len(sub.free)} params, {len(sub.record_names)} records",
             "   eigenvalues: " + "  ".join(f"{x:.3g}" for x in lam),
             f"   decades spanned: {np.log10(lam[0] / max(lam[-1], 1e-300)):.1f};  # below 1: {(lam < 1).sum()}"]
    for j in range(1, min(k_show, len(lam)) + 1):
        v = V[:, -j]
        top = np.argsort(np.abs(v))[::-1][:3]
        comp = ", ".join(f"{sub.free[i]} {v[i]:+.2f}" for i in top if abs(v[i]) > 0.1)
        lines.append(f"   sloppy #{j} (lam={lam[-j]:.3g}): {comp}")
    return lines


def main():
    RES.mkdir(exist_ok=True)
    out, results = [], {}
    with Pool(min(24, 2 * len(TM.PARAM_NAMES))) as pool:
        for name in SPECS:
            sub, F, lam, V, n_obs = fim(name, pool)
            results[name] = (sub, F)
            if name in ("surge", "steering", "diving"):
                sub8, F8, lam8, V8, _ = fim(name, pool, ALL8)
                results[name + "_all8"] = (sub8, F8)
                np.savez(RES / f"fim_{name}_all8.npz", F=F8, eigenvalues=lam8, eigenvectors=V8,
                         parameter_names=np.array(sub8.free))
                d8 = describe(sub8, lam8, V8)
                d8[0] = d8[0].replace(f"== {name}", f"== {name} (ALL 8 records)")
                out += d8
                print("\n".join(d8), flush=True)
            np.savez(RES / f"fim_{name}.npz", F=F, eigenvalues=lam, eigenvectors=V,
                     parameter_names=np.array(sub.free), theta_true=sub.theta_true(), n_obs=n_obs)
            out += describe(sub, lam, V)
            print("\n".join(describe(sub, lam, V)), flush=True)

    # Subsystems vs full: Cramer-Rao std (log space) per parameter
    sub_full, F_full = results["full"]
    cov_full = np.linalg.pinv(F_full)
    out += ["", "== Cramer-Rao std of log(param): subsystem alone vs full coupled model",
            f"   {'param':6s} {'subsys':9s} {'std_sub':>9s} {'sub_all8':>9s} {'std_full':>9s}"]
    for name in ["surge", "steering", "diving", "roll"]:
        sub, F = results[name]
        cov = np.linalg.pinv(F)
        cov8 = np.linalg.pinv(results[name + "_all8"][1]) if name + "_all8" in results else None
        for i, p in enumerate(sub.free):
            j = sub_full.free.index(p)
            s8 = f"{np.sqrt(cov8[i, i]):9.3g}" if cov8 is not None else f"{'-':>9s}"
            out.append(f"   {p:6s} {name:9s} {np.sqrt(cov[i, i]):9.3g} {s8} {np.sqrt(cov_full[j, j]):9.3g}")

    # Cross-subsystem correlations in the full-model covariance
    owner = {}
    for name in ["surge", "steering", "diving", "roll"]:
        for p in results[name][0].free:
            owner.setdefault(p, name)
    d = np.sqrt(np.diag(cov_full))
    corr = cov_full / np.outer(d, d)
    pairs = []
    names = sub_full.free
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            if owner[names[a]] != owner[names[b]]:
                pairs.append((abs(corr[a, b]), names[a], names[b], corr[a, b]))
    pairs.sort(reverse=True)
    out += ["", "== Largest cross-subsystem correlations in the full-model covariance"]
    out += [f"   {a:6s} ({owner[a]}) - {b:6s} ({owner[b]}): {c:+.3f}" for _, a, b, c in pairs[:8]]

    (RES / "fim_summary.txt").write_text("\n".join(out) + "\n")
    print("\n".join(out[out.index(""):]))


if __name__ == "__main__":
    main()

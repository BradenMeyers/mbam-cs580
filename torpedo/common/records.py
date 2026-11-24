"""Load the synthetic records and simulate them offline (numpy, fixed-step RK4)."""
import json
from pathlib import Path

import numpy as np

import torpedo_model as TM

DATA = Path(__file__).resolve().parents[1] / "sim" / "data"


def load_records(names=None):
    meta = json.loads((DATA / "maneuvers.json").read_text())
    z = np.load(DATA / "maneuvers.npz")
    recs = []
    for name in meta["records"]:
        if names is not None and name not in names:
            continue
        r = {k: z[f"{name}__{k}"] for k in ["t_out", "y_true", "y_meas", "t_in", "rpm", "fin_cmd", "x0"]}
        r["name"] = name
        r["purpose"] = meta["records"][name]["purpose"]
        recs.append(r)
    return recs, meta


def fin_cmd_zoh(rec, t):
    """Fin commands are piecewise constant: zero-order hold (right-continuous), not linear interp."""
    i = np.searchsorted(rec["t_in"], t + 1e-9, side="right") - 1
    return rec["fin_cmd"][max(i, 0)]


def inputs_at(rec, t):
    """(rpm, fin_cmd) at time t: rpm is the measured actual rpm (linear interp), fins ZOH."""
    return np.interp(t, rec["t_in"], rec["rpm"]), fin_cmd_zoh(rec, t)


def rk4_record(c, rec, dt=0.02, rhs=None, x0=None):
    """Integrate rhs(x, c, n, fin_cmd, t) over the record; return states at t_out (n_out, nx)."""
    if rhs is None:
        rhs = lambda x, c, n, fc, t: TM.rhs_full(np, x, c, n, fc)  # noqa: E731
    x = np.array(rec["x0"] if x0 is None else x0, float)
    t_out = rec["t_out"]
    out = np.empty((len(t_out), len(x)))
    out[0] = x
    t, k = 0.0, 1
    t_end = t_out[-1]
    while k < len(t_out):
        h = min(dt, t_out[k] - t)
        n1, f1 = inputs_at(rec, t)
        n2, _ = inputs_at(rec, t + h / 2)
        n4, _ = inputs_at(rec, t + h)
        f2 = f4 = f1                     # hold the command over the step (steps land on step edges)
        k1 = rhs(x, c, n1, f1, t)
        k2 = rhs(x + h / 2 * k1, c, n2, f2, t + h / 2)
        k3 = rhs(x + h / 2 * k2, c, n2, f2, t + h / 2)
        k4 = rhs(x + h * k3, c, n4, f4, t + h)
        x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        t += h
        if abs(t - t_out[k]) < 1e-9:
            out[k] = x
            k += 1
        if t > t_end + 1e-9:
            break
    return out

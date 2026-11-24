"""
Subsystem ("input-driven") versions of the torpedo model.

A subsystem integrates only its own states (plus the 4 fin states, which depend on the
commands alone). All other states are taken from the MEASURED outputs (noisy y_meas,
linearly interpolated), i.e. they are treated as known inputs (errors-in-variables).
Parameters outside `free` are held at `fixed` values (TRUE_PARAMS for synthetic runs).

Same rhs as the full model, so the full model is just the subsystem with every state
simulated and every parameter free.
"""
import numpy as np

import torpedo_model as TM
from records import rk4_record

FIN_IDX = [10, 11, 12, 13]

SPECS = {
    "surge": dict(sim=[0], free=["Xud", "Xu", "CD0", "tprop"],
                  records=["surge_1", "surge_2"]),
    "steering": dict(sim=[1, 5, 8], free=["Yvd", "Nrd", "Yv", "Nr", "Cd2D", "CLdr"],
                     records=["turn_fast", "turn_slow", "turn_step"]),
    "diving": dict(sim=[2, 4, 7, 9], free=["Zwd", "Mqd", "Zw", "Mq", "CLa", "CLds", "zg"],
                   records=["dive_fast", "dive_slow"]),
    "roll": dict(sim=[3, 6], free=["Kpd", "Kp", "kq", "zg"],
                 records=["surge_1", "surge_2", "turn_fast", "turn_slow", "turn_step",
                          "dive_fast", "dive_slow", "combo"]),
    "full": dict(sim=list(range(10)), free=list(TM.PARAM_NAMES),
                 records=["surge_1", "surge_2", "turn_fast", "turn_slow", "turn_step",
                          "dive_fast", "dive_slow", "combo"]),
}


class Subsystem:
    def __init__(self, name, fixed=None, **override):
        spec = dict(SPECS[name], **override)
        self.name = name
        self.sim = list(spec["sim"])
        self.free = list(spec["free"])
        self.record_names = list(spec["records"])
        self.free_idx = [TM.IDX[p] for p in self.free]
        self.fixed = np.array(TM.TRUE_PARAMS if fixed is None else fixed, float)
        self.state_idx = self.sim + FIN_IDX          # integrated states
        self.out_idx = self.sim                      # outputs = measured channels of own states

    def coeffs(self, log_theta):
        c = self.fixed.copy()
        c[self.free_idx] = np.exp(log_theta)
        return c

    def theta_true(self):
        return np.log(TM.TRUE_PARAMS[self.free_idx])

    def predict(self, log_theta, rec, dt=0.02):
        """Predicted own outputs at rec['t_out'], shape (n_out, len(sim))."""
        c = self.coeffs(log_theta)
        if len(self.sim) == 10:
            return rk4_record(c, rec, dt)[:, :10]
        t_meas, y_meas = rec["t_out"], rec["y_meas"]
        sidx = np.array(self.state_idx)

        def rhs(xs, c, n, fc, t):
            x = np.empty(14)
            for k in range(10):
                x[k] = np.interp(t, t_meas, y_meas[:, k])
            x[sidx] = xs
            return TM.rhs_full(np, x, c, n, fc)[sidx]

        xs = rk4_record(c, rec, dt, rhs=rhs, x0=rec["x0"][sidx])
        return xs[:, :len(self.sim)]

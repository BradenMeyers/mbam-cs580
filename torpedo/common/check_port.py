"""
Check that torpedo_model.py reproduces the simulator at TRUE_PARAMS.

1. Exact replay: step euler_step_like_sim with the simulator's own inputs at SIM_DT.
   Must match to round-off (validates every force term and the coefficient mapping).
2. ODE form: RK4 (dt = 0.02) of rhs_full with the logged 50 Hz inputs vs. the 5 Hz
   truth. Reports error in units of sensor sigma (discretization + input interpolation).

Run from MBAM/:  python3 torpedo/common/check_port.py
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "sim"))

import torpedo_model as TM   # noqa: E402
import make_data as MD       # noqa: E402
from records import load_records, rk4_record  # noqa: E402


def exact_replay(name, seconds=10.0):
    n0, dur, sched, _ = MD.MANEUVERS[name]
    t, X, Uc, Ua = MD.simulate(n0, min(dur, seconds), sched)
    x = X[0].copy()
    err = 0.0
    for i in range(len(t) - 1):
        x = TM.euler_step_like_sim(x, TM.TRUE_PARAMS, Ua[i, 4], Uc[i, :4], MD.SIM_DT)
        err = max(err, np.max(np.abs(x - X[i + 1])))
    return err


def main():
    print("1) exact replay of the simulator (max |state diff| over 10 s)")
    for name in ["surge_1", "turn_fast", "dive_fast", "combo"]:
        print(f"   {name:10s} {exact_replay(name):.2e}")

    print("2) RK4 dt=0.02 with 50 Hz inputs vs 5 Hz truth: max |err| / sigma per channel")
    recs, meta = load_records()
    sigma = np.array(meta["sigma"])
    print("   " + " ".join(f"{n:>6s}" for n in TM.OUTPUT_NAMES))
    for rec in recs:
        y = rk4_record(TM.TRUE_PARAMS, rec)[:, :10]
        e = np.max(np.abs(y - rec["y_true"]), axis=0) / sigma
        print(f"   {' '.join(f'{v:6.3f}' for v in e)}  {rec['name']}")


if __name__ == "__main__":
    main()

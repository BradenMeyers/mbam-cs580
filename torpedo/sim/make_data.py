"""
Generate synthetic maneuver data from the UNCHANGED PythonVehicleSimulator torpedo.

Each maneuver = one relevon record: a pre-roll to steady cruise at the starting rpm,
then a designed input sequence. Saved per record:
  t_out (5 Hz), y_true / y_meas (10 channels: u v w p q r phi theta psi z),
  t_in (50 Hz), rpm (actual prop rpm, "measured"), fin_cmd (4 commanded fin angles),
  x0 (true 14-state at t=0, including the unmeasured fin angles).

Run:  python3 torpedo/sim/make_data.py        (from MBAM/)
Out:  torpedo/sim/data/maneuvers.npz, torpedo/sim/data/maneuvers.json

CG/CB scenarios (simulator object adjusted after construction; torpedo.py itself is not edited):
      python3 torpedo/sim/make_data.py --rb 0,0,-0.02 --rg 0,0,0 --tag cb_up2
  r_bb (CB) and r_bg (CG) relative to the simulator's CO (the hull point where lift/drag and thrust act).
  MRB, M, Minv and the roll/pitch natural frequencies are recomputed. The simulator's roll/pitch damping is
  built from M[3][3], M[4][4], so it changes slightly with r_bg (m zg^2 terms).
Out:  torpedo/sim/data/maneuvers__<tag>.npz/.json
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]                       # DeadReckoning/
sys.path.insert(0, str(ROOT / "PythonVehicleSimulator" / "src"))
sys.path.insert(0, str(HERE.parent / "common"))

from python_vehicle_simulator.vehicles.torpedo import torpedo  # noqa: E402
from python_vehicle_simulator.lib.gnc import attitudeEuler, Hmtrx  # noqa: E402
from torpedo_model import OUTPUT_NAMES, PARAM_NAMES, TRUE_PARAMS  # noqa: E402

SIM_DT = 0.002          # simulator step (Euler); small so discretization << sensor noise
PREROLL = 80.0          # s at the starting rpm, fins 0, to reach steady cruise
OUT_HZ = 5.0            # sensor/output rate given to relevon
IN_HZ = 50.0            # logged input rate
DEG = np.pi / 180

# Sensor noise (1 sigma) per output channel: DVL, gyro, AHRS, depth
FIN_CL = 0.6            # one lift coefficient for all four fins (simulator default: rudder 0.5, stern 0.7)
SIGMA_RPM = 10.0        # measured prop rpm noise (rpm)
SIGMA = np.array([0.01, 0.01, 0.01,          # u v w   (m/s)
                  0.002, 0.002, 0.002,       # p q r   (rad/s)
                  0.005, 0.005, 0.005,       # phi theta psi (rad)
                  0.02])                     # z (m)


def fins(dr=0.0, ds=0.0):
    """Fin command vector [top, bottom, star, port] from rudder / stern-plane angles (rad)."""
    return np.array([dr, -dr, -ds, ds])


def _pulses(t, pulses):
    for t0, t1, val in pulses:
        if t0 <= t < t1:
            return val
    return 0.0


def _piecewise(t, steps, default):
    val = default
    for t0, v in steps:
        if t >= t0:
            val = v
    return val


# name -> (start rpm, duration, schedule(t) -> u_control (5,), purpose)
MANEUVERS = {
    "surge_1": (1525, 40, lambda t: np.append(fins(), _piecewise(t, [(5, 800), (15, 1200), (25, 500)], 1525)), "surge"),
    "surge_2": (700, 40, lambda t: np.append(fins(), _piecewise(t, [(5, 1525), (20, 1000), (30, 1525)], 700)), "surge"),
    "turn_fast": (1525, 30, lambda t: np.append(fins(dr=_pulses(t, [(2, 7, 10 * DEG), (7, 12, -10 * DEG), (12, 17, 10 * DEG), (17, 22, -10 * DEG)])), 1525), "steering"),
    "turn_slow": (900, 30, lambda t: np.append(fins(dr=_pulses(t, [(2, 7, 12 * DEG), (7, 12, -12 * DEG), (12, 17, 12 * DEG), (17, 22, -12 * DEG)])), 900), "steering"),
    "turn_step": (1200, 30, lambda t: np.append(fins(dr=_pulses(t, [(2, 12, 5 * DEG), (12, 22, -8 * DEG)])), 1200), "steering"),
    "dive_fast": (1525, 30, lambda t: np.append(fins(ds=_pulses(t, [(2, 6, 5 * DEG), (6, 10, -5 * DEG), (16, 20, 3 * DEG), (20, 24, -3 * DEG)])), 1525), "diving"),
    "dive_slow": (900, 30, lambda t: np.append(fins(ds=_pulses(t, [(2, 6, 8 * DEG), (6, 10, -8 * DEG), (16, 20, 5 * DEG), (20, 24, -5 * DEG)])), 900), "diving"),
    "combo": (1200, 30, lambda t: np.append(fins(dr=_pulses(t, [(2, 15, 8 * DEG)]), ds=_pulses(t, [(5, 12, -4 * DEG)])), _piecewise(t, [(15, 900)], 1200)), "combined"),
    "holdout": (1100, 40, lambda t: np.append(fins(dr=6 * DEG * np.sin(2 * np.pi * t / 7), ds=4 * DEG * np.sin(2 * np.pi * t / 5 + 1)), 1100 + 300 * np.sin(2 * np.pi * t / 13)), "holdout"),
    # thruster only, fins at 0: small rpm steps (about +-10%) around three cruise speeds
    "surge_small_lo": (700, 40, lambda t: np.append(fins(), _piecewise(t, [(5, 770), (15, 640), (25, 740), (33, 680)], 700)), "surge"),
    "surge_small_mid": (1100, 40, lambda t: np.append(fins(), _piecewise(t, [(5, 1200), (15, 1000), (25, 1150), (33, 1060)], 1100)), "surge"),
    "surge_small_hi": (1400, 40, lambda t: np.append(fins(), _piecewise(t, [(5, 1500), (15, 1300), (25, 1460), (33, 1360)], 1400)), "surge"),
    # coast-downs: prop cut to 0 (no thrust, deceleration is drag only), then restarted from low speed
    "coast_hi": (1525, 40, lambda t: np.append(fins(), _piecewise(t, [(5, 0), (30, 1000)], 1525)), "surge"),
    "coast_mid": (1000, 40, lambda t: np.append(fins(), _piecewise(t, [(5, 0), (25, 1525)], 1000)), "surge"),
    # TEST ONLY (never exported for fitting): heave at speeds the training dives do not cover, where Zw matters
    "test_dive_lowspeed": (600, 40, lambda t: np.append(fins(ds=_pulses(t, [(2, 8, 8 * DEG), (8, 14, -8 * DEG), (20, 26, 10 * DEG), (26, 32, -10 * DEG)])), 600), "test"),
    "test_dive_speedramp": (500, 40, lambda t: np.append(fins(ds=6 * DEG * np.sin(2 * np.pi * t / 8)), 500 + 1000 * min(t / 30, 1.0)), "test"),
}


GEOMETRY = None         # (r_bb, r_bg) override for CG/CB scenarios; None = simulator default


def set_geometry(veh, r_bb, r_bg):
    """Move the CB and CG (relative to the CO) and recompute everything the simulator derived from them."""
    MRB_CG = Hmtrx(-veh.r_bg).T @ veh.MRB @ Hmtrx(-veh.r_bg)     # back to the CG (H(r)^-1 = H(-r))
    veh.r_bb, veh.r_bg = np.asarray(r_bb, float), np.asarray(r_bg, float)
    veh.MRB = Hmtrx(veh.r_bg).T @ MRB_CG @ Hmtrx(veh.r_bg)
    veh.M = veh.MRB + veh.MA
    veh.Minv = np.linalg.inv(veh.M)
    bg = veh.r_bg[2] - veh.r_bb[2]
    veh.w_roll = np.sqrt(veh.W * bg / veh.M[3][3])
    veh.w_pitch = np.sqrt(veh.W * bg / veh.M[4][4])


def simulate(start_rpm, duration, schedule, dt=SIM_DT, preroll=PREROLL):
    """Pre-roll then run the schedule. Returns sim-rate arrays for the maneuver part (t from 0)."""
    veh = torpedo()
    if GEOMETRY is not None:
        set_geometry(veh, *GEOMETRY)
    for fin_act in veh.actuators[:4]:
        fin_act.CL = FIN_CL
    eta = np.zeros(6)
    eta[2] = 10.0                                # start at 10 m depth (z does not enter dynamics)
    nu = np.zeros(6)
    ua = np.zeros(5)
    n_pre = int(round(preroll / dt))
    n_man = int(round(duration / dt))
    T, X, U_cmd, U_act = [], [], [], []
    for i in range(n_pre + n_man + 1):
        if i < n_pre:
            uc = np.append(fins(), start_rpm)
        else:
            # controller runs at IN_HZ and holds its command (as a real autopilot/logger does)
            t_ctrl = np.floor((i - n_pre) * dt * IN_HZ + 1e-9) / IN_HZ
            uc = np.asarray(schedule(t_ctrl), float)
        if i == n_pre:
            eta[2] = 10.0                        # every maneuver starts at 10 m (the pre-roll spin-up dives a little)
        if i >= n_pre:
            T.append((i - n_pre) * dt)
            fin_act = np.array([a.u_actual_fin for a in veh.actuators[:4]])
            X.append(np.concatenate([nu, eta[3:6], [eta[2]], fin_act]))
            U_cmd.append(uc.copy())
            U_act.append(ua.copy())
        nu, ua = veh.dynamics(eta, nu.copy(), ua, uc, dt)
        eta = attitudeEuler(eta, nu, dt)
    return np.array(T), np.array(X), np.array(U_cmd), np.array(U_act)


def main(seed=3, tag=""):
    rng = np.random.default_rng(seed)
    out, index = {}, {}
    for name, (n0, dur, sched, purpose) in MANEUVERS.items():
        t, X, Uc, Ua = simulate(n0, dur, sched)
        step_out = int(round(1 / (OUT_HZ * SIM_DT)))
        step_in = int(round(1 / (IN_HZ * SIM_DT)))
        t_out, y_true = t[::step_out], X[::step_out, :10]
        y_meas = y_true + rng.normal(size=y_true.shape) * SIGMA
        out[f"{name}__t_out"] = t_out
        out[f"{name}__y_true"] = y_true
        out[f"{name}__y_meas"] = y_meas
        out[f"{name}__t_in"] = t[::step_in]
        out[f"{name}__rpm"] = Ua[::step_in, 4]                    # actual rpm (true), 50 Hz
        out[f"{name}__rpm_cmd"] = Uc[::step_in, 4]                # commanded rpm, 50 Hz (ZOH)
        out[f"{name}__rpm_meas"] = Ua[::step_out, 4] + rng.normal(size=len(t_out)) * SIGMA_RPM  # 5 Hz
        out[f"{name}__fin_cmd"] = Uc[::step_in, :4]
        out[f"{name}__x0"] = X[0]
        index[name] = dict(purpose=purpose, start_rpm=n0, duration=dur, n_out=len(t_out))
        print(f"{name:10s} {purpose:9s} u0={X[0,0]:.3f} m/s  u range [{X[:,0].min():.2f}, {X[:,0].max():.2f}]"
              f"  |r|max={np.abs(X[:,5]).max():.3f}  |q|max={np.abs(X[:,4]).max():.3f}  |phi|max={np.abs(X[:,6]).max():.3f}")
    d = HERE / "data"
    d.mkdir(exist_ok=True)
    stem = f"maneuvers__{tag}" if tag else "maneuvers"
    np.savez(d / f"{stem}.npz", **out)
    meta = dict(records=index, output_names=OUTPUT_NAMES, sigma=SIGMA.tolist(), sigma_rpm=SIGMA_RPM, fin_cl=FIN_CL, sim_dt=SIM_DT,
                out_hz=OUT_HZ, in_hz=IN_HZ, preroll=PREROLL, seed=seed,
                true_params=dict(zip(PARAM_NAMES, TRUE_PARAMS.tolist())),
                note="Simulator: PythonVehicleSimulator torpedo.py, all fin CL overridden to FIN_CL, V_c = 0. x0 is the TRUE state.")
    if GEOMETRY is not None:
        meta["r_bb"], meta["r_bg"] = [list(map(float, v)) for v in GEOMETRY]
        meta["note"] += (" CB/CG moved (r_bb, r_bg relative to the CO); MRB/M/w_roll/w_pitch recomputed, so the"
                         " simulator's roll/pitch damping (from M[3][3], M[4][4]) shifts slightly.")
    (d / f"{stem}.json").write_text(json.dumps(meta, indent=2))
    print("saved", d / f"{stem}.npz")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--rb", help="CB relative to the CO, 'x,y,z' (m)")
    ap.add_argument("--rg", help="CG relative to the CO, 'x,y,z' (m)")
    ap.add_argument("--tag", default="", help="output name: maneuvers__<tag>")
    a = ap.parse_args()
    if a.rb or a.rg:
        assert a.rb and a.rg and a.tag, "--rb, --rg and --tag go together"
        GEOMETRY = ([float(v) for v in a.rb.split(",")], [float(v) for v in a.rg.split(",")])
    main(tag=a.tag)

"""
Write the data-dependent torpedo_cg files from torpedo/sim/data/maneuvers.npz:
  statistical_configuration.py   records (inputs + initial state), prediction_layout, sigma
  torpedo_cg_data.npy / .json    dataset: noisy outputs, records concatenated, time-major

Records: every maneuver except "holdout" and the "test" ones. Output channels per time: u v w p q r phi theta psi z n.

Run from MBAM/:  python3 torpedo/torpedo_cg/export_data.py            (11 channels, with rpm)
                 python3 torpedo/torpedo_cg/export_data.py --no-rpm   (10 channels: statistical_configuration_norpm.py,
                                                                       torpedo_cg_norpm_data.npy/.json)
                 python3 torpedo/torpedo_cg/export_data.py --maneuvers cb_up2
                     reads sim/data/maneuvers__cb_up2.npz (a CG/CB scenario from make_data.py --tag) and writes
                     statistical_configuration__cb_up2.py, torpedo_cg_data__cb_up2.npy/.json
                 python3 torpedo/torpedo_cg/export_data.py --records surge_1,turn_fast,dive_fast --tag min3
                     keep only the named records (reduced experiment design) -> statistical_configuration__min3.py,
                     torpedo_cg_data__min3.npy/.json
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _paths import DATA as DATA_DIR, PARAMS, RESULTS, SIM_DATA, find  # noqa: E402
DATA = SIM_DATA
NO_RPM = "--no-rpm" in sys.argv
MAN_TAG = sys.argv[sys.argv.index("--maneuvers") + 1] if "--maneuvers" in sys.argv else ""
MAN_STEM = f"maneuvers__{MAN_TAG}" if MAN_TAG else "maneuvers"
REC_LIST = sys.argv[sys.argv.index("--records") + 1].split(",") if "--records" in sys.argv else None
REC_TAG = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else ""
if REC_LIST and not REC_TAG:
    sys.exit("--records needs --tag <name> for the output files")
SUFFIX = (f"__{MAN_TAG}" if MAN_TAG else "") + (f"__{REC_TAG}" if REC_TAG else "")
CHANNELS = ["u", "v", "w", "p", "q", "r", "phi", "theta", "psi", "z"] + ([] if NO_RPM else ["n"])
SC_NAME = ("statistical_configuration_norpm" if NO_RPM else "statistical_configuration") + SUFFIX
DATA_NAME = ("torpedo_cg_norpm_data" if NO_RPM else "torpedo_cg_data") + SUFFIX
# Keep every IN_STRIDE-th input sample: the model's RK4 step is the input spacing (50 Hz / 2 = 25 Hz, h = 0.04 s).
# Checked against 50 Hz at nominal: max difference 0.017 sigma at 25 Hz, 1.2 sigma at 10 Hz (too coarse for Tn = 0.1 s).
# All command changes in the maneuvers fall on the 25 Hz grid.
IN_STRIDE = 2


def lit(a, fmt):
    a = np.asarray(a, float)
    if a.ndim == 1:
        return "np.array([" + ", ".join(fmt % v for v in a) + "])"
    return "np.array([\n" + ",\n".join("            [" + ", ".join(fmt % v for v in row) + "]" for row in a) + "])"


def main():
    meta = json.loads((DATA / f"{MAN_STEM}.json").read_text())
    z = np.load(DATA / f"{MAN_STEM}.npz")
    names = [n for n, r in meta["records"].items() if r["purpose"] not in ("holdout", "test")]
    if REC_LIST:
        bad = [n for n in REC_LIST if n not in names]
        if bad:
            sys.exit(f"unknown or non-training records {bad}; available: {names}")
        names = [n for n in names if n in REC_LIST]
    sigma_ch = np.asarray(meta["sigma"]) if NO_RPM else np.append(meta["sigma"], meta["sigma_rpm"])

    recs, data = [], []
    for n in names:
        g = lambda k: z[f"{n}__{k}"]  # noqa: E731
        x0 = np.append(g("x0"), g("rpm")[0])                 # + actual rpm at t = 0
        recs.append(f'''    dict(  # {n}
        t={lit(g("t_out"), "%.6g")},
        t_in={lit(g("t_in")[::IN_STRIDE], "%.6g")},
        rpm_cmd={lit(g("rpm_cmd")[::IN_STRIDE], "%.9g")},
        fin_cmd={lit(g("fin_cmd")[::IN_STRIDE], "%.9g")},
        x0={lit(x0, "%.12g")},
    ),''')
        data.append((g("y_meas") if NO_RPM else np.column_stack([g("y_meas"), g("rpm_meas")])).ravel())
    layout = [len(z[f"{n}__t_out"]) * len(CHANNELS) for n in names]

    (DATA_DIR / f"{SC_NAME}.py").write_text(f'''"""
Statistical configuration for torpedo_cg. Written by export_data.py from the synthetic maneuvers{f" ({MAN_STEM})" if MAN_TAG else ""}.

Records: {", ".join(names)}.
Each record: t (5 Hz output times), t_in (input grid, {50 // IN_STRIDE} Hz = RK4 step), rpm_cmd and fin_cmd (commands, held
between samples), x0 (initial state: 14 simulator states + actual rpm; TRUE values for now).
Predictions per record: channels {CHANNELS} at each t, time-major.
sigma: sensor noise per channel, repeated for every observation.
"""
import numpy as np

CHANNELS = {CHANNELS}
SIGMA_CHANNEL = {lit(sigma_ch, "%.6g")}

records = [
{chr(10).join(recs)}
]

kwargs = dict(
    prediction_layout={layout},
    sigma=np.concatenate([np.tile(SIGMA_CHANNEL, len(r["t"])) for r in records]).tolist(),
)


def plot_record(record):
    return {{"x": np.repeat(record["t"], len(CHANNELS)).tolist(), "series": CHANNELS * len(record["t"])}}
''')
    np.save(DATA_DIR / f"{DATA_NAME}.npy", np.concatenate(data))
    (DATA_DIR / f"{DATA_NAME}.json").write_text(json.dumps(dict(
        statistical_configuration=SC_NAME,
        npy_filename=f"{DATA_NAME}.npy",
        metadata=dict(description="Synthetic torpedo maneuvers (PythonVehicleSimulator, fin CL "
                                  f"{meta['fin_cl']}, seed {meta['seed']}"
                                  + (f", CB r_bb {meta['r_bb']}, CG r_bg {meta['r_bg']}" if "r_bb" in meta else "")
                                  + f"); channels {CHANNELS}, time-major",
                      source="synthetic")), indent=2))
    print(f"{len(names)} records, {sum(layout)} observations, stat-config "
          f"{(DATA_DIR / f'{SC_NAME}.py').stat().st_size / 1e6:.2f} MB -> {SC_NAME}.py, {DATA_NAME}.npy")


if __name__ == "__main__":
    main()

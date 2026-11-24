"""
Write the data-dependent torpedo_cg files from torpedo/sim/data/maneuvers.npz:
  statistical_configuration.py   records (inputs + initial state), prediction_layout, sigma
  torpedo_cg_data.npy / .json    dataset: noisy outputs, records concatenated, time-major

Records: every maneuver except "holdout". Output channels per time: u v w p q r phi theta psi z n.

Run from MBAM/:  python3 torpedo/torpedo_cg/export_data.py
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "sim" / "data"
CHANNELS = ["u", "v", "w", "p", "q", "r", "phi", "theta", "psi", "z", "n"]


def lit(a, fmt):
    a = np.asarray(a, float)
    if a.ndim == 1:
        return "np.array([" + ", ".join(fmt % v for v in a) + "])"
    return "np.array([\n" + ",\n".join("            [" + ", ".join(fmt % v for v in row) + "]" for row in a) + "])"


def main():
    meta = json.loads((DATA / "maneuvers.json").read_text())
    z = np.load(DATA / "maneuvers.npz")
    names = [n for n in meta["records"] if n != "holdout"]
    sigma_ch = np.append(meta["sigma"], meta["sigma_rpm"])

    recs, data = [], []
    for n in names:
        g = lambda k: z[f"{n}__{k}"]  # noqa: E731
        x0 = np.append(g("x0"), g("rpm")[0])                 # + actual rpm at t = 0
        recs.append(f'''    dict(  # {n}
        t={lit(g("t_out"), "%.6g")},
        t_in={lit(g("t_in"), "%.6g")},
        rpm_cmd={lit(g("rpm_cmd"), "%.9g")},
        fin_cmd={lit(g("fin_cmd"), "%.9g")},
        x0={lit(x0, "%.12g")},
    ),''')
        data.append(np.column_stack([g("y_meas"), g("rpm_meas")]).ravel())
    layout = [len(z[f"{n}__t_out"]) * len(CHANNELS) for n in names]

    (HERE / "statistical_configuration.py").write_text(f'''"""
Statistical configuration for torpedo_cg. Written by export_data.py from the synthetic maneuvers.

Records: {", ".join(names)}.
Each record: t (5 Hz output times), t_in (50 Hz input grid), rpm_cmd and fin_cmd (commands, held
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
    np.save(HERE / "torpedo_cg_data.npy", np.concatenate(data))
    (HERE / "torpedo_cg_data.json").write_text(json.dumps(dict(
        statistical_configuration="statistical_configuration",
        npy_filename="torpedo_cg_data.npy",
        metadata=dict(description="Synthetic torpedo maneuvers (PythonVehicleSimulator, fin CL "
                                  f"{meta['fin_cl']}, seed {meta['seed']}); channels {CHANNELS}, time-major",
                      source="synthetic")), indent=2))
    print(f"{len(names)} records, {sum(layout)} observations, stat-config "
          f"{(HERE / 'statistical_configuration.py').stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()

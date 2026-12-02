"""Summarize local geodesic runs: boundary, cost (tau), the parameters running off, and the compensation.

Run from the repository root:
    python scripts/summarize_geodesics.py "results/torpedo_cgb*__s0.npz"
    python scripts/summarize_geodesics.py "results/torpedo_cg_25__s0*.npz"      # noise study
(glob patterns relative to the repository root, or absolute paths)
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for arg in sys.argv[1:]:
    for p in sorted(ROOT.glob(arg)) if not Path(arg).is_absolute() else [Path(arg)]:
        z = np.load(p, allow_pickle=True)
        names = list(z["parameter_names"])
        th, v = z["theta"], z["velocity"]
        d = th[-1] - th[0]
        run = [f"{names[k]} {v[-1][k]:+.2f}" for k in np.argsort(-np.abs(v[-1])) if abs(v[-1][k]) > 0.1]
        comp = [f"{names[k]} {d[k]:+.3f}" for k in np.argsort(-np.abs(d))
                if abs(d[k]) > 0.01 and abs(v[-1][k]) <= 0.1][:6]
        print(f"{p.stem}: {z['stopped_reason']}, t {z['t'][-1]:.1f}, tau {z['tau'][-1]:.3f}, "
              f"start lam {z['eigenvalues'][int(z['direction'])]:.3g}\n"
              f"    running off (final velocity): {', '.join(run)}\n"
              f"    compensation (change in log/value): {', '.join(comp) or 'none > 0.01'}")

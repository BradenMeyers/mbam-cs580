"""
Check the reduction chain torpedo_cgb (29) -> torpedo_cgb_28 (28) -> torpedo_cgb_27 (27).

For each round:
  1. the parameter map applied to the saved geodesic endpoint gives exactly the stored start parameters of the
     reduced model (parameters_cgb_28.py / parameters_cgb_27.py),
  2. the reduced model at those parameters reproduces the full model at the geodesic endpoint (where the dropped
     parameter is ~1e-3 of its nominal value): whitened prediction difference |(f_full - f_reduced) / sigma|,
  3. the geodesic cost tau (data-space distance from the round's start point, sigma units) and chi^2/N against
     the synthetic dataset at each start point.

Run from the repository root (needs results/torpedo_cgb__s0.npz and results/torpedo_cgb_28__s0.npz):
    python scripts/check_reduction.py
"""
import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import jax.numpy as jnp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import DATA, RESULTS, find  # noqa: E402

# Stand-ins for the two relevon decorators/classes used by the upload files, so they import without relevon.
_rel = types.ModuleType("relevon")
_rel.Parameters = lambda values, model_id, metadata: types.SimpleNamespace(values=values, model_id=model_id)
_rel.parameter_reduction = lambda **kw: (lambda f: f)
sys.modules.setdefault("relevon", _rel)


def load(name):
    spec = importlib.util.spec_from_file_location(name, find(name))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


sc = load("statistical_configuration")
sigma = np.asarray(sc.kwargs["sigma"], float)
y = np.load(DATA / "torpedo_cg_data.npy")


def predict(model, theta):
    return np.concatenate([np.asarray(model.predict_record(jnp.asarray(theta), rec)) for rec in sc.records])


def chi2_per_obs(model, theta):
    return float((((y - predict(model, theta)) / sigma) ** 2).mean())


ROUNDS = [  # (full model, geodesic, map, reduced model, reduced start parameters)
    ("torpedo_cgb", "torpedo_cgb__s0", "parameter_map_cgb_28", "torpedo_cgb_28", "parameters_cgb_28"),
    ("torpedo_cgb_28", "torpedo_cgb_28__s0", "parameter_map_cgb_27", "torpedo_cgb_27", "parameters_cgb_27"),
]

print(f"{y.size} observations, {len(sc.records)} records")
full0 = load("torpedo_cgb")
print(f"torpedo_cgb at parameters_cgb (nominal): chi2/N = {chi2_per_obs(full0, load('parameters_cgb').parameters.values):.4f}")
for full_name, geo, map_name, red_name, red_params in ROUNDS:
    full, red, pmap = load(full_name), load(red_name), load(map_name)
    z = np.load(RESULTS / f"{geo}.npz")
    names = [str(s) for s in z["parameter_names"]]
    end = z["theta"][-1]
    dropped = [n for n in names if n not in red.parameter_names]
    mapped = np.asarray(pmap.parameter_map(types.SimpleNamespace(values=end)))
    stored = np.asarray(load(red_params).parameters.values)
    diff = np.linalg.norm((predict(full, end) - predict(red, stored)) / sigma)
    print(f"\n{full_name} -> {red_name}: dropped {dropped}, geodesic stopped: {z['stopped_reason']}, "
          f"tau = {z['tau'][-1]:.3f}")
    print(f"  map(endpoint) == {red_params}: {np.allclose(mapped, stored, rtol=0, atol=1e-12)}")
    print(f"  dropped parameter at endpoint: " +
          ", ".join(f"{n} = {np.exp(end[names.index(n)]):.2e} (start {np.exp(z['theta'][0][names.index(n)]):.3g})"
                    for n in dropped))
    print(f"  |f_full(endpoint) - f_reduced(start)| / sigma = {diff:.4f}")
    print(f"  chi2/N at {red_params}: {chi2_per_obs(red, stored):.4f}")

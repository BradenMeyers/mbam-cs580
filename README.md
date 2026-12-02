# MBAM model reduction of a 6-DOF torpedo AUV

This repository reduces a 29-parameter physics model of a torpedo-shaped autonomous underwater vehicle (AUV)
with the **Manifold Boundary Approximation Method (MBAM)**, using the
[relevon](https://relevon.cross-stream.ai) tool. The goal is a model whose parameters can all be identified
from what the vehicle actually measures, so it can later serve as a dead-reckoning (odometry) model with an
honest covariance.

MBAM finds the parameter combinations the data barely constrain (the *sloppy* directions of the Fisher
information matrix, FIM). It follows a geodesic on the model manifold along such a direction until it reaches a
boundary, which is a limit such as a parameter going to 0. It then replaces the model with that simpler limit.
Two rounds are reported here:

| Model | Params | Change | Geodesic boundary | Cost τ (σ units) | Compensated by |
|---|---|---|---|---|---|
| `torpedo_cgb` | 29 | full model | — | — | — |
| `torpedo_cgb_28` | 28 | surge added mass removed | **Xud → 0** | 0.94 | Xu, CD1, CD2, T1, T2n all scaled by m/(m+Xud) (−2.7 %) |
| `torpedo_cgb_27` | 27 | linear heave damping removed | **Zw → 0** | 2.72 | hull lift CL_alpha +4.6 %, quadratic drag CD2 +6.6 % |

![Reduction geodesics](figures/fig1_geodesics.png)

*Fig. 1: The first two MBAM rounds. (a) FIM eigenvalues at the start of each round, with the followed (sloppiest)
direction highlighted. (b) τ, the distance travelled in data space in units of the sensor noise σ. It plateaus
at the boundary while the dropped parameter keeps running to 0. (c) How the other parameters shift to compensate.
This figure was made on `torpedo_cg`, the same model with the CB pinned at the hull reference point
(26 → 25 → 24 parameters). The `torpedo_cgb` chain reaches the same two limits with the same compensation, and its
τ is 0.94 and 2.72 (vs. 0.94 and 2.76 here).*

---

## Contents

```
models/                         relevon model files (upload these)
  torpedo_cgb.py                  full model, 29 parameters (CG and CB position both free)
  torpedo_cgb_28.py               round 1 reduced model: Xud removed
  torpedo_cgb_27.py               round 2 reduced model: Xud and Zw removed
parameters/                     relevon parameter sets and parameter maps
  parameters_cgb.py               nominal parameters of the full model (start of round 1)
  parameter_map_cgb_28.py         torpedo_cgb    -> torpedo_cgb_28  (drop index 0, Xud)
  parameters_cgb_28.py            round 1 geodesic endpoint mapped = start of round 2
  parameter_map_cgb_27.py         torpedo_cgb_28 -> torpedo_cgb_27  (drop index 7, Zw)
  parameters_cgb_27.py            round 2 geodesic endpoint mapped = start of the 27-parameter model
data/
  statistical_configuration.py    13 maneuvers (inputs, initial states), output layout, sensor sigma
  torpedo_cg_data.npy / .json     synthetic dataset (25,443 noisy observations) in relevon's upload format
  maneuvers.npz / .json           raw simulator output (true states, inputs, noisy outputs) for all 16 maneuvers
scripts/
  geodesic.py                     local MBAM geodesic (FIM, sloppy direction, boundary detection)
  check_reduction.py              verifies both parameter maps and reduced models against the geodesics
  summarize_geodesics.py          one-paragraph summary of saved geodesic runs
  _paths.py                       folder layout shared by the scripts
noise_study/                    sensor-noise study (see below)
  torpedo_cg_25.py, parameters_25.py, run_noise_study.sh
results/                        geodesic outputs (.npz) behind every number in this README
figures/                        Fig. 0, 1, 4 (PNG + PDF) and the scripts that make them (make_all.sh, style.py)
```

The **official submission** is the reduction chain: the three models, the two parameter maps, the parameter
sets, and the statistical configuration. Practice work (relevon tutorial examples, earlier subsystem models,
experiment-design and CG/CB studies, data-generation scripts) is kept on the
[`practice`](../../tree/practice) branch and is not part of the submission.

---

## The model (`models/torpedo_cgb.py`)

A 6-DOF rigid body in Fossen's form, written in JAX so relevon can differentiate it:

```
M ν̇ + C(ν) ν + D ν = τ_liftdrag + τ_crossflow + τ_fins + τ_prop − g(η)
```

- **State (15):** body velocities `u v w p q r`, Euler angles `φ θ ψ`, depth `z`, four fin angles, propeller rpm `n`.
- **Inputs:** propeller rpm command and four fin commands, zero-order hold.
- **Outputs (11 per time step):** `u v w` (DVL), `p q r` (gyro), `φ θ ψ` (AHRS), `z` (depth), `n` (rpm).
  Fin angles are **not** measured, which is why fin dynamics are part of the model.
- **Integration:** fixed-step RK4 inside `jax.lax.scan` on the 25 Hz input grid. Outputs are time-major and
  flattened per record.

| Group | Parameters | Meaning |
|---|---|---|
| Added mass / inertia | Xud Yvd Zwd, Ixx Iyy Izz | surge/sway/heave added mass; inertia about the CG (rigid + added) |
| Linear damping | Xu Yv Zw Kp Mq Nr | one per axis |
| Hull lift/drag | CD1 CD2 CL_alpha | drag (CD1 + CD2 α²) U², lift CL_alpha α U² in the x-z plane (Fossen's form, ρ and areas lumped) |
| Crossflow | Ccf | strip-theory crossflow drag per unit length |
| CG and CB | xg yg zg, xb yb zb | positions (m) relative to the hull reference point. Restoring forces use r_g − r_b, and r_g also enters M_RB |
| Fins | Kf, Tf | lumped fin lift coefficient; fin servo time constant |
| Propeller | T1 T2n, K1 K2n, Tn | thrust T1 n\|n\| − T2n U\|n\|; roll torque K1 n\|n\| − K2n U\|n\|; rpm time constant |

The six positions use relevon's `"identity"` transform, since they can have either sign. All other parameters
are positive and use `"log"`. The rigid-body mass is **fixed** at 31.03 kg. Only accelerations are observed,
so if every mass and force coefficient were free, scaling them all together would leave the motion unchanged
(an exact zero FIM eigenvalue). Fixing the mass sets the scale. The docstring at the top of each model file
gives the full equations and every convention.

## Data (`data/`)

Synthetic data from the open-source PythonVehicleSimulator torpedo (known truth). 13 training maneuvers (30–40 s
each, 0.8–2.55 m/s), sampled at 5 Hz: 2 surge runs, 3 turns, 2 dives, 1 combined, 3 small-rpm-step runs,
2 coast-downs. Sensor noise σ: DVL 0.01 m/s, gyro 0.002 rad/s, attitude 0.005 rad, depth 0.02 m, rpm 10.
The statistical configuration passes these as a per-observation `sigma`, so the FIM and τ are in noise units.

![Maneuvers](figures/fig0_maneuvers.png)

*Fig. 0: Four of the 13 training maneuvers. (a) Top view and (b) side view of the true paths, all starting at
10 m depth heading north. (c–e) The input commands: propeller rpm, rudder and stern plane. The coast-down
(propeller off for 25 s) separates thrust from drag. Turns and dives excite the sway/yaw and heave/pitch
dynamics.*

The generator scripts (`make_data.py`, `export_data.py`) are on the `practice` branch. They need a local copy
of PythonVehicleSimulator.

## Results

### Round 1: Xud → 0 (29 → 28)

The FIM at the nominal parameters has one eigenvalue below 1: **λ = 0.84, almost entirely Xud** (surge added
mass, 0.84 kg against a 31 kg rigid mass). The next ones are Zw (5.1), CD2 (34) and Yv (99), and the spectrum
spans 0.84 to 3 × 10¹³. The geodesic along that direction reaches a boundary at arc length t = 7 with τ = 0.94.
Xud falls to 8 × 10⁻⁴ kg. The other surge parameters all drop by the same 2.7 % (= m/(m+Xud)), so that
(m + Xud)·u̇ is unchanged. The CG/CB positions move by less than 0.05 mm: MBAM never reaches them, because they
are not sloppy.

### Round 2: Zw → 0 (28 → 27)

On `torpedo_cgb_28` the sloppiest direction is **Zw alone (λ = 5.1)**. The geodesic reaches a boundary at
t = 7.5 with τ = 2.72. Hull lift CL_alpha·α·U² ≈ CL_alpha·u·w takes over the role of linear heave damping
Zw·w (CL_alpha +4.6 %, CD2 +6.6 %).

τ² is the increase in χ², so this step costs Δχ² ≈ 7.4 over 25,443 observations. That is detectable, unlike
round 1 (Δχ² ≈ 0.9). In the simulator Zw is a real non-zero constant, so this reduction trades a small, visible
misfit for one fewer parameter.

### The 27-parameter model

The FIM of `torpedo_cgb_27` at its start point has smallest eigenvalue 38 (CD2), followed by 104 (Yv). Every
eigenvalue is now well above 1, the usual stopping rule, so the reduction stops here.

### Verification

`scripts/check_reduction.py` re-derives the chain from the saved geodesics:

```
torpedo_cgb -> torpedo_cgb_28: dropped ['Xud'], geodesic stopped: boundary, tau = 0.939
  map(endpoint) == parameters_cgb_28: True
  |f_full(endpoint) - f_reduced(start)| / sigma = 0.0162
torpedo_cgb_28 -> torpedo_cgb_27: dropped ['Zw'], geodesic stopped: boundary, tau = 2.718
  map(endpoint) == parameters_cgb_27: True
  |f_full(endpoint) - f_reduced(start)| / sigma = 0.0036
```

Each reduced model reproduces the full model at the geodesic endpoint to within a few hundredths of one σ (over
all 25,443 outputs combined), so the parameter maps are correct.

χ²/N against the dataset is 6.19 at all three start points. The geodesics start from the simulator's
**nominal** parameters, not from a fit to this dataset. MBAM's geometry (FIM, geodesic, τ) uses only the
model, the maneuvers and σ, not the observed values, so the reduction holds either way. Use relevon's Fit Data
on `torpedo_cgb_27` with the dataset to get final fitted parameters.

## Sensor-noise study (`noise_study/`)

Question: which sensor carries the information that makes Zw → 0 costly? The round-2 geodesic was rerun with
one sensor group's σ inflated at a time. This study was run on `torpedo_cg_25`, the same model as
`torpedo_cgb_28` with the CB fixed at the hull reference point (25 parameters). Its round-2 geodesic is almost
identical (Zw → 0, τ = 2.76 vs 2.72).

![Noise study](figures/fig4_sensor_noise.png)

*Fig. 4: (a) FIM eigenvalue of the Zw direction and (b) τ at the Zw → 0 boundary when one sensor group's σ is
inflated. Dashed line: τ = 1. Gray: control, where every σ is ×3.*

| Scenario | σ change | start λ (Zw) | τ | Compensation |
|---|---|---|---|---|
| nominal | — | 5.3 | 2.76 | CD2 +0.071, CL_alpha +0.046 (log) |
| all sensors ×3 | every channel ×3 | 0.59 | 0.92 | identical path (τ exactly /3) |
| depth ×5 | z | 0.95 | 1.05 | same |
| DVL ×5 | u v w | 3.9 | 2.40 | CD2 +0.091, CD1 +0.012 |
| gyro + AHRS ×5 | p q r φ θ ψ | 5.1 | 2.71 | adds Yv +0.028 |

- In every scenario the geodesic goes to the same boundary (Zw → 0).
- Scaling all σ together only rescales τ and the eigenvalues; the path is unchanged. Only the *relative*
  weighting of channels changes the geometry.
- **The depth sensor carries most of the information about Zw.** With a 5× noisier depth sensor the cost of
  dropping Zw falls from Δχ² ≈ 7.6 to ≈ 1.1, which makes the reduction acceptable.

Reproduce (about 4 min per run on a laptop CPU, overwrites the committed results):

```bash
bash noise_study/run_noise_study.sh
```

## How to run

### On relevon (web UI)

Upload by file. relevon names each model from its filename, and `model_id` in each parameter file must match.

1. Upload `models/torpedo_cgb.py`, `parameters/parameters_cgb.py`, `data/statistical_configuration.py` and the
   dataset (`data/torpedo_cg_data.npy` + `.json`). Run **Validate/Predict**, then **FIM Analysis**.
2. Run **Geodesic** on direction 0, or take the local result in `results/torpedo_cgb__s0.npz`. Upload
   `models/torpedo_cgb_28.py` and `parameters/parameter_map_cgb_28.py`, and apply the map to the geodesic
   endpoint (equivalently, upload `parameters/parameters_cgb_28.py`).
3. Repeat with `torpedo_cgb_28` → `parameter_map_cgb_27.py` → `torpedo_cgb_27`.

The site's geodesic job timed out on this model (each step needs Jacobians over 25k outputs), so the geodesics
were computed locally with `scripts/geodesic.py`. It implements the same geodesic equation.

### Locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python scripts/geodesic.py --fim-only 3                                          # FIM spectrum of torpedo_cgb
python scripts/geodesic.py                                                       # round 1 (~4 min)
python scripts/geodesic.py --model torpedo_cgb_28 --params parameters_cgb_28     # round 2 (~4 min)
python scripts/check_reduction.py                                                # verify the chain
python scripts/summarize_geodesics.py "results/torpedo_cgb*__s0.npz"
bash figures/make_all.sh                                                         # Fig. 0, 1, 4
```

The upload files import `relevon` only for the `Parameters` class and the `parameter_reduction` decorator. The
scripts substitute small stand-ins, so relevon does not need to be installed locally.

### How the local geodesic works (`scripts/geodesic.py`)

With whitened residuals r(θ) = f(θ)/σ and Jacobian J, the FIM is JᵀJ. The geodesic is written with unit
Euclidean speed in parameter space, as relevon stores it:

```
θ' = u,   u' = a − u (u·a),   a = −(JᵀJ)⁻¹ Jᵀ A_uu,   τ' = |J u|
```

A_uu is the second directional derivative of r along u. It is computed with nested `jax.jvp`. The run starts at
an FIM eigenvector (0 = sloppiest), integrates with RK45 in chunks (saving after each), and stops at a boundary
when the data-space speed |J u| falls below 10⁻³ of its starting value.

## Limitations

- Synthetic data with the true initial state for each maneuver. Real data will need noisy initial states,
  ocean-current terms and fin-servo bias.
- The noise model is white per-channel Gaussian noise.
- Model-structure error is not covered by parameter covariance. The simulator's speed-dependent damping
  (Xu, Yv ∝ e^{−3U}) is not in this model's structure.
- Round 2 (Zw → 0) costs a detectable Δχ² ≈ 7.4 at the nominal sensor noise. Whether to accept it depends on
  how noisy the real depth sensor is (see the noise study).

# Torpedo 6DOF + MBAM

Goal: a torpedo model whose parameters can be fitted from what the vehicle measures
(DVL u,v,w · gyro p,q,r · AHRS φ,θ,ψ · depth z · prop RPM; **fin angles not measured**)
with a well-conditioned covariance for odometry. Synthetic data from the unchanged
PythonVehicleSimulator torpedo first (known truth).

## Files

| Path | What |
|---|---|
| `common/torpedo_model.py` | Port of `torpedo.py` with 20 free coefficients (`PARAM_NAMES`, `TRUE_PARAMS`). Backend agnostic (`xp` = numpy or jax.numpy). |
| `common/records.py` | Load records; fixed-step RK4 simulation (fin commands zero-order hold). |
| `common/subsystems.py` | Input-driven subsystems (surge / steering / diving / roll / full). |
| `common/check_port.py` | Port check vs. the simulator. |
| `sim/make_data.py` | Synthetic maneuvers → `sim/data/maneuvers.{npz,json}`. |
| `analysis/fim_offline.py` | Finite-difference FIM per subsystem and full → `analysis/results/`. |

| `relevon/build.py` | Generates self-contained upload files per model → `relevon/<model>/`. |
| `relevon/verify.py` | Checks generated files: jax == numpy, layout, χ² at truth, autodiff FIM == FD FIM. |
| `relevon/fit_local.py` | Local preview of Fit Data (scipy trf + jax Jacobian) from `parameters_guess`. |

Run from `MBAM/`. Offline numpy scripts work with system `python3`. Anything jax uses
`.venv/bin/python` (jax 0.12.1 CPU, numpy 2.5, scipy 1.18).

## Status

1. **Port verified.** Replaying the simulator's own inputs through the ported Euler step
   matches to 1e-13. ODE form (RK4, dt 0.02, logged 50 Hz inputs) matches the 5 Hz truth
   within 0.2σ on every channel of every record.
   - Fin commands must be zero-order hold, not linear interpolation (linear smeared steps: 2σ error).
     The simulator now holds commands at the 50 Hz controller rate, like a real autopilot.
2. **Synthetic data:** 9 records (2 surge, 3 steering, 2 diving, 1 combo, 1 holdout), each
   30–40 s after an 80 s pre-roll to steady cruise; 0.8–2.55 m/s. Noise σ: DVL 0.01 m/s,
   gyro 0.002 rad/s, attitude 0.005 rad, depth 0.02 m. `x0` is the true state.
3. **Offline FIM done** (log params, those σ, at the truth). Summary in
   `analysis/results/fim_summary.txt`.

## Findings: subsystems vs. full model

**Sloppy directions (eigenvalue < ~2) are the same either way:**

| Direction | Subsystem λ | Full λ | Why | Reduction |
|---|---|---|---|---|
| `Yv` (linear sway damping) | 0.018 | 0.023 | Model fades it by exp(−3U); ≈0.01 or less at the speeds flown | Yv → 0 |
| `Xud` (surge added mass) | 3e-5 (2 rec), 0.48 (8 rec) | 0.76 | 0.84 kg vs. 31 kg rigid mass | Xud → 0 (or fix) |
| `Zw` (linear heave damping) | 1.3 | 1.9 | Heave dominated by body lift `CLa`·α | Borderline; Zw → 0 likely after a real-σ check |

So MBAM on subsystems finds the same reductions MBAM on the full model would.

**Parameter uncertainty (Cramér–Rao std of log θ), same 8 records for both:** surge,
steering and diving subsystems are within ~25% of the full model (e.g. CD0 0.037 vs 0.029,
CLdr 0.0068 vs 0.0063). The one exception is `Zwd`: 0.031 vs 0.013, improved by coupling.
The large gaps seen with each subsystem's *own* records (CD0 4.5 vs 0.03) came from
**data, not coupling**. Two surge records don't excite enough. Records matter more than
full vs. subsystem.

**Roll does not work as a subsystem.**
- Kpd std 281 alone vs. 0.10 in the full model. Roll is barely excited (quasi-static
  prop torque vs. restoring), and the information about it comes through the sway–roll
  coupling (M_RB[1,3] = −m·z_g).
- Even at the true parameters, the input-driven roll model is off by up to **7σ**, because
  noise in the measured v, r fed in as inputs is amplified by the tiny roll inertia.
- Steering and diving show the same errors-in-variables bias, smaller: up to ~1σ at the truth.
- **Handle roll only inside the coupled model** (or fix Kpd, kq).

**Covariance: stacking subsystem blocks is wrong.**
- The full-model covariance has 0.94–0.96 correlations between roll `kq`/`Kpd` and the
  diving set (`zg`, `Mq`, `Mqd`, `CLds`), tied together by the shared `zg`.
- The pitch parameters scale together with `zg`; only the fixed Iy pins the scale.
- A block-diagonal stack of subsystem covariances drops all of that.
- The covariance handed to odometry must come from a **joint fit + FIM of the coupled
  (reduced) model**.

**Practical consequences for relevon:**
- **Fix `Xud` by hand before uploading.** A condition number ~4e10 in the surge subsystem
  is in example3's RL_BADCOND territory. Alternatively, Declare Limit Xud → 0.
- MBAM rounds: steering (Yv → 0), maybe diving (Zw → 0). Then assemble the reduced
  coupled model (with roll inside it) and run the joint fit/FIM.

## Relevon upload files (`relevon/<model>/`)

| Model | Params | Records | Outputs | Smallest FIM λ | MBAM needed? |
|---|---|---|---|---|---|
| `torpedo_surge` (Xud fixed) | 3 | 2 | 402 | 16.6 | No, fit only |
| `torpedo_steering` | 6 | 3 | 1359 | 0.018 (Yv) | 1 round: Yv → 0 |
| `torpedo_diving` | 7 | 2 | 1208 | 1.3 (Zw) | Borderline |
| `torpedo_full` | 20 | 8 | 13080 | 0.023 (Yv), 0.76 (Xud) | 2 rounds |

Per folder: `<model>.py` (upload; the site names the model from the filename), `parameters_true.py`,
`parameters_guess.py` (true ±0.25 in log), `statistical_configuration.py`, `<model>_data.npy` + `.json`.
- `predict_record` is a plain function: fixed-step RK4 via `jax.lax.scan` at the 50 Hz input rate,
  identical to the validated numpy integrator. JaxIVPStructure is not used, so output order is under
  our control: **time-major per record** `[ch0..chK at t0, ch0..chK at t1, ...]`.
- `sigma` is passed as a flat per-observation list in `kwargs` (template syntax; unverified on the site).
  Validate/Predict will say if it wants another form.
- Records hold the input arrays as literals (stat-config 0.1–0.9 MB). If the upload is too large,
  downsample `y_meas_all`, or keep only the driven channels.
- Rebuild after any model change: `.venv/bin/python torpedo/relevon/build.py`.

**Verified locally** (`verify.py`): predictions == numpy (1e-9, input rounding); layouts match;
χ²/N at truth 0.99–1.08; autodiff FIM eigenvalues == finite-difference ones (1e-7).
Jacobian time: 2–3 s per subsystem, 10 s for the full model.

**Local fits from the guess** (`fit_local.py`):
- surge: all within 1σ of the truth.
- steering: the optimizer drives **Yv to exactly 0 on its own** (the MBAM boundary). Others within
  2.5σ (Nrd −2.5σ, Cd2D −1.7σ: errors-in-variables bias).
- diving: Mqd, Mq, CLds, zg all **+4.4σ together**, along the pitch-scale sloppy direction (λ 62).
  With noise-free driven inputs this drops to +2.1σ, so about half is errors-in-variables. The rest is
  one ~2σ draw along that single direction.
- full coupled model: every well-determined parameter within 1.7σ; no driven-input bias.
  Only the sloppy Yv and Xud wander.

**Conclusion:** use subsystems to *find* reductions (cheap, same sloppy directions). Use the coupled
model for the *final* parameters and covariance: driven inputs bias subsystem fits along sloppy
directions, and stacked subsystem covariances miss the 0.95 cross-correlations.

## Next

1. On the site: upload `torpedo_steering`, Validate/Predict (confirms the sigma form and the record
   format), FIM at `parameters_true`, then Geodesic or Detect limit → expect Yv → 0
   (map: drop Yv's index 2).
2. Diving: check whether Zw → 0 is worth a round (λ 1.3 is right at the rule-of-thumb line).
3. Build `torpedo_reduced` (full model without Yv, Xud fixed, maybe without Zw): add a
   `drop`/fixed entry in `build.py` `TARGETS`. Then joint fit + FIM → covariance for odometry.
4. Then: noisy `x0` (not true), perturbed fixed parameters, holdout validation, and the
   real-data items (ocean current nuisance parameters, fin servo bias, actual sensor σ).

# CLAUDE.md

Notes on how **relevon** (an MBAM tool) works, for working in this directory. This is a living document: it records what has been confirmed by the tutorial, the example files, or actual job output. Things not yet confirmed are listed under "Open questions".

## What this directory is

Learning workspace for relevon, a tool that implements the Manifold Boundary Approximation Method (MBAM): reduce a model by finding parameter combinations the data barely constrains (sloppy directions), following a geodesic to the edge of the model manifold, and replacing the model with a simpler limit.

| Path | Contents |
|---|---|
| `relevon-tutorial.html` | Interactive web-UI walkthrough (screenshots + steps); content is in embedded JS/JSON |
| `template/` | Blank skeleton of every file relevon wants |
| `example1/model.py` | 6-compartment mamillary ODE model (uses `JaxIVPStructure`, log-parameters) |
| `example2/` | Simple closed-form model, filled in and uploaded; working end to end through Validate/Predict |

## The file set (a "trio" plus optional dataset)

Relevon separates *what the model is* from *what was measured*. Each is its own Python file, uploaded to the site.

- **`model.py`** — the model. Required: `predict_record(params, record)` (callable), and `parameter_names` (or `n_params`). Optional: `kwargs` (e.g. `dict(autodiff="jax")`), `parameter_transforms` (e.g. `["log"] * n_params`). Must enable x64: `config.update("jax_enable_x64", True)`.
- **`parameters.py`** — `Parameters(values=np.array([...]), model_id="<model name>", metadata={...})`. Values are in the same order as `parameter_names`. If transforms are `"log"`, values are stored as logs.
- **`statistical_configuration.py`** — the experiments and noise model:
  - `records`: list of dicts, one per experiment/condition. Each dict is passed as `record` to `predict_record`.
  - `kwargs["prediction_layout"]`: list of ints, number of outputs `predict_record` returns for each record.
  - `parameter_transforms` may mix entries: `"identity"` is accepted by the site (confirmed on torpedo_cg: `"identity"` for xg, yg and `"log"` for the rest).
  - Optional covariance (identity assumed if absent): `weights`, `sigma`, `apply_W`, `whiten`, `whiten_t`, `studentize`. Optional `loglik_norm`.
  - Optional plot hooks: `plot_record(record)`, `plot_predictions(values, records, observed=None)`.
- **`dataset.py`** (optional until fitting) — `Dataset(values=[np.array, ...], statistical_configuration="nominal", metadata={...})`. One entry per record, aligned with `records`.
- **`parameter_map.py`** (only for reductions) — decorated with `@parameter_reduction(source_model=..., target_model=...)`; returns the target model's parameter values from `params.values`.

## Rules that bit us

- **`model_id` in `parameters.py` must equal the model's name on the site.** Mismatch produces "Could not determine which models "parameters" connects — showing all parameter sets." (a notice, not an error). The model on the site is named `model` (**uploading a model takes its name from the filename**, `model.py` → `model`; only *Duplicate model* asks you to type a name), so example2 uses `model_id="model"`.
- **JAX arrays are immutable.** `x[i] = ...` fails inside `predict_record`. Use `.at[i].set(...)` or `jax.lax.scan` for iterative models.
- **`prediction_layout` must match each record's output length.** Example2: `t` has 20 and 15 points, so `[20, 15]`.
- `predict_record` must return something comparable to the observed data for that record (scalar or array).

## Two ways to write `predict_record`

1. **Plain function** (example2): `predict_record(params, record)` computing the output directly from `params` and `record`.
2. **ODE model** (example1): build `predict_record = JaxIVPStructure(ic_record, rhs_record, obs_record, solver=..., jit=True)`.
   - `ic_record(theta, record)` → initial state
   - `rhs_record(t, x, theta, record)` → dx/dt
   - `obs_record(t, x, theta, record)` → observable
   - Solvers: `"scikits"` (good default), `"scipy"`, `"scipy-auto"`, `"scipy-stiff"`, or custom via `make_ivp_solver("scipy", method="BDF", rtol=..., atol=...)`.

## Workflow in the web UI (from the tutorial)

One reduction cycle:

1. **Select the model** node in the Hasse diagram (panel shows its actions and artifacts).
2. **FIM Analysis** — submit with a parameter set and statistical configuration. Outputs an eigenvalue ladder and eigenvector heat map. Rightmost column = smallest eigenvalue = sloppiest direction. Rule of thumb: keep reducing until every eigenvalue is above 1.
3. **Geodesic** — starts at the latest parameter file, heads along the sloppiest eigenvector (direction 0). Can take 10+ minutes. Check the status line; "Reached a manifold boundary" means done. If τ vs t hasn't plateaued, **Resume geodesic**. At a boundary most parameter velocities settle to 0 and a small group settles to a constant.
4. **Extract point** (step −1 = last step). Saves `<name>_extracted` in Parameters.
5. **Add Model** → duplicate the full model, rewrite its math for the limit, update `parameter_names`, `n_params`, `parameter_transforms`. (Tutorial example: k1, k2 → ∞ with fixed ratio becomes r1 = k1/k2.)
6. **Add Parameter Map** (From = full, To = reduced). Write the mapping. In log space a ratio becomes a difference (`k1 - k2`); a parameter going to zero is simply omitted. **Apply** to the extracted point; output is `<model>__initial`. The Hasse diagram then draws a reduction edge.
7. **Fit Data** on the reduced model using `__initial` and a dataset (tutorial uses `<full model>__synthetic`).
8. Repeat from step 1 with the reduced model.

**Validate/Predict** (run on the model, parameters and stat-config trio) is the first thing to try when anything fails; it reports mismatched attributes.

## Web UI reference (confirmed by inspecting the live site)

Site: `https://relevon.cross-stream.ai`. Docs at `/docs` are a JS SPA behind login (not readable without a session; the user can read them). Layout: Hasse diagram on the left (reduction vs. reparameterization edges, zoom controls, **Rebuild**), right panel with **Actions**, **Artifacts** (PARAMETERS, OUTPUTS) and **Activity**.

Actions on a selected model: Validate/Predict, Fit Data, FIM Analysis, Geodesic, Plot Predictions, Compare to Data, Declare Limit. (Dialogs inspected for all except Plot Predictions and Validate/Predict.)

**FIM Analysis** (dialog titled "FIM Spectrum"): Parameter set, Statistical configuration, Save as. **No dataset is involved.** "Save as" is pre-filled with the parameter set's own name, and keeping it shows "Saving will replace the existing parameters result". Output appears as an artifact under that name.

**Geodesic**: FIM spectrum (dropdown, the artifact from the FIM run), Statistical configuration, Sloppiest direction (0 = sloppiest, default 0), Reverse (off), Algorithmic parameters: Number of steps 1000, atol 1e-4, rtol 1e-3. Save as defaults to `<parameters>__s0`.

**Fit Data** (dialog titled "Fit Parameters"): Parameter set, Data set (required, no default; Submit greyed until chosen), Algorithm Levenberg-Marquardt, Method `trf`, "Bound the search near the initial guess" on, Radius ±0.4 per parameter, ftol/xtol/gtol 1e-8, Save as (empty, required).

**Declare Limit**: records a limit *you* decide on rather than one the geodesic detected; "produces the same record a detection does, so everything after it treats the two alike." Fields: Model, Taken from (a parameter set), Direction (one whole-number component per parameter, in the model's own parameterization; "combine two for a ratio", unspecified stay 0), Note (why you believe it, kept with the job), Save as (default `<parameters>__declared`). So it is the manual alternative to Extract point: e.g. in log space a direction of +1 on k1 and +1 on k2 declares the ratio limit (both -> infinity, k1/k2 fixed). (Corrected: an earlier version said +1/-1, which is a fixed *product* k1*k2 instead.)

**Compare to Data**: whitened residuals r_w = sqrt(W)(y - f(theta)) of a parameter set against a data set, as an index plot and histogram. Nothing is fitted. Fields: Parameter set, Data set (required), Index plot style (default "Bars, coloured by sign"), Save as (figure name).

**Job record** shows: producing step (e.g. `fim_spectrum`), model, stat-config, parameter set, N eigenvalues, wall time, step statuses.

**Detect limit** (button inside the FIM Spectrum viewer: click a FIM output artifact, then "Detect limit..."). Seen in the live workspace `test2-space` (reduction chain example1 -> example1_10 -> example1_9 -> example1_8). Dialog text read, nothing submitted, and the resulting LIM artifact not yet opened, so the integer-exponent examples below are inferred, not observed.
- Purpose: produces a **limit record** (artifact tagged `LIM`, default name `<parameters>__limit`, e.g. `example1_8__initial__limit`) saying which direction in parameter space the model runs off to. Same record type that Extract point / Declare Limit produce, so the parameter-map step downstream treats them alike. A FIM-based, cheap guess; no path is followed (the geodesic is the actual check).
- Fields: Evidence (the FIM spectrum), Strategy, Orientation (collapsed "Orientation" section), Note, Save as. A yellow warning appears if the name exists ("This run will replace it").
- **Strategy "Name the limit" (`lattice`, default):** "which parameters the limit moves, and how far, as integer exponents in the model's own coordinates". Rounds the sloppy direction to a clean integer pattern, e.g. k10 only = `-1` on k10 (k10 -> 0 in log space); a ratio limit (k3, k4 -> infinity, k3/k4 fixed, seen in the example1_8 geodesic) would be `+1, +1` in log space, matching the geodesic's two velocities at +0.7 (the integer direction is the sign-pattern of the velocity). Direction `+1, -1` would be a fixed product instead. The integers are what make it writable as a reduced model and parameter map.
- **Strategy "Check for a boundary" (`geometric`):** on a bare spectrum it only weighs the spectral gap (cluster of tiny eigenvalues separated from the rest). Its real use is on a geodesic that stopped at a boundary.
- **Orientation:** an eigenvector has no sign, so something must choose which way the limit runs (toward 0 or infinity). Default `parameters`: the ray the parameter point already leans toward; reads the point, runs nothing. Other dropdown options not yet inspected.
- example1_8's FIM spectrum is a smooth ladder, about 10 down to about 0.05, no gap, so lattice is just rounding the sloppiest eigenvector.
- **Observed result (round 3, lattice run on the geodesic `example1_8__initial__s0`, saved as `example1_8__initial__s0__limit`, 3.5 s):** "Limit named", confidence 1.00. Direction = primitive integer vector `(0,0,1,1,0,0,0,0)` over (k1,k2,k3,k4,k5,k7,k9,C_0), i.e. **k3 +1, k4 +1**: both log-params run to +inf together, k3/k4 stays fixed (a ratio limit; read as exponents, the product k3^1 k4^1 goes to a boundary). The final geodesic velocity (0.70, 0.70) snapped to (1,1). The reduced model should keep r = k3/k4, map in log space = `theta3 - theta4`.
  - Measurements: decision gap 7.20e+6 (threshold 1.434), lattice alignment 1 (> 0.813), support 2 (nonzero components), linf norm 1 (largest |component|).
  - Alignment alone means nothing (a random direction clears 0.95); the decision gap is the discriminating number: how many times better the winner is than the best answer built from entirely *disjoint* parameters, vs. what a random direction reaches. Confidence = how far that gap exceeds the random-direction level, **not** the probability the answer is right; a limit with no disjoint rival scores 1. The site marks confidence PROVISIONAL.
  - Components are in the model's own coordinates (+inf or -inf per coordinate); with log params, -inf means the parameter goes to zero, but the strategy is not told the coordinates are logs, so it does not assume it.
  - Lattice only *names* a limit; it does not certify a boundary. Certification = run a geodesic along the direction and use the `geometric` strategy. Assumes few parameters participate.
  - The limit viewer has buttons **Approach...**, **Reverse...**, **Apply limit...** (not yet inspected). Earlier mistake corrected: ratio = `+1,+1` (not `+1,-1`).

## Reading Validate/Predict output

Example2 result: 0 errors, 3 warnings, 1 note, saved predictions as `pred_parameters`.

- `warn parameter_transforms: not found` — all parameters treated as unconstrained; may affect geodesic boundary detection. For positive-only parameters, add `parameter_transforms = ["log"] * n_params` and store/exponentiate logs (as example1 does).
- `warn no covariance structure` — identity assumed, so fit and FIM weight all residuals equally. Add `sigma` or `weights` to the stat-config kwargs for real data.
- `warn prediction counts vary across records` — informational when `prediction_layout` already accounts for it (the following `ok` line confirms the match).
- `note loglik_norm not specified` — no additive constant in the log-likelihood; harmless unless comparing absolute likelihoods.
- `ok plot hooks: none` — x axis is inferred from records.

## Current state

- `example2` is a closed-form model, `theta0*exp(theta1*t) - sin(theta2*t)`, starting at `[1.0, -0.5, 2.0]`, two records (20 points on [0, 5], 15 points on [0, 10]). Validate/Predict passes. No dataset yet.
- **FIM Analysis done** (3 eigenvalues, 1.78 s):

| | v1 (λ=342.11) | v2 (λ=13.10) | v3 (λ=2.648) |
|---|---|---|---|
| theta0 | 0.0049 | 0.5871 | -0.8095 |
| theta1 | 0.0095 | 0.8094 | 0.5871 |
| theta2 | 0.9999 | -0.0105 | -0.0016 |

  - v1 (stiffest) is essentially theta2. v3 (sloppiest) is an anti-correlated theta0/theta1 mix. Ratios: λ1/λ2 ≈ 26, λ2/λ3 ≈ 4.9.
  - **Implication:** by the tutorial's rule of thumb (reduce until every eigenvalue is above 1), this model is already fully constrained, so example2 is a poor MBAM reduction target. A geodesic along v3 will probably not reach a boundary. It is still fine for learning the mechanics (Geodesic dialog, reading plots). For an actual reduction demo, use a model with eigenvalues spanning many decades (like example1's compartment model).
- Geodesic has been run on example2 (result not recorded here yet). Example2 FIM files are in `example2/results/`.
- `example1/` now has `parameters.py` and `statistical_configuration.py` (see below). Upload `model.py` renamed to `example1.py`, since the site names models from the filename and `model` is taken. `model_id` in its parameters is `"example1"`.
- Unverified guesses in example1's stat-config: the record key for observation times (`"t"`) and whether `prediction_layout` counts 6*25=150 outputs. Validate/Predict will reveal both.

## What "velocity" means in the geodesic output

- The geodesic is a curve theta(t) in parameter space (log-parameters for example1). `t` is its own running time (0 to ~7.65 in round 1, ~0.02 per step), `velocity = d theta/dt`, and it is stored with **unit Euclidean length at every step** (checked: |v| = 1.0000 throughout).
- Initial velocity = the chosen eigenvector (round 1: k9 -0.44, k10 -0.90 = the sloppiest eigenvector, sign aside). Afterwards the curvature of the model manifold (FIM changing with theta) bends it: v_k10 goes -0.92 (step 10) -> -0.99 (step 100) -> -1.000 (step 300).
- `tau` is different: distance travelled **in data space** (prediction space). d tau/dt collapses from 0.073 to 0.0001 by step 500, while d(log k10)/dt stays -1. The curve keeps moving at unit speed in parameter space and essentially stops in data space: that is exactly the boundary.
- Boundary signature: all velocity components -> 0 except the parameters that are running off (here a single one, k10 at -1). Two parameters running together at about +-0.7 (1/sqrt(2)) would indicate a ratio limit (as in the tutorial's k1/k2).

## Example 1 results (all parameters in log space; example1 uploaded as `example1.py`)

Downloaded artifacts live in `example1/results/` and `example2/results/`:
- `<name>.json` = metadata/provenance (model_id, stat-config, relevon 0.4.0 / pyrelevon 0.3.6 / core 0.2.2, hash of each source file). `<name>.npz` = the arrays.
- FIM spectrum npz: `eigenvalues (n,)`, `eigenvectors (n, n)` (columns, descending). Geodesic npz: `t`, `tau`, `theta (steps+1, n_params)`, `velocity (steps+1, n_params)` (`t` is the geodesic's own time, an affine parameter, NOT the step index and NOT data time; `theta` is in log space for example1; `velocity = d theta / dt`).

**Geodesic `parameters__s0`** (eigenvector_index 10 = sloppiest of 11, 517 steps, `stopped_reason: "boundary"`, tau 0 -> 0.1146, atol 1e-4, rtol 1e-3, boundary_tol 1e-3):
- Only **k10** moves substantially: log k10 goes -3.91 -> -11.48 (k10 ~ 1e-5, effectively 0). Final velocity is -1.000 on k10 and 0 on everything else.
- **k9** drifts down slightly (log -3.00 -> -3.61, 0.050 -> 0.027) as the path settles. Others change < 0.05 in log.
- tau plateaus by about step 300; k10 keeps falling, which is the signature of a parameter running to a limit.
- **Reading:** the boundary is **k10 -> 0** (the P5 compartment stops returning mass to the central compartment, so P5 becomes a trap). This is a "parameter goes to zero" limit, so per the tutorial the reduction simply *omits* k10.
- It is not the k1/k2 rapid-equilibrium limit the seeded parameters were meant to hint at. k1/k2 are *not* sloppy here (see FIM below), so don't expect that limit soon; k1=10, k2=5 are not fast relative to the sampled window.

**FIM spectrum at the example1 start point** (log-parameters, 11 eigenvalues): 8.89, 2.80, 0.94, 0.41, 0.27, 0.19, 0.085, 0.048, 0.019, 0.013, 0.0063 (about 3.2 decades, no cluster of ~0 values; still sloppy-looking, 9 of 11 below 1).
- Stiffest direction v1 (lam 8.9) is almost entirely `C_0` (0.99).
- v2 (lam 2.8): k1 (+0.77) vs k2 (-0.55), i.e. the k1/k2 ratio is well constrained.
- The sloppy tail pairs each peripheral compartment's rates: (k9, k10) -> v11, (k7, k8) -> v10, (k5, k6) -> v9, (k3, k4) -> v8.
- v11 (sloppiest, lam 0.0063): k10 0.90, k9 0.44. The geodesic started along this and ended with only k10 running to -inf.

## Why k10 is "sloppy" (checked numerically with scipy on the example1 model)

- k10 appears only in the P5 loss term (`-k10*P5` in P5, `+k10*P5` in C). It acts on timescale 1/k10 = 50 and only perturbs P5 appreciably: setting k10 = 0 at the same other parameters changes P5(t=100) from 0.212 to 0.455 (large), but **k9 can absorb it**.
- Refitting the k10=0 model to the full model's predictions, varying only k9: **k9 = 0.0258** (geodesic ended at 0.027), residual norm **0.113** (geodesic tau was 0.1146). Freeing all of k1..k9 does not help (0.1126). So the geodesic endpoint is the best k10=0 approximation, and k9 does the compensating.
- Nearly all of the leftover residual is in P5 (0.102 of 0.113).
- **Sloppiness is relative to the noise model.** The stat-config uses identity covariance (sigma = 1) with signals of size 0.1 to 1, so a 0.11 total mismatch over 150 values is invisible. With sigma ~ 0.05 it is ~2 sigma total (still ignorable); with sigma ~ 0.01 it would be ~11 sigma and k10 could NOT be dropped. Before trusting a reduction on real data, set a realistic `sigma` in the statistical configuration and re-run FIM.

**Next steps for the reduction**
1. Extract point (step -1) -> `parameters__s0_extracted` (or skip this and use Declare Limit with a direction of -1 on k10).
2. Add Model: duplicate `example1` as e.g. `example1_r1`; remove `k10` from `parameter_names`, `rhs_record`, the unpacking lines in all three functions, and the `P5` equation becomes `k9 * C` only. `parameter_transforms = ["log"] * n_params` already follows `n_params`.
3. Add Parameter Map example1 -> example1_r1. **Do not use the template's "drop the last parameter"** (`theta[:-1]`): the last parameter is `C_0`, not `k10`. Drop index 9 instead, e.g. `jnp.delete(theta, 9)` (or `np.concatenate([theta[:9], theta[10:]])`).
4. Apply to the extracted point -> `example1_r1__initial`, then Fit Data (needs a dataset) or just run FIM Analysis on `example1_r1` with that parameter set and continue the cycle.

## Round 2 (reduced model `example1_10`, 10 parameters: k1..k9, C_0)

Files: `example1/results/example1_10__initial.{json,npz}` (FIM spectrum) and `example1_10__initial__s0.{json,npz}` (geodesic). The parameter set `example1_10__initial` is the map output; its values (k9 = 0.05, k7 = 0.1, ...) are the ORIGINAL start values, so the map was applied to `parameters`, **not** to the round-1 extracted point (which had k9 = 0.027). The tutorial says to apply it to the extracted point so the reduced model starts at the best k10=0 approximation. It worked anyway, but it is a deviation.

- FIM: 9.01, 2.73, 0.92, 0.44, 0.33, 0.20, 0.083, 0.047, 0.018, 0.013. Almost identical to round 1 minus the removed direction. Sloppiest (lam 0.013) is the (k7, k8) pair: k8 -0.83, k7 -0.55, as predicted from the paired structure.
- Geodesic: eigenvector_index 9 (sloppiest of 10), 544 steps, stopped_reason "boundary", **tau 0 -> 0.264** (round 1: 0.115). Final velocity is -1.000 on k8, 0 elsewhere.
- **k8 -> 1e-5 (0.05 -> ~0)**; **k7 compensates, 0.100 -> 0.035** (the same pattern as k9 in round 1). k5, k6 shrink slightly (0.30 -> 0.26, 0.20 -> 0.17); k1..k4, k9, C_0 change < 4%.
- Reading: P4 becomes a trap (no return flow, k8 -> 0), with k7 lowered to compensate. Next reduction: drop index 7 (k8).
- tau is distance in data space under the current noise model (identity). Mismatch accumulates across rounds (0.115, then 0.264); with realistic sigma this is what eventually stops the reductions.
- Local file note: `example1/example1.py` is byte-identical to `example1_10.py` (the full model file was overwritten locally; site name `example1` still holds whatever was uploaded). `parameter_map.py` still names `example1_r1` as target while the site model is `example1_10`.

## Prediction plots (`example1/plots/`, scripts included)

- `6_predictions_before_after.png` (round 1, `make_prediction_plot.py`): full model vs k10-dropped model at the geodesic endpoint. Max error 0.07 (P5), <= 0.02 elsewhere. Whitened mismatch norm over the 25x6 predictions = 0.1148, matching the geodesic's tau (0.1146): **tau is literally the sigma=1 prediction distance between the two models.**
- `7_predictions_round2.png` (round 2, `make_prediction_plot_round2.py`): original full model vs 10-param model at the round-2 start vs 9-param model at the round-2 endpoint. Round-2 step norm 0.259 (geodesic tau 0.264, within 2%; the geodesic endpoint has k8 = 1e-5 rather than exactly 0). Cumulative full -> 9-param distance 0.424. Round 2's error is visible in the observed compartment itself (P4 max diff 0.16: it becomes a trap and keeps rising instead of plateauing near 0.19), and C, P1-P3 now decay too fast at late times.
- The P5 overshoot in the round-2 plot comes from round 1: the round-2 model started with the original k9 = 0.05 instead of the compensated 0.027, so it carries round 1's naive-k9 error (0.34, vs 0.115 when properly adjusted). Apply the parameter map to the **extracted point** to avoid this.

## Example 3: a simple ratio limit (`example3/`)

Model: **`y = k1 * x / (k2 + x)`** (= `(k1/k2) x / (1 + x/k2)`), params k1, k2 as logs, start k1 = 200, k2 = 100 (ratio 2), one record x = 1..10, `prediction_layout=[10]`. Upload as `example3.py` (`model_id="example3"`). The user does the reduction; no reduced model or map is provided on purpose. When k1, k2 -> infinity with k1/k2 = r fixed, y -> r x, so the reduced model is `y = r * x` and the log-space map is `[theta0 - theta1]`.

**First attempt failed, and why.** The original model `y = (k1/k2) * x` has an exactly rank-1 FIM (exact zero eigenvalue). The geodesic crashed in `christoffel` with `pyrelevon.api.core.IllConditionedError: rl_christoffel_dbl_contract: RL_BADCOND (4)` (it must invert the metric). **Lesson: relevon's geodesic needs a nonsingular FIM. A parameter combination that has *exactly* no effect cannot be followed; it has to be weakly constrained.** An exact ratio dependence is a limit you can only approach; a model has to sit near it, not on it.

Offline checks (log-params, sigma = 1, finite-difference FIM, x = 1..10):

| k1, k2 | FIM eigenvalues | ratio | sloppy eigenvector (k1, k2) |
|---|---|---|---|
| 20, 10 | 682, 2.8 | 4e-3 | (-0.51, -0.86) |
| 200, 100 (chosen) | 2467, 0.23 | 9e-5 | (-0.68, -0.73) |
| 2000, 1000 | 3009, 0.003 | 1e-6 | (-0.70, -0.71) |

As k2 grows the sloppy direction approaches the pure ratio direction (-0.71, -0.71). Chosen start (200, 100) is sloppy but still conditioned like example1's spectrum. Distance to the pure `r*x` model at the start is 2.9 (sigma = 1 units); at (2000, 1000) it is 0.32.

**Data** (`example3_data.npy` + `.json`, and `dataset.py`): synthetic `y = k1 x/(k2+x) + N(0, 0.3^2)` at true k1 = 250, k2 = 100 (seed 3; ratio 2.5). Offline refit with scipy drifts **along the sloppy direction to k1 = 2178, k2 = 931 (ratio 2.34)** with residual norm 1.376 (lower than the true parameters' 1.57, because noise lets the line `r*x` fit as well as the curve). The LS slope of the line model on the data is 2.32. This is the expected symptom: the data can't pin k1 and k2, only their ratio, so a fit wanders toward the ratio limit. Residual norm at the start parameters is 9.25.

**Dataset upload format:** the site's dataset form wants a `.npy` binary plus a `.json` file, not `dataset.py` (that is the template's Python form). `example3_data.npy` is float64, shape (10,): the observations, flat, records concatenated in order. The `.json` schema is a GUESS modeled on the sibling artifact JSONs (`npz_filename` there, `npy_filename` here): keys `statistical_configuration`, `npy_filename`, `metadata`. If the site rejects it, copy the site's stated JSON requirements here.

**Plot hooks** (`example3/statistical_configuration.py`, tested offline only): `plot_record(record)` returns `{"x": [...]}`, one x per prediction (length must equal that record's `prediction_layout` entry); `plot_predictions(values, records, observed=None)` returns a Plotly figure dict (plain JSON, no plotly import) with a predicted line and an optional observed-marker trace. `values` is the flat vector of all predictions, records concatenated in order. Both are optional here because a single-key record `{"x": array}` is inferred automatically.

Also confirmed from example1: `prediction_layout` counts TOTAL outputs and `"t"` works as a time key (`"x"` is used here on the assumption any dict key is allowed, as example2's `U`, `initial`).

Expected geodesic result (not yet run): k1 and k2 both increasing at about +0.7 velocity each, tau plateauing as both grow without bound.

## Workflow rule: structural vs practical non-identifiability

- **Structural (exact):** a parameter combination has *exactly* no effect (e.g. `y = (k1/k2) x`; only the ratio appears). The FIM has an eigenvalue at machine zero (~1e-12 or below). The geodesic crashes (`RL_BADCOND`). **Fix by hand first:** reparameterize or drop the combination (`r = k1/k2`). This costs nothing, since predictions are identical, and relevon cannot do it for you.
- **Practical (sloppy):** the combination matters a little. The FIM spectrum is a smooth ladder with no gap to zero. This is what MBAM is for (geodesic -> boundary -> reduced model -> parameter map). Each reduction costs a small data-space mismatch (tau).
- **Diagnostic before a geodesic:** compare the smallest FIM eigenvalue to the largest. A gap down to ~machine zero means structural: reparameterize first. A gradual slope means go straight to MBAM.
- Most real models have only the practical kind (example1's spectrum had no gap). A reduction never just drops a parameter: it finds a combination that does not matter, and the remaining parameters shift to compensate (example1: k9 0.05 -> 0.027 when k10 -> 0).

## Torpedo 6DOF (`torpedo/`, see `torpedo/README.md`)

The real target: the PythonVehicleSimulator torpedo (`../PythonVehicleSimulator/.../vehicles/torpedo.py`), ported to `torpedo/common/torpedo_model.py` with 20 free coefficients (one per physical effect; mass/inertia, KT curve and geometry fixed). The port matches the simulator to 1e-13 (Euler replay) and to 0.2 sigma in ODE form. Synthetic data: `torpedo/sim/make_data.py`.
- Fin commands must be zero-order hold (linear interpolation of steps costs ~2 sigma). The sim holds commands at 50 Hz.
- Offline FIM (`torpedo/analysis/fim_offline.py`): subsystems (surge, steering, diving) find the same sloppy directions as the full model: Yv -> 0, Xud -> 0, Zw borderline. Same records -> parameter std within ~25%. Roll fails as an input-driven subsystem (7 sigma bias at truth, Kpd unidentifiable); keep roll in the coupled model.
- Full-model covariance has ~0.95 cross-subsystem correlations (roll kq/Kpd with zg, Mq, Mqd, CLds via shared zg), so take the odometry covariance from a joint FIM of the reduced coupled model, never from stacked subsystem blocks.
- Fix Xud by hand before uploading surge (condition ~4e10, RL_BADCOND risk).
- Upload files are generated by `torpedo/relevon/build.py` (model inlined, plain `predict_record` with RK4 in `jax.lax.scan`, outputs time-major per record, `sigma` as a flat per-observation list: unverified on the site). Local venv `MBAM/.venv` has jax.
- **`torpedo/torpedo_cg/`** is the hand-written model the user works from (full model first). Despite the name, the origin is the **CB** (the simulator's CO is also the CB, CG 2 cm below). 26 params: added masses Xud/Yvd/Zwd, Ixx/Iyy/Izz about the CG (rigid + added), 6 linear damping, x-z plane hull lift/drag in Fossen's form with lumped coefficients (drag (CD1 + CD2 alpha^2) U_xz^2, lift CL_alpha alpha U_xz^2; rho/areas folded in), crossflow Ccf (per unit length, rho and D folded in) (strip theory, fixed geometry), CG position xg/yg (m, identity) + zg (m, log), Kf + Tf (one fin coefficient; data generator fin CL forced to 0.6), T1/T2n/K1/K2n (T2 = -T2n) + Tn with rpm as state and output. Rigid mass FIXED (31.03); M_RB built with Fossen's H(r_g), C from m2c. Data files written by `export_data.py`; local check `check.py`.
  - **Folder layout** (`_paths.py`; scripts load files by bare name via `find(name)`, which searches these folders): `models/` (torpedo_cg, _25, _24, cgb, norpm), `parameters/` (parameter sets + parameter maps), `data/` (stat-configs + datasets from export_data.py), `results/` and plot images (gitignored). Scripts stay at the top. relevon names uploads by filename, so subfolders don't matter for uploading. CG/CB scenario files (`*__<tag>` in sim/data and data/, `parameters_cgb__<tag>.py`, sim/logs) are gitignored and regenerable.
- **Exact scale symmetry when every mass AND force coefficient is free:** only accelerations are observed, so scaling all masses, inertias, damping, force coefficients and BG together leaves the motion unchanged (W only enters as W*BG). The fit slid everything down 30x and the FIM had a machine-zero eigenvalue. Fix the rigid mass (or a thrust coefficient) to set the scale.
- torpedo_cg vs simulator: without Ccf, steering failed (turn chi2/N 20-245); a CG-referenced version with hull forces off the centreline left roll misfit. CB-referenced + Ccf + x-z lift/drag: fit chi2/N 1.00, holdout 0.95, every parameter near nominal except Yv -> 0 and Xu -> 0.07 (sim scales them by exp(-3U)), Xud -> 0, and Zw -> 0 (lumped CL_alpha alpha U_xz^2 ~ CL_alpha u w takes over linear heave damping); CD2 sloppy (lam 57). (With axial-only CD0, Zw ran to 85 to stand in for body lift.) **User's rule: keep parameters expected to go to 0; MBAM must show it.** FIM at nominal is nonsingular (smallest 0.72 = Xud), but at a fit Xud/Yv are already at the boundary (eigenvalues ~1e-73, 1e-8): start FIM/geodesics from nominal, not from an unbounded fit.
- **Local geodesic** `torpedo/torpedo_cg/geodesic.py` (the site's geodesic timed out on torpedo_cg). Unit-Euclidean-speed geodesic: u' = a - u(u.a), a = -lstsq(J, A_uu), tau' = |J u|; scipy RK45 in chunks, saves `results/geodesic_s<dir>[r].npz` (t, tau, theta, velocity, speed) after each chunk, `--resume`, `--direction`, `--reverse`, stops when |J u| < 1e-3 of start. Inputs at 25 Hz (`IN_STRIDE = 2` in export_data.py, 0.017 sigma from 50 Hz); ~13 s per 0.5 of t.
- Round 1 (local, direction 0, eigenvalue 0.85): **Xud -> 0**, boundary at t = 7 (29 steps, 3.5 min), tau = 0.94 (sigma-norm over 25443 obs). Compensation: Xu, T1, T2n, CD1, CD2 all shift by -0.027 in log = m/(m+Xud) = 31.03/31.87, i.e. the surge forces scale down to keep the surge acceleration (m+Xud) u_dot unchanged. Reduction: drop Xud; map = delete index 0, applied to the geodesic endpoint.
- Round 2 (`torpedo_cg_25.py`, `parameters_25.py` = round-1 endpoint mapped, `parameter_map_25.py`): FIM eigenvalues at start 5.3, 34, 101, 1.1e3, ... (all > 1). Geodesic direction 0 = **Zw -> 0**, boundary at t = 7.5 (31 steps, 3.7 min), **tau = 2.76** (delta chi2 ~ 7.6, vs 0.9 in round 1), compensated by CL_alpha +4.7% and CD2 +7.4% (lift ~ CL_alpha u w stands in for Zw w). Zw is a real constant (3.02) in the simulator, so this reduction costs a detectable misfit (~2.8 sigma for one parameter). Not yet decided whether to take it.
- **No-rpm variant** (`torpedo_cg_norpm.py`, same 26 params, 10 outputs; `export_data.py --no-rpm` writes `statistical_configuration_norpm.py` + `torpedo_cg_norpm_data.*`; `geodesic.py --statconfig`): dropping the rpm channel changes almost nothing. FIM at nominal identical to 3 digits in the sloppy end (0.85, 5.3, 34, 98); only Tn's sd grows (0.9% -> 1.5%), because the 0.1 s thrust lag shifts the u ramp after each rpm step by ~0.1 m/s (~10 sigma on the DVL). Geodesic: same Xud -> 0 boundary, tau 0.941 vs 0.943, same compensation. Prediction that Tn would go sloppy (quasi-steady-state limit) was WRONG for this data: the big rpm steps make the lag visible in u.
- **Noise-scenario study** (2026-11-30, `geodesic.py --sigma-scale "z=5" --tag depth_x5`, results `torpedo_cg_25__s0__<scenario>.npz`): sloppy order Zw, CD2, Yv is the same in every scenario. Uniform sigma x3: identical path (max diff 2e-4), eigenvalues /9, tau /3 (proof that only relative channel weights change the geometry). Zw information comes mostly from the **depth sensor**: depth x5 -> Zw eigenvalue 5.3 -> 0.95, tau 2.76 -> 1.05 (delta chi2 7.6 -> 1.1, Zw reduction becomes acceptable). DVL x5: tau 2.40, compensation shifts slightly to CD1/Xu (path diff 0.02 in log). IMU+AHRS x5: tau 2.71, hurts K2n/K1/Yv (third direction). Removing rpm (sigma_n x1e4) changes nothing.
- **Monte Carlo covariance check** (`torpedo/torpedo_cg/mc_covariance.py`, results `results/mc_<model>[__truth_<model>].npz`): 60 fits per model on true outputs + fresh sensor noise; linearized prediction sigma sqrt(diag(J Sigma J^T)) on unseen test maneuvers (holdout, `test_dive_lowspeed` 600 rpm, `test_dive_speedramp` 500->1500 rpm; purpose "test", never exported). `torpedo_cg_24.py` / `parameters_24.py` / `parameter_map_24.py` = Zw dropped (round-2 endpoint).
  - FIM sd matches MC sd of the fits (ratio 0.8-1.2) for every parameter except Yv (runs to 0, boundary), and linearized prediction sigma matches the MC spread: the cheap FIM covariance is right about NOISE; MC is only needed to validate it.
  - Truth = torpedo_cg_25 itself (isolates the reduction): 25-param NEES ~1, 95 % within 2 sigma, everywhere. 24-param: same elsewhere, but low-speed dive w NEES 20, z NEES 12 (sigma halved vs 25, error 4-5 sigma); speed-ramp ~5. Dropping Zw = more confident and wrong in low-speed heave (absolute size small: depth 2.5 mm over 40 s).
  - Truth = simulator: both models NEES 100-175 in u and forward position (0.18 m over 40 s at 600 rpm vs sigma 0.014 m): the unmodelled speed-dependent Xu/Yv (exp(-3U)) dominates and parameter covariance cannot cover model-structure error. Need a model-discrepancy term (or fix the structure) for honest odometry covariance.
- The user changed the simulator on 2026-11-23: body lift/drag uses U_xz (x-z plane speed) instead of U. The old port (`torpedo_model.py`) mirrors it.
- Local fits: subsystem fits are biased along sloppy directions by the noisy driven inputs (diving pitch-scale set +4.4 sigma, half of it errors-in-variables); the full coupled fit recovers the truth within 1.7 sigma. Use subsystems to find reductions, the coupled model for final parameters/covariance.

## torpedo_cgb: CG and CB both free (`torpedo/torpedo_cg/torpedo_cgb.py`, 29 params)

- torpedo_cg (full, with Xud) with the origin at a fixed hull point on the centreline (where hull lift/drag and
  thrust act, = the simulator's CO) and **six identity-transform positions** xg yg zg xb yb zb (no sign assumed).
  Restoring uses r_g - r_b (B = W); r_g also enters M_RB. r_b is separated from r_g ONLY through M_RB (the CG's
  lever arm to the force line). Equals torpedo_cg to 7e-17 when r_b = 0. `parameters_cgb.py` = nominal, CB at origin.
- **Not structural**: FIM nonsingular. Positions are in m, so eigenvalues are per m^2 (2e7 to 3e13); compare sd,
  not eigenvalue size. Sloppy tail unchanged in every scenario: Xud 0.8, Zw 1-10, CD2 34, Yv 100.
  Common modes (CG and CB moving together) are the softest position directions: x 2.4e7 (sd ~0.2 mm), z 1.8e8, y 5.8e8.
  FIM sd: xg/xb ~0.85 mm (correlation +1.000), zg 0.05-0.3 mm, zb 0.05-0.5 mm, yg/yb 0.03 mm.
- Geodesic direction 0 (`results/torpedo_cgb__s0.npz`): **Xud -> 0** again, t = 7, tau 0.939 (torpedo_cg: 0.94), same
  -0.027 surge rescaling; positions move < 0.05 mm. MBAM never reaches the positions: they are not sloppy.
- Signed positions -> 0 are interior points, not boundaries, so they are tested by **fix-at-0 refits**
  (`cb_study.py --tag <scenario>`, results `results/cb_study__<tag>.{log,npz}`). The refit start keeps r_g - r_b (a fixed
  CB component moves the CG with it). Pitfalls hit: the pseudo-inverse needs an ABSOLUTE eigenvalue cutoff (1e-6), not
  relative (spectrum spans 1e13); a refit started with BG collapsed never converges.
- Scenario data: `make_data.py --rb x,y,z --rg x,y,z --tag T` (overrides r_bb/r_bg on the simulator object, recomputes
  MRB, M, Minv, w_roll, w_pitch), `export_data.py --maneuvers T` -> `statistical_configuration__T.py`,
  `torpedo_cg_data__T.npy`; `parameters_cgb__T.py` written by cb_study. BG kept 2 cm in all scenarios.
  Every full fit: chi2/N 1.015-1.016, positions recovered within ~0.3 mm (vertical/lateral), but **xg = xb biased
  +1.6-2.5 mm (2-3 sd) in every scenario**: a common x shift absorbing simulator/model structure mismatch.

| scenario (truth) | fix CB at origin, delta chi2 | dominant channels / records | compensation (natural units) |
|---|---|---|---|
| baseline (CB at origin) | 5.9 (zb 0.1, yb 1.8, xb 4.1) | | xb cost = the +1.6 mm x bias |
| cb_up1 (CB 1 cm above centreline) | 3.6e4 | z (2.3e4), p, q, theta; coast/surge records | BG shrinks 20 -> 16 mm, masses/inertias/damping -15..-25 %, Zw +150 %, Xu -57 % |
| cb_up2 (2 cm) | ~1.4e5 (refit still creeping at 1500 nfev) | | zg, Kp, Xu, K1 |
| cb_up5 (5 cm) | ~8e5 (same) | | |
| lat1 (CB and CG 1 cm to starboard) | 7.8e4 | psi (6.2e4), r, p, v; coast/surge records | Yv +186 %, Zwd +12 %, CD2 +17 % |
| lon2 (CB and CG 2 cm forward) | 612 | q, psi; dive/turn records | Zw +325 %, Iyy/Izz -14 %, CL_alpha -15 % |

- **Mechanism:** with the CB fixed on the thrust line, the CG sits at the wrong height (or side) relative to the thrust
  and hull forces, so every surge acceleration/deceleration (rpm steps, coasting) produces the wrong pitch (vertical)
  or yaw (lateral) moment. The depth and heading channels integrate that error. Longitudinal offset only shows up in
  heave-pitch coupling during dives and turns.
- **Answer:** when the CB really is on the force line (baseline), fixing all CB components at 0 costs delta chi2 ~6
  (acceptable). Any real offset above ~0.3 mm vertical/lateral or ~2 mm longitudinal is detectable (delta chi2 ~
  (offset/sd)^2), and no other parameter can absorb it. Caveat: "CB" here is measured relative to the ASSUMED single
  point where thrust AND hull lift/drag act. On a real vehicle those lines differ, and r_b will absorb that difference.
  Make the thrust line and hull-force point separate parameters before trusting r_b physically.

## Reduced experiment design: which parameters go sloppy with fewer maneuvers (2026-11-30)

`export_data.py --records a,b,c --tag NAME` writes `data/statistical_configuration__NAME.py` + `torpedo_cg_data__NAME.*`
(uploadable). `geodesic.py --fim-only K` prints the spectrum + K sloppiest eigenvectors and exits.
`summarize_geodesics.py "results/<glob>.npz"` tabulates boundary, tau, running-off params, compensation.
Scenarios: orig8 (no small-step/coast records), one_each (surge_1, turn_fast, dive_fast), fast_only (surge_small_hi,
turn_fast, dive_fast), slow_only (surge_small_lo, turn_slow, dive_slow), no_surge (turn_step, dive_slow, combo),
combo_only (combo), surge_only (surge_1, surge_2, coast_hi).
- Full 26-param model: with few records Zw becomes the sloppiest (lam down to 2e-4), Xud second. surge_only is
  STRUCTURAL (Kf, Tf exact zeros, Ccf ~4e-6: fins never move) -> not a geodesic case.
- Geodesics on torpedo_cg_24 at parameters_24 (Xud, Zw already dropped), all stopped at "boundary":

| scenario, dir | start lam | boundary | tau | compensation (log) |
|---|---|---|---|---|
| combo_only 0 | 0.075 | CD2 -> 0 | 0.25 | T2n +0.14, CD1 -0.13 |
| combo_only 1 | 0.66 | T2n -> 0 | 0.98 | CD1 +0.59, T1 -0.38, CD2 -0.29, CL_alpha -0.18 |
| slow_only 0 | 1.4 | T2n -> 0 | 1.73 | CD2 -2.0, CD1 +0.61, T1 -0.37 |
| no_surge 0 | 1.9 | T2n -> 0 | 1.81 | CD2 -1.15, CD1 +0.58, T1 -0.39 |
| fast_only 0 | 6.3 | T2n -> 0 | 3.04 | CD1 +0.56, T1 -0.41, CD2 -0.34, Yv -0.22 |
| one_each 2 | 61 | T2n -> 0 | 9.98 | CD1 +0.54, T1 -0.43 |
| slow_only 2 | 5.1 | K2n -> 0 | 2.87 | K1 -0.75, Yv +0.20 |
| combo_only 2 | 7.2 | K2n -> 0 | 3.67 | K1 -0.71, Yv +0.29, Kp -0.27 |
| no_surge 2 | 15 | K2n -> 0 | 5.14 | K1 -0.76, Yv +0.34, Tn -0.17 |
| one_each 0 | 15 | Yv -> 0 | 4.02 | K2n, K1, Kp, Ccf, Izz, Kf all ~+0.1 |

- Order of new limits after Xud, Zw, Yv as maneuvers are removed: **CD2 -> T2n -> K2n** (the speed-dependent prop
  terms and the quadratic drag). T2n -> 0 = thrust T1 n|n| only; the speed-dependent thrust loss is absorbed by more
  drag (CD1 U^2) and less T1. The coast-downs and small rpm steps separate thrust from drag (T2n-direction lam: 1.1e3
  with all 13 records, 214 without them (orig8), 1-6 with three records). K2n -> 0 is the same for the prop roll
  torque, absorbed by K1, Yv, Kp.
- Single geodesics only (no chained reductions), start point = full-data round-2 endpoint, not refit per scenario.

### Chained reductions on one subset, then predict everything (2026-11-30)

`subset_reduction.py --statconfig statistical_configuration__<subset> [--fix Tn=0.02] [--tau-max X] [--tag deep]`:
FIM -> geodesic -> pin the single log-param that runs to 0 (log -40) -> next round from the geodesic endpoint; stops on
tau > tau-max, a non-simple limit, a time constant -> 0, or no boundary. Saves `results/subset_<tag>.npz`
(`theta_levels` = point after each reduction). `evaluate_subset.py <tag> ladder` refits every level to the subset and
scores chi2/N on all 16 maneuvers; `evaluate_subset.py <tag> <level>` compares full (fit to all 13, cached
`results/fit_all13.npz`), full (subset fit), reduced (subset fit) -> `plots/subset_<tag>_{ladder,scores,timeseries}.png`.
- **Baseline pitfall:** nominal `parameters.py` is NOT the all-data fit on the current data (chi2/N ~5); the
  all-data fit is chi2/N 1.016. Old `results/fit.npz` predates the 12:42 data re-export.
- constant_rpm (all turns + dives, no rpm changes): **Tn is structural** (exact zero eigenvalue, rpm never steps).
  Fixed at Tn = 0.02 s (quasi-steady; Tn -> 0 is RK4-unstable at h = 0.04). Chain: Xud 0.29, Zw 1.11, T2n 2.05,
  K2n 2.21, CD2 4.44, Yv 8.94, then Xu 126 (stop). 19 free parameters.
- fast_only (turn_fast, dive_fast, surge_small_hi): Zw 0.01, Xud 0.20, T2n 2.72, Yv 3.32, CD2 4.84, K2n 7.19; round 7
  has no boundary (Xu up / CD1 down, speed grows, lstsq SVD failure). 20 free parameters.
- Result (both): subset chi2/N stays 0.95-1.02 at every level (each step's Delta chi2 = tau^2 is detectable, but
  spread over 5-8k observations it moves chi2/N by ~0.01). Other maneuvers stay ~1 EXCEPT: **the T2n step breaks the
  coast-downs** (coast_hi 1.1 -> 12-16, coast_mid -> 8-10, final dead-reckoning error 0.07-0.13 m -> 2.3-3.5 m;
  the reduced model decelerates too fast with the prop off, because CD1 was raised to stand in for the speed-dependent
  thrust loss) and surge_2 degrades to 1.5-1.8. Turns, dives, holdout, low-speed and speed-ramp dive tests stay ~1.
- Even the FULL model fitted only to constant_rpm misses the coast-downs (chi2/N 2.6, 2.0; DR error 0.7-0.9 m):
  the thrust/drag split is unconstrained by that subset whether or not it is reduced.

## Open questions (update as learned)

- What the LIM artifact actually contains (the integer exponents lattice chose for example1_8), and the other Orientation options in Detect limit.
- Plot Predictions dialog still not inspected. Dataset mechanism: `example1__synthetic` exists in `test2-space` (so a synthetic data set can be made on the site), but how it was created is not yet seen.

- What **Plot Predictions** does (dialog not yet inspected; Validate/Predict saves predictions as `pred_<parameters>`).
- Syntax for `sigma`, `weights`, `whiten`, `parameter_transforms` options, `loglik_norm` — the `/docs` pages do not exist yet, so these must be learned from the template comments, examples, or by asking the relevon authors.
- Behavior of `parameter_transforms` options other than `"log"` and `"identity"` (both confirmed working).
- How to create a synthetic dataset on the site (tutorial mentions a `<full model>__synthetic` data set; the mechanism is not yet seen).
- Whether `relevon`/`pyrelevon` can be run locally (not installed in this environment's Python; neither is `jax`).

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

**Declare Limit**: records a limit *you* decide on rather than one the geodesic detected; "produces the same record a detection does, so everything after it treats the two alike." Fields: Model, Taken from (a parameter set), Direction (one whole-number component per parameter, in the model's own parameterization; "combine two for a ratio", unspecified stay 0), Note (why you believe it, kept with the job), Save as (default `<parameters>__declared`). So it is the manual alternative to Extract point: e.g. in log space a direction of +1 on k1 and -1 on k2 would declare the ratio limit.

**Compare to Data**: whitened residuals r_w = sqrt(W)(y - f(theta)) of a parameter set against a data set, as an index plot and histogram. Nothing is fitted. Fields: Parameter set, Data set (required), Index plot style (default "Bars, coloured by sign"), Save as (figure name).

**Job record** shows: producing step (e.g. `fim_spectrum`), model, stat-config, parameter set, N eigenvalues, wall time, step statuses.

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
- Geodesic has been run on example2 (result not recorded here yet).
- `example1/` now has `parameters.py` and `statistical_configuration.py` (see below). Upload `model.py` renamed to `example1.py`, since the site names models from the filename and `model` is taken. `model_id` in its parameters is `"example1"`.
- Unverified guesses in example1's stat-config: the record key for observation times (`"t"`) and whether `prediction_layout` counts 6*25=150 outputs. Validate/Predict will reveal both.

## Open questions (update as learned)

- What **Plot Predictions** does (dialog not yet inspected; Validate/Predict saves predictions as `pred_<parameters>`).
- Syntax for `sigma`, `weights`, `whiten`, `parameter_transforms` options, `loglik_norm` — the `/docs` pages do not exist yet, so these must be learned from the template comments, examples, or by asking the relevon authors.
- Behavior of `parameter_transforms` options other than `"log"`.
- How to create a synthetic dataset on the site (tutorial mentions a `<full model>__synthetic` data set; the mechanism is not yet seen).
- Whether `relevon`/`pyrelevon` can be run locally (not installed in this environment's Python; neither is `jax`).

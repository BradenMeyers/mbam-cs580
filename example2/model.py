from jax import config
config.update("jax_enable_x64", True)

import jax.numpy as jnp

parameter_names = [
    "theta0",
    "theta1",
    "theta2"
]
n_params = len(parameter_names)

kwargs = dict(autodiff="jax")


def predict_record(params, record):
    """Return model prediction for a single record.

    Args:
        params: 1-D array of parameter values (length n_params).
        record: dict with the fields defined in your statistical configuration.

    Returns:
        1-D array with one prediction per time point in record["t"].
    """
    theta0, theta1, theta2 = params

    # Each record supplies its own independent variable(s). Here: time points.
    t = record["t"]

    # Closed-form model, evaluated at all t at once.
    return theta0 * jnp.exp(theta1 * t) - jnp.sin(theta2 * t)


# --- Alternative: an iterative model --------------------------------------
# If your model steps through time (a discrete-time system, say), JAX arrays
# are immutable, so use jax.lax.scan instead of `x[i+1] = ...`. To try it,
# add "U" and "initial" to each record in statistical_configuration.py
# (U needs the same length as t) and rename this to predict_record.
#
# import jax
#
# def predict_record_iterative(params, record):
#     theta0, theta1, theta2 = params
#     t, U, initial = record["t"], record["U"], record["initial"]
#
#     def step(x, inputs):
#         t_i, u_i = inputs
#         x_next = theta0 * x + theta1 * jnp.sin(t_i) + theta2 * u_i
#         return x_next, x_next
#
#     _, xs = jax.lax.scan(step, initial, (t[:-1], U[:-1]))
#     return jnp.concatenate([jnp.atleast_1d(initial), xs])

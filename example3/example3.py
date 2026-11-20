from jax import config
config.update("jax_enable_x64", True)

import jax.numpy as jnp

# EXAMPLE 3: a simple model with a ratio limit,   y = k1 * x / (k2 + x)
#
# Written as  y = (k1/k2) * x / (1 + x/k2).  When k1 and k2 are both large
# compared with x (k2 >> x), the denominator is ~1 and
#       y  ->  (k1/k2) * x
# so the data only constrains the ratio r = k1/k2, not k1 and k2 separately.
# The geodesic should send k1 and k2 off to infinity together; the reduced
# model is then y = r * x.
#
# (The exact version y = (k1/k2) * x has a perfectly singular FIM, and the
# geodesic fails with RL_BADCOND. The (1 + x/k2) term is what keeps k1 and k2
# weakly distinguishable, so the limit is a boundary rather than a flat valley.)
parameter_names = ["k1", "k2"]
n_params = len(parameter_names)
kwargs = dict(autodiff="jax")
parameter_transforms = ["log"] * n_params   # parameters.py stores LOGS


def predict_record(params, record):
    """y = k1 * x / (k2 + x), evaluated at every x in the record."""
    k1, k2 = jnp.exp(params)      # params are logs, so exponentiate
    x = record["x"]
    return k1 * x / (k2 + x)

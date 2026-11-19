import numpy as np

# One experiment: observe all 6 compartments at these time points.
# Log-spaced so both the fast (k1, k2) and slow (k10) dynamics are sampled.
#
# UNVERIFIED: the key name relevon's JaxIVPStructure reads for the observation
# times. "t" matches the template and example2; if Validate/Predict complains,
# check the relevon docs for the expected key.
records = [
    {"t": np.logspace(-2, 2, 25)},
]

kwargs = dict(
    # obs_record returns 6 values (C, P1..P5) at each of the 25 time points.
    # UNVERIFIED: whether the layout counts total outputs (6 * 25 = 150) or
    # time points (25). Validate/Predict reports the actual prediction count
    # and will tell you if this is wrong.
    prediction_layout=[6 * 25],

    # Noise model omitted: identity covariance. Add "sigma" for real data.
)

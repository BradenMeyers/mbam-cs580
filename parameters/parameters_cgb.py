import numpy as np
from relevon import Parameters

# Nominal torpedo_cgb parameters: torpedo_cg's nominal values (parameters.py) plus the CB position.
# Matches the existing simulator data: CB at the origin (r_bb = 0), CG 2 cm below it (r_bg = [0, 0, 0.02]).
# Stored as relevon values: log of each, except the six positions (identity transform).
nominal = {
    "Xud": 0.838909, "Yvd": 29.4376, "Zwd": 29.4376,
    "Ixx": 0.145621, "Iyy": 7.45398, "Izz": 7.45398,
    "Xu": 1.59341, "Yv": 3.02335, "Zw": 3.02335,
    "Kp": 0.588519, "Mq": 10.7873, "Nr": 7.45398,
    "CD1": 6.10891, "CD2": 20.7042, "CL_alpha": 29.0379,
    "Ccf": 116.743,
    # CG and CB relative to the origin (hull reference point on the centreline), m
    "xg": 0.0, "yg": 0.0, "zg": 0.02,
    "xb": 0.0, "yb": 0.0, "zb": 0.0,
    "Kf": 2.04687, "Tf": 0.1,
    "T1": 0.161971, "T2n": 0.998315, "K1": 0.000386265, "K2n": 0.0021768, "Tn": 0.1,
}
identity = ("xg", "yg", "zg", "xb", "yb", "zb")

parameters = Parameters(
    values=np.array([v if k in identity else np.log(v) for k, v in nominal.items()]),
    model_id="torpedo_cgb",
    metadata={
        "description": "Nominal torpedo_cgb parameters (simulator values; CB on the centreline at the origin)",
        "source": "manual",
    },
)

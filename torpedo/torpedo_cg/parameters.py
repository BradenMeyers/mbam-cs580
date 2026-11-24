import numpy as np
from relevon import Parameters

# Nominal values for torpedo_cg, in natural units, taken from the simulator's own numbers.
# Approximate "truth": same reference point (CB) as the simulator, but the simulator has extra terms
# (body lift, induced drag, speed-dependent damping).
# Stored as relevon values: log of each, except xg and yg (identity transform).
nominal = {
    # added mass (kg) and inertia about the CG (kg m^2, includes added inertia); rigid mass is fixed in the model
    "Xud": 0.838909, "Yvd": 29.4376, "Zwd": 29.4376,
    "Ixx": 0.145621, "Iyy": 7.45398, "Izz": 7.45398,
    # linear damping
    "Xu": 1.59341, "Yv": 3.02335, "Zw": 3.02335,
    "Kp": 0.588519, "Mq": 10.7873, "Nr": 7.45398,
    # hull lift/drag, lumped (simulator: rho = 1026, Cd = 0.42 on the frontal area, S = 0.7 L D,
    # AR = D^2/S, CL_alpha = pi AR / (1 + sqrt(1 + (AR/2)^2)), Oswald e = 0.7):
    #   CD1 = 1/2 rho Cd A_front,  CD2 = 1/2 rho S CL_alpha^2 / (pi e AR),  CL_alpha = 1/2 rho S CL_alpha
    "CD1": 6.10891, "CD2": 20.7042, "CL_alpha": 29.0379,
    # crossflow: 1/2 rho D Cd_2D with the simulator's Hoerner Cd_2D = 1.19773 for a round hull
    "Ccf": 116.743,
    # CG relative to the CB (m): the simulator's r_bg = [0, 0, 0.02]
    "xg": 0.0, "yg": 0.0, "zg": 0.02,
    # fins: Kf = 1/2 rho A C_L = 0.5 * 1026 * 0.00665 * 0.6, servo time constant
    "Kf": 2.04687, "Tf": 0.1,
    # thruster
    "T1": 0.161971, "T2n": 0.998315, "K1": 0.000386265, "K2n": 0.0021768, "Tn": 0.1,
}
identity = ("xg", "yg")

parameters = Parameters(
    values=np.array([v if k in identity else np.log(v) for k, v in nominal.items()]),
    model_id="torpedo_cg",
    metadata={
        "description": "Nominal torpedo_cg parameters from the simulator's values",
        "source": "manual",
    },
)

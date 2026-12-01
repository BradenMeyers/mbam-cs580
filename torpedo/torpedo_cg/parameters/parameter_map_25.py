import numpy as np
from relevon import parameter_reduction


@parameter_reduction(
    source_model="torpedo_cg",
    target_model="torpedo_cg_25",
)
def parameter_map(params):
    """Reduction torpedo_cg -> torpedo_cg_25: the limit Xud -> 0 (geodesic round 1).

    A parameter that goes to zero is left out. Xud is index 0. Apply this to the geodesic
    endpoint, which already carries the compensation (Xu, T1, T2n, CD1, CD2 all -0.027 in log).
    """
    return np.delete(params.values, 0)

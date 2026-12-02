import numpy as np
from relevon import parameter_reduction


@parameter_reduction(
    source_model="torpedo_cgb",
    target_model="torpedo_cgb_28",
)
def parameter_map(params):
    """Reduction torpedo_cgb -> torpedo_cgb_28: the limit Xud -> 0 (geodesic round 1).

    A parameter that goes to zero is left out. Xud is index 0. Apply this to the round-1 geodesic
    endpoint, which already carries the compensation (Xu, CD1, CD2, T1, T2n all -0.027 in log,
    i.e. the surge forces scaled by m/(m+Xud) so that (m+Xud) u_dot is unchanged).
    """
    return np.delete(params.values, 0)

import numpy as np
from relevon import parameter_reduction


@parameter_reduction(
    source_model="torpedo_cg_25",
    target_model="torpedo_cg_24",
)
def parameter_map(params):
    """Reduction torpedo_cg_25 -> torpedo_cg_24: the limit Zw -> 0 (geodesic round 2).

    Zw is index 7. Apply to the round-2 geodesic endpoint (CL_alpha and CD2 already compensated).
    """
    return np.delete(params.values, 7)

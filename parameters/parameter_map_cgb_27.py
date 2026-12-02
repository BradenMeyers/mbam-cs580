import numpy as np
from relevon import parameter_reduction


@parameter_reduction(
    source_model="torpedo_cgb_28",
    target_model="torpedo_cgb_27",
)
def parameter_map(params):
    """Reduction torpedo_cgb_28 -> torpedo_cgb_27: the limit Zw -> 0 (geodesic round 2).

    Zw is index 7 in torpedo_cgb_28 (Yvd, Zwd, Ixx, Iyy, Izz, Xu, Yv, Zw, ...). Apply this to the
    round-2 geodesic endpoint, which already carries the compensation (CL_alpha +4.6 %, CD2 +6.6 %:
    hull lift CL_alpha * alpha * U^2 ~ CL_alpha * u * w takes over the linear heave damping Zw * w).
    """
    return np.delete(params.values, 7)

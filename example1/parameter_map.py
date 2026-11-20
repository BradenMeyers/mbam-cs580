import numpy as np
from relevon import parameter_reduction


@parameter_reduction(
    source_model="example1",
    target_model="example1_10",
)
def parameter_map(params):
    """Reduction example1 -> example1_10: the limit k10 -> 0.

    A parameter that goes to zero is simply left out. Source order is
    k1..k9, k10, C_0 (indices 0..10); k10 is index 9. Do NOT use the
    template's theta[:-1]: the last parameter is C_0, not k10.
    Values are logs, but dropping a component needs no log arithmetic.
    """
    theta = params.values
    return np.delete(theta, 9)

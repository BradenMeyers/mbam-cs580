import numpy as np
from relevon import Parameters

# TRUE coefficients of the simulator (steering subsystem)
# Order: Yvd, Nrd, Yv, Nr, Cd2D, CLdr (log of natural units).
parameters = Parameters(
    values=np.array([3.38227401264, 1.23145472748, 1.1063658452, 2.00874804166, 0.180427125455, -0.69314718056]),
    model_id="torpedo_steering",
    metadata={
        "description": "TRUE coefficients of the simulator (steering subsystem)",
        "source": "torpedo/relevon/build.py",
    },
)

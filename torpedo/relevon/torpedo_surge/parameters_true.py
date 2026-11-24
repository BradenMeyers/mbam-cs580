import numpy as np
from relevon import Parameters

# TRUE coefficients of the simulator (surge subsystem)
# Order: Xu, CD0, tprop (log of natural units).
parameters = Parameters(
    values=np.array([0.465879309957, -2.8831249351, -2.30258509299]),
    model_id="torpedo_surge",
    metadata={
        "description": "TRUE coefficients of the simulator (surge subsystem)",
        "source": "torpedo/relevon/build.py",
    },
)

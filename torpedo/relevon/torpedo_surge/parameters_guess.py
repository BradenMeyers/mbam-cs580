import numpy as np
from relevon import Parameters

# Fit start: true log-coefficients +-0.25 (alternating)
# Order: Xu, CD0, tprop (log of natural units).
parameters = Parameters(
    values=np.array([0.715879309957, -3.1331249351, -2.05258509299]),
    model_id="torpedo_surge",
    metadata={
        "description": "Fit start: true log-coefficients +-0.25 (alternating)",
        "source": "torpedo/relevon/build.py",
    },
)

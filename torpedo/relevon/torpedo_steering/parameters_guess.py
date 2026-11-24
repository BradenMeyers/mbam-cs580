import numpy as np
from relevon import Parameters

# Fit start: true log-coefficients +-0.25 (alternating)
# Order: Yvd, Nrd, Yv, Nr, Cd2D, CLdr (log of natural units).
parameters = Parameters(
    values=np.array([3.63227401264, 0.98145472748, 1.3563658452, 1.75874804166, 0.430427125455, -0.94314718056]),
    model_id="torpedo_steering",
    metadata={
        "description": "Fit start: true log-coefficients +-0.25 (alternating)",
        "source": "torpedo/relevon/build.py",
    },
)

import numpy as np
from relevon import Parameters

# Order must match parameter_names in model.py: theta0, theta1, theta2
parameters = Parameters(
    values=np.array([
        1.0,    # theta0: amplitude of the exponential
        -0.5,   # theta1: decay rate
        2.0,    # theta2: frequency of the sine term
    ]),
    model_id="model",
    metadata={
        "description": "Initial parameter guess",
        "source": "manual",
    },
)

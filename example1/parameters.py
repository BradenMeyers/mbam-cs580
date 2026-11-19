import numpy as np
from relevon import Parameters

# Order must match parameter_names in the model: k1..k10, C_0.
# The model uses parameter_transforms = ["log"], so VALUES ARE LOGS.
rates = np.array([
    10.0,   # k1   central -> p1   (fast pair with k2: rapid equilibrium,
    5.0,    # k2   p1 -> central    the kind of limit MBAM should detect)
    1.0,    # k3
    0.5,    # k4
    0.3,    # k5
    0.2,    # k6
    0.1,    # k7
    0.05,   # k8
    0.05,   # k9
    0.02,   # k10
])
C_0 = 1.0   # initial concentration in the central compartment

parameters = Parameters(
    values=np.log(np.concatenate([rates, [C_0]])),
    # Must equal the model's name on the site. Uploading takes the name from
    # the FILENAME, so upload example1/model.py renamed to example1.py
    # (example2 already owns the name "model").
    model_id="example1",
    metadata={
        "description": "Initial parameter guess (log scale)",
        "source": "manual",
    },
)

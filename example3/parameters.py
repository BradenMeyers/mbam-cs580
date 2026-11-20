import numpy as np
from relevon import Parameters

# Order: k1, k2.  VALUES ARE LOGS (parameter_transforms = ["log"]).
# k2 = 100 is much larger than x (1..10), so the model is close to the
# ratio limit y = (k1/k2) x but not exactly on it: sloppy, not singular.
parameters = Parameters(
    values=np.log(np.array([
        200.0,   # k1
        100.0,   # k2   (ratio k1/k2 = 2)
    ])),
    model_id="example3",        # must match the uploaded filename: example3.py
    metadata={"description": "Initial guess (log scale)", "source": "manual"},
)

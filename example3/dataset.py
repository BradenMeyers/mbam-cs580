import numpy as np
from relevon import Dataset

# SYNTHETIC data for example 3, generated once (seed 3) and pasted in as literals:
#     y = k1 * x / (k2 + x) + Normal(0, 0.3),   x = 1, 2, ..., 10,
#     true k1 = 250, k2 = 100  (ratio k1/k2 = 2.5).
# parameters.py starts at k1 = 200, k2 = 100 (ratio 2), so Compare to Data
# should show a visible residual trend and Fit Data should move toward 2.5.
# k2 is only weakly determined by this data (that is the point of the example).
#
# `values` has one entry per record in statistical_configuration.py, in order,
# each as long as that record's prediction_layout entry (10).
dataset = Dataset(
    values=[
        np.array([
        3.0875,
        4.1353,
        7.4070,
        9.4451,
        11.7690,
        14.0863,
        15.7491,
        18.4489,
        20.3826,
        23.7242,
        ]),
    ],
    statistical_configuration="statistical_configuration",
    metadata={
        "description": "Synthetic y = k1 x/(k2+x) + N(0, 0.3^2); true k1=250, k2=100",
        "source": "synthetic",
    },
)

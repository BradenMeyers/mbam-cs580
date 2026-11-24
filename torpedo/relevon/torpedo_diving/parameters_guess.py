import numpy as np
from relevon import Parameters

# Fit start: true log-coefficients +-0.25 (alternating)
# Order: Zwd, Mqd, Zw, Mq, CLa, CLds, zg (log of natural units).
parameters = Parameters(
    values=np.array([3.63227401264, 0.98145472748, 1.3563658452, 2.12836647965, -1.07427102202, -0.606674943939, -3.66202300543]),
    model_id="torpedo_diving",
    metadata={
        "description": "Fit start: true log-coefficients +-0.25 (alternating)",
        "source": "torpedo/relevon/build.py",
    },
)

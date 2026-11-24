import numpy as np
from relevon import Parameters

# TRUE coefficients of the simulator (diving subsystem)
# Order: Zwd, Mqd, Zw, Mq, CLa, CLds, zg (log of natural units).
parameters = Parameters(
    values=np.array([3.38227401264, 1.23145472748, 1.1063658452, 2.37836647965, -1.32427102202, -0.356674943939, -3.91202300543]),
    model_id="torpedo_diving",
    metadata={
        "description": "TRUE coefficients of the simulator (diving subsystem)",
        "source": "torpedo/relevon/build.py",
    },
)

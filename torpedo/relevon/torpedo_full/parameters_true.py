import numpy as np
from relevon import Parameters

# TRUE coefficients of the simulator (full subsystem)
# Order: Xud, Yvd, Zwd, Kpd, Mqd, Nrd, Xu, Yv, Zw, Kp, Mq, Nr, CD0, CLa, Cd2D, CLdr, CLds, zg, tprop, kq (log of natural units).
parameters = Parameters(
    values=np.array([-0.175653525604, 3.38227401264, 3.38227401264, -3.39308565301, 1.23145472748, 1.23145472748, 0.465879309957, 1.1063658452, 1.1063658452, -0.530145447277, 2.37836647965, 2.00874804166, -2.8831249351, -1.32427102202, 0.180427125455, -0.69314718056, -0.356674943939, -3.91202300543, -2.30258509299, -2.30258509299]),
    model_id="torpedo_full",
    metadata={
        "description": "TRUE coefficients of the simulator (full subsystem)",
        "source": "torpedo/relevon/build.py",
    },
)

import numpy as np
from relevon import Parameters

# Fit start: true log-coefficients +-0.25 (alternating)
# Order: Xud, Yvd, Zwd, Kpd, Mqd, Nrd, Xu, Yv, Zw, Kp, Mq, Nr, CD0, CLa, Cd2D, CLdr, CLds, zg, tprop, kq (log of natural units).
parameters = Parameters(
    values=np.array([0.0743464743959, 3.13227401264, 3.63227401264, -3.64308565301, 1.48145472748, 0.98145472748, 0.715879309957, 0.856365845203, 1.3563658452, -0.780145447277, 2.62836647965, 1.75874804166, -2.6331249351, -1.57427102202, 0.430427125455, -0.94314718056, -0.106674943939, -4.16202300543, -2.05258509299, -2.55258509299]),
    model_id="torpedo_full",
    metadata={
        "description": "Fit start: true log-coefficients +-0.25 (alternating)",
        "source": "torpedo/relevon/build.py",
    },
)

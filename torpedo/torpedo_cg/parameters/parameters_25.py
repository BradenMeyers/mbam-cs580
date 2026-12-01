import numpy as np
from relevon import Parameters

# torpedo_cg_25__initial: the round-1 geodesic endpoint (results/geodesic_s0.npz, Xud -> 0) with Xud
# removed, i.e. parameter_map_25 applied to the endpoint. Values in relevon form (log, except xg, yg).
# Order: Yvd, Zwd, Ixx, Iyy, Izz, Xu, Yv, Zw, Kp, Mq, Nr, CD1, CD2, CL_alpha, Ccf, xg, yg, zg, Kf, Tf, T1, T2n, K1, K2n, Tn
parameters = Parameters(
    values=np.array([
        3.3822147926413226,
        3.3823798846210167,
        -1.927894239910494,
        2.007411509475689,
        2.007293987036361,
        0.4389195271004183,
        1.1188253496821243,
        1.1113404010431407,
        -0.5317697217474843,
        2.377538035113786,
        2.0085149851202666,
        1.7833112484877527,
        3.004154395742442,
        3.37421666318471,
        4.75836244547213,
        -2.0629559235961424e-08,
        -5.456611305672462e-09,
        -3.913151566385497,
        0.7154798140057157,
        -2.301899007152546,
        -1.8468332256849025,
        -0.02829403608558008,
        -7.860293539096902,
        -6.1313328912949165,
        -2.30218932845013,
    ]),
    model_id="torpedo_cg_25",
    metadata={
        "description": "torpedo_cg_25 start: round-1 geodesic endpoint mapped (Xud dropped)",
        "source": "geodesic_s0 endpoint + parameter_map_25",
    },
)

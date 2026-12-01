import numpy as np
from relevon import Parameters

# torpedo_cg_24__initial: the round-2 geodesic endpoint (results/torpedo_cg_25__s0.npz, Zw -> 0) with Zw
# removed, i.e. parameter_map_24 applied to the endpoint. Values in relevon form (log, except xg, yg).
# Order: Yvd, Zwd, Ixx, Iyy, Izz, Xu, Yv, Kp, Mq, Nr, CD1, CD2, CL_alpha, Ccf, xg, yg, zg, Kf, Tf, T1, T2n, K1, K2n, Tn
parameters = Parameters(
    values=np.array([
        3.3818507620660605,
        3.383482886594831,
        -1.9293071822634524,
        2.006112705286929,
        2.006029265694147,
        0.43810820315758975,
        1.1295075253082458,
        -0.5332383790486568,
        2.376140837064143,
        2.0074404316220464,
        1.7841790111617424,
        3.075325315810851,
        3.4198747370631106,
        4.75691266594063,
        7.031840257878517e-08,
        -1.9446802141170616e-08,
        -3.914671426393646,
        0.7141182066146785,
        -2.3025452241460322,
        -1.8466290712884847,
        -0.028418094058343345,
        -7.861693700148318,
        -6.132617619821005,
        -2.301975801740281,
    ]),
    model_id="torpedo_cg_24",
    metadata={
        "description": "torpedo_cg_24 start: round-2 geodesic endpoint mapped (Zw dropped)",
        "source": "torpedo_cg_25__s0 endpoint + parameter_map_24",
    },
)

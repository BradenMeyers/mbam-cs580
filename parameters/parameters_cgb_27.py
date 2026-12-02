import numpy as np
from relevon import Parameters

# torpedo_cgb_27__initial: the round-2 geodesic endpoint (torpedo_cgb_28 from parameters_cgb_28, direction 0,
# boundary Zw -> 0 at t = 7.5, tau = 2.72) with Zw removed, i.e. parameter_map_cgb_27 applied to the
# endpoint. Values in relevon form: log of each, except the six positions xg..zb (identity, m).
parameters = Parameters(
    values=np.array([
        np.float64(3.3822059703731684),  # Yvd
        np.float64(3.383833029307137),  # Zwd
        np.float64(-1.9280113493127413),  # Ixx
        np.float64(2.008518603255757),  # Iyy
        np.float64(2.008555041263639),  # Izz
        np.float64(0.43851169147637065),  # Xu
        np.float64(1.1320504881060918),  # Yv
        np.float64(-0.5319740442572926),  # Kp
        np.float64(2.37558080777106),  # Mq
        np.float64(2.0078276469300578),  # Nr
        np.float64(1.7840287938832777),  # CD1
        np.float64(3.0696433217527246),  # CD2
        np.float64(3.4203943439875637),  # CL_alpha
        np.float64(4.757305417046309),  # Ccf
        np.float64(0.00036842313200301225),  # xg
        np.float64(-1.8095811599904888e-07),  # yg
        np.float64(0.01996827976470716),  # zg
        np.float64(0.0003683601642990121),  # xb
        np.float64(-1.664078497899456e-07),  # yb
        np.float64(-5.86380726418619e-06),  # zb
        np.float64(0.7155600856000921),  # Kf
        np.float64(-2.3034272227624357),  # Tf
        np.float64(-1.8466145539585752),  # T1
        np.float64(-0.028336622260758997),  # T2n
        np.float64(-7.8604351872746205),  # K1
        np.float64(-6.131435276499154),  # K2n
        np.float64(-2.302057879617643),  # Tn
    ]),
    model_id="torpedo_cgb_27",
    metadata={
        "description": "torpedo_cgb_27 start: round-2 geodesic endpoint mapped (Zw dropped)",
        "source": "torpedo_cgb_28__s0 endpoint + parameter_map_cgb_27",
    },
)

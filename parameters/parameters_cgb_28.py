import numpy as np
from relevon import Parameters

# torpedo_cgb_28__initial: the round-1 geodesic endpoint (torpedo_cgb from parameters_cgb, direction 0,
# boundary Xud -> 0 at t = 7.0, tau = 0.939) with Xud removed, i.e. parameter_map_cgb_28 applied to the
# endpoint. Values in relevon form: log of each, except the six positions xg..zb (identity, m).
parameters = Parameters(
    values=np.array([
        np.float64(3.382198194573179),  # Yvd
        np.float64(3.3823322504044913),  # Zwd
        np.float64(-1.9278260018154119),  # Ixx
        np.float64(2.007629471967369),  # Iyy
        np.float64(2.0075393091933056),  # Izz
        np.float64(0.43891277949360846),  # Xu
        np.float64(1.1195545120731907),  # Yv
        np.float64(1.1078183368807328),  # Zw
        np.float64(-0.5316165774697348),  # Kp
        np.float64(2.3774060038926006),  # Mq
        np.float64(2.0084875082416733),  # Nr
        np.float64(1.7833125190553447),  # CD1
        np.float64(3.0038035015047533),  # CD2
        np.float64(3.3744087862472125),  # CL_alpha
        np.float64(4.758327575663643),  # Ccf
        np.float64(4.3939000348832475e-05),  # xg
        np.float64(-5.9419714532515526e-08),  # yg
        np.float64(0.01998189357657294),  # zg
        np.float64(4.3963974916686584e-05),  # xb
        np.float64(-5.3176423097613663e-08),  # yb
        np.float64(2.745997252833115e-06),  # zb
        np.float64(0.7155780853693019),  # Kf
        np.float64(-2.302052889280203),  # Tf
        np.float64(-1.846855669716854),  # T1
        np.float64(-0.028331078374621312),  # T2n
        np.float64(-7.8601759239597415),  # K1
        np.float64(-6.131194168418518),  # K2n
        np.float64(-2.30221933770055),  # Tn
    ]),
    model_id="torpedo_cgb_28",
    metadata={
        "description": "torpedo_cgb_28 start: round-1 geodesic endpoint mapped (Xud dropped)",
        "source": "torpedo_cgb__s0 endpoint + parameter_map_cgb_28",
    },
)

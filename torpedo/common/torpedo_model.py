"""
Torpedo 6DOF dynamics with an explicit hydrodynamic coefficient vector.

Port of PythonVehicleSimulator/.../vehicles/torpedo.py (+ lib/gnc.py, lib/actuator.py)
for MBAM / relevon. Differences from the simulator:

  * Geometry-derived quantities (Lamb k-factors, time constants T_surge..., damping
    ratios, Cd, Hoerner coefficient, lift slope, ...) are replaced by ONE FREE
    COEFFICIENT PER PHYSICAL EFFECT (see PARAM_NAMES). At TRUE_PARAMS the model
    reproduces the simulator exactly (checked by check_port.py).
  * Built-in ties of the simulator (T_heave = T_sway, Z_wdot = Y_vdot, D scaled by M)
    are untied: each coefficient is independent.
  * Known quantities stay fixed: rigid-body mass and inertia, geometry, propeller
    KT/KQ curve, fin geometry, actuator time constants.
  * Backend agnostic: every function takes `xp` (numpy or jax.numpy). No in-place
    assignment, no Python branching on state; sqrt/atan2 guarded so gradients are
    finite at zero speed.
  * No ocean current (V_c = 0). Add per-record current nuisance parameters for real data.

State x (14):  [u v w p q r | phi theta psi | z | d_top d_bot d_star d_port]
Inputs:        prop rpm n(t) (measured, actual), fin commands (4, rad)
Outputs (10):  [u v w p q r phi theta psi z]  (DVL, gyro, AHRS, depth)
"""
import math
import numpy as np

# ---------------------------------------------------------------------------
# Fixed constants (identical to torpedo.py)
# ---------------------------------------------------------------------------
RHO = 1026.0
G = 9.81
L = 1.6
DIAM = 0.19
A_SEMI = L / 2
B_SEMI = DIAM / 2
S_REF = 0.7 * L * DIAM                       # reference area for lift/drag
AR = DIAM**2 / S_REF                         # aspect ratio used by forceLiftDrag
OSWALD_E = 0.7

MASS = 4 / 3 * math.pi * RHO * A_SEMI * B_SEMI**2
IX = (2 / 5) * MASS * B_SEMI**2
IY = (1 / 5) * MASS * (A_SEMI**2 + B_SEMI**2)
IZ = IY
WEIGHT = MASS * G
BUOY = WEIGHT                                # neutrally buoyant, CB at CO

# Fins: order [top rudder, bottom rudder, starboard stern, port stern]
S_FIN = 0.00665
FIN_X = -A_SEMI
FIN_C = 0.1
FIN_ANGLES = np.deg2rad(np.array([270.0, 90.0, 180.0, 0.0]))
FIN_SIN = np.sin(FIN_ANGLES)
FIN_COS = np.cos(FIN_ANGLES)
FIN_R = np.stack([np.full(4, FIN_X), FIN_COS * FIN_C, FIN_SIN * FIN_C], axis=1)  # (4,3)
FIN_IS_RUDDER = np.array([1.0, 1.0, 0.0, 0.0])
T_DELTA = 0.1
DELTA_MAX = np.deg2rad(15.0)

# Propeller (fixed KT/KQ curve: bench-testable, breaks the thrust/mass scale symmetry)
N_MAX = 1525.0
D_PROP = 0.14
WAKE = 0.944
JA_MAX = 0.6632
KT_0, KQ_0 = 0.4566, 0.0700
KT_MAX, KQ_MAX = 0.1798, 0.0312

# Crossflow strips
N_STRIPS = 20
DX_STRIP = L / N_STRIPS
X_STRIPS = -L / 2 + DX_STRIP / 2 + DX_STRIP * np.arange(N_STRIPS)

# Coriolis entries the simulator zeroes in C_A (torpedo.py lines 272-279)
CA_MASK = np.ones((6, 6))
for _i, _j in [(4, 0), (0, 4), (4, 2), (2, 4), (5, 0), (0, 5), (5, 1), (1, 5)]:
    CA_MASK[_i, _j] = 0.0

EPS = 1e-12

# ---------------------------------------------------------------------------
# Free coefficients
# ---------------------------------------------------------------------------
PARAM_NAMES = [
    "Xud", "Yvd", "Zwd", "Kpd", "Mqd", "Nrd",   # added mass / inertia (diag M_A)
    "Xu", "Yv", "Zw", "Kp", "Mq", "Nr",         # linear damping (diag D)
    "CD0",    # parasitic drag coefficient (axial quadratic drag)
    "CLa",    # body lift slope (heave force vs angle of attack)
    "Cd2D",   # crossflow drag coefficient (sway / yaw quadratic damping)
    "CLdr",   # rudder lift coefficient
    "CLds",   # stern-plane lift coefficient
    "zg",     # CG below CO (m): roll/pitch restoring, M_RB coupling
    "tprop",  # thrust deduction: thrust = (1 - tprop) * X_prop
    "kq",     # propeller roll-torque scale (sim uses 1/10)
]
N_PARAMS = len(PARAM_NAMES)
IDX = {n: i for i, n in enumerate(PARAM_NAMES)}

STATE_NAMES = ["u", "v", "w", "p", "q", "r", "phi", "theta", "psi", "z",
               "d_top", "d_bot", "d_star", "d_port"]
OUTPUT_IDX = list(range(10))
OUTPUT_NAMES = STATE_NAMES[:10]


def _hoerner(B, T):
    d1 = np.array([0.0109, 0.1766, 0.3530, 0.4519, 0.4728, 0.4929, 0.4933, 0.5585, 0.6464, 0.8336,
                   0.9880, 1.3081, 1.6392, 1.8600, 2.3129, 2.6000, 3.0088, 3.4508, 3.7379, 4.0031])
    d2 = np.array([1.9661, 1.9657, 1.8976, 1.7872, 1.5837, 1.2786, 1.2108, 1.0836, 0.9986, 0.8796,
                   0.8284, 0.7599, 0.6914, 0.6571, 0.6307, 0.5962, 0.5868, 0.5859, 0.5599, 0.5593])
    return float(np.interp(B / (2 * T), d1, d2))


def _hmtrx_np(r):
    S = np.array([[0, -r[2], r[1]], [r[2], 0, -r[0]], [-r[1], r[0], 0]])
    H = np.eye(6)
    H[0:3, 3:6] = S.T
    return H


def true_params():
    """Coefficient values at which this model equals torpedo.py (computed as torpedo.py does)."""
    zg = 0.02
    MRB = _hmtrx_np([0, 0, zg]).T @ np.diag([MASS, MASS, MASS, IX, IY, IZ]) @ _hmtrx_np([0, 0, zg])
    e = math.sqrt(1 - (B_SEMI / A_SEMI) ** 2)
    alpha_0 = (2 * (1 - e**2) / e**3) * (0.5 * math.log((1 + e) / (1 - e)) - e)
    beta_0 = 1 / e**2 - (1 - e**2) / (2 * e**3) * math.log((1 + e) / (1 - e))
    k1 = alpha_0 / (2 - alpha_0)
    k2 = beta_0 / (2 - beta_0)
    kp = e**4 * (beta_0 - alpha_0) / ((2 - e**2) * (2 * e**2 - (2 - e**2) * (beta_0 - alpha_0)))
    MA = np.array([MASS * k1, MASS * k2, MASS * k2, 0.3 * IX, kp * IY, kp * IY])
    M = MRB + np.diag(MA)
    w_roll = math.sqrt(WEIGHT * zg / M[3, 3])
    w_pitch = math.sqrt(WEIGHT * zg / M[4, 4])
    D = np.array([M[0, 0] / 20, M[1, 1] / 20, M[2, 2] / 20,
                  M[3, 3] * 2 * 0.3 * w_roll, M[4, 4] * 2 * 0.8 * w_pitch, M[5, 5] / 1.0])
    CD0 = 0.42 * math.pi * B_SEMI**2 / S_REF
    CLa = math.pi * AR / (1 + math.sqrt(1 + (AR / 2) ** 2))
    vals = list(MA) + list(D) + [CD0, CLa, _hoerner(DIAM, DIAM), 0.6, 0.6, zg, 0.1, 0.1]  # fin CL: make_data.FIN_CL
    return np.array(vals, dtype=float)


TRUE_PARAMS = true_params()

# ---------------------------------------------------------------------------
# Dynamics (backend agnostic)
# ---------------------------------------------------------------------------

def _skew(xp, a):
    z = xp.zeros_like(a[0])
    return xp.stack([xp.stack([z, -a[2], a[1]]),
                     xp.stack([a[2], z, -a[0]]),
                     xp.stack([-a[1], a[0], z])])


def _m2c(xp, M, nu):
    M = 0.5 * (M + M.T)
    d1 = M[0:3, 0:3] @ nu[0:3] + M[0:3, 3:6] @ nu[3:6]
    d2 = M[3:6, 0:3] @ nu[0:3] + M[3:6, 3:6] @ nu[3:6]
    S1, S2 = -_skew(xp, d1), -_skew(xp, d2)
    Z = xp.zeros((3, 3), dtype=S1.dtype)
    return xp.concatenate([xp.concatenate([Z, S1], axis=1),
                           xp.concatenate([S1, S2], axis=1)], axis=0)


def mass_matrices(xp, c):
    """Return (MRB, MA) for coefficient vector c (natural units)."""
    zg = c[IDX["zg"]]
    m, z0 = MASS, xp.zeros_like(zg)
    # H(r)^T diag(m,m,m,Ix,Iy,Iz) H(r) with r = [0,0,zg], written out
    MRB = xp.stack([
        xp.stack([m + z0, z0, z0, z0, m * zg, z0]),
        xp.stack([z0, m + z0, z0, -m * zg, z0, z0]),
        xp.stack([z0, z0, m + z0, z0, z0, z0]),
        xp.stack([z0, -m * zg, z0, IX + m * zg**2, z0, z0]),
        xp.stack([m * zg, z0, z0, z0, IY + m * zg**2, z0]),
        xp.stack([z0, z0, z0, z0, z0, IZ + z0]),
    ])
    MA = xp.diag(c[0:6])
    return MRB, MA


def forces(xp, c, nu, phi, theta, fins, n_rpm):
    """Generalized force vector (excluding M nu_dot) -> returns (M, f) with M nu_dot = f."""
    u, v, w = nu[0], nu[1], nu[2]
    r = nu[5]
    U2 = u * u + v * v + w * w
    U = xp.sqrt(U2 + EPS)

    MRB, MA = mass_matrices(xp, c)
    M = MRB + MA
    C = _m2c(xp, MRB, nu) + _m2c(xp, MA, nu) * CA_MASK

    # Linear damping, surge/sway faded out at speed (as in torpedo.py)
    fade = xp.exp(-3.0 * U)
    Dvec = c[6:12] * xp.stack([fade, fade, 1.0 + 0 * fade, 1.0 + 0 * fade, 1.0 + 0 * fade, 1.0 + 0 * fade])

    # Body lift / drag (forceLiftDrag); alpha = atan2(w, u) with a gradient-safe guard
    safe = U2 > 1e-10
    u_s = xp.where(safe, u, 1.0)
    w_s = xp.where(safe, w, 0.0)
    alpha = xp.arctan2(w_s, u_s)
    CL = c[IDX["CLa"]] * alpha
    CD = c[IDX["CD0"]] + CL**2 / (math.pi * OSWALD_E * AR)
    qS = 0.5 * RHO * (u * u + w * w) * S_REF    # U_xz^2: speed in the alpha plane (torpedo.py, 2026-11-23)
    Fd, Fl = qS * CD, qS * CL
    ca, sa = xp.cos(alpha), xp.sin(alpha)
    X_ld = ca * (-Fd) - sa * (-Fl)
    Z_ld = sa * (-Fd) + ca * (-Fl)

    # Crossflow drag (strip theory)
    vr = v + X_STRIPS * r
    ucf = xp.abs(vr) * vr
    k_cf = -0.5 * RHO * DIAM * c[IDX["Cd2D"]] * DX_STRIP
    Y_cf = k_cf * xp.sum(ucf)
    N_cf = k_cf * xp.sum(X_STRIPS * ucf)

    # Fins
    CLf = c[IDX["CLdr"]] * FIN_IS_RUDDER + c[IDX["CLds"]] * (1.0 - FIN_IS_RUDDER)
    ur2 = u * u + (v * FIN_SIN) ** 2 + (w * FIN_COS) ** 2        # (4,)
    f = 0.5 * RHO * S_FIN * CLf * fins * ur2
    Ff = xp.stack([-0.5 * RHO * S_FIN * CLf * fins**2 * ur2, FIN_SIN * f, -FIN_COS * f], axis=1)  # (4,3)
    Tf = xp.cross(FIN_R, Ff)
    tau_fin = xp.concatenate([xp.sum(Ff, axis=0), xp.sum(Tf, axis=0)])

    # Propeller (n already the actual rpm)
    n = xp.clip(n_rpm, -N_MAX, N_MAX)
    nr = n / 60.0
    Va = WAKE * U
    fwd = nr > 0
    X_prop = RHO * D_PROP**4 * (KT_0 * xp.abs(nr) * nr
                                + xp.where(fwd, (KT_MAX - KT_0) / JA_MAX * (Va / D_PROP) * xp.abs(nr), 0.0))
    K_prop = RHO * D_PROP**5 * (KQ_0 * xp.abs(nr) * nr
                                + xp.where(fwd, (KQ_MAX - KQ_0) / JA_MAX * (Va / D_PROP) * xp.abs(nr), 0.0))

    # Restoring (W = B, CB at CO)
    zgW = c[IDX["zg"]] * WEIGHT
    g4 = zgW * xp.cos(theta) * xp.sin(phi)
    g5 = zgW * xp.sin(theta)

    zero = 0.0 * u
    tau_ext = xp.stack([
        (1 - c[IDX["tprop"]]) * X_prop + X_ld,
        Y_cf + zero,
        Z_ld,
        c[IDX["kq"]] * K_prop - g4,
        -g5 + zero,
        N_cf + zero,
    ]) + tau_fin
    f_tot = tau_ext - C @ nu - Dvec * nu
    return M, f_tot


def kinematics(xp, nu, phi, theta):
    """d/dt [phi, theta, psi, z]."""
    cphi, sphi, cth, sth = xp.cos(phi), xp.sin(phi), xp.cos(theta), xp.sin(theta)
    p, q, r = nu[3], nu[4], nu[5]
    phid = p + sphi * sth / cth * q + cphi * sth / cth * r
    thd = cphi * q - sphi * r
    psid = sphi / cth * q + cphi / cth * r
    zd = -sth * nu[0] + cth * sphi * nu[1] + cth * cphi * nu[2]
    return xp.stack([phid, thd, psid, zd])


def rhs_full(xp, x, c, n_rpm, fin_cmd):
    """dx/dt for the 14-state model, coefficients c in natural units."""
    nu, phi, theta, fins = x[0:6], x[6], x[7], x[10:14]
    M, f = forces(xp, c, nu, phi, theta, fins, n_rpm)
    nud = xp.linalg.solve(M, f)
    etad = kinematics(xp, nu, phi, theta)
    findot = (xp.clip(fin_cmd, -DELTA_MAX, DELTA_MAX) - fins) / T_DELTA
    return xp.concatenate([nud, etad, findot])


def euler_step_like_sim(x, c, n_rpm, fin_cmd, dt):
    """One step reproducing mainLoop.simulate exactly (numpy only): nu first, then eta with new nu."""
    nu, phi, theta, fins = x[0:6], x[6], x[7], x[10:14]
    M, f = forces(np, c, nu, phi, theta, fins, n_rpm)
    nu_new = nu + dt * np.linalg.solve(M, f)
    etad = kinematics(np, nu_new, phi, theta)
    fins_new = np.clip(fins + dt * (fin_cmd - fins) / T_DELTA, -DELTA_MAX, DELTA_MAX)
    return np.concatenate([nu_new, x[6:10] + dt * etad, fins_new])

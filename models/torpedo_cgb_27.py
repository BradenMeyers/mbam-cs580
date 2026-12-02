"""
torpedo_cgb_27: torpedo_cgb_28 with Zw removed (MBAM round 2: geodesic boundary Zw -> 0).

torpedo_cgb_28: torpedo_cgb with Xud removed (MBAM round 1: geodesic boundary Xud -> 0, tau = 0.94; surge
forces Xu, CD1, CD2, T1, T2n rescaled by m/(m+Xud), -0.027 in log, to compensate). Otherwise identical to torpedo_cgb.

torpedo_cgb: torpedo_cg with BOTH the CG and the CB position free (no assumption that the CB is at the origin).

Origin (CO): a fixed hull reference point on the centreline. Hull lift/drag act there, the crossflow strips are
centred on it, the thrust line passes through it, and the fins sit at x = -L/2 from it. (In the simulator this is
its CO, which is also where its CB sits: r_bb = 0.) The CG r_g and CB r_b are both measured from this point.

Identifiability of r_g vs r_b: with B = W the restoring vector depends only on r_g - r_b (the statics). r_g also
enters the rigid-body mass matrix M_RB = H(r_g)^T M_CG H(r_g) (and through it the Coriolis term): the lever arm
between the CG and the line where thrust and hull forces act. r_b appears nowhere else, so r_b is separated from
r_g only through those M_RB coupling terms. Expect a sloppy direction "r_g and r_b move together", not an exact
zero eigenvalue. B = W (neutral buoyancy) is still assumed.

    M nu_dot + C(nu) nu + D nu = tau_liftdrag + tau_crossflow + tau_fins + tau_prop - g(eta)

State x (15)   [u v w p q r | phi theta psi | z | d_top d_bot d_star d_port | n]
               body velocities at the origin, Euler angles, depth (down), fin angles (rad), prop rpm
Inputs         record["rpm_cmd"], record["fin_cmd"] (4): commands, zero-order hold on record["t_in"]
Outputs (11)   [u v w p q r phi theta psi z n] at record["t"], time-major, flattened
               (DVL, gyro, AHRS, depth sensor, prop rpm feedback). Fin angles are NOT measured.

Parameters (27)
  mass        Yvd Zwd            added mass (kg) in sway and heave (none in surge); rigid-body mass M_RIGID is FIXED
              Ixx Iyy Izz        rotational inertia about the CG, rigid + added (kg m^2)
  damping     Xu Yv Kp Mq Nr     linear damping (no linear heave damping: Zw = 0)
  lift/drag   CD1 CD2 CL_alpha   hull lift and drag in the x-z plane (form of Fossen's forceLiftDrag), with
                                 rho, areas and coefficients lumped:  alpha = atan2(w, u), U_xz^2 = u^2 + w^2
                                 drag = (CD1 + CD2 alpha^2) U_xz^2      lift = CL_alpha alpha U_xz^2
              Ccf                crossflow drag per unit length, strip theory along the hull:
                                 dY = -Ccf |v + x r| (v + x r) dx,  dN = x dY
  CG, CB      xg yg zg           CG position relative to the origin (m, identity transform: any sign)
              xb yb zb           CB position relative to the origin (m, identity).  B = W (neutral);
                                 stable when zg - zb > 0
  fins        Kf                 lumped 1/2 rho A C_L, same for all four fins
              Tf                 fin servo time constant (s)
  thruster    T1 T2n             thrust      X = T1 n|n| - T2n U |n|     (n in rev/s)
              K1 K2n             roll torque K = K1 n|n| - K2n U |n|
              Tn                 prop speed time constant (s)
  (T2 = -T2n and K2 = -K2n: written as positive numbers so they can be log-transformed)

Fixed: g, rigid-body mass M_RIGID and weight W = M_RIGID g, hull length (crossflow strips), fin and
propeller positions relative to the origin. Water density is folded into the lumped force coefficients.
Why the rigid-body mass is fixed: only accelerations are observed, so scaling every mass, inertia,
damping and force coefficient (and the CG-CB offset) by the same factor leaves the motion unchanged. With the mass
free the FIM has an exact zero eigenvalue; a fixed mass sets the scale.

Mass matrix about the origin (Fossen): M = H(r_g)^T diag(m, m, m, Ixx, Iyy, Izz) H(r_g) + diag(0, Yvd, Zwd, 0, 0, 0)
Coriolis has no parameters: C = C_RB + C_A built from M with Fossen's m2c. The Munk-type added-mass
entries of C_A are left out, as in the simulator.
"""
from jax import config
config.update("jax_enable_x64", True)

from functools import cached_property

import jax
import jax.numpy as jnp
import numpy as np

########################### Relevon model interface ############################
parameter_names = ["Yvd", "Zwd", "Ixx", "Iyy", "Izz",
                   "Xu", "Yv", "Kp", "Mq", "Nr",
                   "CD1", "CD2", "CL_alpha", "Ccf",
                   "xg", "yg", "zg", "xb", "yb", "zb",
                   "Kf", "Tf",
                   "T1", "T2n", "K1", "K2n", "Tn"]
n_params = len(parameter_names)
kwargs = dict(autodiff="jax")
POSITIONS = ("xg", "yg", "zg", "xb", "yb", "zb")
parameter_transforms = ["identity" if p in POSITIONS else "log" for p in parameter_names]
################################################################################

# ------------------------------------------------------------------ constants
G = 9.81                                       # gravity (m/s^2)
L = 1.6                                        # hull length (m): crossflow strips, fin position
M_RIGID = 31.0294                              # rigid-body mass (kg), fixed
W = M_RIGID * G                                # weight = buoyancy (N)

# Crossflow strips along the hull (x relative to the origin)
N_STRIP = 20
DX = L / N_STRIP
X_STRIP = -L / 2 + DX / 2 + DX * np.arange(N_STRIP)

# Fins at the tail, 0.1 m off the centreline: top, bottom, starboard, port
FIN_ANGLE = np.deg2rad([270.0, 90.0, 180.0, 0.0])
FIN_SIN, FIN_COS = np.sin(FIN_ANGLE), np.cos(FIN_ANGLE)
FIN_POS = np.stack([np.full(4, -L / 2), 0.1 * FIN_COS, 0.1 * FIN_SIN], axis=1)   # (4, 3)
FIN_MAX = np.deg2rad(15.0)                     # fin command limit (rad)
N_MAX = 1525.0              # rpm command limit (rev/min)  
# Propeller on the centreline: thrust along x through the origin (no moment about the origin; about the CG it acts through M_RB).

# Added-mass Coriolis entries left out (Munk moments and pitch-surge/heave terms)
CA_KEEP = np.ones((6, 6))
for i, j in [(4, 0), (0, 4), (4, 2), (2, 4), (5, 0), (0, 5), (5, 1), (1, 5)]:
    CA_KEEP[i, j] = 0.0

OUT_IDX = jnp.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 14])
IS_LOG = np.array([t == "log" for t in parameter_transforms])


# ------------------------------------------------------------------ model
def skew(a):
    return jnp.array([[0.0, -a[2], a[1]],
                      [a[2], 0.0, -a[0]],
                      [-a[1], a[0], 0.0]])


def coriolis(M, nu):
    """C(nu) from a symmetric 6x6 mass matrix: Fossen's m2c."""
    d1 = M[0:3, 0:3] @ nu[0:3] + M[0:3, 3:6] @ nu[3:6]
    d2 = M[3:6, 0:3] @ nu[0:3] + M[3:6, 3:6] @ nu[3:6]
    return jnp.block([[jnp.zeros((3, 3)), -skew(d1)], [-skew(d1), -skew(d2)]])


class Params:
    """Parameters in natural units as attributes (p.Xu, p.zg, ...) plus derived quantities."""

    def __init__(self, theta):
        values = jnp.where(IS_LOG, jnp.exp(theta), theta)
        for name, value in zip(parameter_names, values):
            setattr(self, name, value)

    @property
    def r_g(self):
        """CG position relative to the origin (m)."""
        return jnp.array([self.xg, self.yg, self.zg])

    @property
    def r_b(self):
        """CB position relative to the origin (m)."""
        return jnp.array([self.xb, self.yb, self.zb])

    @cached_property
    def M_rb(self):
        """Rigid-body mass matrix about the origin: CG offset r_g, inertia about the CG (Fossen's H(r_g))."""
        S = skew(self.r_g)
        Ig = jnp.diag(jnp.array([self.Ixx, self.Iyy, self.Izz]))
        return jnp.block([[M_RIGID * jnp.eye(3), -M_RIGID * S],
                          [M_RIGID * S, Ig - M_RIGID * S @ S]])

    @cached_property
    def M_a(self):
        """Added-mass matrix about the origin (rotational added inertia is lumped into Ixx, Iyy, Izz)."""
        return jnp.diag(jnp.array([0.0, self.Yvd, self.Zwd, 0.0, 0.0, 0.0]))

    @cached_property
    def M_inv(self):
        return jnp.linalg.inv(self.M_rb + self.M_a)


def rhs(x, p, n_cmd, fin_cmd):
    nu, phi, theta, fins, n = x[0:6], x[6], x[7], x[10:14], x[14]
    u, v, w, pr, q, r = nu
    U = jnp.sqrt(u**2 + v**2 + w**2 + 1e-12)

    # Coriolis and linear damping
    C = coriolis(p.M_rb, nu) + CA_KEEP * coriolis(p.M_a, nu)
    D = jnp.array([p.Xu, p.Yv, 0.0, p.Kp, p.Mq, p.Nr])

    # Hull lift and drag in the x-z plane (flow axes -> body axes through alpha), acting at the origin
    Uxz2 = u**2 + w**2
    u_safe = jnp.where(Uxz2 > 1e-12, u, 1.0)          # atan2 has no gradient at u = w = 0
    alpha = jnp.arctan2(w, u_safe)
    F_drag = (p.CD1 + p.CD2 * alpha**2) * Uxz2
    F_lift = p.CL_alpha * alpha * Uxz2
    ca, sa = jnp.cos(alpha), jnp.sin(alpha)
    tau_liftdrag = jnp.array([-ca * F_drag + sa * F_lift, 0.0, -sa * F_drag - ca * F_lift, 0.0, 0.0, 0.0])

    # Crossflow drag, strips along the hull (Ccf)
    v_strip = v + X_STRIP * r
    f_strip = -p.Ccf * DX * jnp.abs(v_strip) * v_strip
    tau_crossflow = jnp.array([0.0, f_strip.sum(), 0.0, 0.0, 0.0, (f_strip * X_STRIP).sum()])

    # Restoring forces about the origin (B = W, CG at r_g, CB at r_b): only r_g - r_b enters
    xg, yg, zg = p.r_g - p.r_b
    sphi, cphi, sth, cth = jnp.sin(phi), jnp.cos(phi), jnp.sin(theta), jnp.cos(theta)
    g = W * jnp.array([0.0, 0.0, 0.0,
                       -yg * cth * cphi + zg * cth * sphi,
                       zg * sth + xg * cth * cphi,
                       -xg * cth * sphi - yg * sth])

    # Fins: lift  Kf * delta * U_f^2  normal to the fin, drag  -Kf * delta^2 * U_f^2  along x
    Uf2 = u**2 + (v * FIN_SIN) ** 2 + (w * FIN_COS) ** 2
    lift = p.Kf * fins * Uf2
    F_fin = jnp.stack([-p.Kf * fins**2 * Uf2, FIN_SIN * lift, -FIN_COS * lift], axis=1)   # (4, 3)
    tau_fins = jnp.concatenate([F_fin.sum(0), jnp.cross(FIN_POS, F_fin).sum(0)])

    # Thruster (n in rpm in the state, rev/s in the force law)
    ns = n / 60.0
    X_prop = p.T1 * jnp.abs(ns) * ns - p.T2n * U * jnp.abs(ns)
    K_prop = p.K1 * jnp.abs(ns) * ns - p.K2n * U * jnp.abs(ns)
    tau_prop = jnp.array([X_prop, 0.0, 0.0, K_prop, 0.0, 0.0])

    tau = tau_liftdrag + tau_crossflow + tau_fins + tau_prop - g
    nu_dot = p.M_inv @ (tau - C @ nu - D * nu)

    # Kinematics: Euler angle rates and depth rate
    eta_dot = jnp.array([pr + sphi * sth / cth * q + cphi * sth / cth * r,
                         cphi * q - sphi * r,
                         sphi / cth * q + cphi / cth * r,
                         -sth * u + cth * sphi * v + cth * cphi * w])

    # Actuators: first-order lags
    fin_dot = (jnp.clip(fin_cmd, -FIN_MAX, FIN_MAX) - fins) / p.Tf
    n_dot = jnp.array([(jnp.clip(n_cmd, 0, N_MAX) - n) / p.Tn])
    return jnp.concatenate([nu_dot, eta_dot, fin_dot, n_dot])


################################# Relevon hook #################################
def predict_record(params, record):
    """Fixed-step RK4 on the 50 Hz input grid (inputs held over each step); outputs at record['t']."""
    p = Params(jnp.asarray(params))
    t_in = jnp.asarray(record["t_in"])
    h = t_in[1] - t_in[0]

    def step(x, inputs):
        n_cmd, fin_cmd = inputs
        k1 = rhs(x, p, n_cmd, fin_cmd)
        k2 = rhs(x + 0.5 * h * k1, p, n_cmd, fin_cmd)
        k3 = rhs(x + 0.5 * h * k2, p, n_cmd, fin_cmd)
        k4 = rhs(x + h * k3, p, n_cmd, fin_cmd)
        x_next = x + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        return x_next, x_next

    x0 = jnp.asarray(record["x0"])
    inputs = (jnp.asarray(record["rpm_cmd"])[:-1], jnp.asarray(record["fin_cmd"])[:-1])
    _, traj = jax.lax.scan(step, x0, inputs)
    traj = jnp.concatenate([x0[None, :], traj])
    stride = (t_in.shape[0] - 1) // (jnp.asarray(record["t"]).shape[0] - 1)
    return traj[::stride][:, OUT_IDX].ravel()
################################################################################

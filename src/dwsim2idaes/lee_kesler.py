"""Lee-Kesler enthalpy and entropy departures.

B. I. Lee and M. G. Kesler, "A generalized thermodynamic correlation based on
three-parameter corresponding states", AIChE J. 21 (1975) 510-527: the equation of
state, its constants for the simple fluid and for n-octane, the departure functions
and the pseudo-critical mixing rules.  DWSIM's activity-coefficient packages use this
model for the enthalpies of both phases unless the user picks another one.

The equation is implicit in the density, so the model needs a density variable and an
equation per phase and reference fluid.  The smooth VLE formulation evaluates both
phases at every stream, also the one that is absent there, whose root need not exist.
:func:`limited_state` therefore keeps temperature and pressure inside the region in
which the phase can exist, metastable states included; then there is always exactly
one root on the branch.  States of phases that are present are not changed by it, and
:func:`root_error` tells when one is.  All functions but :func:`density` and
:func:`root_error` accept floats and Pyomo expressions.
"""
from __future__ import annotations

from typing import Dict, Tuple

from pyomo.environ import exp, log

from .correlations import smooth_max, smooth_min

R_DWSIM = 8.314             # J/mol/K as DWSIM rounds it; reproduces its enthalpies to 0.1 J/mol
OMEGA_REF = 0.3978          # acentric factor of n-octane, the reference fluid

# Constants of the paper, and per fluid three fits to the numerical solution of its
# equation (the first two for the liquid, the third for the vapour):
#   y_liq   reduced density of the saturated liquid, powers of (1 - T)^(1/3)
#   p_liq   P/T where the liquid branch ends (spinodal), highest power of T first
#   p_vap   the same for the vapour branch, relative to -1/(4*B)
SIMPLE = dict(
    b=(0.1181193, 0.265728, 0.154790, 0.030323), c=(0.0236744, 0.0186984, 0.0, 0.042724),
    d=(0.155488e-4, 0.623689e-4), beta=0.65392, gamma=0.060167,
    y_liq=(5.602, -15.452, 79.343, -120.268, 66.823), p_liq=(-48.65, 104.13, -54.48),
    p_vap=(1.839, -3.026, 1.760, 0.733))
REFERENCE = dict(
    b=(0.2026579, 0.331511, 0.027655, 0.203488), c=(0.0313385, 0.0503618, 0.016901, 0.041577),
    d=(0.48736e-4, 0.0740336e-4), beta=1.226, gamma=0.03754,
    y_liq=(1.351, 32.562, -84.159, 122.089, -59.219), p_liq=(-81.49, 173.12, -90.63),
    p_vap=(2.391, -3.794, 2.167, 0.637))
T_LIQ_MAX = 0.98            # reduced temperature up to which the liquid branch is followed
Y_LIQ_MIN = 4.0             # below every density of the liquid branches up to T_LIQ_MAX
FLUIDS = {"simple": SIMPLE, "reference": REFERENCE}


def _poly(coeffs, x):
    """Horner's rule, highest power first."""
    out = 0.0
    for c in coeffs:
        out = out * x + c
    return out


def _virial(f, T):
    b1, b2, b3, b4 = f["b"]
    c1, c2, c3, c4 = f["c"]
    d1, d2 = f["d"]
    return b1 - b2 / T - b3 / T**2 - b4 / T**3, c1 - c2 / T + c3 / T**3, d1 + d2 / T, c4 / T**3


def p_over_t(f, T, y):
    """``P/T`` at the reduced density ``y = 1/V``."""
    B, C, D, c4 = _virial(f, T)
    q = f["gamma"] * y**2
    return y + B * y**2 + C * y**3 + D * y**6 + c4 * exp(-q) * y**3 * (f["beta"] + q)


def _dp_over_t(f, T, y):
    B, C, D, c4 = _virial(f, T)
    q = f["gamma"] * y**2
    return (1.0 + 2.0 * B * y + 3.0 * C * y**2 + 6.0 * D * y**5
            + c4 * exp(-q) * y**2 * (3.0 * f["beta"] + 5.0 * q - 2.0 * q * (f["beta"] + q)))


def limited_state(f, phase: str, T, pt):
    """Reduced ``(T, P/T)`` moved to the end of the liquid or vapour branch if it lies beyond it."""
    if phase == "Liq":
        T = smooth_min(T, T_LIQ_MAX, 1e-8)
        return T, smooth_max(pt, _poly(f["p_liq"], T) + 0.02, 1e-8)
    limit = 0.97 * _poly(f["p_vap"], smooth_min(T, 1.3, 1e-4)) / smooth_max(-4.0 * _virial(f, T)[0], 0.02, 1e-6)
    return T, smooth_min(pt, limit, 1e-8)


def density(f, phase: str, T: float, pt: float) -> float:
    """Reduced density on the branch at a :func:`limited_state`.

    Newton's method.  ``P/T`` is convex in the density on the liquid branch and concave
    on the vapour branch below the critical temperature, so it converges from any start
    on the branch: from the saturated liquid, and from the virial equation cut after B,
    which lies below the root.
    """
    if phase == "Liq":
        y = _poly(reversed(f["y_liq"]), (1.0 - T) ** (1.0 / 3.0))
    else:
        y = 2.0 * pt / (1.0 + max(1.0 + 4.0 * _virial(f, T)[0] * pt, 0.02) ** 0.5)
    for _ in range(60):
        step = (pt - p_over_t(f, T, y)) / _dp_over_t(f, T, y)
        y += step
        if abs(step) < 1e-12 * y:
            break
    return y


def reduced_departures(f, T, pt, y):
    """``((H - H_ig)/(R*Tc), (S - S_ig)/R)`` of one fluid at reduced ``T``, ``P/T`` and density ``y``."""
    b1, b2, b3, b4 = f["b"]
    c1, c2, c3, c4 = f["c"]
    d1, d2 = f["d"]
    beta, q = f["beta"], f["gamma"] * y**2
    Z = pt / y
    E = c4 / (2.0 * T**3 * f["gamma"]) * (beta + 1.0 - (beta + 1.0 + q) * exp(-q))
    h = (T * (Z - 1.0 + 3.0 * E) - (b2 + 2.0 * b3 / T + 3.0 * b4 / T**2) * y
         - (c2 - 3.0 * c3 / T**2) * y**2 / 2.0 + d2 * y**5 / 5.0)
    s = (log(Z) - (b1 + b3 / T**2 + 2.0 * b4 / T**3) * y - (c1 - 2.0 * c3 / T**3) * y**2 / 2.0
         - d1 * y**5 / 5.0 + 2.0 * E)
    return h, s


def pseudo_critical(x: Dict[str, object], crit: Dict[str, Tuple[float, float, float]]):
    """``(Tc, Vc, omega)`` of a mixture from ``crit = {j: (Tc, Pc, omega)}``; ``Vc`` in K/Pa, over R."""
    names = list(x)
    v = {j: (0.2905 - 0.085 * crit[j][2]) * crit[j][0] / crit[j][1] for j in names}
    vc = tv = 0.0
    for n, j in enumerate(names):
        for k in names[n:]:
            vjk = (v[j] ** (1.0 / 3.0) + v[k] ** (1.0 / 3.0)) ** 3 / 8.0 * (1.0 if j == k else 2.0)
            vc = vc + x[j] * x[k] * vjk
            tv = tv + x[j] * x[k] * (vjk * (crit[j][0] * crit[k][0]) ** 0.5)
    return tv / vc, vc, sum(x[j] * crit[j][2] for j in names)


def reduced_p_over_t(T, P, vc, omega):
    """Reduced pressure over reduced temperature: ``Pc = (0.2905 - 0.085*omega)*R*Tc/Vc``."""
    return P * vc / ((0.2905 - 0.085 * omega) * T)


def departures(phase: str, T: float, P: float, x: Dict[str, float], crit: Dict[str, Tuple[float, float, float]]):
    """``(H - H_ig, S - S_ig)`` in J/mol and J/mol/K at ``T`` (K), ``P`` (Pa) and mole fractions ``x``.

    ``S_ig`` is the ideal-gas entropy at the same pressure; ``phase`` is ``"Liq"`` or ``"Vap"``.
    """
    tc, vc, w = pseudo_critical(x, crit)
    out = []
    for f in FLUIDS.values():
        t, pt = limited_state(f, phase, T / tc, reduced_p_over_t(T, P, vc, w))
        out.append(reduced_departures(f, t, pt, density(f, phase, t, pt)))
    return mix(T / tc, T, w, *out)


def mix(tr, T, omega, simple, reference):
    """``(H - H_ig, S - S_ig)`` in SI units from the reduced departures of the two fluids."""
    f = omega / OMEGA_REF
    return (R_DWSIM * T / tr * (simple[0] + f * (reference[0] - simple[0])),
            R_DWSIM * (simple[1] + f * (reference[1] - simple[1])))


def root_error(phase: str, T: float, P: float, x: Dict[str, float],
               crit: Dict[str, Tuple[float, float, float]]) -> float:
    """Largest relative error of the two reduced densities as roots of the equation of state.

    Practically zero where the phase exists.  Large if the state lies beyond the end of
    its branch, where the departures are those at the end of the branch.
    """
    tc, vc, w = pseudo_critical(x, crit)
    t, pt, worst = T / tc, reduced_p_over_t(T, P, vc, w), 0.0
    for f in FLUIDS.values():
        y = density(f, phase, *limited_state(f, phase, t, pt))
        worst = max(worst, abs((pt - p_over_t(f, t, y)) / (_dp_over_t(f, t, y) * y)))
    return worst

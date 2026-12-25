"""Liquid molar volume of a translated property package, evaluated outside IDAES.

The code generator uses it to compare the volume the converted model will have
with the liquid density stored in the DWSIM file (see ``codegen._pump``). It
follows the same equations as the IDAES model: the liquid root of the cubic
equation of state, or an ideal mixture of the compounds' density correlations.
"""
from __future__ import annotations

import math
from typing import Dict, Optional

import numpy as np

from . import correlations as corr
from .thermo import CUBIC_MODELS

GAS_CONSTANT = 8.314462618      # J/mol/K, the value IDAES uses

# Omega_a, Omega_b, u, w of P = RT/(V-b) - a/(V^2 + u b V + w b^2)
_CUBIC = {
    "PR": (0.45724, 0.07780, 2.0, -1.0),
    "PR78": (0.45724, 0.07780, 2.0, -1.0),
    "SRK": (0.42748, 0.08664, 1.0, 0.0),
}


def _alpha_slope(model: str, omega: float) -> float:
    if model == "SRK":
        return 0.48 + 1.574 * omega - 0.176 * omega**2
    if model == "PR78" and omega > 0.491:
        return 0.379642 + 1.48503 * omega - 0.164423 * omega**2 + 0.016666 * omega**3
    return 0.37464 + 1.54226 * omega - 0.26992 * omega**2


def liquid_molar_volume(spec: dict, x: Dict[str, float], T: float, P: float) -> Optional[float]:
    """Molar volume (m3/mol) of a liquid with mole fractions ``x``; None if it has none.

    ``spec`` is a :func:`~dwsim2idaes.thermo.thermo_spec` dictionary and ``x`` is
    keyed like its components.
    """
    if spec["model"] == "IAPWS95":
        return None             # steam tables: the converted model uses the density of IAPWS-95 itself
    comps = spec["components"]
    x = {k: v for k, v in x.items() if k in comps and v > 0.0}
    tot = sum(x.values())
    if not (tot > 0.0 and T > 0.0 and P > 0.0):
        return None
    x = {k: v / tot for k, v in x.items()}
    if spec["model"] not in _CUBIC:
        if spec["model"] in CUBIC_MODELS:
            return None         # a cubic equation this function does not know
        v = 0.0
        for k, xk in x.items():
            c = comps[k]
            rho = float(corr.dens_liq_value(c["dens_liq"], T, c["tc"], c["pc"]))
            if not (math.isfinite(rho) and rho > 0.0):
                return None
            v += xk / rho
        return v
    om_a, om_b, u, w = _CUBIC[spec["model"]]
    a, b = {}, {}
    for k in x:
        tc, pc = comps[k]["tc"], comps[k]["pc"]
        m = _alpha_slope(spec["model"], comps[k]["omega"])
        a[k] = om_a * (GAS_CONSTANT * tc) ** 2 / pc * (1.0 + m * (1.0 - math.sqrt(T / tc))) ** 2
        b[k] = om_b * GAS_CONSTANT * tc / pc
    kij = spec.get("kij", {})
    a_mix = sum(x[i] * x[j] * math.sqrt(a[i] * a[j])
                * (1.0 - kij.get(f"{i}|{j}", kij.get(f"{j}|{i}", 0.0))) for i in x for j in x)
    b_mix = sum(x[k] * b[k] for k in x)
    A = a_mix * P / (GAS_CONSTANT * T) ** 2
    B = b_mix * P / (GAS_CONSTANT * T)
    roots = np.roots([1.0, -(1.0 + B - u * B), A + w * B**2 - u * B - u * B**2,
                      -(A * B + w * B**2 + w * B**3)])
    real = sorted(r.real for r in roots if abs(r.imag) < 1e-9 * max(1.0, abs(r.real)) and r.real > B)
    return real[0] * GAS_CONSTANT * T / P if real else None

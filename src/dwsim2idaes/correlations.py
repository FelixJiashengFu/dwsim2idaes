"""DWSIM / ChemSep temperature-dependent property correlations.

:func:`eval_eq` mirrors ``PropertyPackage.CalcCSTDepProp`` in the DWSIM source.
It is written with Pyomo's ``exp``/``log`` so the same code evaluates plain
floats (for checks and fitting) and builds Pyomo expressions (for the model).
"""
from __future__ import annotations

import math
from typing import Sequence, Tuple

import numpy as np
from pyomo.environ import exp, log

R_GAS = 8.314462618  # J/mol/K

SUPPORTED_EQS = {
    1, 2, 3, 4, 5, 6, 10, 11, 12, 13, 14, 15, 16, 17, 100, 101, 102, 103, 104, 105, 106, 115, 119,
    207, 208,
}


class CorrelationError(Exception):
    pass


def is_int_eq(eq) -> bool:
    try:
        int(str(eq).strip())
        return True
    except (TypeError, ValueError):
        return False


def eval_eq(eq, A, B, C, D, E, T, Tc=None):
    """Evaluate DWSIM equation number ``eq`` at ``T`` (float or Pyomo expr)."""
    n = int(str(eq).strip())
    if n == 1:
        return A
    if n == 2:
        return A + B * T
    if n == 3:
        return A + B * T + C * T**2
    if n == 4:
        return A + B * T + C * T**2 + D * T**3
    if n in (5, 100):
        return A + B * T + C * T**2 + D * T**3 + E * T**4
    if n == 6:
        return A + B * T + C * T**2 + D * T**3 + E / T**2
    if n in (10, 207):
        return exp(A - B / (T + C))
    if n == 11:
        return math.exp(A)
    if n == 12:
        return exp(A + B * T)
    if n == 13:
        return exp(A + B * T + C * T**2)
    if n == 14:
        return exp(A + B * T + C * T**2 + D * T**3)
    if n == 15:
        return exp(A + B * T + C * T**2 + D * T**3 + E * T**4)
    if n == 16:
        return A + exp(B / T + C + D * T + E * T**2)
    if n == 17:
        return A + exp(B + C * T + D * T**2 + E * T**3)
    if n == 101:
        return exp(A + B / T + C * log(T) + D * T**E)
    if n == 102:
        return A * T**B / (1 + C / T + D / T**2)
    if n == 103:
        return A + B * exp(-C / (T**D))
    if n == 104:
        return A + B / T + C / T**2 + D / T**8 + E / T**9
    if n == 105:
        return A / (B ** (1 + (1 - T / C) ** D))
    if n == 106:
        if not Tc:
            raise CorrelationError("equation 106 needs the critical temperature")
        Tr = T / Tc
        return A * (1 - Tr) ** (B + C * Tr + D * Tr**2 + E * Tr**3)
    if n == 115:
        return exp(A + B / T + C * log(T) + D * T**2 + E / T**2)
    if n == 119:
        return exp(A / T + B + C * T + D * T**2 + E * log(T))
    if n == 208:
        return 10 ** (A - B / (T + C))
    raise CorrelationError(f"DWSIM temperature equation {n} is not supported")


def smooth_min(a, b, eps=1e-2):
    """Smooth ``min(a, b)``; works for floats and Pyomo expressions."""
    return 0.5 * (a + b - ((a - b) ** 2 + eps) ** 0.5)


def smooth_max(a, b, eps=1e-2):
    """Smooth ``max(a, b)``; works for floats and Pyomo expressions."""
    return 0.5 * (a + b + ((a - b) ** 2 + eps) ** 0.5)


def eval_eq_dT(eq, A, B, C, D, E, T, Tc=None):
    """Exact analytic temperature derivative ``d/dT eval_eq(eq, A..E, T, Tc)``."""
    n = int(str(eq).strip())
    if n == 1:
        return 0.0 * T
    if n == 2:
        return B + 0.0 * T
    if n == 3:
        return B + 2.0 * C * T
    if n == 4:
        return B + 2.0 * C * T + 3.0 * D * T**2
    if n in (5, 100):
        return B + 2.0 * C * T + 3.0 * D * T**2 + 4.0 * E * T**3
    if n == 6:
        return B + 2.0 * C * T + 3.0 * D * T**2 - 2.0 * E / T**3
    if n in (10, 207):
        return exp(A - B / (T + C)) * (B / (T + C) ** 2)
    if n == 11:
        return 0.0 * T
    if n == 12:
        return exp(A + B * T) * B
    if n == 13:
        return exp(A + B * T + C * T**2) * (B + 2.0 * C * T)
    if n == 14:
        return exp(A + B * T + C * T**2 + D * T**3) * (B + 2.0 * C * T + 3.0 * D * T**2)
    if n == 15:
        return exp(A + B * T + C * T**2 + D * T**3 + E * T**4) * (
            B + 2.0 * C * T + 3.0 * D * T**2 + 4.0 * E * T**3
        )
    if n == 16:
        return exp(B / T + C + D * T + E * T**2) * (-B / T**2 + D + 2.0 * E * T)
    if n == 17:
        return exp(B + C * T + D * T**2 + E * T**3) * (C + 2.0 * D * T + 3.0 * E * T**2)
    if n == 101:
        y = exp(A + B / T + C * log(T) + D * T**E)
        dterm = D * E * T ** (E - 1.0) if (D != 0.0 and E != 0.0) else 0.0
        return y * (-B / T**2 + C / T + dterm)
    if n == 102:
        denom = 1.0 + C / T + D / T**2
        ddenom = -C / T**2 - 2.0 * D / T**3
        num = A * T**B
        dnum = A * B * T ** (B - 1.0) if B != 0.0 else 0.0
        return (dnum * denom - num * ddenom) / (denom**2)
    if n == 103:
        return B * exp(-C / (T**D)) * (C * D * T ** (-D - 1.0))
    if n == 104:
        return -B / T**2 - 2.0 * C / T**3 - 8.0 * D / T**9 - 9.0 * E / T**10
    if n == 105:
        u = 1.0 - T / C
        e = 1.0 + u**D
        de_dT = -D * (u ** (D - 1.0)) / C
        return -(A / (B**e)) * log(B) * de_dT
    if n == 106:
        if not Tc:
            raise CorrelationError("equation 106 needs the critical temperature")
        Tr = T / Tc
        u = 1.0 - Tr
        p = B + C * Tr + D * Tr**2 + E * Tr**3
        dp_dTr = C + 2.0 * D * Tr + 3.0 * E * Tr**2
        return (A * u**p / Tc) * (dp_dTr * log(u) - p / u)
    if n == 115:
        return exp(A + B / T + C * log(T) + D * T**2 + E / T**2) * (
            -B / T**2 + C / T + 2.0 * D * T - 2.0 * E / T**3
        )
    if n == 119:
        return exp(A / T + B + C * T + D * T**2 + E * log(T)) * (
            -A / T**2 + C + 2.0 * D * T + E / T
        )
    if n == 208:
        return (10.0 ** (A - B / (T + C))) * math.log(10.0) * (B / (T + C) ** 2)
    raise CorrelationError(f"DWSIM temperature equation {n} is not supported")


# --------------------------------------------------------------------------
# Ideal-gas heat capacity, J/mol/K
# --------------------------------------------------------------------------
def cp_ig(db: str, eq: str, coeffs: Sequence[float], T: float, mw: float = 0.0) -> float:
    A, B, C, D, E = coeffs
    if db in ("DWSIM", ""):
        return A + B * T + C * T**2 + D * T**3 + E * T**4          # kJ/kmol/K
    if db == "CheResources":
        return (A + B * T + C * T**2 + D * T**3) * 4.1868           # cal/mol/K
    if db in ("ChemSep", "User"):
        if not is_int_eq(eq):
            raise CorrelationError(f"ideal gas Cp given as free-form equation '{eq}'")
        v = eval_eq(eq, A, B, C, D, E, T) / 1000.0                  # J/kmol/K
        return v if v != 0.0 else 3.5 * R_GAS
    if db in ("ChEDL Thermo", "CoolProp", "Biodiesel"):
        if not is_int_eq(eq):
            raise CorrelationError(f"ideal gas Cp given as free-form equation '{eq}'")
        if mw <= 0.0:
            raise CorrelationError(f"compound database '{db}' needs molar weight for ideal gas Cp")
        # DWSIM CalcCSTDepProp returns kJ/(kg*K); multiply by mw [g/mol] -> J/(mol*K)
        v = eval_eq(eq, A, B, C, D, E, T) * mw
        return v if v != 0.0 else 3.5 * R_GAS
    raise CorrelationError(f"compound database '{db}' is not supported for ideal gas Cp")


def cp_ig_spec(db: str, eq: str, coeffs: Sequence[float], mw: float = 0.0) -> dict:
    """JSON-friendly description of the ideal gas Cp correlation in J/mol/K.

    ``{"form": "poly", "c": [a0..a4]}`` for polynomial sources (integrated
    analytically) or ``{"form": "eq", "eq": n, "c": [...], "scale": s}`` for the
    exponential ChemSep/ChEDL/CoolProp forms (integrated by Gauss-Legendre quadrature).
    """
    A, B, C, D, E = coeffs
    if db in ("DWSIM", ""):
        if not any(coeffs):
            raise CorrelationError("no ideal gas Cp coefficients")
        return {"form": "poly", "c": [A, B, C, D, E]}
    if db == "CheResources":
        return {"form": "poly", "c": [A * 4.1868, B * 4.1868, C * 4.1868, D * 4.1868, 0.0]}
    if db in ("ChemSep", "User", "ChEDL Thermo", "CoolProp", "Biodiesel"):
        if not is_int_eq(eq):
            raise CorrelationError(f"ideal gas Cp given as free-form equation '{eq}'")
        n = int(eq)
        if not any(coeffs) or n == 0:
            return {"form": "poly", "c": [3.5 * R_GAS, 0.0, 0.0, 0.0, 0.0]}
        if db in ("ChemSep", "User"):
            scale = 1e-3
        else:
            if mw <= 0.0:
                raise CorrelationError(f"compound database '{db}' needs molar weight for ideal gas Cp")
            scale = float(mw)
        if n in (1, 2, 3, 4, 5, 100):
            keep = {1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 100: 5}[n]
            return {"form": "poly", "c": [(c * scale if i < keep else 0.0) for i, c in enumerate(coeffs)]}
        if n not in SUPPORTED_EQS:
            raise CorrelationError(f"ideal gas Cp equation {n} is not supported")
        return {"form": "eq", "eq": n, "c": [A, B, C, D, E], "scale": scale}
    raise CorrelationError(f"compound database '{db}' is not supported for ideal gas Cp")


_GL_X, _GL_W = np.polynomial.legendre.leggauss(10)
_GL_X = [float(0.5 * (x + 1.0)) for x in _GL_X]     # nodes on [0, 1]
_GL_W = [float(0.5 * w) for w in _GL_W]


def cp_ig_value(spec: dict, T):
    """Ideal gas Cp, J/mol/K."""
    c = spec["c"]
    if spec["form"] == "poly":
        return c[0] + c[1] * T + c[2] * T**2 + c[3] * T**3 + c[4] * T**4
    return spec["scale"] * eval_eq(spec["eq"], c[0], c[1], c[2], c[3], c[4], T)


def enth_ig_value(spec: dict, T, Tref: float):
    """Integral of Cp dT from Tref to T, J/mol."""
    c = spec["c"]
    if spec["form"] == "poly":
        return sum(c[i] / (i + 1) * (T ** (i + 1) - Tref ** (i + 1)) for i in range(5) if c[i] != 0.0) \
            if any(c) else 0.0 * T
    dT = T - Tref
    return dT * sum(w * cp_ig_value(spec, Tref + x * dT) for x, w in zip(_GL_X, _GL_W))


def entr_ig_value(spec: dict, T, Tref: float):
    """Integral of Cp/T dT from Tref to T, J/mol/K."""
    c = spec["c"]
    if spec["form"] == "poly":
        s = c[0] * log(T / Tref)
        for i in range(1, 5):
            if c[i] != 0.0:
                s = s + c[i] / i * (T**i - Tref**i)
        return s
    # substitute u = ln T so the integrand Cp(e^u) is smooth and well resolved
    lr = log(T / Tref)
    return lr * sum(w * cp_ig_value(spec, Tref * exp(x * lr)) for x, w in zip(_GL_X, _GL_W))


# --------------------------------------------------------------------------
# Vapour pressure (Pa), heat of vaporisation (J/mol), liquid density (mol/m3)
# as (kind, parameters) descriptions that are JSON friendly.
# --------------------------------------------------------------------------
def psat_spec(db: str, eq: str, coeffs: Sequence[float]) -> dict:
    A, B, C, D, E = coeffs
    lk = {"form": "lee_kesler"}
    if db in ("DWSIM", ""):
        if A == 0 and B == 0:
            return lk
        return {"form": "eq", "eq": 101, "c": [A, B, C, D, E], "scale": 1.0}
    if db == "CheResources":
        return {"form": "eq", "eq": 10, "c": [A, B, C, 0.0, 0.0], "scale": 133.322368}
    if db in ("ChemSep", "CoolProp", "User", "ChEDL Thermo", "KDB"):
        if not is_int_eq(eq) or int(eq) == 0 or int(eq) not in SUPPORTED_EQS:
            return lk
        return {"form": "eq", "eq": int(eq), "c": [A, B, C, D, E], "scale": 1.0}
    if db == "Biodiesel" and is_int_eq(eq) and int(eq) in SUPPORTED_EQS:
        return {"form": "eq", "eq": int(eq), "c": [A, B, C, D, E], "scale": 1000.0}
    return lk


def psat_value(spec: dict, T, tc: float, pc: float, omega: float):
    if spec["form"] == "eq":
        A, B, C, D, E = spec["c"]
        return spec["scale"] * eval_eq(spec["eq"], A, B, C, D, E, T, tc)
    Tr = T / tc
    f0 = 5.92714 - 6.09648 / Tr - 1.28862 * log(Tr) + 0.169347 * Tr**6
    f1 = 15.2518 - 15.6875 / Tr - 13.4721 * log(Tr) + 0.43577 * Tr**6
    return pc * exp(f0 + omega * f1)


def dpsat_dT_value(spec: dict, T, tc: float, pc: float, omega: float):
    """Exact analytic derivative ``dPsat/dT`` in Pa/K (floats or Pyomo expr)."""
    if spec["form"] == "eq":
        A, B, C, D, E = spec["c"]
        return spec["scale"] * eval_eq_dT(spec["eq"], A, B, C, D, E, T, tc)
    Tr = T / tc
    f0 = 5.92714 - 6.09648 / Tr - 1.28862 * log(Tr) + 0.169347 * Tr**6
    f1 = 15.2518 - 15.6875 / Tr - 13.4721 * log(Tr) + 0.43577 * Tr**6
    df0_dTr = 6.09648 / Tr**2 - 1.28862 / Tr + 6.0 * 0.169347 * Tr**5
    df1_dTr = 15.6875 / Tr**2 - 13.4721 / Tr + 6.0 * 0.43577 * Tr**5
    return pc * exp(f0 + omega * f1) * (df0_dTr + omega * df1_dTr) / tc


def hvap_spec(db: str, eq: str, coeffs: Sequence[float], allow_pitzer: bool = False,
              omega: float = 0.0, mw: float = 0.0, nbp: float = 0.0, tc: float = 0.0) -> dict:
    """Heat of vaporisation as DWSIM evaluates it for this compound database.

    Compounds without an equation carry one number in HVap_A: the heat of
    vaporisation in kJ/kg at the normal boiling point, which DWSIM extends with
    Watson's exponent 0.375 (form ``watson``).  ``mw`` (g/mol), ``nbp`` and ``tc``
    are needed for the forms that are stored per kilogram.
    """
    A, B, C, D, E = coeffs
    if db in ("DWSIM", "") and any(coeffs):
        return {"form": "eq106", "c": [A / 1000.0, B, C, D, 0.0]}      # J/kmol -> J/mol
    has_eq = is_int_eq(eq) and int(eq) in SUPPORTED_EQS
    if db in ("ChemSep", "User") and is_int_eq(eq) and int(eq) == 106 and A != 0:
        return {"form": "eq106", "c": [A / 1000.0, B, C, D, E]}
    if db == "ChEDL Thermo" and has_eq and A != 0 and mw > 0:          # kJ/kg
        return {"form": "eq", "eq": int(eq), "c": [A, B, C, D, E], "scale": float(mw)}
    if db in ("User", "CoolProp", "CheResources", "KDB") and A > 0 and not has_eq and mw > 0:
        tb = B if db == "KDB" else nbp
        if 0.0 < tb < tc:
            return {"form": "watson", "c": [A * mw], "tb": float(tb)}
    if allow_pitzer:
        return {"form": "pitzer", "omega": float(omega)}
    raise CorrelationError(f"no usable heat of vaporisation correlation (database '{db}', equation '{eq}')")


def hvap_value(spec: dict, T, tc: float):
    Te = smooth_min(T, 0.9999 * tc)
    Tr = Te / tc
    if spec["form"] == "pitzer":
        # Pitzer acentric-factor correlation (Poling, Prausnitz & O'Connell, eq. 7-10.1)
        w = spec["omega"]
        return R_GAS * tc * (7.08 * (1.0 - Tr) ** 0.354 + 10.95 * w * (1.0 - Tr) ** 0.456)
    if spec["form"] == "watson":
        return spec["c"][0] * ((1.0 - Tr) / (1.0 - spec["tb"] / tc)) ** 0.375
    A, B, C, D, E = spec["c"]
    if spec["form"] == "eq":
        return spec["scale"] * eval_eq(spec["eq"], A, B, C, D, E, Te, tc)
    return A * (1 - Tr) ** (B + C * Tr + D * Tr**2 + E * Tr**3)


def dens_liq_spec(db: str, eq: str, coeffs: Sequence[float], tc: float, pc: float,
                  omega: float, zra: float, mw: float = 0.0) -> dict:
    """Saturated liquid density: the file's equation, else Rackett.

    ChemSep equations give kmol/m3; the User, CoolProp and ChEDL Thermo databases
    of DWSIM give kg/m3, which needs ``mw`` (g/mol).  ``scale`` converts to mol/m3.
    """
    A, B, C, D, E = coeffs
    if is_int_eq(eq) and int(eq) in SUPPORTED_EQS and A != 0:
        n = int(eq)
        if db in ("User", "CoolProp", "ChEDL Thermo") and mw > 0:
            return {"form": "eq", "eq": n, "c": [A, B, C, D, E], "scale": 1000.0 / mw}
        if db == "ChemSep" and n in (105, 106):
            return {"form": "eq", "eq": n, "c": [A, B, C, D, E]}       # kmol/m3
    z = zra if zra and zra > 0 else 0.29056 - 0.08775 * omega
    return {"form": "rackett", "zra": z}


def dens_liq_value(spec: dict, T, tc: float, pc: float):
    Te = smooth_min(T, 0.99 * tc)
    if spec["form"] == "eq":
        A, B, C, D, E = spec["c"]
        if spec["eq"] == 105:
            Te = smooth_min(Te, 0.999 * C)
        return spec.get("scale", 1000.0) * eval_eq(spec["eq"], A, B, C, D, E, Te, tc)
    Tr = Te / tc
    v = R_GAS * tc / pc * spec["zra"] ** (1 + (1 - Tr) ** (2.0 / 7.0))   # m3/mol
    return 1.0 / v


# --------------------------------------------------------------------------
# Liquid-phase fugacity corrections of DWSIM's activity-coefficient packages
# --------------------------------------------------------------------------
POYNTING_EPS_PA = 100.0      # rounds the corner of |P - Psat|; at most 4e-6 in ln K


def ln_poynting_value(psat_spec: dict, dens_spec: dict, P, T, tc: float, pc: float, omega: float):
    """``ln`` of DWSIM's Poynting factor, ``V_liq(T) * |P - Psat(T)| / (R*T)``.

    DWSIM uses the *absolute* pressure difference, so the factor is never below 1.
    ``|d|`` is written ``sqrt(d^2 + eps^2)`` because IPOPT needs a derivative at
    P = Psat.  Psat is held at its value at 0.98 Tc above that temperature: the
    factor is not used there, but extrapolated vapour pressures overflow.
    """
    ps = psat_value(psat_spec, smooth_min(T, 0.98 * tc), tc, pc, omega)
    rho = dens_liq_value(dens_spec, T, tc, pc)
    return ((P - ps) ** 2 + POYNTING_EPS_PA ** 2) ** 0.5 / (rho * R_GAS * T)

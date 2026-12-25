"""DWSIM / ChemSep temperature-dependent property correlations.

:func:`eval_eq` mirrors ``PropertyPackage.CalcCSTDepProp`` in the DWSIM source.
It is written with Pyomo's ``exp``/``log`` so the same code evaluates plain
floats (for checks and fitting) and builds Pyomo expressions (for the model).
"""
from __future__ import annotations

import math
from typing import Sequence, Tuple

import numpy as np
from pyomo.environ import exp, log, tanh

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


def ln_psat_value(spec: dict, T, tc: float, pc: float, omega: float):
    """``ln(Psat / Pa)``; the direct forms avoid exp() overflow and underflow."""
    if spec["form"] == "eq":
        n = int(spec["eq"])
        A, B, C, D, E = spec["c"]
        s = math.log(spec["scale"]) if spec["scale"] != 1.0 else 0.0
        if n == 101:
            return s + A + B / T + C * log(T) + D * T**E
        if n in (10, 207):
            return s + A - B / (T + C)
        if n == 115:
            return s + A + B / T + C * log(T) + D * T**2 + E / T**2
        if n == 119:
            return s + A / T + B + C * T + D * T**2 + E * log(T)
        if n == 208:
            return s + math.log(10.0) * (A - B / (T + C))
    elif spec["form"] == "lee_kesler":
        Tr = T / tc
        f0 = 5.92714 - 6.09648 / Tr - 1.28862 * log(Tr) + 0.169347 * Tr**6
        f1 = 15.2518 - 15.6875 / Tr - 13.4721 * log(Tr) + 0.43577 * Tr**6
        return math.log(pc) + f0 + omega * f1
    return log(psat_value(spec, T, tc, pc, omega))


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


# --------------------------------------------------------------------------
# Henry's law for compounds above their critical temperature
# --------------------------------------------------------------------------
# Solubility constant Hcp in water at 298.15 K, mol/(m3 Pa), and its temperature
# coefficient C = -d ln(Hcp)/d(1/T), K, by CAS number.  Selected values from
# R. Sander, "Compilation of Henry's law constants (version 5.0.0) for water as
# solvent", Atmos. Chem. Phys. 23, 10901-12440 (2023), doi:10.5194/acp-23-10901-2023,
# CC BY 4.0.  The compilation lists several measurements per compound; these are the
# compounds for which DWSIM 8.4.5 and later has constants, with the values it uses.
# 1,3-butadiene and others with a comma in their name are missing on purpose: DWSIM
# does not find them and extrapolates their vapour pressure.
HENRY_SANDER = {
    "1333-74-0": (7.8e-6, 530.0),       # hydrogen
    "7440-59-7": (3.9e-6, 15.0),        # helium
    "7440-01-9": (4.5e-6, 430.0),       # neon
    "7440-37-1": (1.4e-5, 1700.0),      # argon
    "7439-90-9": (2.5e-5, 1700.0),      # krypton
    "7440-63-3": (4.4e-5, 2200.0),      # xenon
    "7727-37-9": (6.4e-6, 1600.0),      # nitrogen
    "7782-44-7": (1.3e-5, 1500.0),      # oxygen
    "10028-15-6": (1.0e-4, 2800.0),     # ozone
    "630-08-0": (9.7e-6, 1300.0),       # carbon monoxide
    "124-38-9": (3.3e-4, 2400.0),       # carbon dioxide
    "74-82-8": (1.4e-5, 1900.0),        # methane
    "74-84-0": (1.9e-5, 2400.0),        # ethane
    "74-98-6": (1.5e-5, 2700.0),        # propane
    "106-97-8": (1.2e-5, 3100.0),       # n-butane
    "75-28-5": (9.1e-6, 2700.0),        # isobutane
    "74-85-1": (5.9e-5, 2200.0),        # ethylene
    "115-07-1": (7.3e-5, 3400.0),       # propylene
    "106-98-9": (1.3e-4, 6400.0),       # 1-butene
    "115-11-7": (5.6e-5, 3000.0),       # isobutene
    "74-86-2": (4.1e-4, 1700.0),        # acetylene
    "7783-06-4": (1.0e-3, 2100.0),      # hydrogen sulfide
    "463-58-1": (2.1e-4, 3300.0),       # carbonyl sulfide
    "7446-09-5": (1.3e-2, 2900.0),      # sulfur dioxide
    "10102-43-9": (1.9e-5, 1600.0),     # nitric oxide
    "10024-97-2": (2.4e-4, 2700.0),     # nitrous oxide
    "7664-41-7": (5.9e-1, 4200.0),      # ammonia
    "7782-50-5": (9.2e-4, 2000.0),      # chlorine
    "50-00-0": (3.2e-1, 6800.0),        # formaldehyde
    "74-87-3": (1.3e-3, 3300.0),        # methyl chloride
    "75-01-4": (3.8e-4, 3100.0),        # vinyl chloride
    "75-00-3": (8.3e-4, 2800.0),        # ethyl chloride
    "7783-54-2": (7.9e-6, 1900.0),      # nitrogen trifluoride
    "2551-62-4": (2.4e-6, 3100.0),      # sulfur hexafluoride
    "75-73-0": (2.1e-6, 2300.0),        # carbon tetrafluoride
    "56-23-5": (3.4e-4, 4200.0), "56-55-3": (9.0e-1, 7900.0), "64-17-5": (1.9, 6400.0), "64-18-6": (8.8e-1, 6100.0),
    "64-19-7": (4.0e-1, 6200.0), "67-56-1": (2.0, 5600.0), "67-63-0": (1.3, 7500.0), "67-64-1": (2.7e-1, 5500.0),
    "67-66-3": (2.5e-3, 4500.0), "67-72-1": (2.5e-3, 5600.0), "71-23-8": (1.4, 6900.0), "71-36-3": (1.2, 7500.0),
    "71-41-0": (1.0, 7900.0), "71-43-2": (1.7e-3, 4200.0), "74-83-9": (1.7e-3, 3100.0), "74-88-4": (2.0e-3, 3600.0),
    "74-89-5": (3.5e-1, 2600.0), "74-90-8": (1.7e-1, 4400.0), "74-93-1": (3.8e-3, 3400.0),
    "75-03-6": (1.5e-3, 4200.0), "75-04-7": (3.5e-1, 3600.0), "75-05-8": (5.2e-1, 4000.0),
    "75-07-0": (1.3e-1, 5900.0), "75-08-1": (2.8e-3, 3700.0), "75-09-2": (3.6e-3, 4100.0),
    "75-15-0": (6.1e-4, 3900.0), "75-18-3": (5.6e-3, 3500.0), "75-19-4": (1.1e-4, 1600.0),
    "75-25-2": (1.7e-2, 5200.0), "75-27-4": (4.0e-3, 5200.0), "75-45-6": (3.4e-4, 3400.0),
    "75-46-7": (1.3e-4, 3300.0), "75-52-5": (3.4e-1, 4000.0), "75-65-0": (6.9e-1, 8300.0),
    "75-69-4": (1.1e-4, 3400.0), "75-71-8": (3.0e-5, 3400.0), "75-72-9": (9.9e-6, 1700.0),
    "75-96-7": (3.0e-3, 9000.0), "76-03-9": (7.3e-2, 8700.0), "76-04-0": (2.5e-2, 10000.0),
    "76-05-1": (8.9e-1, 9300.0), "76-15-3": (3.4e-6, 2800.0), "78-92-2": (1.1, 7300.0), "78-93-3": (1.8e-1, 5700.0),
    "78-95-5": (5.8e-1, 5400.0), "79-01-6": (1.1e-3, 4300.0), "79-08-3": (1.5e-3, 9300.0),
    "79-11-8": (1.1e-3, 9700.0), "79-14-1": (2.8e-2, 4000.0), "79-21-0": (8.3, 5300.0), "79-24-3": (2.1e-1, 4400.0),
    "79-43-6": (1.2e-3, 8000.0), "79-46-9": (8.3e-2, 4500.0), "83-32-9": (5.5e-2, 6500.0),
    "85-01-8": (2.3e-1, 4200.0), "87-68-3": (8.3e-4, 3100.0), "90-12-0": (2.2e-2, 6100.0),
    "91-20-3": (2.2e-2, 5300.0), "91-57-6": (1.8e-2, 5600.0), "98-82-8": (1.2e-3, 3200.0), "98-86-2": (1.1, 7700.0),
    "100-41-4": (1.4e-3, 4800.0), "100-52-7": (3.8e-1, 5500.0), "107-00-6": (7.5e-4, 1900.0),
    "107-22-2": (4.1e-3, 7500.0), "107-31-3": (4.1e-2, 4000.0), "108-03-2": (1.3e-1, 4700.0),
    "108-86-1": (5.0e-3, 4200.0), "108-88-3": (1.5e-3, 4300.0), "108-90-7": (2.7e-3, 3800.0),
    "109-52-4": (2.3e-1, 6900.0), "109-66-0": (8.0e-6, 3400.0), "109-94-4": (3.4e-2, 4600.0),
    "110-54-3": (6.1e-6, 3800.0), "110-74-7": (2.6e-2, 5100.0), "111-65-9": (3.1e-6, 4300.0),
    "115-25-3": (1.3e-6, 3100.0), "116-14-3": (1.6e-5, 2100.0), "116-15-4": (2.9e-6, 2400.0),
    "118-74-1": (1.9e-2, 6000.0), "120-12-7": (1.7e-1, 5700.0), "123-38-6": (9.9e-2, 4300.0),
    "123-72-8": (9.5e-2, 6200.0), "124-40-3": (3.0e-1, 4000.0), "124-48-1": (8.6e-3, 5500.0),
    "127-17-3": (3.1e-3, 5100.0), "127-18-4": (6.2e-4, 4500.0), "129-00-0": (6.6e-1, 4800.0),
    "141-78-6": (5.9e-2, 5900.0), "142-62-1": (1.3e-1, 6100.0), "142-82-5": (4.4e-6, 4100.0),
    "206-44-0": (5.4e-1, 4800.0), "208-96-8": (9.1e-2, 6700.0), "298-12-4": (1.1e-2, 4800.0),
    "381-73-7": (3.0e-2, 6900.0), "463-82-1": (5.9e-6, 3300.0), "593-53-3": (6.1e-4, 2000.0),
    "593-70-4": (1.5e-3, 2600.0), "598-58-3": (2.0e-2, 4700.0), "608-93-5": (1.4e-2, 5200.0),
    "625-58-1": (1.6e-2, 5400.0), "627-13-4": (1.1e-2, 5500.0), "631-64-1": (2.3e-3, 8900.0),
    "689-97-4": (3.7e-4, 1700.0), "924-52-7": (6.4e-3, 5400.0), "928-45-0": (1.0e-2, 5800.0),
    "1712-64-7": (7.8e-3, 5400.0), "2051-62-9": (2.8e-2, 5700.0), "2278-22-0": (2.9e-2, 5700.0),
    "3031-73-0": (2.9, 5200.0), "3031-74-1": (3.3, 6000.0), "3400-09-7": (2.9e-1, 4200.0),
    "7439-97-6": (1.1e-3, 4800.0), "7722-84-1": (9.1e-2, 6600.0), "7726-95-6": (7.2e-3, 4400.0),
    "7782-77-6": (4.8e-1, 4800.0), "7782-79-8": (1.2e-1, 3800.0), "7783-07-5": (8.3e-4, 1900.0),
    "7784-42-1": (8.8e-5, 2100.0), "7790-92-3": (6.5, 5900.0), "7791-21-1": (1.7e-1, 1800.0),
    "7803-51-2": (8.1e-5, 2000.0), "10025-85-1": (9.9e-4, 4100.0), "10036-47-2": (8.4e-6, 2500.0),
    "10043-92-2": (9.1e-5, 2900.0), "10049-04-4": (1.0e-2, 3500.0), "10102-44-0": (1.2e-4, 2400.0),
    "10599-90-3": (8.6e-1, 6000.0), "13863-41-7": (9.7e-3, 5600.0), "15932-89-5": (1.7e-4, 9900.0),
    "21981-48-6": (3.7e-3, 6400.0), "26404-66-0": (3.9e-1, 8400.0), "51218-45-2": (6.2e-2, 15000.0),
}
# DWSIM before 8.4.5 had constants for these compounds only.  Oxygen's come from another
# measurement; dinitrogen monoxide's Hcp is 1000 times too small there, a typing error that
# its results contain.
HENRY_BEFORE_8_4_5 = {cas: HENRY_SANDER[cas] for cas in (
    "1333-74-0", "7440-59-7", "7440-01-9", "7440-37-1", "7439-90-9", "7440-63-3", "10043-92-2", "7727-37-9",
    "10028-15-6", "74-82-8", "74-84-0", "74-98-6", "7664-41-7", "10102-43-9", "10102-44-0", "7782-50-5")}
HENRY_BEFORE_8_4_5.update({"7782-44-7": (1.2e-5, 1700.0), "10024-97-2": (2.4e-7, 2700.0)})
HENRY_DEFAULT = (6.4e-6, 1600.0)        # nitrogen's, used before 8.4.5 for every other compound

# reduced temperatures between which each kind of switch acts
HENRY_WINDOW = {"blend": (0.98, 1.02), "tc": (1.0, 1.0)}

# DWSIM divides by the molar density of water, 996 kg/m3 / 18 g/mol
_LN_C_WATER = math.log(996.0 * 1000.0 / 18.0)


def ln_henry_value(henry: dict, T):
    """``ln`` of Henry's constant in Pa (partial pressure over mole fraction in the liquid).

    Below ``t_ext``, a temperature well under every stream of the flowsheet, the
    constant is bent downwards.  The smooth VLE formulation solves a bubble-point
    equation for every stream, and Henry's constant alone puts the bubble point of a
    gas near 100 K, outside the temperature bounds and where the mole fractions of
    heavy compounds underflow.  All that matters of that number is that it lies below
    the stream temperature; the bend moves it to at most five ``dt_ext`` below ``t_ext``.
    Further down it is linear: IDAES starts its dew-point estimate at the lowest critical
    temperature, 32 K for hydrogen, and divides by the square of this constant there.
    """
    ln_h = _LN_C_WATER - math.log(henry["hcp"]) - henry["c"] * (1.0 / T - 1.0 / 298.15)
    if henry.get("t_ext"):
        u = smooth_max(henry["t_ext"] - T, 0.0) / henry["dt_ext"]
        ln_h = ln_h - u**2 / (1.0 + u / 6.0)
    return ln_h


def always_henry(henry) -> bool:
    return bool(henry) and henry["switch"] is None


def _step(u):
    """``(1 + tanh(u)) / 2`` for ``u`` of any size.

    The solver library behind IPOPT computes the derivative of tanh from cosh(u), which
    overflows for ``|u| > 710``: IPOPT then stops before its first step. Far from the
    switch u reaches thousands. Limited to 30 the result is 0 or 1 within 1e-26.
    """
    return 0.5 * (1.0 + tanh(smooth_max(smooth_min(u, 30.0), -30.0)))


def henry_weight(henry: dict, T, tc: float):
    """Share of Henry's law in the liquid reference fugacity, 0 far below and 1 far above Tc.

    ``switch="blend"`` is DWSIM's activity-coefficient packages, which interpolate linearly
    from 0.98 Tc to 1.02 Tc; ``switch="tc"`` is Raoult's law, which changes over at Tc.  Henry's
    constant is often 1000 times the vapour pressure, so the share must vanish
    exponentially below the window or it would spoil the subcritical K-values;
    that is what the tanh terms do.  They blur the lower end over about 0.0002 Tc
    and round the upper end by up to 4 %.
    """
    if henry["switch"] == "tc":
        return _step((T / tc - 1.0) / 0.001)
    u = (T / tc - 0.98) / 0.04
    d = 0.005
    ramp = _step(u / (2.0 * d)) * (u**2 + d**2) ** 0.5
    return ramp / (1.0 + ramp**16) ** (1.0 / 16.0)


def ln_liquid_reference_value(psat_spec: dict, henry, T, tc: float, pc: float, omega: float, ln_factor=0.0):
    """``ln(f_i / x_i)`` in Pa of a dissolved compound, for floats and Pyomo expressions.

    Below Tc this is the vapour pressure times ``exp(ln_factor)`` (activity
    coefficient and Poynting factor), above Tc Henry's constant alone, as in DWSIM.
    ``henry`` is ``None`` for a compound that stays subcritical, or a dict with
    ``hcp``, ``c`` and ``switch`` (``None``: always above Tc).  With ``psat`` in it the
    extrapolated vapour pressure alone is used.
    """
    if not henry:
        return ln_factor + ln_psat_value(psat_spec, T, tc, pc, omega)
    if henry.get("psat"):
        return ln_psat_value(psat_spec, T, tc, pc, omega)
    if always_henry(henry):
        return ln_henry_value(henry, T)
    lo, hi = HENRY_WINDOW[henry["switch"]]
    w = henry_weight(henry, T, tc)
    sub = exp(ln_factor + ln_psat_value(psat_spec, smooth_min(T, lo * tc, 1e-4), tc, pc, omega))
    return log((1.0 - w) * sub + w * exp(ln_henry_value(henry, smooth_max(T, hi * tc, 1e-4))))

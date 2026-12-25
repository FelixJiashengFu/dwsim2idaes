"""Build IDAES generic (modular) property and reaction packages from DWSIM data.

The input is a small JSON-friendly ``thermo spec`` (see :func:`thermo_spec`)
so that generated model scripts can carry their own property data.
"""
from __future__ import annotations

import logging
import math
from typing import Dict, Iterable, Optional

from pyomo.environ import Block, Constraint, Expression, Var, exp, log, value, units as pyunits

from idaes.core import Component, LiquidPhase, VaporPhase
from idaes.models.properties.modular_properties.base import generic_property
from idaes.models.properties.modular_properties.eos import ceos, ceos_common
from idaes.models.properties.modular_properties.eos.ceos import Cubic, CubicType
from idaes.models.properties.modular_properties.eos.ideal import Ideal
from idaes.models.properties.modular_properties.phase_equil import (
    CubicComplementarityVLE,
    SmoothVLE,
)
from idaes.models.properties.modular_properties.phase_equil.bubble_dew import (
    IdealBubbleDew,
    LogBubbleDew,
)
from idaes.models.properties.modular_properties.phase_equil.forms import fugacity, log_fugacity
from idaes.models.properties.modular_properties.reactions.dh_rxn import constant_dh_rxn
from idaes.models.properties.modular_properties.state_definitions import FTPx

from . import correlations as corr
from . import lee_kesler
from .ir import Flowsheet, PropertyPackage
from .unifac import (
    GROUP_MODELS,
    UnifacError,
    group_contribution_spec,
    ln_wilson_fugacity,
    unifac_dln_gamma_dT,
    unifac_excess_gh,
    unifac_ln_gamma,
)

_log = logging.getLogger("dwsim2idaes")

R_CAL = 1.98721  # cal/(mol*K), exact constant used in DWSIM NRTL/UNIQUAC/Wilson

SUPPORTED_PACKAGES = {
    "SteamTables": "IAPWS95",       # see steam.py
    "PengRobinson": "PR",
    "PengRobinson1978": "PR78",
    "SRK": "SRK",
    "Raoult": "Ideal",
    "NRTL": "NRTL",
    "UNIQUAC": "UNIQUAC",
    "Wilson": "Wilson",
    "UNIFAC": "UNIFAC",
    "MODFAC": "MODFAC",
}

CUBIC_MODELS = {"PR", "PR78", "SRK"}
ACTIVITY_MODELS = {"NRTL", "UNIQUAC", "Wilson", *GROUP_MODELS}


class ThermoError(Exception):
    pass


# ---------------------------------------------------------------------------
# Upstream IDAES/ASL SRK Hessian crash fix
# ---------------------------------------------------------------------------
_SRK_PATCHED = False


def patch_idaes_srk_cubic_roots() -> None:
    """Fix the upstream IDAES/ASL Hessian segfault for Soave-Redlich-Kwong (SRK).

    In IDAES ``ceos_common.CubicThermoExpressions``, the monic cubic coefficient
    is formed as ``b = -(1.0 + B - u * B)``.  For SRK (``u = 1, w = 0``),
    ``1.0 + B - 1 * B`` equals ``-1.0`` identically, yet Pyomo does not cancel
    ``B - B`` symbolically and passes the self-cancelling expression tree as
    argument 0 to the AMPL ExternalFunction ``cubic_root_l/h(b, c, d)``.  When
    IPOPT requests exact Hessians on enthalpy/VLE blocks containing ``Z``, ASL
    crashes with SIGBUS/SIGSEGV.  Passing the exact algebraic constant ``b = -1.0``
    and ``d = -A * B`` eliminates the crash and enables ``CubicComplementarityVLE``
    for SRK as well as PR.
    """
    global _SRK_PATCHED
    if _SRK_PATCHED:
        return

    orig_z_liq = ceos_common.CubicThermoExpressions.z_liq
    orig_z_vap = ceos_common.CubicThermoExpressions.z_vap
    orig_eq_coeff = ceos.calculate_equilibrium_cubic_coefficients

    def _wrap_z(orig):
        def _z(self, eos=None, u=None, w=None, A=None, B=None, b=None, c=None, d=None):
            if eos == CubicType.SRK and b is None and A is not None and B is not None:
                return orig(self, b=-1.0, c=A - B - B**2, d=-(A * B))
            return orig(self, eos=eos, u=u, w=w, A=A, B=B, b=b, c=c, d=d)
        return _z

    def _patched_eq_coeff(blk, cubic_name, cubic_type, p1, p2, p3):
        if cubic_type == CubicType.SRK:
            A_eq = getattr(blk, "_" + cubic_name + "_A_eq")[p1, p2, p3]
            B_eq = getattr(blk, "_" + cubic_name + "_B_eq")[p1, p2, p3]
            return -1.0, A_eq - B_eq - B_eq**2, -(A_eq * B_eq)
        return orig_eq_coeff(blk, cubic_name, cubic_type, p1, p2, p3)

    ceos_common.CubicThermoExpressions.z_liq = _wrap_z(orig_z_liq)
    ceos_common.CubicThermoExpressions.z_vap = _wrap_z(orig_z_vap)
    ceos.calculate_equilibrium_cubic_coefficients = _patched_eq_coeff
    try:
        from idaes.models.properties.modular_properties.phase_equil import smooth_VLE_2
        smooth_VLE_2.calculate_equilibrium_cubic_coefficients = _patched_eq_coeff
    except Exception:
        pass
    _SRK_PATCHED = True


# ---------------------------------------------------------------------------
# Peng-Robinson 1978 (Robinson & Peng, 1978 heavy-acentric branch)
# ---------------------------------------------------------------------------
def func_fw_PR78(cobj):
    """Robinson & Peng (1978) acentric-factor correlation ``kappa(omega)``."""
    w = value(cobj.omega)
    if w > 0.491:
        return (
            0.379642
            + 1.48503 * cobj.omega
            - 0.164423 * cobj.omega**2
            + 0.016666 * cobj.omega**3
        )
    return 0.37464 + 1.54226 * cobj.omega - 0.26992 * cobj.omega**2


class DwsimCubicPR78(Cubic):
    """Peng-Robinson EoS with the 1978 heavy-compound ``kappa(omega)`` branch."""

    @staticmethod
    def build_parameters(b):
        Cubic.build_parameters(b)
        param_block = b.parent_block()
        setattr(param_block, b._cubic_type.name + "_func_fw", func_fw_PR78)


# ---------------------------------------------------------------------------
# Pure-component methods that reproduce the DWSIM correlations
# ---------------------------------------------------------------------------
def _T(b, T):
    return pyunits.convert(T, to_units=pyunits.K) / pyunits.K      # dimensionless K


def _Tref(b) -> float:
    return value(pyunits.convert(b.params.temperature_ref, to_units=pyunits.K))


def _dw(cobj) -> dict:
    return cobj.config.parameter_data["dwsim"]


def _ln_liquid_ref(d: dict, Tk, ln_factor=0.0):
    return corr.ln_liquid_reference_value(
        d["psat"], d.get("henry"), Tk, d["tc"], d["pc"], d["omega"], ln_factor)


class DwsimPure:
    """DWSIM/ChemSep correlations for ideal gas Cp, Psat, Hvap and liquid density.

    Reference state is the one DWSIM uses: ideal gas at 298.15 K (and 101325 Pa
    for entropy) has zero enthalpy/entropy; heats of formation are not included.
    """

    class cp_mol_ig_comp:
        @staticmethod
        def build_parameters(cobj):
            pass

        @staticmethod
        def return_expression(b, cobj, T):
            cp = corr.cp_ig_value(_dw(cobj)["cp_ig"], _T(b, T)) * pyunits.J / pyunits.mol / pyunits.K
            return pyunits.convert(cp, b.params.get_metadata().derived_units.HEAT_CAPACITY_MOLE)

    class enth_mol_ig_comp:
        @staticmethod
        def build_parameters(cobj):
            pass

        @staticmethod
        def return_expression(b, cobj, T):
            h = corr.enth_ig_value(_dw(cobj)["cp_ig"], _T(b, T), _Tref(b)) * pyunits.J / pyunits.mol
            return pyunits.convert(h, b.params.get_metadata().derived_units.ENERGY_MOLE)

    class entr_mol_ig_comp:
        @staticmethod
        def build_parameters(cobj):
            pass

        @staticmethod
        def return_expression(b, cobj, T):
            s = corr.entr_ig_value(_dw(cobj)["cp_ig"], _T(b, T), _Tref(b)) * pyunits.J / pyunits.mol / pyunits.K
            return pyunits.convert(s, b.params.get_metadata().derived_units.ENTROPY_MOLE)

    class pressure_sat_comp:
        """Vapour pressure, or Henry's constant for a compound above its critical temperature.

        A compound whose spec entry has ``henry`` follows
        :func:`correlations.ln_liquid_reference_value`; see there for the switch.
        """

        @staticmethod
        def build_parameters(cobj):
            pass

        @staticmethod
        def return_expression(b, cobj, T, dT=False):
            d = _dw(cobj)
            du = b.params.get_metadata().derived_units
            Tk = _T(b, T)
            if d.get("henry"):
                if dT:
                    # only IDAES' bubble and dew temperature estimates ask for the slope
                    hi, lo = (exp(_ln_liquid_ref(d, Tk + h)) for h in (0.01, -0.01))
                    return pyunits.convert((hi - lo) / 0.02 * pyunits.Pa / pyunits.K, du.PRESSURE / du.TEMPERATURE)
                return pyunits.convert(exp(_ln_liquid_ref(d, Tk)) * pyunits.Pa, du.PRESSURE)
            if dT:
                dp = corr.dpsat_dT_value(d["psat"], Tk, d["tc"], d["pc"], d["omega"])
                return pyunits.convert(dp * pyunits.Pa / pyunits.K, du.PRESSURE / du.TEMPERATURE)
            p = corr.psat_value(d["psat"], Tk, d["tc"], d["pc"], d["omega"]) * pyunits.Pa
            return pyunits.convert(p, du.PRESSURE)

        @staticmethod
        def return_log_expression(b, cobj, T):
            return _ln_liquid_ref(_dw(cobj), _T(b, T))

    class dens_mol_liq_comp:
        @staticmethod
        def build_parameters(cobj):
            pass

        @staticmethod
        def return_expression(b, cobj, T):
            d = _dw(cobj)
            rho = corr.dens_liq_value(d["dens_liq"], _T(b, T), d["tc"], d["pc"]) * pyunits.mol / pyunits.m**3
            return pyunits.convert(rho, b.params.get_metadata().derived_units.DENSITY_MOLE)

    class enth_mol_liq_comp:
        """DWSIM ideal-liquid baseline: H_liq = H_ig(T) - Hvap(T), with or without P*V.

        The Ideal equation of state of IDAES adds (P - P_ref)*V with P_ref = 1 atm, which is
        neither of the two forms DWSIM has used (see :func:`_liquid_pv`).  The difference
        is made up here: P_ref*V is added, or (P - P_ref)*V taken away again.
        """

        @staticmethod
        def build_parameters(cobj):
            pass

        @staticmethod
        def return_expression(b, cobj, T):
            d = _dw(cobj)
            Tk = _T(b, T)
            dh = corr.hvap_value(d["hvap"], Tk, d["tc"])
            pv = d.get("liquid_pv")                 # None: a spec written before v0.4.0
            if pv is not None:
                pref = value(pyunits.convert(b.params.pressure_ref, to_units=pyunits.Pa))
                excess = -pref if pv else pyunits.convert(b.pressure, to_units=pyunits.Pa) / pyunits.Pa - pref
                dh = dh + excess / corr.dens_liq_value(d["dens_liq"], Tk, d["tc"], d["pc"])
            h = DwsimPure.enth_mol_ig_comp.return_expression(b, cobj, T)
            du = b.params.get_metadata().derived_units
            return h - pyunits.convert(dh * pyunits.J / pyunits.mol, du.ENERGY_MOLE)

    class entr_mol_liq_comp:
        """S_liq = S_ig(T, Psat) - Hvap/T (thermodynamically consistent form)."""

        @staticmethod
        def build_parameters(cobj):
            pass

        @staticmethod
        def return_expression(b, cobj, T):
            d = _dw(cobj)
            Tk = _T(b, T)
            hv = corr.hvap_value(d["hvap"], Tk, d["tc"])
            pref = value(pyunits.convert(b.params.pressure_ref, to_units=pyunits.Pa))
            ds = -hv / Tk - corr.R_GAS * (_ln_liquid_ref(d, Tk) - math.log(pref))
            ds = ds * pyunits.J / pyunits.mol / pyunits.K
            s = DwsimPure.entr_mol_ig_comp.return_expression(b, cobj, T)
            return s + pyunits.convert(ds, b.params.get_metadata().derived_units.ENTROPY_MOLE)


# ---------------------------------------------------------------------------
# Start values of the bubble and dew temperatures
# ---------------------------------------------------------------------------
_IDAES_ESTIMATES = {}


def patch_idaes_saturation_estimates() -> None:
    """Give IDAES' initialisation a better first guess of bubble and dew temperatures.

    IDAES solves Raoult's law by at most 30 Newton steps from the lowest critical
    temperature in the mixture.  With hydrogen that is 32 K, where the vapour pressures
    of the other compounds are 1e-50 Pa and less; the dew point is not reached and the
    state block fails to initialise.  For the packages of this module the same equation is
    solved by bisection between the temperature bounds.  Only start values change.
    """
    if _IDAES_ESTIMATES:
        return
    for name, dew in (("estimate_Tbub", False), ("estimate_Tdew", True)):
        original = _IDAES_ESTIMATES[name] = getattr(generic_property, name)

        def estimate(blk, T_units, raoult_comps, henry_comps, liquid_phase, _original=original, _dew=dew):
            T = None if henry_comps else _saturation_temperature(blk, raoult_comps, _dew)
            return T if T is not None else _original(blk, T_units, raoult_comps, henry_comps, liquid_phase)

        setattr(generic_property, name, estimate)


def _saturation_temperature(blk, comps, dew: bool):
    """Raoult's-law bubble or dew temperature in K; None if this module cannot tell."""
    try:
        data = [(value(blk.mole_frac_comp[j]), _dw(blk.params.get_component(j))) for j in comps]
        ln_p = math.log(value(pyunits.convert(blk.pressure, to_units=pyunits.Pa)))
        lo, hi = blk.temperature.lb, blk.temperature.ub

        def f(T):
            """ln(sum(x*f)/P) at the bubble point, -ln(sum(y*P/f)) at the dew point; rises with T."""
            terms = [math.log(x) + (-1.0 if dew else 1.0) * (value(_ln_liquid_ref(d, T)) - ln_p)
                     for x, d in data if x > 0.0]
            top = max(terms)
            total = top + math.log(sum(math.exp(t - top) for t in terms))
            return -total if dew else total

        if not f(lo) < 0.0 < f(hi):
            return None
        while hi - lo > 1e-3:
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if f(mid) < 0.0 else (lo, mid)
        return 0.5 * (lo + hi)
    except (ArithmeticError, ValueError, TypeError, KeyError):
        return None


# ---------------------------------------------------------------------------
# Non-ideal liquid-phase activity-coefficient EoS models (NRTL, UNIQUAC, Wilson)
# ---------------------------------------------------------------------------
def _pair_record(params: dict, i: str, j: str, *names: str):
    """Values of the binary record of ``(i, j)`` as DWSIM looks them up from row ``i``.

    The record stored as ``i|j`` wins; without it ``j|i`` is read with its indices
    swapped.  Returns ``(forward, reverse)`` lists, e.g. ``A12`` and ``A21`` for
    ``names=("A",)``, or ``None`` when the pair is not stored.  Forward and reverse
    come from the *same* record: some DWSIM files hold both ``i|j`` and ``j|i`` with
    values that do not mirror each other, and DWSIM never mixes the two in one row.
    """
    rec, f, r = params.get(f"{i}|{j}"), "12", "21"
    if rec is None:
        rec, f, r = params.get(f"{j}|{i}"), "21", "12"
        if rec is None:
            return None
    return [rec[n + f] for n in names], [rec[n + r] for n in names], rec


def _nrtl_tau(abc, T):
    """``tau = (A + B*T + C*T^2) / (R_cal*T)`` and its temperature derivative."""
    a, b, c = abc
    if a == 0.0 and b == 0.0 and c == 0.0:
        return 0.0, 0.0
    return (a + b * T + c * T**2) / (R_CAL * T), (-a / (T**2) + c) / R_CAL


def _nrtl_matrices(comps, params: dict, T):
    """Return ``(fwd, rev)``, each ``{(i, j): (tau, dtau_dT, G, dG_dT)}`` in DWSIM NRTL convention.

    DWSIM defines ``tau_ij(T) = (A_ij + B_ij*T + C_ij*T^2) / (R_cal * T)`` and
    ``G_ij(T) = exp(-alpha_ij * tau_ij(T))`` with ``R_cal = 1.98721 cal/(mol*K)``.
    ``fwd[i, j]`` holds ``tau_ij`` and ``rev[i, j]`` holds ``tau_ji``, both taken from
    the record that row ``i`` sees; ``rev[i, j] == fwd[j, i]`` unless the file stores
    the pair twice with conflicting values.
    """
    fwd, rev = {}, {}
    for i in comps:
        for j in comps:
            rec = None if i == j else _pair_record(params, i, j, "A", "B", "C")
            if rec is None:
                fwd[(i, j)] = rev[(i, j)] = (0.0, 0.0, 1.0, 0.0)
                continue
            al = rec[2]["alpha12"]
            for out, abc in ((fwd, rec[0]), (rev, rec[1])):
                t, dt = _nrtl_tau(abc, T)
                g = exp(-al * t) if al != 0.0 and any(abc) else 1.0
                out[(i, j)] = (t, dt, g, -al * g * dt if any(abc) else 0.0)
    return fwd, rev


def _nrtl_sums(comps, rev: dict, x: dict):
    """``S_i``, ``C_i`` and their temperature derivatives."""
    S = {i: sum(x[j] * rev[(i, j)][2] for j in comps) for i in comps}
    C = {i: sum(x[j] * rev[(i, j)][2] * rev[(i, j)][0] for j in comps) for i in comps}
    dS = {i: sum(x[j] * rev[(i, j)][3] for j in comps) for i in comps}
    dC = {i: sum(x[j] * (rev[(i, j)][3] * rev[(i, j)][0] + rev[(i, j)][2] * rev[(i, j)][1]) for j in comps)
          for i in comps}
    return S, C, dS, dC


def nrtl_ln_gamma(comps, params: dict, x: dict, T) -> dict:
    """Evaluate NRTL ``ln(gamma_i)`` for every component (floats or Pyomo exprs)."""
    fwd, rev = _nrtl_matrices(comps, params, T)
    S, C, _, _ = _nrtl_sums(comps, rev, x)
    return {
        i: C[i] / S[i] + sum((x[j] * fwd[(i, j)][2] / S[j]) * (fwd[(i, j)][0] - C[j] / S[j]) for j in comps)
        for i in comps
    }


def nrtl_dln_gamma_dT(comps, params: dict, x: dict, T) -> dict:
    """Exact ``d ln(gamma_i)/dT`` at constant composition."""
    fwd, rev = _nrtl_matrices(comps, params, T)
    S, C, dS, dC = _nrtl_sums(comps, rev, x)
    r = {j: C[j] / S[j] for j in comps}
    dr = {j: (dC[j] - r[j] * dS[j]) / S[j] for j in comps}
    out = {}
    for i in comps:
        out[i] = dr[i]
        for j in comps:
            t, dt, g, dg = fwd[(i, j)]
            out[i] = out[i] + x[j] / S[j] * ((dg - g * dS[j] / S[j]) * (t - r[j]) + g * (dt - dr[j]))
    return out


def nrtl_excess_gh(comps, params: dict, x: dict, T):
    """Return exact analytical ``(g^E, h^E)`` in J/mol via Gibbs-Helmholtz."""
    _, rev = _nrtl_matrices(comps, params, T)
    S, C, dS, dC = _nrtl_sums(comps, rev, x)
    gE_RT = 0.0
    dgE_RT_dT = 0.0
    for i in comps:
        gE_RT = gE_RT + x[i] * (C[i] / S[i])
        dgE_RT_dT = dgE_RT_dT + x[i] * (dC[i] * S[i] - C[i] * dS[i]) / (S[i]**2)
    gE = corr.R_GAS * T * gE_RT
    hE = -corr.R_GAS * (T**2) * dgE_RT_dT
    return gE, hE


def _uniquac_matrices(comps, params: dict, T):
    """Return ``(fwd, rev)``, each ``{(i, j): (tau, dtau_dT)}`` in DWSIM UNIQUAC convention.

    DWSIM defines ``tau_ij(T) = exp((-A_ij + B_ij*T + C_ij*T^2) / (R_cal * T))``.
    ``fwd`` and ``rev`` as in :func:`_nrtl_matrices`.
    """
    fwd, rev = {}, {}
    for i in comps:
        for j in comps:
            rec = None if i == j else _pair_record(params, i, j, "A", "B", "C")
            if rec is None:
                fwd[(i, j)] = rev[(i, j)] = (1.0, 0.0)
                continue
            for out, (a, b, c) in ((fwd, rec[0]), (rev, rec[1])):
                if a == 0.0 and b == 0.0 and c == 0.0:
                    out[(i, j)] = (1.0, 0.0)
                else:
                    t = exp((-a + b * T + c * T**2) / (R_CAL * T))
                    out[(i, j)] = (t, t * (a / (T**2) + c) / R_CAL)
    return fwd, rev


def uniquac_ln_gamma(comps, params: dict, r_map: dict, q_map: dict, x: dict, T) -> dict:
    """Evaluate UNIQUAC ``ln(gamma_i) = ln(gamma_i^C) + ln(gamma_i^R)`` (z = 10)."""
    z = 10.0
    fwd, rev = _uniquac_matrices(comps, params, T)
    r_bar = sum(x[k] * r_map[k] for k in comps)
    q_bar = sum(x[k] * q_map[k] for k in comps)
    theta = {k: x[k] * q_map[k] / q_bar for k in comps}
    S = {i: sum(theta[j] * rev[(i, j)][0] for j in comps) for i in comps}
    out = {}
    for i in comps:
        ri_r = r_map[i] / r_bar
        qi_q = q_map[i] / q_bar
        phi_over_theta = ri_r / qi_q
        lng_c = (
            1.0 - ri_r + log(ri_r)
            - 0.5 * z * q_map[i] * (1.0 - phi_over_theta + log(phi_over_theta))
        )
        lng_r = q_map[i] * (1.0 - log(S[i]) - sum(theta[j] * fwd[(i, j)][0] / S[j] for j in comps))
        out[i] = lng_c + lng_r
    return out


def uniquac_dln_gamma_dT(comps, params: dict, r_map: dict, q_map: dict, x: dict, T) -> dict:
    """Exact ``d ln(gamma_i)/dT`` at constant composition (only the residual part depends on T)."""
    fwd, rev = _uniquac_matrices(comps, params, T)
    q_bar = sum(x[k] * q_map[k] for k in comps)
    theta = {k: x[k] * q_map[k] / q_bar for k in comps}
    S = {i: sum(theta[j] * rev[(i, j)][0] for j in comps) for i in comps}
    dS = {i: sum(theta[j] * rev[(i, j)][1] for j in comps) for i in comps}
    return {
        i: -q_map[i] * (dS[i] / S[i] + sum(
            theta[j] / S[j] * (fwd[(i, j)][1] - fwd[(i, j)][0] * dS[j] / S[j]) for j in comps))
        for i in comps
    }


def uniquac_excess_gh(comps, params: dict, r_map: dict, q_map: dict, x: dict, T):
    """Return exact analytical ``(g^E, h^E)`` in J/mol for UNIQUAC."""
    z = 10.0
    _, rev = _uniquac_matrices(comps, params, T)
    r_bar = sum(x[k] * r_map[k] for k in comps)
    q_bar = sum(x[k] * q_map[k] for k in comps)
    theta = {k: x[k] * q_map[k] / q_bar for k in comps}
    gE_C_RT = sum(
        x[i] * (log(r_map[i] / r_bar) + 0.5 * z * q_map[i] * log((q_map[i] / q_bar) / (r_map[i] / r_bar)))
        for i in comps
    )
    gE_R_RT = 0.0
    hE = 0.0
    for i in comps:
        Si = sum(theta[j] * rev[(i, j)][0] for j in comps)
        dSi = sum(theta[j] * rev[(i, j)][1] for j in comps)
        gE_R_RT = gE_R_RT - q_map[i] * x[i] * log(Si)
        hE = hE + corr.R_GAS * (T**2) * q_map[i] * x[i] * (dSi / Si)
    gE = corr.R_GAS * T * (gE_C_RT + gE_R_RT)
    return gE, hE


def _wilson_matrices(comps, params: dict, v_map: dict, T):
    """Return ``(Lambda, dLambda_dT)`` in DWSIM Wilson convention."""
    lam, dlam = {}, {}
    for i in comps:
        for j in comps:
            if i == j:
                lam[(i, j)] = 1.0
                dlam[(i, j)] = 0.0
                continue
            rec = _pair_record(params, i, j, "A")
            a_ij = rec[0][0] if rec is not None else 0.0
            ratio = v_map[j] / v_map[i]
            if a_ij == 0.0:
                lam[(i, j)] = ratio
                dlam[(i, j)] = 0.0
            else:
                L_ij = ratio * exp(-a_ij / (R_CAL * T))
                lam[(i, j)] = L_ij
                dlam[(i, j)] = L_ij * a_ij / (R_CAL * T**2)
    return lam, dlam


def wilson_ln_gamma(comps, params: dict, v_map: dict, x: dict, T) -> dict:
    """Evaluate Wilson ``ln(gamma_i)`` (floats or Pyomo exprs)."""
    lam, _ = _wilson_matrices(comps, params, v_map, T)
    S = {i: sum(x[j] * lam[(i, j)] for j in comps) for i in comps}
    return {
        i: 1.0 - log(S[i]) - sum(x[k] * lam[(k, i)] / S[k] for k in comps)
        for i in comps
    }


def wilson_dln_gamma_dT(comps, params: dict, v_map: dict, x: dict, T) -> dict:
    """Exact ``d ln(gamma_i)/dT`` at constant composition."""
    lam, dlam = _wilson_matrices(comps, params, v_map, T)
    S = {i: sum(x[j] * lam[(i, j)] for j in comps) for i in comps}
    dS = {i: sum(x[j] * dlam[(i, j)] for j in comps) for i in comps}
    return {
        i: -dS[i] / S[i] - sum(x[k] / S[k] * (dlam[(k, i)] - lam[(k, i)] * dS[k] / S[k]) for k in comps)
        for i in comps
    }


def wilson_excess_gh(comps, params: dict, v_map: dict, x: dict, T):
    """Return exact analytical ``(g^E, h^E)`` in J/mol for Wilson."""
    lam, dlam = _wilson_matrices(comps, params, v_map, T)
    gE_RT = 0.0
    hE = 0.0
    for i in comps:
        Si = sum(x[j] * lam[(i, j)] for j in comps)
        dSi = sum(x[j] * dlam[(i, j)] for j in comps)
        gE_RT = gE_RT - x[i] * log(Si)
        hE = hE + corr.R_GAS * (T**2) * x[i] * (dSi / Si)
    return corr.R_GAS * T * gE_RT, hE


class _ActivityLiquidBase(Ideal):
    """Liquid-phase activity-coefficient EoS compatible with IDAES ``SmoothVLE`` + ``LogBubbleDew``."""

    @classmethod
    def _ln_gamma_map(cls, b, p, x: dict, Tk):
        raise NotImplementedError

    @classmethod
    def _excess_gh(cls, b, p, x: dict, Tk):
        """Thermodynamically consistent ``(g^E, h^E)`` in J/mol."""
        raise NotImplementedError

    @classmethod
    def _dln_gamma_dT_map(cls, b, p, x: dict, Tk):
        """``d ln(gamma_i)/dT`` per component; ``None`` makes h^E fall back on :meth:`_excess_gh`."""
        return None

    @classmethod
    def _excess_enthalpy(cls, b, p, x: dict, Tk):
        """Excess enthalpy in J/mol as DWSIM computes it: ``-R*T^2 * sum(x_i * d gamma_i/dT)``.

        Gibbs-Helmholtz has ``d ln(gamma_i)/dT`` there, so DWSIM weights each term
        with gamma_i.  The form is kept because it is what the file's stream
        enthalpies contain; both agree for an ideal solution.
        """
        dlng = cls._dln_gamma_dT_map(b, p, x, Tk)
        if dlng is None:
            return cls._excess_gh(b, p, x, Tk)[1]
        lng = cls._ln_gamma_map(b, p, x, Tk)
        return -corr.R_GAS * Tk**2 * sum(x[j] * exp(lng[j]) * dlng[j] for j in x)

    @staticmethod
    def _phase_x(b, p):
        mf = b.get_mole_frac(p)
        return {j: mf[p, j] for j in b.components_in_phase(p)}

    @staticmethod
    def _option(b, name: str):
        """Package option written by :func:`thermo_spec`."""
        return (b.params.config.parameter_data.get("dwsim_options") or {}).get(name, False)

    @classmethod
    def _ln_f_over_x(cls, b, j, ln_g, T, P):
        """``ln(f_i / x_i)`` in Pa of liquid component ``j`` with activity coefficient ``exp(ln_g)``.

        Every fugacity expression below goes through this method, so all
        activity-coefficient models share DWSIM's reference fugacity: vapour
        pressure times Poynting factor, or Henry's constant (without activity
        coefficient) for a compound above its critical temperature.
        """
        d = _dw(b.params.get_component(j))
        Tk = _T(b, T)
        if cls._option(b, "poynting") and not corr.always_henry(d.get("henry")):
            Pa = pyunits.convert(P, to_units=pyunits.Pa) / pyunits.Pa
            ln_g = ln_g + corr.ln_poynting_value(d["psat"], d["dens_liq"], Pa, Tk, d["tc"], d["pc"], d["omega"])
        return _ln_liquid_ref(d, Tk, ln_g)

    @classmethod
    def act_coeff_phase_comp(cls, b, p, j):
        x = cls._phase_x(b, p)
        return exp(cls._ln_gamma_map(b, p, x, _T(b, b.temperature))[j])

    @classmethod
    def _fug(cls, b, p, j, T):
        x = cls._phase_x(b, p)
        ln_g = cls._ln_gamma_map(b, p, x, _T(b, T))[j]
        f = x[j] * exp(cls._ln_f_over_x(b, j, ln_g, T, b.pressure)) * pyunits.Pa
        return pyunits.convert(f, b.params.get_metadata().derived_units.PRESSURE)

    @classmethod
    def fug_phase_comp(cls, b, p, j):
        return cls._fug(b, p, j, b.temperature)

    @classmethod
    def fug_phase_comp_eq(cls, b, p, j, pp):
        return cls._fug(b, p, j, b._teq[pp])

    @classmethod
    def _log_fug(cls, b, p, j, x, log_x, T, P=None):
        ln_g = cls._ln_gamma_map(b, p, x, _T(b, T))[j]
        return log_x[j] + cls._ln_f_over_x(b, j, ln_g, T, b.pressure if P is None else P)

    @classmethod
    def log_fug_phase_comp(cls, b, p, j):
        x = cls._phase_x(b, p)
        log_x = {k: b.log_mole_frac_phase_comp[p, k] for k in b.components_in_phase(p)}
        return cls._log_fug(b, p, j, x, log_x, b.temperature)

    @classmethod
    def log_fug_phase_comp_eq(cls, b, p, j, pp):
        x = cls._phase_x(b, p)
        log_x = {k: b.log_mole_frac_phase_comp[p, k] for k in b.components_in_phase(p)}
        return cls._log_fug(b, p, j, x, log_x, b._teq[pp])

    @classmethod
    def log_fug_phase_comp_Tbub(cls, b, p, j, pp):
        x = {k: b.mole_frac_comp[k] for k in b.components_in_phase(p)}
        return cls._log_fug(b, p, j, x, b.log_mole_frac_comp, b.temperature_bubble[pp])

    @classmethod
    def log_fug_phase_comp_Tdew(cls, b, p, j, pp):
        x = {k: b._mole_frac_tdew[pp[0], pp[1], k] for k in b.components_in_phase(p)}
        log_x = {k: b.log_mole_frac_tdew[pp[0], pp[1], k] for k in b.components_in_phase(p)}
        return cls._log_fug(b, p, j, x, log_x, b.temperature_dew[pp])

    @classmethod
    def log_fug_phase_comp_Pbub(cls, b, p, j, pp):
        x = {k: b.mole_frac_comp[k] for k in b.components_in_phase(p)}
        return cls._log_fug(b, p, j, x, b.log_mole_frac_comp, b.temperature, b.pressure_bubble[pp])

    @classmethod
    def log_fug_phase_comp_Pdew(cls, b, p, j, pp):
        x = {k: b._mole_frac_pdew[pp[0], pp[1], k] for k in b.components_in_phase(p)}
        log_x = {k: b.log_mole_frac_pdew[pp[0], pp[1], k] for k in b.components_in_phase(p)}
        return cls._log_fug(b, p, j, x, log_x, b.temperature, b.pressure_dew[pp])

    @classmethod
    def enth_mol_phase(cls, b, p):
        if cls._option(b, "lee_kesler"):
            return _ig_mixture(b, p, "enth_mol_ig_comp") + _lee_kesler_departures(b, p)[0]
        h = Ideal.enth_mol_phase(b, p)
        excess = cls._option(b, "excess_enthalpy")
        if excess:
            x, Tk = cls._phase_x(b, p), _T(b, b.temperature)
            if excess == "gibbs-helmholtz":         # a script written before v0.4.0
                hE = cls._excess_gh(b, p, x, Tk)[1]
            else:                                   # True, or -1 where DWSIM subtracts it
                hE = float(excess) * cls._excess_enthalpy(b, p, x, Tk)
            h = h + pyunits.convert(hE * pyunits.J / pyunits.mol, b.params.get_metadata().derived_units.ENERGY_MOLE)
        return h

    @classmethod
    def entr_mol_phase(cls, b, p):
        if cls._option(b, "lee_kesler"):
            return _ig_entropy(b, p) + _lee_kesler_departures(b, p)[1]
        s = Ideal.entr_mol_phase(b, p)
        if cls._option(b, "excess_enthalpy"):
            Tk = _T(b, b.temperature)
            gE, hE = cls._excess_gh(b, p, cls._phase_x(b, p), Tk)
            sE = (hE - gE) / Tk * pyunits.J / pyunits.mol / pyunits.K
            s = s + pyunits.convert(sE, b.params.get_metadata().derived_units.ENTROPY_MOLE)
        return s


def _ig_mixture(b, p, method: str):
    """Mole-fraction average of an ideal-gas property over the components of phase ``p``."""
    mf = b.get_mole_frac(p)
    return sum(mf[p, j] * getattr(DwsimPure, method).return_expression(b, b.params.get_component(j), b.temperature)
               for j in b.components_in_phase(p))


def _ig_entropy(b, p):
    """Entropy of phase ``p`` as an ideal-gas mixture at its temperature and pressure."""
    mf = b.get_mole_frac(p)
    mixing = sum(mf[p, j] * log(mf[p, j] * b.pressure / b.params.pressure_ref) for j in b.components_in_phase(p))
    return _ig_mixture(b, p, "entr_mol_ig_comp") - Ideal.gas_constant(b) * mixing


def _lee_kesler_departures(b, p):
    """``(enthalpy, entropy)`` departure of phase ``p`` from the ideal gas, with units.

    Adds the reduced temperature of the phase and the reduced densities of the two
    reference fluids to the state block, with their equations.  They start at the
    solution for the present state, so a value read from a solved model is right even
    if it is the first use of the enthalpy; :func:`refresh_lee_kesler` repeats that
    after a state has been written into the block without solving it.
    """
    lk = b.component(f"lee_kesler_{p}")
    if lk is None:
        crit = {}
        for j in b.components_in_phase(p):
            d = _dw(b.params.get_component(j))
            crit[j] = (d["tc"], d["pc"], d["omega"])
        mf = b.get_mole_frac(p)
        phase = "Vap" if b.params.get_phase(p).is_vapor_phase() else "Liq"
        T = _T(b, b.temperature)
        P = pyunits.convert(b.pressure, to_units=pyunits.Pa) / pyunits.Pa
        tc, vc, omega = lee_kesler.pseudo_critical({j: mf[p, j] for j in crit}, crit)

        lk = Block(doc="Lee-Kesler equation of state")
        b.add_component(f"lee_kesler_{p}", lk)
        lk.tr = Var(initialize=0.7, doc="reduced temperature")
        lk.y = Var(list(lee_kesler.FLUIDS), initialize=1.0, doc="reduced density of the reference fluids")
        lk.phase = phase
        lk.temperature = Expression(expr=T)
        lk.temperature_crit = Expression(expr=tc)
        lk.omega = Expression(expr=omega)
        lk.p_over_t = Expression(expr=lee_kesler.reduced_p_over_t(T, P, vc, omega))
        lk.tr_eqn = Constraint(expr=lk.tr * lk.temperature_crit == lk.temperature)
        lk.state = Expression(list(lee_kesler.FLUIDS), ["tr", "p_over_t"])
        lk.departure = Expression(list(lee_kesler.FLUIDS), ["enth", "entr"])
        lk.y_eqn = Constraint(list(lee_kesler.FLUIDS))
        for name, f in lee_kesler.FLUIDS.items():
            if phase == "Liq":
                lk.y[name].setlb(lee_kesler.Y_LIQ_MIN)
            lk.state[name, "tr"], lk.state[name, "p_over_t"] = lee_kesler.limited_state(f, phase, lk.tr, lk.p_over_t)
            t, pt = lk.state[name, "tr"], lk.state[name, "p_over_t"]
            lk.y_eqn[name] = lee_kesler.p_over_t(f, t, lk.y[name]) == pt
            lk.departure[name, "enth"], lk.departure[name, "entr"] = lee_kesler.reduced_departures(f, t, pt, lk.y[name])
        h, s = lee_kesler.mix(lk.tr, lk.temperature, lk.omega, *(
            [lk.departure[name, "enth"], lk.departure[name, "entr"]] for name in lee_kesler.FLUIDS))
        lk.enth, lk.entr = Expression(expr=h), Expression(expr=s)
        _start_lee_kesler(lk)
    du = b.params.get_metadata().derived_units
    return (pyunits.convert(lk.enth * pyunits.J / pyunits.mol, du.ENERGY_MOLE),
            pyunits.convert(lk.entr * pyunits.J / pyunits.mol / pyunits.K, du.ENTROPY_MOLE))


def _start_lee_kesler(lk) -> None:
    """Solve the equations of one ``lee_kesler_<phase>`` block for the state its parent holds."""
    try:
        tr = value(lk.temperature) / value(lk.temperature_crit)
        lk.tr.set_value(tr)
        for name, f in lee_kesler.FLUIDS.items():
            t, pt = lee_kesler.limited_state(f, lk.phase, tr, value(lk.p_over_t))
            lk.y[name].set_value(lee_kesler.density(f, lk.phase, t, pt))
    except (ValueError, ArithmeticError, TypeError) as err:      # no state yet
        _log.debug("no start for %s: %s", lk.name, err)


def refresh_lee_kesler(block) -> None:
    """Bring the Lee-Kesler densities below ``block`` in line with the states written into it.

    The enthalpy of a package with Lee-Kesler departures depends on solved variables.
    Code that sets temperature, pressure or composition of a state block and reads an
    enthalpy without solving has to call this first.
    """
    for lk in block.component_data_objects(Block, descend_into=True):
        if lk.local_name.startswith("lee_kesler_"):
            _start_lee_kesler(lk)


class DwsimLeeKeslerVapor(Ideal):
    """Ideal-gas fugacities with Lee-Kesler enthalpy and entropy, as in DWSIM's activity packages."""

    @staticmethod
    def enth_mol_phase(b, p):
        return _ig_mixture(b, p, "enth_mol_ig_comp") + _lee_kesler_departures(b, p)[0]

    @staticmethod
    def entr_mol_phase(b, p):
        return _ig_entropy(b, p) + _lee_kesler_departures(b, p)[1]


class DwsimNRTL(_ActivityLiquidBase):
    """Liquid-phase NRTL activity-coefficient EoS matching DWSIM's exact parameterisation."""

    @classmethod
    def _ln_gamma_map(cls, b, p, x, Tk):
        comps = list(b.components_in_phase(p))
        params = b.params.config.parameter_data.get("dwsim_nrtl", {})
        return nrtl_ln_gamma(comps, params, x, Tk)

    @classmethod
    def _dln_gamma_dT_map(cls, b, p, x, Tk):
        comps = list(b.components_in_phase(p))
        params = b.params.config.parameter_data.get("dwsim_nrtl", {})
        return nrtl_dln_gamma_dT(comps, params, x, Tk)

    @classmethod
    def _excess_gh(cls, b, p, x, Tk):
        comps = list(b.components_in_phase(p))
        params = b.params.config.parameter_data.get("dwsim_nrtl", {})
        return nrtl_excess_gh(comps, params, x, Tk)


class DwsimUNIQUAC(_ActivityLiquidBase):
    """Liquid-phase UNIQUAC activity-coefficient EoS matching DWSIM's exact parameterisation."""

    @classmethod
    def _rq(cls, b, comps):
        r_map = {j: _dw(b.params.get_component(j))["uniquac_r"] for j in comps}
        q_map = {j: _dw(b.params.get_component(j))["uniquac_q"] for j in comps}
        return r_map, q_map

    @classmethod
    def _ln_gamma_map(cls, b, p, x, Tk):
        comps = list(b.components_in_phase(p))
        params = b.params.config.parameter_data.get("dwsim_uniquac", {})
        r_map, q_map = cls._rq(b, comps)
        return uniquac_ln_gamma(comps, params, r_map, q_map, x, Tk)

    @classmethod
    def _dln_gamma_dT_map(cls, b, p, x, Tk):
        comps = list(b.components_in_phase(p))
        params = b.params.config.parameter_data.get("dwsim_uniquac", {})
        r_map, q_map = cls._rq(b, comps)
        return uniquac_dln_gamma_dT(comps, params, r_map, q_map, x, Tk)

    @classmethod
    def _excess_gh(cls, b, p, x, Tk):
        comps = list(b.components_in_phase(p))
        params = b.params.config.parameter_data.get("dwsim_uniquac", {})
        r_map, q_map = cls._rq(b, comps)
        return uniquac_excess_gh(comps, params, r_map, q_map, x, Tk)


class DwsimWilson(_ActivityLiquidBase):
    """Liquid-phase Wilson activity-coefficient EoS matching DWSIM's exact parameterisation."""

    @classmethod
    def _vref(cls, b, comps):
        return {j: _dw(b.params.get_component(j))["v_liq_ref"] for j in comps}

    @classmethod
    def _ln_gamma_map(cls, b, p, x, Tk):
        comps = list(b.components_in_phase(p))
        params = b.params.config.parameter_data.get("dwsim_wilson", {})
        return wilson_ln_gamma(comps, params, cls._vref(b, comps), x, Tk)

    @classmethod
    def _dln_gamma_dT_map(cls, b, p, x, Tk):
        comps = list(b.components_in_phase(p))
        params = b.params.config.parameter_data.get("dwsim_wilson", {})
        return wilson_dln_gamma_dT(comps, params, cls._vref(b, comps), x, Tk)

    @classmethod
    def _excess_gh(cls, b, p, x, Tk):
        comps = list(b.components_in_phase(p))
        params = b.params.config.parameter_data.get("dwsim_wilson", {})
        return wilson_excess_gh(comps, params, cls._vref(b, comps), x, Tk)


class DwsimUNIFAC(_ActivityLiquidBase):
    """Liquid-phase UNIFAC activity-coefficient EoS with the group counts stored by DWSIM."""

    @classmethod
    def _data(cls, b) -> dict:
        return b.params.config.parameter_data["dwsim_unifac"]

    @staticmethod
    def _ln_wilson(b, j, Tk):
        d = _dw(b.params.get_component(j))
        return ln_wilson_fugacity(d["tc"], d["pc"], d["omega"], Tk)

    @classmethod
    def _ln_gamma_map(cls, b, p, x, Tk):
        u = cls._data(b)
        out = unifac_ln_gamma(list(b.components_in_phase(p)), u, x, Tk)
        for j in u["wilson_k"]:
            # DWSIM finds no gamma for a compound without groups and falls back on
            # Wilson's K-value; this gamma makes gamma * Psat equal to that K * P
            out[j] = cls._ln_wilson(b, j, Tk) - DwsimPure.pressure_sat_comp.return_log_expression(
                b, b.params.get_component(j), Tk * pyunits.K)
        return out

    @classmethod
    def _ln_f_over_x(cls, b, j, ln_g, T, P):
        """Wilson's K-value is the whole K-value: no Poynting factor goes on top of it."""
        if j in cls._data(b)["wilson_k"]:
            return cls._ln_wilson(b, j, _T(b, T))
        return super()._ln_f_over_x(b, j, ln_g, T, P)

    @classmethod
    def _dln_gamma_dT_map(cls, b, p, x, Tk):
        return unifac_dln_gamma_dT(list(b.components_in_phase(p)), cls._data(b), x, Tk)

    @classmethod
    def _excess_gh(cls, b, p, x, Tk):
        return unifac_excess_gh(list(b.components_in_phase(p)), cls._data(b), x, Tk)


class DwsimMODFAC(DwsimUNIFAC):
    """Modified UNIFAC (Dortmund). The spec holds everything that differs from UNIFAC:
    R and Q, temperature-dependent interactions and the exponent 3/4 in the combinatorial part."""


# ---------------------------------------------------------------------------
# thermo spec  (Flowsheet + package  ->  JSON-friendly dict)
# ---------------------------------------------------------------------------
def _version(version: str, parts: int = 2) -> tuple:
    """The first numbers of a DWSIM version such as 5.8.7356.18801; () if it has none."""
    try:
        return tuple(int(v) for v in version.split(".")[:parts])
    except ValueError:
        return ()


_ENTHALPY_MODES = {"0": "LeeKesler", "1": "Ideal", "2": "Excess"}


def enthalpy_mode(pkg: PropertyPackage, version: str = "") -> str:
    """DWSIM's enthalpy method for the package: LeeKesler, Ideal, Excess, ExpData or LiqCp_Excess.

    Files saved before DWSIM 5.8 hold it as ``PP_ENTH_CP_CALC_METHOD``.  Some files
    carry both settings.  The stored enthalpies of the sample saved by build 5.8.7344
    (Pervaporation) follow the older one, those of build 5.8.7356 (cs2) the newer one.
    """
    old = _ENTHALPY_MODES.get(pkg.options.get("PP_ENTH_CP_CALC_METHOD", "").strip(), "")
    new = pkg.options.get("EnthalpyEntropyCpCvCalculationMode", "").strip()
    if old and new:
        return old if () < _version(version, 3) <= (5, 8, 7344) else new
    return old or new


def _liquid_pv(model: str, version: str) -> bool:
    """Whether DWSIM's ideal-liquid enthalpy contains the term P*V.

    Older versions store H_ig - Hvap alone.  The liquid enthalpies of the samples, up to
    60 bar, tell the two apart without a contradiction: the activity packages got the term
    between builds 5.2.6731 and 5.2.6820, Raoult's law between 5.5.6886 and 5.6.6975.
    """
    build = _version(version, 3)
    return not build or build >= ((5, 6) if model == "Ideal" else (5, 2, 6800))


def _poynting_enabled(pkg: PropertyPackage) -> bool:
    """DWSIM's Poynting switch: an element of its own since 5.8, before that ``PP_POYNTING``
    in the nested <Parameters>.  On unless the file says otherwise, as in DWSIM."""
    flag = pkg.options.get("LiquidFugacity_UsePoyntingCorrectionFactor")
    if flag is not None:
        return flag.strip().lower() != "false"
    return pkg.options.get("PP_POYNTING", "1").strip() not in ("0", "false", "False")


def _conflicting_pairs(pkg: PropertyPackage, model: str, names) -> list:
    """NRTL/UNIQUAC pairs whose records ``a|b`` and ``b|a`` do not mirror each other."""
    records = {"NRTL": pkg.nrtl, "UNIQUAC": pkg.uniquac}.get(model, {})
    out = []
    for pair, rec in records.items():
        a, b = pair.split("|")
        rev = records.get(f"{b}|{a}")
        if rev is None or a > b or a not in names or b not in names:
            continue
        mirror = {k: k[:-2] + {"12": "21", "21": "12"}[k[-2:]] if k != "alpha12" else k for k in rec}
        if any(abs(rec[k] - rev[m]) > 1e-6 for k, m in mirror.items()):
            out.append((a, b))
    return out


def _henry_rules(version: tuple, enabled: bool = True) -> list:
    """What DWSIM puts in place of the vapour pressure above Tc: functions CAS number -> ``(Hcp, C)``.

    ``None`` stands for the vapour-pressure equation, extrapolated.  Since 8.4.5 DWSIM has a
    long list of constants and extrapolates for the other compounds, or for all when Henry's
    constants are switched off in the package; before, it had a short list and used nitrogen's
    constants for the rest.  The rule of the file's version comes first.  The older one follows
    because a file can hold results that a newer version has loaded and saved but not calculated
    again; the last rule is what one sample with an electrolysis cell shows.
    """
    def recent(cas):
        return corr.HENRY_SANDER.get(cas) if enabled else None

    def older(cas):
        return corr.HENRY_BEFORE_8_4_5.get(cas, corr.HENRY_DEFAULT)

    def extrapolated(cas):
        return None

    return ([recent, older] if not version or version >= (8, 4, 5) else [older]) + [extrapolated]


# package kinds that use Henry's law; UNIFAC and its variants share DWSIM's activity base class
_HENRY_KINDS = {"Raoult", "NRTL", "UNIQUAC", "Wilson", "UNIFAC", "UNIFACLL", "MODFAC", "NISTMFAC"}


def _henry_entries(fs: Flowsheet, pkg: PropertyPackage, names: Iterable[str], t_min: float, t_lo: float):
    """Henry's law data for the compounds that dissolve above their critical temperature.

    Returns ``({name: entry}, notes)``.  DWSIM's Raoult and activity-coefficient
    packages replace the vapour pressure by Henry's constant there.  Which compounds
    are concerned is read from the temperatures of the file's streams that contain
    liquid; a compound that occurs in vapour only is judged by those streams.
    Which of :func:`_henry_rules` the results in the file follow is checked against the
    phase compositions it holds, for all compounds together: one DWSIM version treats
    them alike, and hydrogen with x = 1e-16 says nothing itself but oxygen of the same file does.

    ``t_min`` is the coldest stream of the flowsheet and ``t_lo`` the lower temperature
    bound of the model.  Every stream of the model holds a trace of every compound of its
    package, so the bend of :func:`correlations.ln_henry_value` has to lie below the
    coldest stream of all, not only below those in which DWSIM has the compound.
    """
    span = max(t_min - t_lo, 30.0)
    t_ext, dt_ext = round(t_min - span / 3.0, 2), round(span / 15.0, 3)
    version = _version(fs.dwsim_version, 3)
    enabled = pkg.options.get("UseHenryConstants", "true").strip().lower() != "false"
    switch = "tc" if pkg.kind == "Raoult" else "blend"
    lo, hi = corr.HENRY_WINDOW[switch]
    # all such streams of the file, not only this package's, so that equal packages stay equal
    streams = [s for s in fs.streams.values()
               if s.flow_mol > 0 and s.temperature > 0 and s.pressure > 0
               and (s.package_id not in fs.packages or fs.packages[s.package_id].kind in _HENRY_KINDS)]
    rules = _henry_rules(version, enabled)
    found, notes = {}, []
    for n in names:
        c = fs.compounds[n]
        if not c.tc > 0:
            continue                            # thermo_spec reports it
        with_n = [s for s in streams if s.z.get(n, 0.0) > 1e-9]
        wet = [s for s in with_n if s.vapor_fraction < 1.0 - 1e-6]
        tr = [s.temperature / c.tc for s in (wet or with_n)]
        if (8, 4, 0) <= version < (8, 4, 5) and enabled and tr and min(tr) < lo and c.cas in corr.HENRY_BEFORE_8_4_5:
            notes.append(f"DWSIM 8.4.0 to 8.4.3 use Henry's constant of {n} below its critical temperature too; "
                         "the model uses the vapour pressure there")
        if not tr or max(tr) <= lo or (not wet and min(tr) < hi):
            continue
        try:
            psat = corr.psat_spec(c.db, c.psat.eq, c.psat.coeffs)
        except corr.CorrelationError:
            continue                            # thermo_spec reports it

        def ln_f(constants, T):
            if constants is None:
                try:
                    return value(corr.ln_psat_value(psat, T, c.tc, c.pc, c.omega))
                except (ValueError, ArithmeticError):       # negative or infinite above Tc
                    return math.nan
            return corr.ln_henry_value({"hcp": constants[0], "c": constants[1]}, T)

        # y*P/x of the stored two-phase streams is Henry's constant itself
        stored = [(s.temperature, math.log(s.vapor.x[n] * s.pressure / s.liquid.x[n])) for s in wet
                  if 1e-6 < s.vapor_fraction and s.temperature >= max(hi, 1.0) * c.tc
                  and s.liquid2_fraction < 1e-9 and s.solid_fraction < 1e-9
                  and s.liquid.x.get(n, 0.0) > 1e-9 and s.vapor.x.get(n, 0.0) > 1e-9]
        # count matches instead of averaging: some files hold snapshots of a dynamic run,
        # whose streams are partly out of equilibrium
        hits = [sum(abs(ln_h - ln_f(rule(c.cas), T)) < 0.02 for T, ln_h in stored) for rule in rules]
        found[n] = (hits, len(stored), min(tr) < hi)

    totals = [sum(hits[k] for hits, _, _ in found.values()) for k in range(len(rules))]
    best = totals.index(max(totals))
    entries = {}
    for n, (hits, n_stored, crosses) in found.items():
        cas, k = fs.compounds[n].cas, hits[best]
        constants = rules[best](cas)
        above = f"{n} is above its critical temperature{' in part of the flowsheet' if crosses else ''}"
        check = "" if not n_stored else (
            f"; {'reproduces' if k else 'does not reproduce'} the stored equilibrium of {k or n_stored}"
            f"{f' of {n_stored}' if 0 < k < n_stored else ''} stream(s)")
        if constants is None:
            why = ("the phase compositions stored in the file show that DWSIM did the same" if best
                   else "as in DWSIM, which has no Henry's constants for it" if enabled
                   else "as in DWSIM, where Henry's constants are switched off")
            notes.append(f"{above}; its vapour-pressure equation is extrapolated ({why}{check})")
            if not crosses:                     # DWSIM then leaves out activity coefficient and Poynting factor
                entries[n] = {"psat": True, "switch": None}
            continue
        entries[n] = {"hcp": constants[0], "c": constants[1], "switch": switch if crosses else None}
        origin = "tabulated"
        if constants == corr.HENRY_DEFAULT and cas != "7727-37-9":
            origin = "DWSIM's default, which is nitrogen's"
        if best:
            origin += ", as in DWSIM before 8.4.5"
        bend = ""
        if not crosses:
            entries[n].update(t_ext=t_ext, dt_ext=dt_ext)
            bend = f"; bent down below {t_ext:g} K for the solver"
        notes.append(
            f"{above}; as in DWSIM it dissolves by Henry's law {'there ' if crosses else ''}instead of an extrapolated "
            f"vapour pressure (Hcp = {constants[0]:g} mol/(m3 Pa), C = {constants[1]:g} K, {origin}{check}{bend})"
        )
    return entries, notes


def _outside_lee_kesler(fs: Flowsheet, pkg: PropertyPackage, names) -> list:
    """Tags of the package's streams at whose state a phase has no Lee-Kesler root.

    :func:`lee_kesler.departures` then gives the value at the end of the branch.
    """
    crit = {n: (fs.compounds[n].tc, fs.compounds[n].pc, fs.compounds[n].omega) for n in names}
    out = []
    for s in fs.streams.values():
        if s.package_id != pkg.id or not (s.flow_mol > 0 and s.temperature > 0 and s.pressure > 0):
            continue
        for phase, frac, ph in (("Vap", s.vapor_fraction, s.vapor), ("Liq", 1.0 - s.vapor_fraction, s.liquid)):
            x = {n: v for n, v in (ph.x if 1e-6 < frac < 1.0 - 1e-6 else s.z).items() if n in crit and v > 1e-9}
            if frac <= 1e-6 or not x:
                continue
            total = sum(x.values())
            x = {n: v / total for n, v in x.items()}
            if not lee_kesler.root_error(phase, s.temperature, s.pressure, x, crit) < 1e-4:
                out.append(s.tag)
                break
    return out


def thermo_spec(fs: Flowsheet, pkg: PropertyPackage, compounds: Optional[Iterable[str]] = None,
                t_range=None, p_range=None, flow_max=None) -> dict:
    """Collect everything the IDAES property package needs, as plain data."""
    if pkg.kind not in SUPPORTED_PACKAGES:
        raise ThermoError(
            f"property package '{pkg.kind}' is not supported yet "
            f"(supported: {', '.join(sorted(SUPPORTED_PACKAGES))})")
    model = SUPPORTED_PACKAGES[pkg.kind]
    names = list(compounds) if compounds is not None else list(fs.compounds)
    if model == "IAPWS95":
        from .steam import steam_spec
        return steam_spec(fs, names)
    ts = [s.temperature for s in fs.streams.values() if math.isfinite(s.temperature)]
    ps = [s.pressure for s in fs.streams.values() if math.isfinite(s.pressure) and s.pressure > 0]
    fl = [s.flow_mol for s in fs.streams.values() if math.isfinite(s.flow_mol)]
    t_min = min(ts + [298.15])
    t_lo, t_hi = t_range or (min(0.5 * t_min, max(50.0, t_min - 150.0)), max(ts + [298.15]) + 300.0)
    p_lo, p_hi = p_range or (min(ps + [101325.0]) / 50.0, max(ps + [101325.0]) * 20.0)
    f_hi = flow_max or max(fl + [1.0]) * 100.0
    f_nom = max(fl + [1.0])

    comps, notes = {}, []
    mode = enthalpy_mode(pkg, fs.dwsim_version)
    lk = model in ACTIVITY_MODELS and mode == "LeeKesler"
    needs_hvap = model not in CUBIC_MODELS
    henry = {}
    if model not in CUBIC_MODELS:
        henry, henry_notes = _henry_entries(fs, pkg, names, t_min, t_lo)
        notes.extend(henry_notes)
    for n in names:
        c = fs.compounds[n]
        if c.is_petroleum_fraction:
            raise ThermoError(f"compound '{n}' is a petroleum fraction / hypothetical; not supported yet")
        if not (c.tc > 0 and c.pc > 0 and c.mw > 0):
            raise ThermoError(f"compound '{n}' has no critical properties or molar weight")
        try:
            cp = corr.cp_ig_spec(c.db, c.cp_ig.eq, c.cp_ig.coeffs, mw=c.mw)
        except corr.CorrelationError as e:
            raise ThermoError(f"compound '{n}': {e}") from e
        dens = corr.dens_liq_spec(c.db, c.dens_liq.eq, c.dens_liq.coeffs, c.tc, c.pc, c.omega, c.zra, mw=c.mw)
        entry = {
            "name": n, "mw": c.mw, "tc": c.tc, "pc": c.pc, "omega": c.omega,
            "cp_ig": cp,
            "psat": corr.psat_spec(c.db, c.psat.eq, c.psat.coeffs),
            "dens_liq": dens,
        }
        if needs_hvap:
            hv = corr.hvap_spec(c.db, c.hvap.eq, c.hvap.coeffs, allow_pitzer=True, omega=c.omega,
                                mw=c.mw, nbp=c.nbp, tc=c.tc)
            if hv["form"] == "pitzer" and not lk:       # Lee-Kesler enthalpies do not use it
                notes.append(
                    f"compound '{n}' has no Hvap correlation in the file; Pitzer's acentric-factor "
                    "correlation is used for liquid enthalpy"
                )
            entry["hvap"] = hv
        if n in henry:
            entry["henry"] = henry[n]
        if model == "UNIQUAC":
            if not (c.uniquac_r > 0 and c.uniquac_q > 0):
                raise ThermoError(f"compound '{n}' has no UNIQUAC structural parameters (UNIQUAC_R / UNIQUAC_Q)")
            entry["uniquac_r"] = c.uniquac_r
            entry["uniquac_q"] = c.uniquac_q
        if model == "Wilson":
            t_vref = min(298.15, 0.9 * c.tc)
            rho_ref = corr.dens_liq_value(dens, t_vref, c.tc, c.pc)
            entry["v_liq_ref"] = 1.0 / rho_ref  # m3/mol
        comps[c.key] = entry

    kij = {}
    if model in CUBIC_MODELS:
        for pair, v in pkg.kij.items():
            a, b = pair.split("|")
            if a not in names or b not in names:
                continue
            rev = pkg.kij.get(f"{b}|{a}")
            # a zero is dropped only when it carries no information: next to a
            # non-zero reverse record it is a value of its own
            if v != 0.0 or rev:
                kij[f"{fs.compounds[a].key}|{fs.compounds[b].key}"] = v
            if rev is not None and a < b and abs(v - rev) > 1e-9:
                notes.append(
                    f"kij of {a} / {b} is stored with two values ({v:g} and {rev:g}); both are used, "
                    "each in the direction in which DWSIM applies it"
                )

    for a, b in _conflicting_pairs(pkg, model, names):
        notes.append(
            f"{model} parameters of {a} / {b} are stored twice with different values; as in DWSIM each compound's "
            "activity coefficient uses its own record, which is not an exact Gibbs-energy model"
        )
    nrtl, uniquac, wilson = {}, {}, {}
    if model == "NRTL":
        for pair, rec in pkg.nrtl.items():
            a, b = pair.split("|")
            if a in names and b in names:
                nrtl[f"{fs.compounds[a].key}|{fs.compounds[b].key}"] = dict(rec)
    elif model == "UNIQUAC":
        for pair, rec in pkg.uniquac.items():
            a, b = pair.split("|")
            if a in names and b in names:
                uniquac[f"{fs.compounds[a].key}|{fs.compounds[b].key}"] = dict(rec)
    elif model == "Wilson":
        for pair, rec in pkg.wilson.items():
            a, b = pair.split("|")
            if a in names and b in names:
                wilson[f"{fs.compounds[a].key}|{fs.compounds[b].key}"] = dict(rec)

    excess = model in ACTIVITY_MODELS and mode in ("Excess", "LiqCp_Excess")
    if excess and () < _version(fs.dwsim_version, 3) < (8, 6, 5):
        excess = -1                             # these versions subtract the excess enthalpy
    if model in CUBIC_MODELS and pkg.options.get("LiquidEnthalpyEntropyCpCvCalculationMode_EOS", "EOS") != "EOS":
        notes.append("the DWSIM file asks for liquid enthalpies from liquid heat capacities; the model uses the "
                     f"departure function of {model}, so liquid duties can differ")
    if model == "Ideal" and mode in ("Excess", "ExpData", "LiqCp_Excess"):
        notes.append(f"DWSIM enthalpy mode '{mode}' is mapped to the ideal form H_liq = H_ig - Hvap")
    if model in ACTIVITY_MODELS:
        notes.append(
            f"{model} uses an ideal-gas vapour phase with modified Raoult's law "
            f"(gamma-phi VLE{', Poynting factor' if _poynting_enabled(pkg) else ''}; "
            f"{'Lee-Kesler enthalpies' if lk else 'with excess enthalpy' if excess else 'without excess enthalpy'}, "
            "as the file asks)"
        )
        if lk:
            outside = _outside_lee_kesler(fs, pkg, names)
            if outside:
                notes.append(
                    f"the Lee-Kesler equation has no root for a phase of stream(s) {', '.join(outside[:5])}"
                    f"{' ...' if len(outside) > 5 else ''} at the stored state; its enthalpy is taken at the "
                    "end of the liquid or vapour branch and can differ from DWSIM's"
                )
        elif mode in ("ExpData", "LiqCp_Excess"):
            notes.append(f"DWSIM enthalpy mode '{mode}' (liquid heat capacities) is replaced by "
                         f"H_liq = H_ig - Hvap{' + excess enthalpy' if excess else ''}")
        if excess:
            notes.append("the excess enthalpy follows DWSIM, -R*T^2*sum(x*d(gamma)/dT), which weights each term "
                         "of the Gibbs-Helmholtz equation with gamma"
                         + ("; DWSIM before 8.6.5 subtracts it from the liquid enthalpy, and so does the model"
                            if excess == -1 else ""))
        if (pkg.options.get("VaporPhaseFugacityCalculationMode", "Ideal") != "Ideal"
                or pkg.options.get("PP_IDEAL_VAPOR_PHASE_FUG", "1") == "0"):
            notes.append("the DWSIM file asks for Peng-Robinson fugacities in the vapour; the model uses an ideal gas")
    spec = {
        "model": model,
        "package": pkg.kind,
        "components": comps,
        "kij": kij,
        "bounds": {
            "flow_mol": [0.0, f_nom, f_hi],
            "temperature": [t_lo, 298.15, t_hi],
            "pressure": [p_lo, 101325.0, p_hi],
        },
        "notes": notes,
    }
    if model in GROUP_MODELS:
        try:
            spec["unifac"], group_notes = group_contribution_spec(fs, model, names)
        except UnifacError as e:
            raise ThermoError(str(e)) from e
        notes.extend(group_notes)
    if nrtl:
        spec["nrtl"] = nrtl
    if uniquac:
        spec["uniquac"] = uniquac
    if wilson:
        spec["wilson"] = wilson
    if model not in CUBIC_MODELS:
        spec["liquid_pv"] = _liquid_pv(model, fs.dwsim_version)
    if model in ACTIVITY_MODELS:
        spec["poynting"] = _poynting_enabled(pkg)
        spec["excess_enthalpy"] = excess
        if lk:
            spec["lee_kesler"] = True
    return spec


# ---------------------------------------------------------------------------
# thermo spec  ->  IDAES GenericParameterBlock configuration
# ---------------------------------------------------------------------------
def build_property_config(spec: Dict, phases: str = "VLE") -> dict:
    """Return the ``configuration`` dict for ``GenericParameterBlock(**cfg)``.

    ``phases`` selects the phase set: ``"VLE"`` (vapour-liquid equilibrium),
    ``"Vap"`` (vapour only) or ``"Liq"`` (liquid only). The single-phase
    variants share the state variables of the VLE package, so units built on
    different variants can be connected directly with Arcs.
    """
    if phases not in ("VLE", "Vap", "Liq"):
        raise ValueError(f"phases must be 'VLE', 'Vap' or 'Liq', not {phases!r}")
    model = spec["model"]
    cubic = model in CUBIC_MODELS
    activity = model in ACTIVITY_MODELS
    if model == "SRK":
        patch_idaes_srk_cubic_roots()
    if not cubic:
        patch_idaes_saturation_estimates()
    form = log_fugacity if (cubic or activity) else fugacity
    components = {}
    for key, c in spec["components"].items():
        pdata = {
            "mw": (c["mw"] * 1e-3, pyunits.kg / pyunits.mol),
            "pressure_crit": (c["pc"], pyunits.Pa),
            "temperature_crit": (c["tc"], pyunits.K),
            "omega": c["omega"],
            "dwsim": {
                k: c.get(k)
                for k in ("tc", "pc", "omega", "cp_ig", "psat", "henry", "hvap", "dens_liq",
                          "uniquac_r", "uniquac_q", "v_liq_ref")
            },
        }
        comp = {
            "type": Component,
            "cp_mol_ig_comp": DwsimPure.cp_mol_ig_comp,
            "enth_mol_ig_comp": DwsimPure.enth_mol_ig_comp,
            "entr_mol_ig_comp": DwsimPure.entr_mol_ig_comp,
            "pressure_sat_comp": DwsimPure.pressure_sat_comp,
            "dens_mol_liq_comp": DwsimPure.dens_mol_liq_comp,
            "parameter_data": pdata,
        }
        if "liquid_pv" in spec:
            pdata["dwsim"]["liquid_pv"] = spec["liquid_pv"]
        if phases == "VLE":
            comp["phase_equilibrium_form"] = {("Vap", "Liq"): form}
        if not cubic:
            comp["enth_mol_liq_comp"] = DwsimPure.enth_mol_liq_comp
            comp["entr_mol_liq_comp"] = DwsimPure.entr_mol_liq_comp
        components[key] = comp

    if cubic:
        ctype = CubicType.SRK if model == "SRK" else CubicType.PR
        eos_cls = DwsimCubicPR78 if model == "PR78" else Cubic
        liq_eos = {"equation_of_state": eos_cls, "equation_of_state_options": {"type": ctype}}
        vap_eos = {"equation_of_state": eos_cls, "equation_of_state_options": {"type": ctype}}
        vle_state = CubicComplementarityVLE
        bubble_dew = LogBubbleDew
    elif activity:
        act_cls = {"NRTL": DwsimNRTL, "UNIQUAC": DwsimUNIQUAC, "Wilson": DwsimWilson,
                   "UNIFAC": DwsimUNIFAC, "MODFAC": DwsimMODFAC}[model]
        liq_eos = {"equation_of_state": act_cls}
        vap_eos = {"equation_of_state": Ideal}
        vle_state = SmoothVLE
        bubble_dew = LogBubbleDew
    else:
        liq_eos = {"equation_of_state": Ideal}
        vap_eos = {"equation_of_state": Ideal}
        vle_state, bubble_dew = SmoothVLE, IdealBubbleDew

    b = spec["bounds"]
    cfg = {
        "components": components,
        "phases": {k: v for k, v in (
            ("Liq", dict(type=LiquidPhase, **liq_eos)),
            ("Vap", dict(type=VaporPhase, **vap_eos)),
        ) if phases in ("VLE", k)},
        "base_units": {
            "time": pyunits.s, "length": pyunits.m, "mass": pyunits.kg,
            "amount": pyunits.mol, "temperature": pyunits.K,
        },
        "state_definition": FTPx,
        "state_bounds": {
            "flow_mol": (b["flow_mol"][0], b["flow_mol"][1], b["flow_mol"][2], pyunits.mol / pyunits.s),
            "temperature": (b["temperature"][0], b["temperature"][1], b["temperature"][2], pyunits.K),
            "pressure": (b["pressure"][0], b["pressure"][1], b["pressure"][2], pyunits.Pa),
        },
        "pressure_ref": (101325.0, pyunits.Pa),
        "temperature_ref": (298.15, pyunits.K),
        "include_enthalpy_of_formation": False,
    }
    if phases == "VLE":
        cfg["phases_in_equilibrium"] = [("Vap", "Liq")]
        cfg["phase_equilibrium_state"] = {("Vap", "Liq"): vle_state}
        cfg["bubble_dew_method"] = bubble_dew
    if cubic:
        kappa_key = "SRK_kappa" if model == "SRK" else "PR_kappa"
        kappa = {}
        keys = list(spec["components"])
        for i in keys:
            for j in keys:
                # ln(phi_i) of IDAES sums x_j*sqrt(a_j)*(1 - kappa[i, j]).  DWSIM applies
                # the record stored as "j|i" there, which matters for the pairs of its
                # database that hold two values (CO2|Water 0.0063, Water|CO2 -0.12155).
                kappa[(i, j)] = spec["kij"].get(f"{j}|{i}", spec["kij"].get(f"{i}|{j}", 0.0))
        cfg["parameter_data"] = {kappa_key: kappa}
    elif model in GROUP_MODELS:
        cfg["parameter_data"] = {
            "dwsim_unifac": spec["unifac"],
            "dwsim_options": {k: spec[k] for k in ("poynting", "excess_enthalpy") if k in spec},
        }
    elif activity:
        pdata_key = {"NRTL": "dwsim_nrtl", "UNIQUAC": "dwsim_uniquac", "Wilson": "dwsim_wilson"}[model]
        spec_key = {"NRTL": "nrtl", "UNIQUAC": "uniquac", "Wilson": "wilson"}[model]
        cfg["parameter_data"] = {
            pdata_key: dict(spec.get(spec_key, {})),
            # specs written before v0.4.0 lack these keys and keep the terms they had
            "dwsim_options": {
                "poynting": spec.get("poynting", False),
                "excess_enthalpy": spec.get("excess_enthalpy", "gibbs-helmholtz"),
            },
        }
    if activity and spec.get("lee_kesler"):
        # both phases, whichever activity model the liquid has
        cfg["parameter_data"].setdefault("dwsim_options", {})["lee_kesler"] = True
        if "Vap" in cfg["phases"]:
            cfg["phases"]["Vap"]["equation_of_state"] = DwsimLeeKeslerVapor
    return cfg


# ---------------------------------------------------------------------------
# reaction spec  ->  IDAES GenericReactionParameterBlock configuration
# ---------------------------------------------------------------------------
def build_reaction_config(rxn_spec: Dict) -> dict:
    """Build an IDAES ``GenericReactionParameterBlock`` configuration dict
    from a JSON-friendly stoichiometry/heat-of-reaction specification."""
    rate_reactions = {}
    for rkey, r in rxn_spec["reactions"].items():
        phase = r["phase"]
        stoich = {(phase, comp): float(nu) for comp, nu in r["stoichiometry"].items()}
        rate_reactions[rkey] = {
            "stoichiometry": stoich,
            "heat_of_reaction": constant_dh_rxn,
            "parameter_data": {
                "dh_rxn_ref": (float(r.get("dh_rxn_ref", 0.0)), pyunits.J / pyunits.mol),
            },
        }
    return {
        "base_units": {
            "time": pyunits.s, "length": pyunits.m, "mass": pyunits.kg,
            "amount": pyunits.mol, "temperature": pyunits.K,
        },
        "rate_reactions": rate_reactions,
    }

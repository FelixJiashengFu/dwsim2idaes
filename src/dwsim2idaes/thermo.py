"""Build IDAES generic (modular) property and reaction packages from DWSIM data.

The input is a small JSON-friendly ``thermo spec`` (see :func:`thermo_spec`)
so that generated model scripts can carry their own property data.
"""
from __future__ import annotations

import math
from typing import Dict, Iterable, Optional

from pyomo.environ import exp, log, value, units as pyunits

from idaes.core import Component, LiquidPhase, VaporPhase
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
from .ir import Flowsheet, PropertyPackage
from .unifac import (
    GROUP_MODELS,
    UnifacError,
    ln_wilson_fugacity,
    unifac_excess_gh,
    unifac_ln_gamma,
    unifac_spec,
)

R_CAL = 1.98721  # cal/(mol*K), exact constant used in DWSIM NRTL/UNIQUAC/Wilson

SUPPORTED_PACKAGES = {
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
        @staticmethod
        def build_parameters(cobj):
            pass

        @staticmethod
        def return_expression(b, cobj, T, dT=False):
            d = _dw(cobj)
            du = b.params.get_metadata().derived_units
            Tk = _T(b, T)
            if dT:
                dp = corr.dpsat_dT_value(d["psat"], Tk, d["tc"], d["pc"], d["omega"])
                return pyunits.convert(dp * pyunits.Pa / pyunits.K, du.PRESSURE / du.TEMPERATURE)
            p = corr.psat_value(d["psat"], Tk, d["tc"], d["pc"], d["omega"]) * pyunits.Pa
            return pyunits.convert(p, du.PRESSURE)

        @staticmethod
        def return_log_expression(b, cobj, T):
            d = _dw(cobj)
            Tk = _T(b, T)
            spec = d["psat"]
            # Direct log-space forms avoid exp() overflow/underflow in LogBubbleDew
            if spec["form"] == "eq":
                n = int(spec["eq"])
                A, B, C, D, E = spec["c"]
                s = math.log(spec["scale"]) if spec["scale"] != 1.0 else 0.0
                if n == 101:
                    return s + A + B / Tk + C * log(Tk) + D * Tk**E
                if n in (10, 207):
                    return s + A - B / (Tk + C)
                if n == 115:
                    return s + A + B / Tk + C * log(Tk) + D * Tk**2 + E / Tk**2
                if n == 119:
                    return s + A / Tk + B + C * Tk + D * Tk**2 + E * log(Tk)
                if n == 208:
                    return s + math.log(10.0) * (A - B / (Tk + C))
            elif spec["form"] == "lee_kesler":
                Tr = Tk / d["tc"]
                f0 = 5.92714 - 6.09648 / Tr - 1.28862 * log(Tr) + 0.169347 * Tr**6
                f1 = 15.2518 - 15.6875 / Tr - 13.4721 * log(Tr) + 0.43577 * Tr**6
                return math.log(d["pc"]) + f0 + d["omega"] * f1
            return log(corr.psat_value(spec, Tk, d["tc"], d["pc"], d["omega"]))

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
        """DWSIM ideal-liquid baseline: H_liq = H_ig(T) - Hvap(T)."""

        @staticmethod
        def build_parameters(cobj):
            pass

        @staticmethod
        def return_expression(b, cobj, T):
            d = _dw(cobj)
            hv = corr.hvap_value(d["hvap"], _T(b, T), d["tc"]) * pyunits.J / pyunits.mol
            h = DwsimPure.enth_mol_ig_comp.return_expression(b, cobj, T)
            return h - pyunits.convert(hv, b.params.get_metadata().derived_units.ENERGY_MOLE)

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
            ps = corr.psat_value(d["psat"], Tk, d["tc"], d["pc"], d["omega"])
            pref = pyunits.convert(b.params.pressure_ref, to_units=pyunits.Pa) / pyunits.Pa
            ds = (-hv / Tk - corr.R_GAS * log(ps / pref)) * pyunits.J / pyunits.mol / pyunits.K
            s = DwsimPure.entr_mol_ig_comp.return_expression(b, cobj, T)
            return s + pyunits.convert(ds, b.params.get_metadata().derived_units.ENTROPY_MOLE)


# ---------------------------------------------------------------------------
# Non-ideal liquid-phase activity-coefficient EoS models (NRTL, UNIQUAC, Wilson)
# ---------------------------------------------------------------------------
def _nrtl_matrices(comps, params: dict, T):
    """Return ``(tau, dtau_dT, G, alpha)`` dicts keyed by ``(i, j)`` in DWSIM NRTL convention.

    DWSIM defines ``tau_ij(T) = (A_ij + B_ij*T + C_ij*T^2) / (R_cal * T)`` and
    ``G_ij(T) = exp(-alpha_ij * tau_ij(T))`` with ``R_cal = 1.98721 cal/(mol*K)``.
    """
    tau, dtau, G, alpha = {}, {}, {}, {}
    for i in comps:
        for j in comps:
            if i == j:
                tau[(i, j)] = 0.0
                dtau[(i, j)] = 0.0
                G[(i, j)] = 1.0
                alpha[(i, j)] = 0.0
                continue
            rec = params.get(f"{i}|{j}")
            if rec is not None:
                a_ij, b_ij, c_ij, al = rec["A12"], rec["B12"], rec["C12"], rec["alpha12"]
            else:
                rev = params.get(f"{j}|{i}")
                if rev is not None:
                    a_ij, b_ij, c_ij, al = rev["A21"], rev["B21"], rev["C21"], rev["alpha12"]
                else:
                    a_ij = b_ij = c_ij = al = 0.0
            if a_ij == 0.0 and b_ij == 0.0 and c_ij == 0.0:
                tau[(i, j)] = 0.0
                dtau[(i, j)] = 0.0
                G[(i, j)] = 1.0
                alpha[(i, j)] = al
            else:
                t_ij = (a_ij + b_ij * T + c_ij * T**2) / (R_CAL * T)
                dt_ij = (-a_ij / (T**2) + c_ij) / R_CAL
                tau[(i, j)] = t_ij
                dtau[(i, j)] = dt_ij
                alpha[(i, j)] = al
                G[(i, j)] = exp(-al * t_ij) if al != 0.0 else 1.0
    return tau, dtau, G, alpha


def nrtl_ln_gamma(comps, params: dict, x: dict, T) -> dict:
    """Evaluate NRTL ``ln(gamma_i)`` for every component (floats or Pyomo exprs)."""
    tau, _, G, _ = _nrtl_matrices(comps, params, T)
    S = {i: sum(x[j] * G[(j, i)] for j in comps) for i in comps}
    C = {i: sum(x[j] * G[(j, i)] * tau[(j, i)] for j in comps) for i in comps}
    return {
        i: C[i] / S[i] + sum((x[j] * G[(i, j)] / S[j]) * (tau[(i, j)] - C[j] / S[j]) for j in comps)
        for i in comps
    }


def nrtl_excess_gh(comps, params: dict, x: dict, T):
    """Return exact analytical ``(g^E, h^E)`` in J/mol via Gibbs-Helmholtz."""
    tau, dtau, G, alpha = _nrtl_matrices(comps, params, T)
    gE_RT = 0.0
    dgE_RT_dT = 0.0
    for i in comps:
        Si = sum(x[j] * G[(j, i)] for j in comps)
        Ci = sum(x[j] * G[(j, i)] * tau[(j, i)] for j in comps)
        dSi = sum(-x[j] * alpha[(j, i)] * G[(j, i)] * dtau[(j, i)] for j in comps)
        dCi = sum(x[j] * G[(j, i)] * dtau[(j, i)] * (1.0 - alpha[(j, i)] * tau[(j, i)]) for j in comps)
        gE_RT = gE_RT + x[i] * (Ci / Si)
        dgE_RT_dT = dgE_RT_dT + x[i] * (dCi * Si - Ci * dSi) / (Si**2)
    gE = corr.R_GAS * T * gE_RT
    hE = -corr.R_GAS * (T**2) * dgE_RT_dT
    return gE, hE


def _uniquac_matrices(comps, params: dict, T):
    """Return ``(tau, dtau_dT)`` dicts in DWSIM UNIQUAC convention.

    DWSIM defines ``tau_ij(T) = exp((-A_ij + B_ij*T + C_ij*T^2) / (R_cal * T))``.
    """
    tau, dtau = {}, {}
    for i in comps:
        for j in comps:
            if i == j:
                tau[(i, j)] = 1.0
                dtau[(i, j)] = 0.0
                continue
            rec = params.get(f"{i}|{j}")
            if rec is not None:
                a_ij, b_ij, c_ij = rec["A12"], rec["B12"], rec["C12"]
            else:
                rev = params.get(f"{j}|{i}")
                if rev is not None:
                    a_ij, b_ij, c_ij = rev["A21"], rev["B21"], rev["C21"]
                else:
                    a_ij = b_ij = c_ij = 0.0
            if a_ij == 0.0 and b_ij == 0.0 and c_ij == 0.0:
                tau[(i, j)] = 1.0
                dtau[(i, j)] = 0.0
            else:
                t_ij = exp((-a_ij + b_ij * T + c_ij * T**2) / (R_CAL * T))
                tau[(i, j)] = t_ij
                dtau[(i, j)] = t_ij * (a_ij / (T**2) + c_ij) / R_CAL
    return tau, dtau


def uniquac_ln_gamma(comps, params: dict, r_map: dict, q_map: dict, x: dict, T) -> dict:
    """Evaluate UNIQUAC ``ln(gamma_i) = ln(gamma_i^C) + ln(gamma_i^R)`` (z = 10)."""
    z = 10.0
    tau, _ = _uniquac_matrices(comps, params, T)
    r_bar = sum(x[k] * r_map[k] for k in comps)
    q_bar = sum(x[k] * q_map[k] for k in comps)
    theta = {k: x[k] * q_map[k] / q_bar for k in comps}
    S = {i: sum(theta[j] * tau[(j, i)] for j in comps) for i in comps}
    out = {}
    for i in comps:
        ri_r = r_map[i] / r_bar
        qi_q = q_map[i] / q_bar
        phi_over_theta = ri_r / qi_q
        lng_c = (
            1.0 - ri_r + log(ri_r)
            - 0.5 * z * q_map[i] * (1.0 - phi_over_theta + log(phi_over_theta))
        )
        lng_r = q_map[i] * (1.0 - log(S[i]) - sum(theta[j] * tau[(i, j)] / S[j] for j in comps))
        out[i] = lng_c + lng_r
    return out


def uniquac_excess_gh(comps, params: dict, r_map: dict, q_map: dict, x: dict, T):
    """Return exact analytical ``(g^E, h^E)`` in J/mol for UNIQUAC."""
    z = 10.0
    tau, dtau = _uniquac_matrices(comps, params, T)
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
        Si = sum(theta[j] * tau[(j, i)] for j in comps)
        dSi = sum(theta[j] * dtau[(j, i)] for j in comps)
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
            rec = params.get(f"{i}|{j}")
            if rec is not None:
                a_ij = rec["A12"]
            else:
                rev = params.get(f"{j}|{i}")
                a_ij = rev["A21"] if rev is not None else 0.0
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
        raise NotImplementedError

    @staticmethod
    def _phase_x(b, p):
        mf = b.get_mole_frac(p)
        return {j: mf[p, j] for j in b.components_in_phase(p)}

    @classmethod
    def act_coeff_phase_comp(cls, b, p, j):
        x = cls._phase_x(b, p)
        return exp(cls._ln_gamma_map(b, p, x, _T(b, b.temperature))[j])

    @classmethod
    def fug_phase_comp(cls, b, p, j):
        x = cls._phase_x(b, p)
        Tk = _T(b, b.temperature)
        gamma = exp(cls._ln_gamma_map(b, p, x, Tk)[j])
        c = b.params.get_component(j)
        psat = DwsimPure.pressure_sat_comp.return_expression(b, c, b.temperature)
        return x[j] * gamma * psat

    @classmethod
    def fug_phase_comp_eq(cls, b, p, j, pp):
        x = cls._phase_x(b, p)
        Teq = b._teq[pp]
        gamma = exp(cls._ln_gamma_map(b, p, x, _T(b, Teq))[j])
        c = b.params.get_component(j)
        psat = DwsimPure.pressure_sat_comp.return_expression(b, c, Teq)
        return x[j] * gamma * psat

    @classmethod
    def _log_fug(cls, b, p, j, x, log_x, T):
        ln_g = cls._ln_gamma_map(b, p, x, _T(b, T))[j]
        c = b.params.get_component(j)
        ln_ps = DwsimPure.pressure_sat_comp.return_log_expression(b, c, T)
        return log_x[j] + ln_g + ln_ps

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
        return cls._log_fug(b, p, j, x, b.log_mole_frac_comp, b.temperature)

    @classmethod
    def log_fug_phase_comp_Pdew(cls, b, p, j, pp):
        x = {k: b._mole_frac_pdew[pp[0], pp[1], k] for k in b.components_in_phase(p)}
        log_x = {k: b.log_mole_frac_pdew[pp[0], pp[1], k] for k in b.components_in_phase(p)}
        return cls._log_fug(b, p, j, x, log_x, b.temperature)

    @classmethod
    def enth_mol_phase(cls, b, p):
        h_id = Ideal.enth_mol_phase(b, p)
        _, hE = cls._excess_gh(b, p, cls._phase_x(b, p), _T(b, b.temperature))
        du = b.params.get_metadata().derived_units
        return h_id + pyunits.convert(hE * pyunits.J / pyunits.mol, du.ENERGY_MOLE)

    @classmethod
    def entr_mol_phase(cls, b, p):
        s_id = Ideal.entr_mol_phase(b, p)
        Tk = _T(b, b.temperature)
        gE, hE = cls._excess_gh(b, p, cls._phase_x(b, p), Tk)
        sE = (hE - gE) / Tk
        du = b.params.get_metadata().derived_units
        return s_id + pyunits.convert(sE * pyunits.J / pyunits.mol / pyunits.K, du.ENTROPY_MOLE)


class DwsimNRTL(_ActivityLiquidBase):
    """Liquid-phase NRTL activity-coefficient EoS matching DWSIM's exact parameterisation."""

    @classmethod
    def _ln_gamma_map(cls, b, p, x, Tk):
        comps = list(b.components_in_phase(p))
        params = b.params.config.parameter_data.get("dwsim_nrtl", {})
        return nrtl_ln_gamma(comps, params, x, Tk)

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
    def _excess_gh(cls, b, p, x, Tk):
        comps = list(b.components_in_phase(p))
        params = b.params.config.parameter_data.get("dwsim_wilson", {})
        return wilson_excess_gh(comps, params, cls._vref(b, comps), x, Tk)


class DwsimUNIFAC(_ActivityLiquidBase):
    """Liquid-phase UNIFAC activity-coefficient EoS with the group counts stored by DWSIM."""

    @classmethod
    def _data(cls, b) -> dict:
        return b.params.config.parameter_data["dwsim_unifac"]

    @classmethod
    def _ln_gamma_map(cls, b, p, x, Tk):
        comps = list(b.components_in_phase(p))
        u = cls._data(b)
        out = unifac_ln_gamma(comps, u, x, Tk)
        for j in u["wilson_k"]:
            # DWSIM finds no gamma for a compound without groups and falls back on
            # Wilson's K-value; this gamma makes gamma * Psat equal to that K * P
            c = b.params.get_component(j)
            out[j] = cls._ln_wilson(c, Tk) - DwsimPure.pressure_sat_comp.return_log_expression(b, c, Tk * pyunits.K)
        return out

    @staticmethod
    def _ln_wilson(c, Tk):
        d = _dw(c)
        return ln_wilson_fugacity(d["tc"], d["pc"], d["omega"], Tk)

    @classmethod
    def _excess_gh(cls, b, p, x, Tk):
        return unifac_excess_gh(list(b.components_in_phase(p)), cls._data(b), x, Tk)


class DwsimMODFAC(DwsimUNIFAC):
    """Modified UNIFAC (Dortmund). The spec holds everything that differs from UNIFAC:
    R and Q, temperature-dependent interactions and the exponent 3/4 in the combinatorial part."""


# ---------------------------------------------------------------------------
# thermo spec  (Flowsheet + package  ->  JSON-friendly dict)
# ---------------------------------------------------------------------------
def _group_contribution_spec(fs: Flowsheet, model: str, names) -> tuple:
    """Return ``(spec, notes)`` of a UNIFAC-type package. Compounds without groups are treated
    as DWSIM treats them. Its stored flash results show how: K/K_Wilson is 1.000000 for ammonia,
    nitric and sulfuric acid in 13 streams, and the other gammas need raw mole fractions."""
    stored = {fs.compounds[n].key: getattr(fs.compounds[n], f"{model.lower()}_groups") for n in names}
    try:
        u, notes = unifac_spec(model, stored, {fs.compounds[n].key: n for n in names})
    except UnifacError as e:
        raise ThermoError(str(e)) from e
    u["wilson_k"] = []
    hot = []
    for n in names:
        c = fs.compounds[n]
        if c.key in u["r"]:
            continue
        wet = [s for s in fs.streams.values() if s.z.get(n, 0.0) > 1e-12 and math.isfinite(s.temperature)]
        # the K-value matters where both phases exist, so those streams decide if there are any
        wet = [s for s in wet if 1e-4 < s.vapor_fraction < 1.0 - 1e-4] or wet
        if all(s.temperature < 0.98 * c.tc for s in wet):
            u["wilson_k"].append(c.key)
        else:
            hot.append(n)
    cold = [n for n in names if fs.compounds[n].key in u["wilson_k"]]
    if cold:
        notes.append(
            f"{model}: DWSIM has no groups for {', '.join(cold)}; as in DWSIM their K-values come from Wilson's "
            "correlation (Tc, Pc, acentric factor) and they are left out of the group sums")
    if hot:
        notes.append(
            f"{model}: DWSIM has no groups for {', '.join(hot)}, which is above its critical temperature; it is "
            "left out of the group sums and gets no activity coefficient")
    return u, notes


def thermo_spec(fs: Flowsheet, pkg: PropertyPackage, compounds: Optional[Iterable[str]] = None,
                t_range=None, p_range=None, flow_max=None) -> dict:
    """Collect everything the IDAES property package needs, as plain data."""
    if pkg.kind not in SUPPORTED_PACKAGES:
        raise ThermoError(
            f"property package '{pkg.kind}' is not supported yet "
            f"(supported: {', '.join(sorted(SUPPORTED_PACKAGES))})")
    model = SUPPORTED_PACKAGES[pkg.kind]
    names = list(compounds) if compounds is not None else list(fs.compounds)
    ts = [s.temperature for s in fs.streams.values() if math.isfinite(s.temperature)]
    ps = [s.pressure for s in fs.streams.values() if math.isfinite(s.pressure) and s.pressure > 0]
    fl = [s.flow_mol for s in fs.streams.values() if math.isfinite(s.flow_mol)]
    t_min = min(ts + [298.15])
    t_lo, t_hi = t_range or (min(0.5 * t_min, max(50.0, t_min - 150.0)), max(ts + [298.15]) + 300.0)
    p_lo, p_hi = p_range or (min(ps + [101325.0]) / 50.0, max(ps + [101325.0]) * 20.0)
    f_hi = flow_max or max(fl + [1.0]) * 100.0
    f_nom = max(fl + [1.0])

    comps, notes = {}, []
    needs_hvap = model not in CUBIC_MODELS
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
        dens = corr.dens_liq_spec(c.db, c.dens_liq.eq, c.dens_liq.coeffs, c.tc, c.pc, c.omega, c.zra)
        entry = {
            "name": n, "mw": c.mw, "tc": c.tc, "pc": c.pc, "omega": c.omega,
            "cp_ig": cp,
            "psat": corr.psat_spec(c.db, c.psat.eq, c.psat.coeffs),
            "dens_liq": dens,
        }
        if needs_hvap:
            hv = corr.hvap_spec(c.db, c.hvap.eq, c.hvap.coeffs, allow_pitzer=True, omega=c.omega)
            if hv["form"] == "pitzer":
                notes.append(
                    f"compound '{n}' has no Hvap correlation in the file; Pitzer's acentric-factor "
                    "correlation is used for liquid enthalpy"
                )
            entry["hvap"] = hv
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
            if a in names and b in names and v != 0.0:
                kij[f"{fs.compounds[a].key}|{fs.compounds[b].key}"] = v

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

    mode = pkg.options.get("EnthalpyEntropyCpCvCalculationMode", "")
    if model in CUBIC_MODELS and mode == "LeeKesler":
        notes.append("the DWSIM file asks for Lee-Kesler enthalpy/entropy; the IDAES model uses "
                     f"{model} departure functions, so duties can differ slightly")
    if model == "Ideal" and mode in ("Excess", "ExpData"):
        notes.append(f"DWSIM enthalpy mode '{mode}' is mapped to the ideal form H_liq = H_ig - Hvap")
    if model in ACTIVITY_MODELS:
        notes.append(
            f"{model} uses an ideal-gas vapour phase with modified Raoult's law "
            "(gamma-phi VLE, analytical Gibbs-Helmholtz excess enthalpy and entropy)"
        )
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
        spec["unifac"], group_notes = _group_contribution_spec(fs, model, names)
        notes.extend(group_notes)
    if nrtl:
        spec["nrtl"] = nrtl
    if uniquac:
        spec["uniquac"] = uniquac
    if wilson:
        spec["wilson"] = wilson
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
                for k in ("tc", "pc", "omega", "cp_ig", "psat", "hvap", "dens_liq",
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
                kappa[(i, j)] = spec["kij"].get(f"{i}|{j}", spec["kij"].get(f"{j}|{i}", 0.0))
        cfg["parameter_data"] = {kappa_key: kappa}
    elif model in GROUP_MODELS:
        cfg["parameter_data"] = {"dwsim_unifac": spec["unifac"]}
    elif activity:
        pdata_key = {"NRTL": "dwsim_nrtl", "UNIQUAC": "dwsim_uniquac", "Wilson": "dwsim_wilson"}[model]
        spec_key = {"NRTL": "nrtl", "UNIQUAC": "uniquac", "Wilson": "wilson"}[model]
        cfg["parameter_data"] = {pdata_key: dict(spec.get(spec_key, {}))}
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

"""Equilibrium-stage column (MESH equations) as an IDAES unit model.

:class:`MeshColumn` is a normal IDAES unit: it takes property packages, has inlet and outlet
Ports that connect with Arcs, and is initialised with ``unit.initialize()``. It knows nothing
about DWSIM, so it can be used on its own; dwsim2idaes generates its ``column`` argument from
the columns stored in DWSIM files.

Every stage has a liquid and a vapour state block from two *single-phase* property packages
(``liquid_package`` and ``vapor_package``). Stage equations, with stages numbered from the top
and the condenser as stage 1::

    component balance   V[j+1] y[j+1,i] + L[j-1] x[j-1,i] + F[j,i] = (V[j]+W[j]) y[j,i] + (L[j]+U[j]) x[j,i]
    total balance       V[j+1] + L[j-1] + F[j] = V[j] + W[j] + L[j] + U[j]
    equilibrium         f_vap(T, P, y)[i] = f_liq(T, P, x)[i] * exp(a[i] + b[i] (1/T - 1/Tm) + d[j,i])
    summation           sum(y[j]) = sum(x[j])
    enthalpy balance    with the condenser duty on stage 1 and the reboiler duty on stage N

``a`` and ``b`` are an optional K-value correction per component (zero by default). ``d`` and a
heat flow per stage are optional constant offsets that make a known profile the exact solution of the
base case; ``unit.anchor`` scales them, and with ``unit.anchor.set_value(0)`` they are gone. A cubic
equation of state needs no complementarity conditions here, because on a stage both phases are
known to be present. The column is solved from its specifications: each specification is a
variable that is fixed (``reflux_ratio``, ``bottoms_flow``, ...), so it can be swept, optimised
or swapped for another one.
"""
from __future__ import annotations

import logging
import math
from typing import Dict, List, Optional

import numpy as np
import pyomo.environ as pyo
from pyomo.common.config import ConfigValue
from pyomo.common.numeric_types import native_types
from pyomo.core.expr.calculus.derivatives import Modes, differentiate
from pyomo.core.expr.visitor import StreamBasedExpressionVisitor, identify_variables
from pyomo.environ import exp, log, units as pyunits
from pyomo.network import Port  # noqa: F401  (re-exported for users of the ports)

from idaes.core import UnitModelBlockData, declare_process_block_class
from idaes.core.util.config import is_physical_parameter_block
from idaes.core.util.exceptions import ConfigurationError, InitializationError
from idaes.core.util.initialization import fix_state_vars
from idaes.models.properties.modular_properties.eos.ideal import Ideal

from . import correlations as corr
from . import runtime as rt
from .thermo import (
    DwsimPure,
    R_CAL,
    build_property_config,
    nrtl_excess_gh,
    nrtl_ln_gamma,
    refresh_lee_kesler,
    wilson_excess_gh,
    wilson_ln_gamma,
)

_log = logging.getLogger("dwsim2idaes")

H_SCALE = 3.0e4          # J/mol, the size of a molar heat of vaporisation
PHASE_MARGIN_K = 0.005   # how far inside its phase a saturated product leaves the column
SATURATION_TOL_K = 0.2   # a product this close to its bubble or dew point is taken to be saturated
FLOOR = 1e-12            # start value of a mole fraction that is stored as zero

# (section, type) -> name of the variable to fix
SPEC_NAMES = {
    ("condenser", "ratio"): "reflux_ratio",
    ("condenser", "duty"): "condenser_duty",
    ("condenser", "temperature"): "condenser_temperature",
    ("condenser", "product_flow"): "distillate_flow",
    ("condenser", "product_mass_flow"): "distillate_mass_flow",
    ("condenser", "internal_flow"): "reflux_flow",
    ("condenser", "mole_fraction"): "distillate_mole_frac",
    ("condenser", "component_flow"): "distillate_component_flow",
    ("condenser", "recovery"): "distillate_recovery",
    ("condenser", "feed_fraction"): "distillate_feed_fraction",
    ("condenser", "vapor_flow"): "overhead_vapor_flow",
    ("reboiler", "ratio"): "boilup_ratio",
    ("reboiler", "duty"): "reboiler_duty",
    ("reboiler", "temperature"): "reboiler_temperature",
    ("reboiler", "product_flow"): "bottoms_flow",
    ("reboiler", "product_mass_flow"): "bottoms_mass_flow",
    ("reboiler", "internal_flow"): "boilup_flow",
    ("reboiler", "mole_fraction"): "bottoms_mole_frac",
    ("reboiler", "component_flow"): "bottoms_component_flow",
    ("reboiler", "recovery"): "bottoms_recovery",
    ("reboiler", "feed_fraction"): "bottoms_feed_fraction",
}
# always present when the column has that end, so a user can change what is specified
_STANDARD_SPECS = ("ratio", "product_flow")


# ---------------------------------------------------------------------------
# liquid-phase models that only columns need (ChemSep's), for floats and Pyomo
# ---------------------------------------------------------------------------
def uniquac_qprime(comps, tau_params, r, q, qp, x, T, enthalpy=False):
    """UNIQUAC with a separate residual area ``q'`` (Anderson and Prausnitz, 1978).

    ``tau_ij = exp(-A_ij/(R T))`` with ``A_ij`` in J/mol. Returns ``ln gamma`` per
    component, or the excess enthalpy in J/mol.
    """
    tau = {(i, j): 1.0 if i == j else
           exp(-tau_params.get((i, j), 0.0) / (corr.R_GAS * T)) if tau_params.get((i, j), 0.0) else 1.0
           for i in comps for j in comps}
    qp_bar = sum(x[k] * qp[k] for k in comps)
    theta = {k: x[k] * qp[k] / qp_bar for k in comps}
    S = {i: sum(theta[j] * tau[j, i] for j in comps) for i in comps}
    if enthalpy:
        # h^E = R T^2 sum(q'_i x_i S_i'/S_i), and tau_ji' = tau_ji A_ji / (R T^2)
        return sum(qp[i] * x[i] / S[i] * sum(theta[j] * tau[j, i] * tau_params.get((j, i), 0.0)
                                             for j in comps if j != i) for i in comps)
    r_bar, q_bar = sum(x[k] * r[k] for k in comps), sum(x[k] * q[k] for k in comps)
    out = {}
    for i in comps:
        V, F = r[i] / r_bar, q[i] / q_bar
        out[i] = (1.0 - V + log(V) - 5.0 * q[i] * (1.0 - V / F + log(V / F))
                  + qp[i] * (1.0 - log(S[i]) - sum(theta[j] * tau[i, j] / S[j] for j in comps)))
    return out


def unifac_groups(comps, table: dict, x, T, modified=False, enthalpy=False):
    """UNIFAC (Fredenslund 1975) or modified UNIFAC (Weidlich and Gmehling 1987).

    ``table`` holds ``R``, ``Q``, ``main`` per subgroup, the counts ``nu[component][k]`` and the
    main-group matrices ``a``, ``b``, ``c``: ``psi_mn = exp(-(a + b T + c T^2)/T)``.
    Returns ``ln gamma`` per component, or the excess enthalpy in J/mol.
    """
    Q, main, nu = table["Q"], table["main"], table["nu"]
    K = range(len(Q))
    a, b, c = table["a"], table["b"], table["c"]
    psi, dpsi = {}, {}                        # psi and T^2 dpsi/dT
    for m in K:
        for k in K:
            am, bm, cm = (t[main[m]][main[k]] for t in (a, b, c))
            if am == bm == cm == 0.0:
                psi[m, k], dpsi[m, k] = 1.0, 0.0
            else:
                psi[m, k] = exp(-(am + bm * T + cm * T**2) / T)
                dpsi[m, k] = psi[m, k] * (am - cm * T**2)
    idx = range(len(comps))
    xs = [x[j] for j in comps]

    def group_sums(amount):
        """Residual activity terms of a mixture with ``amount`` of each group (0.0 = absent)."""
        here = [k for k in K if not (isinstance(amount[k], float) and amount[k] == 0.0)]
        total = sum(amount[k] * Q[k] for k in here)
        theta = {k: amount[k] * Q[k] / total for k in here}
        S = {k: sum(theta[m] * psi[m, k] for m in here) for k in K}
        return here, theta, S

    def ln_group(amount, wanted):
        here, theta, S = group_sums(amount)
        return {k: Q[k] * (1.0 - log(S[k]) - sum(theta[m] * psi[k, m] / S[m] for m in here)) for k in wanted}

    def group_enthalpy(amount):
        # residual g/RT = -sum N_k Q_k ln S_k, so h/R = sum N_k Q_k (T^2 S_k')/S_k
        here, theta, S = group_sums(amount)
        return sum(amount[k] * Q[k] * sum(theta[m] * dpsi[m, k] for m in here) / S[k] for k in here)

    mix = [sum(xs[i] * nu[i][k] for i in idx if nu[i][k]) if any(nu[i][k] for i in idx) else 0.0 for k in K]
    if enthalpy:
        return corr.R_GAS * (group_enthalpy(mix) - sum(xs[i] * group_enthalpy([float(v) for v in nu[i]])
                                                       for i in idx))
    r = [sum(nu[i][k] * table["R"][k] for k in K) for i in idx]
    q = [sum(nu[i][k] * Q[k] for k in K) for i in idx]
    rp = [v**0.75 for v in r] if modified else r
    r_bar, q_bar = sum(xs[i] * r[i] for i in idx), sum(xs[i] * q[i] for i in idx)
    rp_bar = sum(xs[i] * rp[i] for i in idx) if modified else r_bar
    G = ln_group(mix, [k for k in K if any(nu[i][k] for i in idx)])
    out = {}
    for i, name in enumerate(comps):
        V, F, Vp = r[i] / r_bar, q[i] / q_bar, rp[i] / rp_bar
        own = [k for k in K if nu[i][k]]
        pure = ln_group([float(v) for v in nu[i]], own)
        out[name] = (1.0 - Vp + log(Vp) - 5.0 * q[i] * (1.0 - V / F + log(V / F))
                     + sum(nu[i][k] * (G[k] - pure[k]) for k in own))
    return out


def liquid_model(par: dict, comps, x, T, enthalpy=False):
    """``ln gamma`` or excess enthalpy of the activity model described by ``par``."""
    kind = par["activity"]
    if kind == "ideal":
        return 0.0 if enthalpy else {j: 0.0 for j in comps}
    if kind == "nrtl":
        return nrtl_excess_gh(comps, par["nrtl"], x, T)[1] if enthalpy else nrtl_ln_gamma(comps, par["nrtl"], x, T)
    if kind == "wilson":
        if enthalpy:
            return wilson_excess_gh(comps, par["wilson"], par["volume"], x, T)[1]
        return wilson_ln_gamma(comps, par["wilson"], par["volume"], x, T)
    if kind == "uniquac":
        tau = {tuple(k.split("|")): v for k, v in par["uniquac"].items()}
        return uniquac_qprime(comps, tau, par["r"], par["q"], par["q_prime"], x, T, enthalpy)
    if kind in ("unifac", "modified_unifac"):
        order = [par["order"].index(j) for j in comps]
        table = dict(par["groups"], nu=[par["groups"]["nu"][k] for k in order])
        return unifac_groups(comps, table, x, T, modified=kind == "modified_unifac", enthalpy=enthalpy)
    raise ValueError(f"unknown activity model {kind!r}")


class ColumnLiquid(Ideal):
    """Liquid phase with the activity model in ``parameter_data["column_liquid"]``.

    The activity coefficients of a state block are built once and shared by all components.
    """

    @staticmethod
    def _setup(b, p):
        x = {j: b.mole_frac_phase_comp[p, j] for j in b.components_in_phase(p)}
        return b.params.config.parameter_data["column_liquid"], list(x), x, b.temperature / pyunits.K

    @classmethod
    def _ln_gamma(cls, b, p):
        if not hasattr(b, "column_ln_gamma"):
            par, comps, x, T = cls._setup(b, p)
            values = liquid_model(par, comps, x, T)
            b.column_ln_gamma = pyo.Expression(comps, rule=lambda _, j: values[j])
        return b.column_ln_gamma

    @classmethod
    def act_coeff_phase_comp(cls, b, p, j):
        return exp(cls._ln_gamma(b, p)[j])

    @classmethod
    def fug_phase_comp(cls, b, p, j):
        psat = DwsimPure.pressure_sat_comp.return_expression(b, b.params.get_component(j), b.temperature)
        return b.mole_frac_phase_comp[p, j] * exp(cls._ln_gamma(b, p)[j]) * psat

    @classmethod
    def enth_mol_phase(cls, b, p):
        h = Ideal.enth_mol_phase(b, p)
        par, comps, x, T = cls._setup(b, p)
        if par.get("enthalpy") != "excess":
            return h
        return h + liquid_model(par, comps, x, T, enthalpy=True) * pyunits.J / pyunits.mol


def column_property_config(spec: dict, phase: str) -> dict:
    """``GenericParameterBlock`` configuration of a single phase of a column's own thermodynamics.

    ``spec`` is a thermo spec of :func:`dwsim2idaes.thermo.thermo_spec`; with a
    ``"column_liquid"`` entry the liquid uses :class:`ColumnLiquid`.
    """
    cfg = build_property_config(spec, phases=phase)
    if phase == "Liq" and "column_liquid" in spec:
        cfg["phases"]["Liq"]["equation_of_state"] = ColumnLiquid
        cfg["parameter_data"] = {"column_liquid": spec["column_liquid"]}
    return cfg


class _Evaluator(StreamBasedExpressionVisitor):
    """``pyo.value`` for the current values of the variables, each named Expression once.

    With a cubic equation of state the fugacities are nested Expressions that refer to each other
    many times over; ``pyo.value`` expands all of them and needs up to half a second per fugacity.
    Make a new object after changing a variable.
    """

    def __init__(self):
        super().__init__()
        self.known: Dict[int, float] = {}

    def initializeWalker(self, expr):
        go_on, v = self.beforeChild(None, expr, 0)
        return go_on, v

    def beforeChild(self, node, child, child_idx):
        if child.__class__ in native_types:
            return False, child
        if not child.is_expression_type():
            return False, pyo.value(child)
        if id(child) in self.known:
            return False, self.known[id(child)]
        return True, None

    def exitNode(self, node, data):
        v = node._apply_operation(data)
        if node.is_named_expression_type():
            self.known[id(node)] = v
        return v

    def __call__(self, expr) -> float:
        """NaN where the expression is undefined."""
        try:
            return float(self.walk_expression(expr))
        except (ValueError, ZeroDivisionError, OverflowError, TypeError):
            return math.nan


# ---------------------------------------------------------------------------
# the unit model
# ---------------------------------------------------------------------------
def _reference(blocks, member, index):
    return pyo.Reference({j: getattr(blocks[j], member) for j in index})


@declare_process_block_class("MeshColumn")
class MeshColumnData(UnitModelBlockData):
    """Equilibrium-stage column; see the module documentation.

    ``column`` is plain data:

    ``components``
        component names (a subset of those of the port packages)
    ``pressure``
        stage pressures in Pa, top first; their number is the number of stages
    ``condenser``
        ``"total"``, ``"partial"`` (vapour product), ``"partial_mixed"`` (both) or ``"none"``
    ``reboiler``
        ``"partial"``, ``"total_liquid"``, ``"total_vapor"`` or ``"none"``
    ``feeds``
        ``{port: {"stage": n, "split": ..., "inlet": ..., "at_stage": ...}}``. ``split`` is
        ``"stage"`` (everything on the stage), ``"above"`` (the vapour part goes to the stage above)
        or ``"below"`` (the liquid part goes to the stage below). ``inlet`` is ``"port"`` (enthalpy and
        phases of the port's property package) or ``"Liq"``, ``"Vap"``, ``"two_phase"`` (evaluated with the
        column's packages). ``at_stage`` is the phase after the adiabatic flash to the stage pressure.
    ``left_out``
        ``{component: port}``: where a component of the port packages leaves that is not one of
        ``components``; the default is ``bottoms``
    ``products``
        ``{port: {"phase": "Liq"|"Vap", "stage": n, "temperature": "stage"|"bubble"|"dew",
        "temperature_offset": K}}`` (the offset is added to the stage temperature) with the
        ports ``distillate`` (liquid), ``overhead`` (vapour), ``bottoms`` and any side draws.
        ``"bubble"`` and ``"dew"`` are the saturation temperature of the product in its own package;
        they need the single-phase packages ``<port>_liquid`` and ``<port>_vapor`` in ``port_packages``
    ``specs``
        ``[{"section": "condenser"|"reboiler", "type": ..., "component": ..., "value": ...}]``;
        the types are the keys of :data:`SPEC_NAMES`
    ``energy``
        ``"enthalpy"`` or ``"constant_molar_overflow"``
    ``efficiency``
        Murphree vapour efficiency of the stages other than condenser and reboiler
    ``k_correction``, ``k_correction_temperature``
        ``{component: [a, b]}`` and ``Tm`` of the equilibrium equation
    ``k_offset``, ``heat_offset``
        ``ln K`` per stage and component and W per stage (scaled with the feed): what is left between
        the model and the profile, see ``anchor``
    ``profile``
        ``temperature``, ``vapor``, ``liquid`` per stage and ``x``, ``y`` per stage and component:
        the starting point, and the reference of :func:`profile_deviations`
    """

    CONFIG = UnitModelBlockData.CONFIG()
    CONFIG.declare("liquid_package", ConfigValue(domain=is_physical_parameter_block))
    CONFIG.declare("vapor_package", ConfigValue(domain=is_physical_parameter_block))
    CONFIG.declare("port_packages", ConfigValue(default={}, domain=dict,
                                                doc="property package of every feed and product port"))
    CONFIG.declare("column", ConfigValue(domain=dict))

    # -- construction --------------------------------------------------------
    def build(self):
        super().build()
        if self.config.dynamic:
            raise ConfigurationError(f"{self.name}: MeshColumn is a steady-state model")
        col = self.config.column
        t = self.flowsheet().time.first()
        comps = list(col["components"])
        N = len(col["pressure"])
        self.stages = pyo.RangeSet(N)
        self.column_components = pyo.Set(initialize=comps, ordered=True)
        self.held = False                       # True after hold_products()
        prof = col["profile"]
        self._flow0 = float(sum(f["flow"] for f in col["feeds"].values()))
        cond, reb = col["condenser"], col["reboiler"]

        # --- stage states -------------------------------------------------------
        self.liquid = self.config.liquid_package.build_state_block(self.stages, defined_state=True)
        self.vapor = self.config.vapor_package.build_state_block(self.stages, defined_state=True)
        liq, vap = self.liquid, self.vapor
        for j in self.stages:
            self._leave_out_others(liq[j])
            self._leave_out_others(vap[j])
        self.temperature = _reference(liq, "temperature", self.stages)
        self.flow_liquid = _reference(liq, "flow_mol", self.stages)
        self.flow_vapor = _reference(vap, "flow_mol", self.stages)
        self.x = pyo.Reference({(j, i): liq[j].mole_frac_comp[i] for j in self.stages for i in comps})
        self.y = pyo.Reference({(j, i): vap[j].mole_frac_comp[i] for j in self.stages for i in comps})

        self.pressure_top = pyo.Var(initialize=col["pressure"][0], bounds=(1.0, None), units=pyunits.Pa,
                                    doc="pressure of stage 1; the other stages keep their difference to it")
        self.pressure_offset = pyo.Param(self.stages, mutable=True, units=pyunits.Pa, initialize={
            j: col["pressure"][j - 1] - col["pressure"][0] for j in self.stages})

        @self.Constraint(self.stages)
        def liquid_pressure(b, j):
            return liq[j].pressure == b.pressure_top + b.pressure_offset[j]

        @self.Constraint(self.stages)
        def vapor_pressure(b, j):
            return vap[j].pressure == b.pressure_top + b.pressure_offset[j]

        @self.Constraint(self.stages)
        def thermal_equilibrium(b, j):
            return vap[j].temperature == liq[j].temperature

        self.has_efficiency = abs(col.get("efficiency", 1.0) - 1.0) > 1e-9
        if self.has_efficiency:
            self.efficiency = pyo.Var(initialize=col["efficiency"], bounds=(1e-3, 1.5),
                                      doc="Murphree vapour efficiency")

        # --- K-value corrections ------------------------------------------------
        given = col.get("k_correction") or {}
        self.k_correction_a = pyo.Param(self.column_components, mutable=True, initialize={
            i: given.get(i, (0.0, 0.0))[0] for i in comps})
        self.k_correction_b = pyo.Param(self.column_components, mutable=True, initialize={
            i: given.get(i, (0.0, 0.0))[1] for i in comps})
        self._corrected = bool(given)
        self._Tm = float(col.get("k_correction_temperature") or 1.0)
        # Constant differences between the model and the profile it was taken from.
        k_offset, heat_offset = col.get("k_offset"), col.get("heat_offset")
        self.anchor = pyo.Param(mutable=True, initialize=1.0 if k_offset or heat_offset else 0.0,
                                doc="1: the offsets apply, 0: the property model alone")
        self.k_offset = pyo.Param(self.stages, self.column_components, mutable=True, default=0.0, initialize={
            (j, i): v for j, row in enumerate(k_offset or [], 1) for i, v in zip(comps, row)})
        self.heat_offset = pyo.Param(self.stages, mutable=True, default=0.0, units=pyunits.W, initialize=dict(
            enumerate(heat_offset or [], 1)))
        self._offsets = (bool(k_offset), bool(heat_offset))
        # Used by initialize() only: shifts of ln K and of the enthalpy balance that make the starting
        # profile an exact solution, times a factor that is taken back to zero.
        self.homotopy = pyo.Param(mutable=True, initialize=0.0)
        self.k_shift = pyo.Param(self.stages, self.column_components, mutable=True, initialize=0.0)
        self.enthalpy_shift = pyo.Param(self.stages, mutable=True, initialize=0.0)

        # --- feeds ----------------------------------------------------------------
        zero = {i: 0.0 for i in comps}
        f_comp = {j: dict(zero) for j in range(0, N + 2)}      # 0 / N+1: past the top / the bottom
        f_enth = {j: 0.0 for j in range(0, N + 2)}
        f_vap = {j: 0.0 for j in range(0, N + 2)}
        self._feed_total = dict(zero)
        self._build_feeds(col, t, comps, N, cond, reb, f_comp, f_enth, f_vap)

        # --- flows leaving the stages --------------------------------------------
        F0 = self._flow0
        flow = dict(bounds=(0.0, None), units=pyunits.mol / pyunits.s)
        self.distillate_liquid = pyo.Var(initialize=0.0, doc="liquid distillate", **flow)
        if cond == "total":
            vap[1].flow_mol.fix(0.0)
        elif cond in ("partial", "none"):
            self.distillate_liquid.fix(0.0)
        draws = col.get("side_draws") or {}
        self.side_draw = pyo.Set(initialize=list(draws), ordered=True)
        self.side_draw_flow = pyo.Var(self.side_draw, initialize={k: d["flow"] for k, d in draws.items()}, **flow)
        U = {j: [] for j in self.stages}
        W = {j: [] for j in self.stages}
        for k, d in draws.items():
            (W if d["phase"] == "Vap" else U)[d["stage"]].append(self.side_draw_flow[k])
        U[1].append(self.distillate_liquid)

        energy = col.get("energy", "enthalpy") == "enthalpy"
        self._energy = energy
        time = self.flowsheet().time
        if cond != "none":
            self.condenser_duty = pyo.Var(time, initialize=0.0, units=pyunits.W, doc="heat added to stage 1")
        if reb != "none":
            self.reboiler_duty = pyo.Var(time, initialize=0.0, units=pyunits.W, doc="heat added to stage N")
        if not energy:
            # constant molar overflow has no enthalpies, so there are no duties to report
            for q in ("condenser_duty", "reboiler_duty"):
                if hasattr(self, q):
                    getattr(self, q).fix(0.0)

        def y_out(j, i):          # vapour leaving stage j
            return vap[j].mole_frac_comp[i]

        def x_out(j, i):          # "liquid" leaving stage j; a total-vapour reboiler's product is vapour
            return vap[j].mole_frac_comp[i] if j == N and reb == "total_vapor" else liq[j].mole_frac_comp[i]

        @self.Constraint(self.stages, self.column_components)
        def component_balance(b, j, i):
            inflow = f_comp[j][i]
            if j < N:
                inflow = inflow + vap[j + 1].flow_mol * y_out(j + 1, i)
            if j > 1:
                inflow = inflow + liq[j - 1].flow_mol * x_out(j - 1, i)
            return 0 == (inflow - (vap[j].flow_mol + sum(W[j])) * y_out(j, i)
                         - (liq[j].flow_mol + sum(U[j])) * x_out(j, i)) / F0

        @self.Constraint(self.stages)
        def total_balance(b, j):
            inflow = sum(f_comp[j].values())
            if j < N:
                inflow = inflow + vap[j + 1].flow_mol
            if j > 1:
                inflow = inflow + liq[j - 1].flow_mol
            return 0 == (inflow - vap[j].flow_mol - sum(W[j]) - liq[j].flow_mol - sum(U[j])) / F0

        equilibrium_stage = {j for j in self.stages if not (j == N and reb == "total_liquid")}
        inner = {j for j in equilibrium_stage
                 if j < N and not (j == 1 and cond != "none")} if self.has_efficiency else set()

        @self.Constraint(self.stages, self.column_components)
        def equilibrium(b, j, i):
            P = vap[j].pressure
            if j not in equilibrium_stage:
                # total reboiler: the bottoms and the boilup are not separated by equilibrium
                return liq[j].mole_frac_comp[i] == liq[j - 1].mole_frac_comp[i]
            rhs = b._fugacity(liq[j], i, j) / P
            if j in inner:
                # K x with the fugacity coefficient of the actual vapour, as ChemSep applies it
                y_star = rhs / vap[j].fug_coeff_phase_comp["Vap", i]
                return y_out(j, i) == b.efficiency * y_star + (1.0 - b.efficiency) * y_out(j + 1, i)
            return vap[j].fug_phase_comp["Vap", i] / P == rhs

        @self.Constraint(self.stages)
        def summation(b, j):
            if j not in equilibrium_stage:      # bubble point of the bottoms
                return sum(b._fugacity(liq[j], i, j) / vap[j].pressure for i in comps) == 1.0
            return sum(vap[j].mole_frac_comp[i] for i in comps) == sum(liq[j].mole_frac_comp[i] for i in comps)

        feed_ratio = sum(self._feed_total.values()) / F0

        def enthalpy_residual(j):
            hv = {k: vap[k].enth_mol_phase["Vap"] for k in (j, j + 1) if k <= N}
            hl = {k: liq[k].enth_mol_phase["Liq"] for k in (j - 1, j) if k >= 1}
            h_out = hv[j] if j == N and reb == "total_vapor" else hl[j]
            r = f_enth[j]
            if j < N:
                r = r + vap[j + 1].flow_mol * hv[j + 1]
            if j > 1:
                r = r + liq[j - 1].flow_mol * hl[j - 1]
            r = r - (vap[j].flow_mol + sum(W[j])) * hv[j] - (liq[j].flow_mol + sum(U[j])) * h_out
            if j == 1 and cond != "none":
                r = r + self.condenser_duty[t]
            if j == N and reb != "none":
                r = r + self.reboiler_duty[t]
            if self._offsets[1]:
                r = r + self.anchor * self.heat_offset[j] * feed_ratio
            return r / (F0 * H_SCALE)

        @self.Constraint(self.stages)
        def energy_balance(b, j):
            if energy:
                return enthalpy_residual(j) == b.homotopy * b.enthalpy_shift[j]
            if (j == 1 and cond != "none") or (j == N and reb != "none"):
                return pyo.Constraint.Skip
            upflow = f_vap[j] + (vap[j + 1].flow_mol if j < N else 0.0)
            return 0 == (upflow - vap[j].flow_mol - sum(W[j])) / F0

        self._build_products(col, t, comps, N, f_comp, y_out, x_out)
        self._build_specs(col, t, comps, N, cond, reb, x_out)
        self.load_profile()

    def _leave_out_others(self, sb):
        """Compounds of the package that the column does not have are not on its stages."""
        for i in sb.mole_frac_comp:
            if i not in self.column_components:
                sb.mole_frac_comp[i].fix(FLOOR)

    def _fugacity(self, sb, i, stage=None):
        """Liquid fugacity including the K-value correction."""
        f = sb.fug_phase_comp["Liq", i]
        shift = 0.0
        if self._corrected:
            shift = self.k_correction_a[i] + self.k_correction_b[i] * (pyunits.K / sb.temperature - 1.0 / self._Tm)
        if stage is not None:
            shift = shift + self.homotopy * self.k_shift[stage, i]
            if self._offsets[0]:
                shift = shift + self.anchor * self.k_offset[stage, i]
        return f * exp(shift)

    def _build_feeds(self, col, t, comps, N, cond, reb, f_comp, f_enth, f_vap):
        packages = self.config.port_packages
        self._flashes = []                     # (state block pair, vapour fraction, start values)
        energy = col.get("energy", "enthalpy") == "enthalpy"
        for name, d in col["feeds"].items():
            self.add_component(name + "_state", packages[name].build_state_block(
                self.flowsheet().time, defined_state=True))
            port_states = getattr(self, name + "_state")
            self.add_port(name=name, block=port_states)
            sb = port_states[t]
            flow = {i: sb.flow_mol * sb.mole_frac_comp[i] for i in comps}
            for i in comps:
                self._feed_total[i] = self._feed_total[i] + flow[i]
            stage, split = d["stage"], d.get("split", "stage")
            if d.get("inlet", "port") == "port":
                for i in comps:
                    f_comp[stage][i] = f_comp[stage][i] + flow[i]
                f_enth[stage] = f_enth[stage] + sb.flow_mol * sum(
                    sb.phase_frac[p] * sb.enth_mol_phase[p] for p in sb.phase_list)
                f_vap[stage] = f_vap[stage] + sum(sb.flow_mol * sb.phase_frac[p] for p in sb.phase_list if p == "Vap")
                continue

            z = {i: sb.mole_frac_comp[i] for i in comps}
            others = [i for i in sb.mole_frac_comp if i not in comps]
            if others:                         # traces the column does not know
                own = 1.0 - sum(sb.mole_frac_comp[i] for i in others)
                z = {i: v / own for i, v in z.items()}
            total = sum(flow.values())
            P_stage = self.pressure_top + self.pressure_offset[stage]
            guess = d.get("start") or {}

            # molar enthalpy of the feed as it arrives, with the column's thermodynamics
            h_in = None
            if energy:
                if d["inlet"] in ("Liq", "Vap"):
                    one = self._single_phase(name + "_inlet", d["inlet"], t, z, sb.temperature, sb.pressure, comps)
                    h_in = one.enth_mol_phase[d["inlet"]]
                else:
                    pv = "Vap" in sb.phase_list and "Liq" in sb.phase_list
                    pair, vf = self._flash(name + "_inlet", t, z, sb.pressure, comps, guess.get("inlet"),
                                           temperature=None if pv else sb.temperature,
                                           vapor_fraction=sb.phase_frac["Vap"] if pv else None)
                    h_in = (vf * pair["Vap"].enth_mol_phase["Vap"]
                            + (1.0 - vf) * pair["Liq"].enth_mol_phase["Liq"])

            j_vap = stage - 1 if split == "above" else stage
            j_liq = stage + 1 if split == "below" else stage
            if cond != "none":
                j_vap = max(j_vap, 1)
            if reb != "none":
                j_liq = min(j_liq, N)
            if d["at_stage"] in ("Liq", "Vap"):
                j = j_vap if d["at_stage"] == "Vap" else j_liq
                for i in comps:
                    f_comp[j][i] = f_comp[j][i] + flow[i]
                if energy:
                    f_enth[j] = f_enth[j] + total * h_in
                if d["at_stage"] == "Vap":
                    f_vap[j] = f_vap[j] + total
                continue
            pair, vf = self._flash(name + "_flash", t, z, P_stage, comps, guess.get("at_stage"),
                                   enthalpy=h_in, vapor_fraction=None if energy else d["vapor_fraction"])
            for i in comps:
                f_comp[j_vap][i] = f_comp[j_vap][i] + total * vf * pair["Vap"].mole_frac_comp[i]
                f_comp[j_liq][i] = f_comp[j_liq][i] + total * (1.0 - vf) * pair["Liq"].mole_frac_comp[i]
            f_vap[j_vap] = f_vap[j_vap] + total * vf
            if energy:
                f_enth[j_vap] = f_enth[j_vap] + total * vf * pair["Vap"].enth_mol_phase["Vap"]
                f_enth[j_liq] = f_enth[j_liq] + total * (1.0 - vf) * pair["Liq"].enth_mol_phase["Liq"]

    def _single_phase(self, name, phase, t, z, T, P, comps):
        package = self.config.liquid_package if phase == "Liq" else self.config.vapor_package
        self.add_component(name, package.build_state_block([t], defined_state=True))
        sb = getattr(self, name)[t]
        self._leave_out_others(sb)
        sb.flow_mol.fix(1.0)                   # only molar properties are used
        self.add_component(name + "_link", pyo.ConstraintList())
        link = getattr(self, name + "_link")
        link.add(sb.temperature == T)
        link.add(sb.pressure == P)
        for i in comps:
            link.add(sb.mole_frac_comp[i] == z[i])
        self._links = getattr(self, "_links", []) + [(sb, T, P, z)]
        return sb

    def _flash(self, name, t, z, P, comps, start, temperature=None, vapor_fraction=None, enthalpy=None,
               owner=None, packages=None):
        """Two-phase flash with the column's equilibrium model: given T, or the vapour fraction, or h.

        With ``packages`` (liquid, vapour) these are used instead, without a K-value correction.
        """
        owner = self if owner is None else owner
        fugacity = self._fugacity if packages is None else (lambda sb, i: sb.fug_phase_comp["Liq", i])
        packages = packages or (self.config.liquid_package, self.config.vapor_package)
        pair = {}
        for phase, package in zip(("Liq", "Vap"), packages):
            owner.add_component(f"{name}_{phase.lower()}", package.build_state_block([t], defined_state=True))
            pair[phase] = getattr(owner, f"{name}_{phase.lower()}")[t]
            self._leave_out_others(pair[phase])
            pair[phase].flow_mol.fix(1.0)
        liq, vap = pair["Liq"], pair["Vap"]
        # Not bounded to 0...1: slightly outside, the equations still describe a barely subcooled or
        # superheated feed, and a bound would make the model infeasible there.
        owner.add_component(name + "_vapor_fraction", pyo.Var(initialize=0.5, bounds=(-1.0, 2.0)))
        vf = getattr(owner, name + "_vapor_fraction")
        owner.add_component(name + "_equations", pyo.ConstraintList())
        eq = getattr(owner, name + "_equations")
        eq.add(vap.temperature == liq.temperature)
        for sb in (liq, vap):
            eq.add(sb.pressure == P)
        for i in comps:
            eq.add(vf * vap.mole_frac_comp[i] + (1.0 - vf) * liq.mole_frac_comp[i] == z[i])
            eq.add(vap.fug_phase_comp["Vap", i] / vap.pressure == fugacity(liq, i) / vap.pressure)
        eq.add(sum(vap.mole_frac_comp[i] for i in comps) == sum(liq.mole_frac_comp[i] for i in comps))
        if temperature is not None:
            eq.add(liq.temperature == temperature)
        elif enthalpy is not None:
            eq.add((vf * vap.enth_mol_phase["Vap"] + (1.0 - vf) * liq.enth_mol_phase["Liq"]
                    - enthalpy) / H_SCALE == 0.0)
        else:
            eq.add(vf == vapor_fraction)
        self._flashes.append((liq, vap, vf, P, z, start or {}))
        return pair, vf

    def _build_products(self, col, t, comps, N, f_comp, y_out, x_out):
        packages = self.config.port_packages
        F0 = self._flow0
        liq, vap = self.liquid, self.vapor
        self._products = {}
        for name, d in col["products"].items():
            j, phase = d["stage"], d["phase"]
            self.add_component(name + "_state", packages[name].build_state_block(
                self.flowsheet().time, defined_state=False))
            states = getattr(self, name + "_state")
            self.add_port(name=name, block=states)
            sb = states[t]
            if name in self.side_draw:
                q = self.side_draw_flow[name]
            elif name == "distillate":
                q = self.distillate_liquid
            elif name == "overhead":
                q = vap[1].flow_mol
            else:
                q = liq[N].flow_mol
            out = {i: q * (y_out(j, i) if phase == "Vap" and name != "bottoms" else x_out(j, i)) for i in comps}
            # feed that never reaches the stages: vapour of a feed above the top stage, liquid below the last
            past = {"overhead": 0, "bottoms": N + 1}.get(name)
            if past is not None:
                out = {i: out[i] + f_comp[past][i] for i in comps}
            for i in sb.mole_frac_comp:
                if i not in out:
                    # A component the column does not have is there only as the 1e-8 floor of the feed
                    # composition, or as a trace that passes the stages by.
                    out[i] = sum(getattr(self, f + "_state")[t].flow_mol * getattr(self, f + "_state")[t].mole_frac_comp[i]
                                 for f in col["feeds"]) if name == (col.get("left_out") or {}).get(i, "bottoms") else 0.0
            self.add_component(name + "_material_link", pyo.Constraint(
                sb.mole_frac_comp.index_set(), rule=lambda b, i, sb=sb, out=out: sb.flow_mol * sb.mole_frac_comp[i] / F0
                == out[i] / F0))
            self.add_component(name + "_pressure_link", pyo.Constraint(expr=sb.pressure == liq[j].pressure))
            mode = d.get("temperature", "stage")
            stage_T = col["profile"]["temperature"][j - 1]
            ref = (col.get("reference") or {}).get(name) or {}
            offset = d.get("temperature_offset", ref.get("temperature", stage_T) - stage_T if mode != "stage" else 0.0)
            self.add_component(name + "_temperature_offset", pyo.Param(initialize=offset, mutable=True, units=pyunits.K))
            # The unit behind the column flashes the product at T and P. Exactly on the phase boundary
            # that gives any split for a nearly pure product such as a recovered solvent.
            inside = 0.0 if len(sb.phase_list) > 1 else (PHASE_MARGIN_K if phase == "Vap" else -PHASE_MARGIN_K)
            rhs = liq[j].temperature + getattr(self, name + "_temperature_offset") + (
                0.0 if offset else inside) * pyunits.K
            if mode != "stage":
                # The stage equations once more, with the package of the port. IDAES' temperature_bubble
                # would bring the complementarity equations of a two-phase state along with it.
                own = sum(sb.mole_frac_comp[i] for i in comps)
                self.add_component(name + "_saturation", pyo.Block())
                sat = getattr(self, name + "_saturation")
                pair, _ = self._flash("state", t, {i: sb.mole_frac_comp[i] / own for i in comps}, sb.pressure, comps, {
                    "temperature": ref.get("temperature", stage_T), "pressure": col["pressure"][j - 1],
                    "vapor_fraction": 0.0 if mode == "bubble" else 1.0,
                    "x": col["profile"]["x"][j - 1], "y": col["profile"]["y"][j - 1]},
                    vapor_fraction=0.0 if mode == "bubble" else 1.0, owner=sat,
                    packages=(packages[name + "_liquid"], packages[name + "_vapor"]))
                # what initialize() falls back to: the stored distance to the stage temperature
                self.add_component(name + "_offset_link", pyo.Constraint(expr=sb.temperature == rhs))
                getattr(self, name + "_offset_link").deactivate()
                rhs = pair["Liq"].temperature + inside * pyunits.K
            self.add_component(name + "_temperature_link", pyo.Constraint(expr=sb.temperature == rhs))
            self._products[name] = (sb, out, j)

    def _build_specs(self, col, t, comps, N, cond, reb, x_out):
        F0 = self._flow0
        liq, vap = self.liquid, self.vapor
        prof = col["profile"]
        top = {i: 0.0 for i in comps}
        if "distillate" in self._products:
            top = {i: top[i] + self._products["distillate"][1][i] for i in comps}
        if "overhead" in self._products:
            top = {i: top[i] + self._products["overhead"][1][i] for i in comps}
        bottom = {i: self._products["bottoms"][1][i] for i in comps}
        # the reflux ratio refers to the liquid distillate if there is one, else to the vapour product
        d_ref = self.distillate_liquid if cond in ("total", "partial_mixed") else vap[1].flow_mol
        ends = {"condenser": (cond, top, d_ref, liq[1].flow_mol, 1),
                "reboiler": (reb, bottom, liq[N].flow_mol, vap[N].flow_mol, N)}
        wanted = {(s["section"], s["type"]): s for s in col.get("specs", [])}
        V1, D1 = prof["vapor"][0], prof.get("distillate", 0.0)
        # start values: total product, the product a ratio refers to, and the internal flow
        start = {"condenser": (V1 + D1, D1 if cond in ("total", "partial_mixed") else V1, prof["liquid"][0]),
                 "reboiler": (prof["liquid"][-1], prof["liquid"][-1], prof["vapor"][-1])}
        self.specified = {}
        for (section, kind), name in SPEC_NAMES.items():
            unit, product, q, inner, j = ends[section]
            if unit == "none":
                continue
            spec = wanted.get((section, kind))
            if spec is None and kind not in _STANDARD_SPECS:
                continue
            product0, base0, inner0 = start[section]
            if spec is None and kind == "ratio" and base0 <= 1e-6 * F0:
                continue                       # a ratio to a vanishing product is undefined
            flow_unit = pyunits.mol / pyunits.s
            total = sum(product.values())
            i = spec.get("component") if spec else None
            if kind == "duty":
                self.specified[name] = getattr(self, name)[t]
                continue
            if kind == "ratio":
                var = pyo.Var(initialize=inner0 / max(base0, 1e-12 * F0), bounds=(0.0, None))
                scale = max(base0, inner0, 1e-6 * F0)
                rule = lambda v: (v * q - inner) / scale == 0.0                                  # noqa: E731
            elif kind == "product_flow":
                var = pyo.Var(initialize=product0, bounds=(0.0, None), units=flow_unit)
                rule = lambda v: (v - total) / F0 == 0.0                                         # noqa: E731
            elif kind == "internal_flow":
                var = pyo.Var(initialize=inner0, bounds=(0.0, None), units=flow_unit)
                rule = lambda v: (v - inner) / F0 == 0.0                                         # noqa: E731
            elif kind == "vapor_flow":
                var = pyo.Var(initialize=prof["vapor"][0], bounds=(0.0, None), units=flow_unit)
                rule = lambda v: (v - vap[1].flow_mol) / F0 == 0.0                               # noqa: E731
            elif kind == "temperature":
                var = pyo.Var(initialize=prof["temperature"][j - 1], bounds=(1.0, None), units=pyunits.K)
                rule = lambda v: v == liq[j].temperature                                         # noqa: E731
            elif kind == "product_mass_flow":
                mw = {k: pyo.value(self.config.liquid_package.get_component(k).mw) for k in comps}   # kg/mol
                m0 = max(spec["value"], 1e-12)
                var = pyo.Var(initialize=m0, bounds=(0.0, None), units=pyunits.kg / pyunits.s)
                rule = lambda v: (v - sum(mw[k] * product[k] for k in comps)) / m0 == 0.0        # noqa: E731
            elif kind == "component_flow":
                v0 = max(spec["value"], 1e-9 * F0)
                var = pyo.Var(initialize=v0, bounds=(0.0, None), units=flow_unit)
                rule = lambda v: (v - product[i]) / v0 == 0.0                                    # noqa: E731
            elif kind == "feed_fraction":
                var = pyo.Var(initialize=product0 / F0, bounds=(0.0, 1.0))
                rule = lambda v: (v * sum(self._feed_total.values()) - total) / F0 == 0.0        # noqa: E731
            elif kind == "recovery":
                var = pyo.Var(initialize=spec["value"], bounds=(0.0, 1.0))
                f0 = max(sum(f["flow"] * f["z"].get(i, 0.0) for f in col["feeds"].values()), 1e-9 * F0)
                s = f0 * _small_side(spec["value"])
                rule = lambda v: (v * self._feed_total[i] - product[i]) / s == 0.0               # noqa: E731
            else:                              # mole_fraction
                var = pyo.Var(initialize=spec["value"], bounds=(0.0, 1.0))
                s = _small_side(spec["value"]) * max(product0, 1e-6 * F0)
                if spec["value"] <= 0.5:
                    rule = lambda v: (v * total - product[i]) / s == 0.0                         # noqa: E731
                else:
                    # a purity: write it for the impurities, which carry the digits
                    rule = lambda v: ((1.0 - v) * total - sum(product[k] for k in comps if k != i)) / s == 0.0  # noqa: E731,E501
            self.add_component(name, var)
            self.add_component(name + "_definition", pyo.Constraint(expr=rule(getattr(self, name))))
            if spec is not None:
                self.specified[name] = getattr(self, name)

    # -- starting point --------------------------------------------------------
    def load_profile(self):
        """Write the stored stage profile into the stage variables."""
        col = self.config.column
        prof, comps = col["profile"], list(self.column_components)

        def put(var, value):
            if not var.fixed and value is not None and math.isfinite(value):
                var.set_value(value, skip_validation=True)

        def state(sb, phase, flow, T, P, frac):
            put(sb.flow_mol, flow)
            put(sb.temperature, T)
            put(sb.pressure, P)
            put(sb.flow_mol_phase[phase], flow)
            put(sb.phase_frac[phase], 1.0)
            for i, v in zip(comps, frac):
                put(sb.mole_frac_comp[i], max(v, FLOOR))
                put(sb.mole_frac_phase_comp[phase, i], max(v, FLOOR))

        self.pressure_top.set_value(col["pressure"][0])
        for j in self.stages:
            T, P = prof["temperature"][j - 1], col["pressure"][j - 1]
            state(self.liquid[j], "Liq", max(prof["liquid"][j - 1], 0.0), T, P, prof["x"][j - 1])
            state(self.vapor[j], "Vap", max(prof["vapor"][j - 1], 0.0), T, P, prof["y"][j - 1])
        put(self.distillate_liquid, prof.get("distillate", 0.0))
        for name in ("condenser_duty", "reboiler_duty"):
            var = self.find_component(name)
            if var is not None:
                for v in var.values():
                    put(v, prof.get(name))
        for liq, vap, vf, P, z, start in self._flashes:
            T = start.get("temperature")
            put(vf, start.get("vapor_fraction"))
            for sb, phase, key in ((liq, "Liq", "x"), (vap, "Vap", "y")):
                put(sb.temperature, T)
                put(sb.pressure, start.get("pressure"))
                put(sb.flow_mol_phase[phase], 1.0)
                put(sb.phase_frac[phase], 1.0)
                for i, v in zip(comps, start.get(key) or []):
                    put(sb.mole_frac_comp[i], max(v, FLOOR))
                    put(sb.mole_frac_phase_comp[phase, i], max(v, FLOOR))
        refresh_lee_kesler(self)               # its densities are variables that follow the state

    def _copy_inlet_states(self):
        for sb, T, P, z in getattr(self, "_links", []):
            sb.temperature.set_value(pyo.value(T))
            sb.pressure.set_value(pyo.value(P))
            phase = sb.phase_list.first()
            for i, v in z.items():
                sb.mole_frac_comp[i].set_value(pyo.value(v))
                sb.mole_frac_phase_comp[phase, i].set_value(pyo.value(v))
            sb.flow_mol_phase[phase].set_value(1.0)
            sb.phase_frac[phase].set_value(1.0)

    def _set_shifts(self):
        """Shifts that make the current (stored) profile satisfy the equilibrium and enthalpy equations."""
        self.homotopy.set_value(0.0)
        refresh_lee_kesler(self)
        eq, value = self.equilibrium, _Evaluator()
        for j in self.stages:
            for i in self.column_components:
                shift = 0.0
                x, y = pyo.value(self.liquid[j].mole_frac_comp[i]), pyo.value(self.vapor[j].mole_frac_comp[i])
                if min(x, y) > 10.0 * FLOOR and not self.has_efficiency:
                    # f_liq/x and f_vap/y at the stored state; their ratio should be y/x
                    ratio = value(self._fugacity(self.liquid[j], i, j)) / x / (
                        value(self.vapor[j].fug_phase_comp["Vap", i]) / y)
                    if ratio > 0:
                        shift = math.log(y / x) - math.log(ratio)
                self.k_shift[j, i].set_value(shift if math.isfinite(shift) and (j, i) in eq else 0.0)
            if self._energy and j in self.energy_balance:
                r = value(self.energy_balance[j].body)
                self.enthalpy_shift[j].set_value(r if math.isfinite(r) else 0.0)

    # -- initialisation ----------------------------------------------------------
    def initialize_build(self, state_args=None, outlvl=logging.WARNING, solver=None, optarg=None):
        """Solve the column at its current feeds, starting from the stored stage profile.

        If the direct solution fails, the K-values and stage enthalpies are first shifted so that
        the stored profile is an exact solution, and the shift is then taken back in steps. This
        follows the solution branch the profile belongs to, which matters for azeotropic columns
        that have several steady states.
        """
        self.load_profile()
        rt.set_vle_smoothing(self)             # of the port states, as in the solution of the flowsheet
        col = self.config.column
        flags = {}
        for name in col["feeds"]:
            flags[name] = _start_state(getattr(self, name + "_state"), hold_state=True)
        try:
            self._copy_inlet_states()
            outlets = [getattr(self, n + s) for n in col["products"]
                       for s in ("_state", "_material_link", "_pressure_link", "_temperature_link", "_saturation")
                       if hasattr(self, n + s)]
            for c in outlets:
                c.deactivate()
            try:
                self._solve_stages()
            finally:
                for c in outlets:
                    c.activate()
            for name, (sb, out, j) in self._products.items():
                self._initialize_product(name, sb, out, j, col["products"][name].get("temperature", "stage"))
            if not rt._quiet_solve(self) and not rt._quiet_solve(self, {}):
                raise InitializationError(f"{self.name}: the product states did not converge")
        finally:
            for name, f in flags.items():
                getattr(self, name + "_state").release_state(f, outlvl=logging.CRITICAL)
        return None

    def _solve_stages(self):
        if rt.dof(self) != 0:
            raise InitializationError(f"{self.name}: {rt.dof(self)} degrees of freedom instead of 0")
        # the specifications rarely hold to the last digit in the stored profile; that is IPOPT's job
        snapshot = rt._snapshot(self)
        if rt._quiet_solve(self) and self._near_profile():
            return
        direct = rt._snapshot(self) if self._converged() else None
        rt._restore(snapshot)
        self._set_shifts()
        self.homotopy.set_value(1.0)
        value, step = 1.0, 1.0
        if rt._quiet_solve(self):
            for _ in range(24):
                target = max(value - step, 0.0)
                good = rt._snapshot(self)
                self.homotopy.set_value(target)
                if rt._quiet_solve(self):
                    value = target
                    if value == 0.0:
                        return
                    step *= 2.0
                else:
                    rt._restore(good)
                    self.homotopy.set_value(value)
                    step *= 0.25
                    if step < 1e-3:
                        break
        self.homotopy.set_value(0.0)
        if direct is not None:
            rt._restore(direct)                # a solution, although not on the stored branch
            return
        rt._restore(snapshot)
        if not rt._quiet_solve(self, {"max_iter": 500}):
            raise InitializationError(f"{self.name}: the stage equations did not converge")

    def _converged(self) -> bool:
        return _largest_residual(self) < 1e-3

    def _near_profile(self, tolerance: float = 0.02) -> bool:
        return self.profile_deviation()["max_abs_dx"] <= tolerance

    def _initialize_product(self, name, sb, out, j, mode):
        total = {i: max(pyo.value(v), 0.0) for i, v in out.items()}
        flow = sum(total.values())
        sb.flow_mol.set_value(max(flow, 1e-12 * self._flow0))
        for i, v in total.items():
            sb.mole_frac_comp[i].set_value(max(v / flow, rt.MIN_MOLE_FRAC * 1e-4) if flow > 0
                                           else 1.0 / len(total))
        sb.pressure.set_value(pyo.value(self.liquid[j].pressure))
        sb.temperature.set_value(pyo.value(self.liquid[j].temperature + getattr(self, name + "_temperature_offset")))
        if mode in ("bubble", "dew"):
            self._initialize_saturation(name, sb, j, mode)
        _start_state(sb.parent_component())

    def _solve_saturation(self, name, sb, j, mode) -> Optional[float]:
        """Bubble or dew temperature of a product at its present composition, None without a solution."""
        sat = getattr(self, name + "_saturation")
        liq, vap = (getattr(sat, "state_" + p)[self.flowsheet().time.first()] for p in ("liq", "vap"))
        comps = list(self.column_components)
        fixed, own, other = (liq, vap, self.vapor) if mode == "bubble" else (vap, liq, self.liquid)
        guess = {i: max(pyo.value(other[j].mole_frac_comp[i]), FLOOR) for i in comps}
        total = sum(pyo.value(sb.mole_frac_comp[i]) for i in comps)
        for state, phase, frac in ((fixed, "Liq" if mode == "bubble" else "Vap",
                                    {i: pyo.value(sb.mole_frac_comp[i]) / total for i in comps}),
                                   (own, "Vap" if mode == "bubble" else "Liq", guess)):
            state.pressure.set_value(pyo.value(sb.pressure))
            for i, v in frac.items():
                state.mole_frac_comp[i].set_value(v)
                state.mole_frac_phase_comp[phase, i].set_value(v)
        given = [sb.pressure, *sb.mole_frac_comp.values()]
        free = [v for v in given if not v.fixed]
        for v in free:
            v.fix()
        try:
            ok = rt._quiet_solve(sat) or rt._quiet_solve(sat, {})
        finally:
            for v in free:
                v.unfix()
        return pyo.value(liq.temperature) if ok else None

    def _initialize_saturation(self, name, sb, j, mode):
        """Start a product at its bubble or dew point, or leave that equation for the stored offset."""
        expected = pyo.value(self.liquid[j].temperature + getattr(self, name + "_temperature_offset"))
        found = self._solve_saturation(name, sb, j, mode)
        if found is not None and abs(found - expected) <= SATURATION_TOL_K:
            sb.temperature.set_value(found)
            return
        # DWSIM did not deliver this product at the saturation temperature of its package
        getattr(self, name + "_saturation").deactivate()
        getattr(self, name + "_temperature_link").deactivate()
        getattr(self, name + "_offset_link").activate()
        sb.temperature.set_value(expected)
        _log.warning("%s: the %s point of %s in the package of its stream %s; it leaves at the stage temperature plus "
                     "the difference stored in the file", self.name, mode, name,
                     "was not found" if found is None else f"is {found:.2f} K instead of {expected:.2f} K")

    # -- comparison and fallback -----------------------------------------------
    def profile_deviation(self) -> dict:
        """Largest deviations of the current stage profile from the stored one."""
        prof, comps = self.config.column["profile"], list(self.column_components)
        T = np.array([pyo.value(self.temperature[j]) for j in self.stages])
        x = np.array([[pyo.value(self.x[j, i]) for i in comps] for j in self.stages])
        y = np.array([[pyo.value(self.y[j, i]) for i in comps] for j in self.stages])
        V = np.array([pyo.value(self.flow_vapor[j]) for j in self.stages])
        L = np.array([pyo.value(self.flow_liquid[j]) for j in self.stages])
        V0, L0 = np.array(prof["vapor"]), np.array(prof["liquid"])
        dT, dx = np.abs(T - prof["temperature"]), np.abs(x - prof["x"]).max(axis=1)
        return {
            "max_abs_dT_K": float(dT.max()), "stage_dT": int(dT.argmax()) + 1,
            "max_abs_dx": float(dx.max()), "stage_dx": int(dx.argmax()) + 1,
            "max_abs_dy": float(np.abs(y - prof["y"]).max()),
            "max_rel_dV": float(np.abs(V - V0).max() / max(V0.max(), 1e-30)),
            "max_rel_dL": float(np.abs(L - L0).max() / max(L0.max(), 1e-30)),
        }

    def hold_products(self, reference: Optional[Dict[str, dict]] = None):
        """Take the column out of the equations and fix its products, as if it had been cut.

        ``reference`` maps product ports to ``{"flow_mol", "temperature", "pressure", "x"}``; the
        default is ``column["reference"]``. A product with two phases is fixed by its
        ``"vapor_fraction"`` if that is given, like the two-phase feeds of a flowsheet.
        """
        reference = reference or self.config.column.get("reference") or {}
        t = self.flowsheet().time.first()
        missing = [n for n in self._products if n not in reference]
        if missing:
            raise ConfigurationError(f"{self.name}: no reference state for {', '.join(missing)}")
        keep = {id(sb.parent_component()) for sb, _, _ in self._products.values()}
        keep |= {id(getattr(self, n + "_state")) for n in self.config.column["feeds"]}
        for c in self.component_objects((pyo.Constraint, pyo.Block), descend_into=False):
            if id(c) not in keep:
                c.deactivate()
        for name, (sb, _, j) in self._products.items():
            T = reference[name]["temperature"]
            rt.fix_feed(getattr(self, name), flow_mol=reference[name]["flow_mol"], temperature=T,
                        pressure=reference[name]["pressure"], mole_frac=reference[name]["x"])
            mode = self.config.column["products"][name].get("temperature", "stage")
            if mode != "stage":
                # keep the saturated product on the right side of its phase boundary
                sat = getattr(self, name + "_saturation")
                sat.activate()
                found = self._solve_saturation(name, sb, j, mode)
                if found is not None and abs(found - T) <= SATURATION_TOL_K:
                    getattr(self, name + "_temperature_link").activate()
                    sb.temperature.unfix()
                else:
                    sat.deactivate()
        for name in [*self.config.column["feeds"], *self._products]:
            states = getattr(self, name + "_state")
            sb = states[t]
            if name not in self._products and not sb.flow_mol.fixed:
                sb.deactivate()                # the stream that arrives is calculated at its source
            elif len(sb.phase_list) > 1:
                _start_state(states)
            if name in self._products and hasattr(sb, "sum_mole_frac_out"):
                sb.sum_mole_frac_out.deactivate()      # a fixed composition already sums to one
            if len(sb.phase_list) > 1:
                split = reference[name].get("vapor_fraction") if name in self._products else None
                if split is not None:
                    rt.fix_feed(getattr(self, name), flow_mol=reference[name]["flow_mol"], vapor_fraction=split,
                                temperature=reference[name]["temperature"], pressure=reference[name]["pressure"],
                                mole_frac=reference[name]["x"])
        for name in ("condenser_duty", "reboiler_duty"):
            var = self.find_component(name)
            if var is not None:                # there is no result to report
                var[t].fix(float("nan"), skip_validation=True)
        self.held = True

    def _get_performance_contents(self, time_point=0):
        names = [n for n in ("reflux_ratio", "distillate_flow", "boilup_ratio", "bottoms_flow") if hasattr(self, n)]
        out = {n.replace("_", " "): getattr(self, n) for n in names}
        for n in ("condenser_duty", "reboiler_duty"):
            if hasattr(self, n):
                out[n.replace("_", " ")] = getattr(self, n)[time_point]
        return {"vars": out}


def _start_state(states, hold_state=False):
    """Initialise the state block of a port at the values in it.

    A state that cannot be solved on its own starts from an independent flash; the solution of the
    column that follows does the rest. Returns the flags for ``release_state`` with ``hold_state``.
    """
    try:
        flags = rt.hold_state(states)
    except InitializationError as err:
        _log.debug("%s", err)
        for sb in states.values():
            if len(sb.phase_list) > 1 and rt.seed_from_flash(sb):
                rt.drop_excluded_root_conditions(sb)
        flags = fix_state_vars(states)
    if hold_state:
        return flags
    # released separately, because IDAES forgets outlvl when initialize() releases the state
    states.release_state(flags, outlvl=logging.CRITICAL)
    return None


def _largest_residual(block) -> float:
    """Largest violation of the active equality constraints, relative to a tenth of their terms.

    Smaller values than 1 count as 1: the equations of the columns are scaled. An enthalpy balance in W
    with terms of 4e5 W, on the other hand, holds when 0.1 W are missing.
    """
    worst, value = 0.0, _Evaluator()
    for c in block.component_data_objects(pyo.Constraint, active=True, descend_into=True):
        if c.upper is None or not c.equality:
            continue
        r, rhs = value(c.body), pyo.value(c.upper)
        if not math.isfinite(r):
            return math.inf
        gap = abs(r - rhs)
        if gap > max(worst, 1e-9):
            gap /= max(1.0, 0.1 * abs(rhs), 0.1 * _size_of_terms(c))
            worst = max(worst, gap)
    return worst


def _size_of_terms(c) -> float:
    """Largest ``|v dc/dv|`` over the variables of a constraint."""
    variables = [v for v in identify_variables(c.body, include_fixed=False) if v.value is not None]
    try:
        slopes = differentiate(c.body, wrt_list=variables, mode=Modes.reverse_numeric)
        return max((abs(v.value * d) for v, d in zip(variables, slopes)), default=0.0)
    except Exception:                          # an expression without numeric derivatives
        return 0.0


def _small_side(v: float) -> float:
    """Distance of a fraction to the nearer end of 0...1: the scale that keeps its digits."""
    return max(min(v, 1.0 - v), 1e-9)


# ---------------------------------------------------------------------------
# reference check: K-values and enthalpies of a stored profile
# ---------------------------------------------------------------------------
def evaluate_profile(liquid_config: dict, vapor_config: dict, components: List[str], temperature, pressure,
                     x, y, others: Optional[List[str]] = None) -> dict:
    """``ln K`` and phase enthalpies of the property packages at given stage states.

    Uses the same kind of state blocks as :class:`MeshColumn`, so an unusable package or parameter
    set shows up here and not when the model is built. One block per phase is moved from stage to
    stage: with a cubic equation of state, building them takes far longer than evaluating them.
    """
    from idaes.core import FlowsheetBlock
    from idaes.models.properties.modular_properties import GenericParameterBlock

    m = pyo.ConcreteModel()
    m.fs = FlowsheetBlock(dynamic=False)
    m.fs.liq = GenericParameterBlock(**liquid_config)
    m.fs.vap = GenericParameterBlock(**vapor_config)
    N = len(temperature)
    m.fs.L = m.fs.liq.build_state_block([0], defined_state=True)
    m.fs.V = m.fs.vap.build_state_block([0], defined_state=True)
    liq, vap = m.fs.L[0], m.fs.V[0]
    ln_k = np.full((N, len(components)), np.nan)
    h_l, h_v = np.full(N, np.nan), np.full(N, np.nan)
    for j in range(N):
        for sb, phase, frac in ((liq, "Liq", x[j]), (vap, "Vap", y[j])):
            sb.temperature.set_value(float(temperature[j]), skip_validation=True)
            sb.pressure.set_value(float(pressure[j]), skip_validation=True)
            for i in sb.mole_frac_comp:
                v = max(float(frac[components.index(i)]) if i in components else 0.0, FLOOR)
                sb.mole_frac_comp[i].set_value(v)
                sb.mole_frac_phase_comp[phase, i].set_value(v)
        refresh_lee_kesler(m)
        at = _Evaluator()
        for k, i in enumerate(components):
            f_l, f_v = (at(sb.fug_phase_comp[p, i]) / max(float(frac[k]), FLOOR)
                        for sb, p, frac in ((liq, "Liq", x[j]), (vap, "Vap", y[j])))
            ln_k[j, k] = math.log(f_l / f_v) if f_l > 0 and f_v > 0 else math.nan
        h_l[j], h_v[j] = at(liq.enth_mol_phase["Liq"]), at(vap.enth_mol_phase["Vap"])
    return {"ln_k": ln_k, "h_liquid": h_l, "h_vapor": h_v}


# ---------------------------------------------------------------------------
# reporting
# ---------------------------------------------------------------------------
def _columns(m, columns):
    for name, col in columns.items():
        yield rt.get(m, name), col


def hold_columns(m, columns: Dict[str, dict], only: Optional[List[str]] = None) -> List[str]:
    """Replace columns by their stored products (see :meth:`MeshColumnData.hold_products`).

    ``only`` limits this to some keys of ``columns``. Returns the DWSIM tags.
    """
    done = []
    for unit, col in _columns(m, columns):
        if not unit.held and (only is None or unit.local_name in only):
            unit.hold_products()
            done.append(col["tag"])
    return done


def profile_deviations(m, columns: Dict[str, dict]) -> List[dict]:
    """Every column's solved stage profile against the one stored in the DWSIM file."""
    rows = []
    for unit, col in _columns(m, columns):
        row = {"unit": col["tag"], "key": unit.local_name, "stages": len(col["pressure"]), "held": bool(unit.held),
               "k_calibrated": bool(col.get("k_correction")),
               "anchored": bool(pyo.value(unit.anchor)) and any(unit._offsets)}
        if not unit.held:
            row.update(unit.profile_deviation())
        rows.append(row)
    return rows


def mark_held_streams(rows: List[dict], m, columns: Dict[str, dict], streams: Dict[str, dict]) -> List[dict]:
    """Mark the products of held columns in ``rt.compare`` rows as feeds: they are not calculated."""
    held = tuple(name + "." for name in columns if rt.get(m, name).held)
    for r in rows:
        ports = streams[r["stream"]].get("ports") or [""]
        if held and ports[0].startswith(held):
            r["is_feed"] = r["held"] = True
    return rows


def format_profile_deviations(rows: List[dict]) -> str:
    if not rows:
        return ""
    lines = [f"{'column':<24}{'stages':>7}{'max |dT|':>11}{'at':>5}{'max |dx|':>11}{'at':>5}{'max |dV|':>10}{'max |dL|':>10}",
             "-" * 83]
    for r in rows:
        head = f"{r['unit'][:23]:<24}{r['stages']:>7}"
        if r["held"]:
            lines.append(head + "  not solved: its products are held at the DWSIM values")
            continue
        lines.append(f"{head}{r['max_abs_dT_K']:>9.3g} K{r['stage_dT']:>5}{r['max_abs_dx']:>11.2g}{r['stage_dx']:>5}"
                     f"{r['max_rel_dV']:>10.2%}{r['max_rel_dL']:>10.2%}"
                     + ("  (K-values calibrated)" if r["k_calibrated"] else "")
                     + ("  (anchored to this profile)" if r["anchored"] else ""))
    return "\n".join(lines)


def _free_compositions(m, columns: Dict[str, dict]) -> list:
    """Drop the lower bounds of the mole fractions inside the columns; returns them for restoring."""
    old = []
    for unit, _ in _columns(m, columns):
        for v in unit.component_objects(pyo.Var, descend_into=True):
            if v.local_name.startswith("mole_frac_"):
                old += [(d, d.lb) for d in v.values() if not d.fixed]
    for d, _ in old:
        d.setlb(None)
    return old


RESIDUAL_TOL = 1e-5       # of _largest_residual(); IPOPT's own limit is 1e-4, whatever the terms


def _solved(m, results) -> bool:
    """Whether the point in the model is a solution, also if IPOPT did not call it one.

    A model without degrees of freedom is solved when its equations hold; there is no optimality to
    check. IPOPT reports "infeasible" at such points when it cannot meet its tolerance for the bound
    multipliers of compounds that are down to 1e-12 on some stages.
    """
    if results is None or rt._ok(results):
        return results is not None
    if rt.dof(m) != 0:
        return False
    worst = _largest_residual(m)
    if worst > RESIDUAL_TOL:
        return False
    results.dwsim2idaes_equilibrium = check = rt.check_equilibrium(m)
    if check["false_equilibrium"]:
        return False
    said = str(results.solver.termination_condition)
    results.solver.termination_condition = pyo.TerminationCondition.optimal
    results.solver.status = pyo.SolverStatus.ok
    results.solver.message = f"IPOPT stopped with '{said}', but every equation holds within {worst:.1e}"
    _log.info("%s; accepted as solved", results.solver.message)
    return True


def solve_with_columns(m, columns: Dict[str, dict], tee: bool = False, **kwargs):
    """``rt.solve`` for the base case of a converted flowsheet with columns.

    Tried in turn until the equations are solved (see :func:`_solved`):

    1. IPOPT warm-started from the DWSIM solution;
    2. the smoothing of the phase boundaries that IDAES has by default. Where it is wider than ours
       (small streams), the sharp one is tried again from that solution;
    3. a start without the lower bounds of the mole fractions inside the columns. Down a column a
       volatile compound falls by many powers of ten, so thousands of variables sit next to their
       bound, and IPOPT can stall there with all equations solved;
    4. a start after the outlets were passed on where the two ends of a connection disagree;
    5. the columns whose own solution is off their stored profile are held at the DWSIM products;
    6. all columns are held, and ``rt.solve`` goes through everything it knows.

    ``results.dwsim2idaes_held_columns`` names the columns that were held; a warning does too. Use
    ``rt.solve`` for changed specifications: a column that is held no longer answers to them.
    """
    start = rt._snapshot(m)
    if kwargs.get("options") is None:
        # from the stored solution this takes some 20 iterations, so 100 without success are enough
        warm = dict(kwargs, options=dict(rt.WARM_START, max_iter=100))
        default, sharp = dict(warm, smoothing=None), dict(kwargs, options=dict(rt.WARM_START, max_iter=50))
    else:
        warm = default = sharp = kwargs
    smoothing = kwargs.get("smoothing", 1e-4)
    last = {}

    def attempt(options, bounds=()) -> bool:
        try:
            last["results"] = results = rt.solve(m, tee=tee, **options)
        except Exception as exc:               # e.g. IPOPT terminated by a signal
            last["error"], results = exc, None
        if _solved(m, results) and min((d.value for d, _ in bounds), default=0.0) >= -1e-6:
            return True
        rt._restore(start)
        for d, lb in bounds:
            d.setlb(lb)
        return False

    held: List[str] = []
    done = attempt(warm)
    if not done and attempt(default):
        done = True
        if smoothing is not None and rt._default_is_wider(m, smoothing):
            start, found = rt._snapshot(m), last["results"]
            if not attempt(sharp):             # goes back to the solution with the wide smoothing
                last["results"] = found
                _log.warning("converged only with the default VLE smoothing of IDAES; phase fractions close to a "
                             "phase boundary are approximate")
    done = (done or attempt(warm, _free_compositions(m, columns))
            or rt._reconcile(m) and attempt(warm))
    if not done:
        rt._restore(start)
        rows = [r for r in profile_deviations(m, columns) if not r["held"]]
        off = [r["key"] for r in rows if not r["max_abs_dx"] <= 0.05]
        if off and len(off) < len(rows):
            held += hold_columns(m, columns, off)
            start = rt._snapshot(m)
            done = attempt(warm)
        if not done:
            held += hold_columns(m, columns)
            start = rt._snapshot(m)
            done = attempt(kwargs)
        if held:
            _log.warning("%s with the products of column(s) %s held at the DWSIM values",
                         "converged only" if done else "not even converged", ", ".join(held))
    if "results" not in last:
        raise last["error"]
    # those that initialize() gave up are held as well
    last["results"].dwsim2idaes_held_columns = [col["tag"] for unit, col in _columns(m, columns) if unit.held]
    return last["results"]

"""Pure fluids that boil or condense.

Temperature, pressure and composition do not fix the phase split of a boiling pure
fluid, so the vapour-liquid packages of :mod:`thermo` cannot describe one. The units
concerned get a property package with one compound and two phases that are *not* tied
by an equilibrium condition. Every state then has one equation too few, and it is the
phase regime DWSIM found there that supplies it:

========== ===================================================================
liquid     vapour fraction = 0
vapour     vapour fraction = 1
two-phase  T = Tsat(P); the vapour fraction follows from the energy balance
========== ===================================================================

The equations of state and pure-component methods are the ones the other packages of
the flowsheet use, so enthalpies agree across a connection. The ports keep the
(F, T, P, x) state variables; the vapour fraction of a two-phase stream is handed over
by one extra equation per connection.

The regimes are data (``PURE_STATES`` in the generated script), not a result: a model is
valid only as long as no state leaves its regime. :func:`check_regimes` tells.

Tsat(P) is the temperature at which the vapour-pressure correlation gives P, also for
cubic equations of state. That is what DWSIM does for a single compound: it reproduces 16
of the 19 boiling pure streams of its samples within 0.001 K (the other three leave a
component separator or a distillation column), whereas the saturation temperature of the
equation of state itself lies up to 0.9 K away.
"""
from __future__ import annotations

import logging
import math
import re
from typing import Dict, List, NamedTuple, Optional, Tuple

import pyomo.environ as pyo
from pyomo.common.collections import ComponentSet
from pyomo.network import Port
from scipy.optimize import brentq

from idaes.core.base.property_base import StateBlock
from idaes.core.util.exceptions import InitializationError

from . import correlations as corr
from .thermo import CUBIC_MODELS, build_property_config

_log = logging.getLogger("dwsim2idaes")

LIQUID, VAPOUR, TWO_PHASE = "liquid", "vapour", "two-phase"
REGIME_OF = {"L": LIQUID, "V": VAPOUR, "2": TWO_PHASE}

# unit operations whose IDAES counterpart works with one closing equation per state
SUPPORTED_KINDS = {
    "Heater", "Cooler", "Valve", "OrificePlate", "Mixer", "Splitter", "Tank", "Pipe",
    "Vessel", "HeatExchanger", "Compressor", "Expander",
}
# Other compounds up to this mole fraction do not make a mixture: it is the floor that
# runtime.clean_composition() puts under every mole fraction of a model anyway.
PURE_TRACE = 1e-8
# A saved two-phase stream further than this from Tsat(P) is no saturated pure fluid.
TSAT_NOTE_K = 0.5
# Tolerances of check_regimes(): vapour fraction, and distance from Tsat(P). Files hold
# saturated single-phase streams, so a single-phase state may sit on the boundary.
REGIME_VF_TOL = 1e-6
REGIME_T_TOL = 0.05
# Mole fraction of other compounds that may arrive at a unit whose package has only one.
# Each of them is at least MIN_MOLE_FRAC = 1e-8 in the other units of the model.
PURITY_TOL = 1e-4


class PureState(NamedTuple):
    """One state of a pure fluid: its regime, and the DWSIM values as initial guess."""
    phase: str
    temperature: float          # K
    pressure: float             # Pa
    flow_mol: float             # mol/s
    vapor_fraction: float


# ---------------------------------------------------------------------------
# numbers: saturation temperature, enthalpy and entropy without a Pyomo model
# ---------------------------------------------------------------------------
class PureFluid:
    """Properties of one compound of a thermo spec, in floats (J, mol, K, Pa).

    Only used to choose regimes and starting points; the model itself evaluates the
    IDAES expressions.
    """

    def __init__(self, spec: dict, key: str):
        self.c = spec["components"][key]
        self.model = spec["model"]

    @property
    def cubic(self) -> bool:
        return self.model in CUBIC_MODELS

    def psat(self, T: float) -> float:
        c = self.c
        return float(pyo.value(corr.psat_value(c["psat"], T, c["tc"], c["pc"], c["omega"])))

    def tsat(self, P: float) -> Optional[float]:
        """Saturation temperature, or None (supercritical, or the correlation fails)."""
        tc = self.c["tc"]
        if not 0.0 < P < self.c["pc"]:
            return None
        def f(T):
            return math.log(self.psat(T) / P)
        # walk down from the critical point: far below the range of the data a
        # correlation can turn around and give a second, meaningless root
        hi = 0.99999 * tc
        try:
            if f(hi) < 0.0:
                return None
            while hi > 0.2 * tc:
                lo = hi - 0.02 * tc
                if f(lo) <= 0.0:
                    return float(brentq(f, lo, hi, xtol=1e-9))
                hi = lo
        except (ValueError, OverflowError, ZeroDivisionError):
            pass
        return None

    def _hvap(self, T: float) -> float:
        return float(pyo.value(corr.hvap_value(self.c["hvap"], T, self.c["tc"])))

    def _cubic_terms(self, T, P, phase):
        """(Z, B, a, da/dT, b, u, sqrt(u^2 - 4w)) of the stable-side root of ``phase``."""
        tc, pc, w = self.c["tc"], self.c["pc"], self.c["omega"]
        if self.model == "SRK":
            u, wq, oa, ob = 1.0, 0.0, 0.42748, 0.08664
            fw = 0.48 + 1.574 * w - 0.176 * w**2
        else:
            u, wq, oa, ob = 2.0, -1.0, 0.45724, 0.07780
            fw = 0.37464 + 1.54226 * w - 0.26992 * w**2
            if self.model == "PR78" and w > 0.491:
                fw = 0.379642 + 1.48503 * w - 0.164423 * w**2 + 0.016666 * w**3
        R = corr.R_GAS
        root = 1.0 + fw * (1.0 - math.sqrt(T / tc))
        a0 = oa * (R * tc) ** 2 / pc
        a, da = a0 * root**2, -a0 * root * fw / math.sqrt(T * tc)
        b = ob * R * tc / pc
        A, B = a * P / (R * T) ** 2, b * P / (R * T)
        import numpy as np
        z = np.roots([1.0, -(1.0 + B - u * B), A + wq * B**2 - u * B - u * B**2,
                      -(A * B + wq * B**2 + wq * B**3)])
        z = [r.real for r in z if abs(r.imag) < 1e-9 and r.real > B]
        return (max(z) if phase == "Vap" else min(z)), B, a, da, b, u, math.sqrt(u * u - 4.0 * wq)

    def enthalpy(self, T: float, P: float, phase: str) -> float:
        h = float(pyo.value(corr.enth_ig_value(self.c["cp_ig"], T, 298.15)))
        if self.cubic:
            Z, B, a, da, b, u, s = self._cubic_terms(T, P, phase)
            log_term = math.log((2.0 * Z + B * (u + s)) / (2.0 * Z + B * (u - s)))
            return h + corr.R_GAS * T * (Z - 1.0) + (T * da - a) / (b * s) * log_term
        return h if phase == "Vap" else h - self._hvap(T)

    def entropy(self, T: float, P: float, phase: str) -> float:
        R, pref = corr.R_GAS, 101325.0
        s0 = float(pyo.value(corr.entr_ig_value(self.c["cp_ig"], T, 298.15)))
        if self.cubic:
            Z, B, a, da, b, u, s = self._cubic_terms(T, P, phase)
            log_term = math.log((2.0 * Z + B * (u + s)) / (2.0 * Z + B * (u - s)))
            return s0 - R * math.log(P / pref) + R * math.log(Z - B) + da / (b * s) * log_term
        if phase == "Vap":
            return s0 - R * math.log(P / pref)
        return s0 - R * math.log(self.psat(T) / pref) - self._hvap(T) / T

    def state(self, P: float, target: float, prop: str = "enthalpy") -> Tuple[str, float, float]:
        """(regime, T, vapour fraction) at pressure ``P`` and the given enthalpy or entropy."""
        f = getattr(self, prop)
        ts = self.tsat(P)
        tc = self.c["tc"]
        if ts is None:
            phase, regime, lo, hi = "Vap", VAPOUR, 0.3 * tc, 6.0 * tc
        else:
            liq, vap = f(ts, P, "Liq"), f(ts, P, "Vap")
            if liq < target < vap:
                return TWO_PHASE, ts, (target - liq) / (vap - liq)
            phase, regime, lo, hi = (("Liq", LIQUID, 0.3 * tc, ts) if target <= liq
                                     else ("Vap", VAPOUR, ts, 6.0 * tc))
        try:
            T = float(brentq(lambda x: f(x, P, phase) - target, lo, hi, xtol=1e-9))
        except (ValueError, OverflowError):
            T = ts if ts is not None else tc
        return regime, T, 0.0 if regime == LIQUID else 1.0


# ---------------------------------------------------------------------------
# property package
# ---------------------------------------------------------------------------
def property_config(spec: Dict, compound: str) -> dict:
    """``GenericParameterBlock`` configuration for one compound of a thermo spec.

    Both phases exist, but no phase-equilibrium condition is written: the regime
    of each state (see :func:`set_regimes`) closes the equations instead.
    """
    one = dict(spec, components={compound: spec["components"][compound]})
    cfg = build_property_config(one, phases="VLE")
    for name in ("phases_in_equilibrium", "phase_equilibrium_state", "bubble_dew_method"):
        cfg.pop(name, None)
    for c in cfg["components"].values():
        c.pop("phase_equilibrium_form", None)
    return cfg


def _compound(sb) -> str:
    return sb.component_list.first()


def _tsat_residual(sb):
    """ln Psat(T) - ln P of a state block."""
    d = sb.params.get_component(_compound(sb)).config.parameter_data["dwsim"]
    T = sb.temperature / pyo.units.K
    psat = corr.psat_value(d["psat"], T, d["tc"], d["pc"], d["omega"])
    return pyo.log(psat) - pyo.log(sb.pressure / pyo.units.Pa)


def is_pure_state(sb) -> bool:
    """True for a state block whose phase regime has been set by :func:`set_regimes`."""
    return getattr(sb, "dwsim_regime", None) is not None


def _all_states(block) -> List:
    return [sb for b in block.component_objects(pyo.Block, descend_into=True)
            if isinstance(b, StateBlock) for sb in b.values()]


def _own_states(block) -> List:
    """The states this module and :mod:`steam` start from their own guess."""
    return [sb for sb in _all_states(block) if hasattr(sb, "dwsim_guess")]


def is_pure_unit(unit) -> bool:
    """True for a unit that :func:`initialize_unit` has to initialise."""
    return bool(_own_states(unit))


def vapor_fraction(sb) -> float:
    """Molar vapour fraction of any state block of a converted model."""
    if hasattr(sb, "vapor_frac"):       # Helmholtz package: one mixed phase
        return pyo.value(sb.vapor_frac)
    return pyo.value(sb.phase_frac["Vap"]) if "Vap" in sb.phase_list else 0.0


# ---------------------------------------------------------------------------
# building the model
# ---------------------------------------------------------------------------
def set_regimes(m, states: Dict[str, Tuple]):
    """Close every state of ``states`` (path below ``m.fs`` -> :class:`PureState`)."""
    from . import runtime as rt
    for path, record in states.items():
        rec = PureState(*record)
        block = rt.get(m, path)
        t = m.fs.time.first()
        set_regime(block[t], rec.phase, rec)


def set_regime(sb, phase: str, guess: Optional[PureState] = None):
    """Give one state block its phase regime."""
    if phase not in (LIQUID, VAPOUR, TWO_PHASE):
        raise ValueError(f"phase must be {LIQUID!r}, {VAPOUR!r} or {TWO_PHASE!r}, not {phase!r}")
    sb.dwsim_regime = phase
    sb.dwsim_guess = guess
    if phase != TWO_PHASE:
        _fix_vapor_fraction(sb, 1.0 if phase == VAPOUR else 0.0)
        return
    for p in sb.phase_list:
        sb.phase_frac[p].setub(1.0)
    splitter = _splitter_of(sb)
    if splitter is not None:
        # a splitter equates the temperatures, which are Tsat(P) already: what the
        # outlets share with the inlet is the quality
        sb.dwsim_same_quality = pyo.Constraint(expr=sb.phase_frac["Vap"] == splitter.phase_frac["Vap"])
    elif not sb.config.defined_state:
        # an inlet gets T and the vapour fraction from upstream instead
        sb.dwsim_saturation = pyo.Constraint(expr=_tsat_residual(sb) == 0.0)


def _splitter_of(sb):
    """The mixed state of the Separator whose outlet ``sb`` is, else None."""
    unit = sb.parent_component().parent_block()
    if not hasattr(unit, "split_fraction") or not hasattr(unit, "mixed_state"):
        return None
    mixed = unit.mixed_state[sb.index()]
    return None if mixed is sb else mixed


def _fix_vapor_fraction(sb, vapor_fraction: float):
    sb.phase_frac["Vap"].fix(vapor_fraction)
    if not 0.0 < vapor_fraction < 1.0:
        # one phase flow is exactly zero: at a bound an interior-point solver would push it off
        for p in sb.phase_list:
            sb.flow_mol_phase[p].setlb(None)
            sb.phase_frac[p].setlb(None)


def fix_vapor_fraction(states, vapor_fraction: float):
    """Specify the vapour fraction of a two-phase (saturated) state of a unit."""
    for sb in states.values():
        if getattr(sb, "dwsim_regime", None) != TWO_PHASE:
            raise ValueError(f"{sb.name} is not a two-phase pure-fluid state")
        _fix_vapor_fraction(sb, float(vapor_fraction))


def fix_feed(port, *, flow_mol, temperature, pressure, mole_frac, vapor_fraction=None):
    """Fix a pure-fluid feed. A two-phase feed gets T = Tsat(P) and its vapour fraction."""
    from . import runtime as rt
    rt.fix_feed(port, flow_mol=flow_mol, temperature=temperature, pressure=pressure, mole_frac=mole_frac)
    sb = rt.state_block(port, port.parent_block().flowsheet().time.first())
    if sb.dwsim_regime != TWO_PHASE:
        return
    if vapor_fraction is None:
        raise ValueError(f"{port.name}: a two-phase feed needs a vapor_fraction")
    sb.temperature.unfix()
    sb.parent_component().parent_block().add_component(
        "dwsim_feed_saturation_" + port.local_name, pyo.Constraint(expr=_tsat_residual(sb) == 0.0))
    _fix_vapor_fraction(sb, float(vapor_fraction))


def link_phase_split(arc):
    """Hand the vapour fraction of a pure stream over to the next unit, if that takes it as two-phase."""
    from . import runtime as rt
    fs = arc.parent_block()
    t = fs.time.first()
    src, dst = rt.state_block(arc.source, t), rt.state_block(arc.destination, t)
    if is_pure_state(dst) and dst.dwsim_regime != TWO_PHASE:
        return                          # T and P define a stream in one phase
    if not is_pure_state(dst):
        _receive_phase_split(dst, src.dwsim_guess)
    fs.add_component(arc.local_name + "_phase_split",
                     pyo.Constraint(expr=dst.phase_frac["Vap"] == src.phase_frac["Vap"]))


def _receive_phase_split(sb, guess: PureState):
    """Let an inlet state of a unit with several compounds take its phase split from upstream.

    The unit has a vapour-liquid package, but the stream entering here is a boiling pure
    fluid: bubble and dew point coincide and a flash finds no split. The equilibrium
    equations of this one state are taken out; both phases have the composition of the
    stream, and T, P and the vapour fraction are those of the unit upstream.
    """
    for con in list(sb.component_objects(pyo.Constraint, descend_into=False)):
        if con.local_name not in ("total_flow_balance", "phase_fraction_constraint"):
            sb.del_component(con)
    if sb.component("_teq") is not None:
        sb.del_component("_teq")        # the mark of a state in vapour-liquid equilibrium
    sb.dwsim_same_composition = pyo.Constraint(
        sb.phase_component_set, rule=lambda b, p, j: b.mole_frac_phase_comp[p, j] == b.mole_frac_comp[j])
    sb.dwsim_guess = guess


def full_ports(unit, components: List[str], ports: List[str]):
    """Give ports of a one-compound unit the mole fractions of all compounds.

    The property package of the unit knows a single compound. In a flowsheet with
    more, its neighbours expect a mole fraction for each; the ports are replaced by
    ones that have them, so that ordinary Arcs connect the units.
    """
    from . import runtime as rt
    time = unit.flowsheet().time
    for name in ports:
        old = unit.component(name)
        blocks = _port_state(unit, name)
        own = _compound(blocks[time.first()])
        x = rt.clean_composition({own: 1.0}, components)
        members = {k: v for k, v in old.vars.items() if k != "mole_frac_comp"}
        doc = old.doc
        unit.del_component(old)
        port = Port(noruleinit=True, doc=doc)
        unit.add_component(name, port)
        for k, v in members.items():
            port.add(v, k)
        if "inlet" in name:
            # received from the neighbour; the model takes the stream as pure
            xs = pyo.Var(time, components, bounds=(1e-20, 1.001), initialize=lambda _, t, j: x[j])
            for t in time:
                blocks[t].mole_frac_comp[own].fix(1.0)
        else:
            xs = pyo.Expression(time, components, rule=lambda _, t, j: x[j])
        unit.add_component(name + "_mole_frac_comp", xs)
        port.add(xs, "mole_frac_comp")
        if "inlet" in name:
            for t in time:
                blocks[t].dwsim_received = xs[t, own]       # see invalid_states()


def _port_state(unit, name: str):
    """The (time-indexed) state block behind a port."""
    if name in ("vap_outlet", "liq_outlet"):
        return unit.control_volume.properties_out
    for v in unit.component(name).vars["temperature"].values():
        return v.parent_block().parent_component()
    raise KeyError(name)


# ---------------------------------------------------------------------------
# initialisation
# ---------------------------------------------------------------------------
def _seed(sb):
    """Write the regime's own consistent state into the free variables of a state block."""
    from . import steam
    if steam.is_steam_state(sb):
        steam.seed(sb)
        return
    g = sb.dwsim_guess
    if g is None:
        return

    def put(var, value):
        if not var.fixed and value is not None and math.isfinite(value):
            var.set_value(value, skip_validation=True)
    vf = pyo.value(sb.phase_frac["Vap"]) if sb.phase_frac["Vap"].fixed else g.vapor_fraction
    put(sb.flow_mol, g.flow_mol)
    put(sb.temperature, g.temperature)
    put(sb.pressure, g.pressure)
    F = pyo.value(sb.flow_mol)
    if len(sb.component_list) == 1:
        put(sb.mole_frac_comp[_compound(sb)], 1.0)
    for p, frac in (("Vap", vf), ("Liq", 1.0 - vf)):
        put(sb.phase_frac[p], frac)
        put(sb.flow_mol_phase[p], frac * F)
        for j in sb.component_list:
            put(sb.mole_frac_phase_comp[p, j], pyo.value(sb.mole_frac_comp[j]))


def _seed_heat_exchanger(unit, t):
    """Heat flows, temperature differences and U*A from the states already seeded."""
    for name in ("hot_side", "cold_side"):
        side = getattr(unit, name)
        ins, out = side.properties_in[t], side.properties_out[t]
        if hasattr(ins, "dwsim_guess") and not side.heat[t].fixed:
            q = pyo.value(sum(out.get_enthalpy_flow_terms(p) for p in out.phase_list)
                          - sum(ins.get_enthalpy_flow_terms(p) for p in ins.phase_list))
            side.heat[t].set_value(q)
            other = getattr(unit, "cold_side" if name == "hot_side" else "hot_side")
            if not other.heat[t].fixed:
                other.heat[t].set_value(-q)
    from pyomo.util.calc_var_value import calculate_variable_from_constraint
    for var, con in (("delta_temperature_in", "delta_temperature_in_equation"),
                     ("delta_temperature_out", "delta_temperature_out_equation")):
        v, c = getattr(unit, var, None), getattr(unit, con, None)
        if v is not None and c is not None and not v[t].fixed:
            calculate_variable_from_constraint(v[t], c[t])
    u, a = unit.overall_heat_transfer_coefficient[t], unit.area
    try:
        ua = abs(pyo.value(unit.cold_side.heat[t]) / pyo.value(unit.delta_temperature[t]))
        if not u.fixed:
            u.set_value(ua / pyo.value(a))
        elif not a.fixed:
            a.set_value(ua / pyo.value(u))
    except (ZeroDivisionError, ValueError, TypeError):
        pass


def _seed_mixer_pressure(unit, t):
    """The running minimum of the inlet pressures of a Mixer, which IDAES leaves without a value."""
    lowest = getattr(unit, "minimum_pressure", None)
    if lowest is None:
        return
    pressures = []
    for i, name in enumerate(unit.config.inlet_list, 1):
        pressures.append(pyo.value(getattr(unit, name + "_state")[t].pressure))
        lowest[t, i].set_value(min(pressures))


def initialize_unit(unit, outlvl=logging.WARNING) -> bool:
    """Solve a unit with pure-fluid states on its own, from the regimes and DWSIM values.

    The routines of IDAES start every state from the inlet temperature and split the
    phases by a flash, which is what a boiling pure fluid does not allow.
    """
    from . import runtime as rt
    t = unit.flowsheet().time.first()
    states = _own_states(unit)
    held = []
    for sb in states:
        _seed(sb)
        if "Vap" not in sb.phase_list:
            continue                    # steam: flow, pressure and enthalpy define the state
        quality = sb.phase_frac["Vap"]
        if sb.config.defined_state and not quality.fixed and _splitter_of(sb) is None:
            quality.fix()              # comes from the unit upstream in the full model
            held.append(quality)
    feeds = [c for c in unit.component_objects(pyo.Constraint, descend_into=True)
             if c.local_name.startswith("dwsim_feed_saturation_") and c.active]
    for c in feeds:                    # all inlet temperatures are held while the unit is solved
        c.deactivate()
    try:
        if hasattr(unit, "hold_products"):
            # a column with a boiling pure feed: it starts from its own stage profile
            unit.initialize(outlvl=outlvl)
            return True
        _init_other_states(unit, states, outlvl)
        if hasattr(unit, "hot_side"):
            _seed_heat_exchanger(unit, t)
        else:
            _seed_mixer_pressure(unit, t)
            rt._seed_isentropic_state(unit, t)
            for sb in states:           # that copied the outlet into the isentropic state
                _seed(sb)
            rt._seed_energy_terms(unit, t)
        return _solve_square(unit)
    except InitializationError as err:
        _log.debug("%s not initialised: %s", unit.name, str(err)[:200])
        return False
    finally:
        for c in feeds:
            c.activate()
        for v in held:
            v.unfix()


def _init_other_states(unit, own, outlvl) -> None:
    """Initialise the states of mixtures in the unit: the other side of a heat exchanger, or
    the outlet and other inlets of a mixer that a boiling pure stream enters.

    Not the states in ``own``: the routine of IDAES flashes a state at its T and P.
    """
    from . import runtime as rt
    own = ComponentSet(sb.parent_component() for sb in own)
    for block in ComponentSet(sb.parent_component() for sb in _all_states(unit)) - own:
        snapshot = rt._snapshot(block)
        try:
            # released here: IDAES would do it without the output level and log a line for each
            block.release_state(block.initialize(outlvl=outlvl, hold_state=True), outlvl=outlvl)
        except Exception as err:
            rt._restore(snapshot)
            _log.debug("state block %s not initialised: %s", block.name, str(err)[:120])


def _solve_square(unit) -> bool:
    from . import runtime as rt
    freed = ComponentSet()
    for port in unit.component_objects(Port, descend_into=False):
        if "inlet" in port.local_name:
            for v in port.iter_vars(fixed=False):
                if v.is_variable_type():
                    v.fix()
                    freed.add(v)
    try:
        return rt.dof(unit) == 0 and rt._quiet_solve(unit)
    finally:
        for v in freed:
            v.unfix()


# ---------------------------------------------------------------------------
# after the solution
# ---------------------------------------------------------------------------
def check_regimes(m) -> List[dict]:
    """States that left the phase regime the model was written for.

    Returns one record per state with its block name, the assumed phase, T, Tsat(P) and
    the vapour fraction. The enthalpy of such a state is that of a phase that does not
    exist there: give the state its new regime in ``PURE_STATES`` and solve again.
    """
    out = []
    for sb in _own_states(m):
        if not is_pure_state(sb):
            continue
        F, T, P = (pyo.value(v) for v in (sb.flow_mol, sb.temperature, sb.pressure))
        vf = pyo.value(sb.phase_frac["Vap"])
        d = sb.params.get_component(_compound(sb)).config.parameter_data["dwsim"]
        ts = PureFluid({"model": "", "components": {"c": d}}, "c").tsat(P)
        if abs(F) < 1e-12:
            continue
        if ts is None:                  # supercritical: one fluid phase, whatever it is called
            left, ts = sb.dwsim_regime == TWO_PHASE, math.nan
        else:
            left = {LIQUID: T > ts + REGIME_T_TOL, VAPOUR: T < ts - REGIME_T_TOL,
                    TWO_PHASE: not -REGIME_VF_TOL <= vf <= 1.0 + REGIME_VF_TOL}[sb.dwsim_regime]
        if left:
            out.append({"block": sb.name, "phase": sb.dwsim_regime, "temperature": T,
                        "saturation_temperature": ts, "vapor_fraction": vf})
    return out


def invalid_states(m) -> List[str]:
    """Why a converged solution is not valid: one message per state, normally none.

    Besides the states of :func:`check_regimes` these are streams that no longer are
    pure where they enter a unit whose property package knows a single compound.
    """
    out = [f"{r['block']} was built for a {r['phase']} pure fluid but is at {r['temperature']:.2f} K with a "
           f"saturation temperature of {r['saturation_temperature']:.2f} K and a vapour fraction of "
           f"{r['vapor_fraction']:.4g}" for r in check_regimes(m)]
    for sb in _own_states(m):
        x = getattr(sb, "dwsim_received", None)
        if x is not None and pyo.value(x) < 1.0 - PURITY_TOL:
            out.append(f"{sb.name} was built for a pure fluid but receives a mole fraction of only "
                       f"{pyo.value(x):.6g} of its compound")
    return out


def warn_left_regimes(m) -> None:
    for message in invalid_states(m):
        _log.warning("%s: this solution is not valid", message)


# ---------------------------------------------------------------------------
# conversion (called by codegen)
# ---------------------------------------------------------------------------
class PurePlan:
    """What the conversion has collected about the pure fluids of a flowsheet."""

    def __init__(self):
        self.packages: Dict[str, Tuple[str, str]] = {}       # attribute -> (package key, compound key)
        self.used: set = set()                               # attributes of the packages in use
        self.states: Dict[str, PureState] = {}               # state block path -> state
        self.ports: Dict[str, List[str]] = {}                # IDAES unit -> its ports on such a package
        self.classes: Dict[str, str] = {}                    # IDAES unit -> class name
        self.units: List[str] = []                           # DWSIM tags
        self.links: List[str] = []                           # arcs that hand over a phase split
        self.qualities: Dict[str, float] = {}                # state path -> vapour fraction to fix
        self.thermo: Dict[str, dict] = {}                    # package key or "default" -> thermo spec
        from .steam import SteamPlan
        self.steam = SteamPlan()                             # units on DWSIM's steam tables

    def __bool__(self):
        return bool(self.states)

    def has_port(self, path: str) -> bool:
        unit, _, port = path.rpartition(".")
        return port in self.ports.get(unit, ())

    def state_of_port(self, port_path: str) -> Optional[str]:
        """The state block behind a port (paths below ``m.fs``), if it is a pure-fluid one."""
        if not self.has_port(port_path):
            return None
        unit, _, port = port_path.rpartition(".")
        return state_path(self.classes[unit], unit, port)


def _flowing(ctx, streams) -> List:
    return [s for s in streams if s is not None and ctx.label(s)]


def single_compound(ctx, streams) -> Optional[str]:
    """Name of the only compound in the streams that flow, else None."""
    names = set()
    for s in _flowing(ctx, streams):
        name = max(s.z, key=s.z.get, default=None)
        if name is None or _trace(s, name) > PURE_TRACE:
            return None
        names.add(name)
    return names.pop() if len(names) == 1 else None


def _trace(s, name: str) -> float:
    """Mole fraction of everything but ``name`` in a stream."""
    return sum(x for n, x in s.z.items() if n != name)


def changes_phase(ctx, streams, model: str = "") -> bool:
    """True if a pure fluid boils, condenses or arrives as a two-phase stream."""
    name = single_compound(ctx, streams)
    if name is None:
        return False
    ss = _flowing(ctx, streams)
    labels = {ctx.label(s) for s in ss}
    if "2" in labels:
        return True
    if not {"V", "L"} <= labels:
        return False
    # above the critical pressure a cubic equation of state has one fluid root and the
    # labels mean nothing; the other models give a "liquid" its heat of vaporisation
    dense = all(s.pressure > ctx.fs.compounds[name].pc for s in ss)
    return not (dense and model in CUBIC_MODELS)


def package_for(ctx, streams, pkg_key: str, saturated: bool, pure: bool) -> Optional[str]:
    """Attribute of the pure-fluid package for these streams, or None if they need none.

    ``saturated``: the unit specifies or computes a phase split, so even streams that
    DWSIM found in a single phase need a state with a defined split. ``pure``: the unit
    can work with a package of one compound; steam tables are used either way, and
    :func:`steam.adapt_unit` refuses the units that cannot.
    """
    from . import steam
    model = ctx.pure.thermo.get(pkg_key or "default", {}).get("model", "")
    if model == steam.MODEL:
        return steam.package_for(ctx, streams)
    name = single_compound(ctx, streams)
    if not pure or name is None or not (saturated or changes_phase(ctx, streams, model)):
        return None
    key = ctx.key_of[name]
    attr = f"m.fs.props_{pkg_key}_pure_{key}" if pkg_key else f"m.fs.props_pure_{key}"
    ctx.pure.packages[attr] = (pkg_key, key)
    return attr


def isentropic_point_is_wet(ctx, u) -> bool:
    """True for a machine with dry pure streams whose isentropic outlet state is two-phase.

    DWSIM flashes that state at the inlet entropy; a vapour-only package would take
    the enthalpy of a subcooled vapour instead.
    """
    if u.kind not in ("Compressor", "Expander"):
        return False
    a, b = ctx.in_stream(u), ctx.out_stream(u)
    name = single_compound(ctx, [a, b])
    if name is None or not ctx.label(a) == ctx.label(b) == "V":
        return False
    package_id = u.package_id or next((s.package_id for s in (a, b) if s.package_id in ctx.pkg_key_of), "")
    spec = ctx.pure.thermo.get(ctx.pkg_key_for(package_id) or "default")
    if spec is None or spec["model"] == "IAPWS95":      # enthalpy is a state variable there
        return False
    fluid = PureFluid(spec, ctx.key_of[name])
    return fluid.state(b.pressure, fluid.entropy(a.temperature, a.pressure, "Vap"), "entropy")[0] == TWO_PHASE


_BUILD = re.compile(r"m\.fs\.(\w+) = (\w+)\(")
_SIDE = re.compile(r'(hot|cold)_side=\{"property_package": (m\.fs\.\w+)')
_PACKAGE = re.compile(r"property_package=(m\.fs\.\w+)")


def unit_blocks(plan) -> Dict[str, Tuple[str, Dict[str, str]]]:
    """IDAES units a plan builds -> (class, {heat exchanger side or "": property package})."""
    blocks = {}
    for line in plan.build:
        m = _BUILD.match(line)
        if m:
            sides = dict(_SIDE.findall(line))
            blocks[m[1]] = (m[2], sides or {"": "".join(_PACKAGE.findall(line)[:1])})
    return blocks


def state_path(cls: str, unit: str, port: str) -> Optional[str]:
    """State block behind a port of an IDAES unit (None for the phase outlets of a Flash)."""
    if port in ("vap_outlet", "liq_outlet"):
        return None
    if cls == "Mixer":
        return f"{unit}.mixed_state" if port == "outlet" else f"{unit}.{port}_state"
    if cls == "Separator":
        return f"{unit}.mixed_state" if port == "inlet" else f"{unit}.{port}_state"
    if cls == "HeatExchanger":
        side, end = port.rsplit("_", 1)
        return f"{unit}.{side}.properties_{'in' if end == 'inlet' else 'out'}"
    return f"{unit}.control_volume.properties_{'in' if port == 'inlet' else 'out'}"


def adapt_unit(ctx, u, plan, thermo_packages: Dict[str, dict]) -> None:
    """Work out the regimes of a converted unit, and exchange specifications that do
    not define a boiling pure fluid (a temperature) for the DWSIM vapour fraction."""
    from . import steam
    steam.adapt_unit(ctx, u, plan)
    pure = ctx.pure
    if not any(attr in line for attr in pure.packages for line in plan.build):
        return
    fluids = {attr: PureFluid(thermo_packages[key or "default"], comp)
              for attr, (key, comp) in pure.packages.items()}
    blocks = unit_blocks(plan)

    def fluid_at(name, port="") -> Optional[PureFluid]:
        cls, packages = blocks[name]
        return fluids.get(packages.get(port.split("_")[0] if cls == "HeatExchanger" else "", ""))

    # collected here and handed to ``pure`` at the end: a unit that fails is cut out
    states: Dict[str, PureState] = {}
    own_ports: Dict[str, List[str]] = {}
    for ports, ids in ((plan.in_ports, u.inlets), (plan.out_ports, u.outlets)):
        for idx, port_path in ports.items():
            name, port = port_path.split(".")
            fluid = fluid_at(name, port)
            if fluid is None:
                continue
            own_ports.setdefault(name, []).append(port)
            path = state_path(blocks[name][0], name, port)
            if path is not None and idx in ids:
                states[path] = _stream_state(ctx, u, ctx.stream(ids[idx]), fluid)

    for name, (cls, _) in blocks.items():
        fluid = fluid_at(name)
        if fluid is None:
            continue
        cv = f"{name}.control_volume"
        if cls == "Flash":
            states[f"{cv}.properties_out"] = _flash_state(ctx, u, fluid)
        elif cls == "Mixer" and f"{name}.mixed_state" not in states:
            # in front of a vessel or tank; DWSIM does not save this state
            mixed = _mixture_state([s for k, s in states.items() if k.startswith(f"{name}.inlet_")], fluid,
                                   "\n".join(plan.specs))
            states[f"{name}.mixed_state"] = states[f"{plan.key}.control_volume.properties_in"] = mixed
        elif cls == "PressureChanger" and any("ThermodynamicAssumption.isentropic" in b for b in plan.build):
            a, b = states[f"{cv}.properties_in"], states[f"{cv}.properties_out"]
            phase, T, vf = fluid.state(b.pressure, _molar(a, fluid, "entropy"), "entropy")
            states[f"{name}.properties_isentropic"] = PureState(phase, T, b.pressure, a.flow_mol, vf)
    for _, a, b in plan.internal_arcs:
        for path in (a, b):
            name, port = path.split(".")
            if fluid_at(name, port) is not None and port not in own_ports.setdefault(name, []):
                own_ports[name].append(port)
    plan.specs = [_adapt_spec(ctx, u, line, plan.key, states) for line in plan.specs]
    ss = _flowing(ctx, [ctx.stream(i) for i in list(u.inlets.values()) + list(u.outlets.values())])
    traces = [t for t in (_trace(s, max(s.z, key=s.z.get)) for s in ss) if 1e-12 < t <= PURE_TRACE]
    if traces:
        ctx.note(f"'{u.tag}': up to {max(traces):.1g} mol/mol of other compounds in its streams is below the smallest "
                 f"mole fraction of the converted model ({PURE_TRACE:g}); the fluid is treated as pure")
    pure.classes.update({name: cls for name, (cls, _) in blocks.items()})
    pure.units.append(u.tag)
    pure.used |= {attr for attr in pure.packages for line in plan.build if re.search(attr + r"\b", line)}
    pure.ports.update(own_ports)
    pure.states.update(states)


def _stream_state(ctx, u, s, fluid: PureFluid) -> PureState:
    label = ctx.label(s)
    ts = fluid.tsat(s.pressure)
    if label == "2":
        if ts is None:
            from .codegen import ConversionError
            raise ConversionError([f"{u.kind} '{u.tag}': DWSIM found two phases in the pure stream '{s.tag}', but "
                                   "its compound has no saturation temperature at that pressure"])
        if abs(s.temperature - ts) > TSAT_NOTE_K:
            ctx.note(f"the pure stream '{s.tag}' is saved as two-phase at {s.temperature:.2f} K, but its saturation "
                     f"temperature is {ts:.2f} K; the converted model uses the latter")
        return PureState(TWO_PHASE, ts, s.pressure, s.flow_mol, s.vapor_fraction)
    if not label:                       # nothing flows: any regime does, take the stable one
        label = "V" if ts is None or s.temperature > ts else "L"
    return PureState(REGIME_OF[label], s.temperature, s.pressure, s.flow_mol, 1.0 if label == "V" else 0.0)


def _flash_state(ctx, u, fluid: PureFluid) -> PureState:
    """The mixture inside a vessel, from the two streams that leave it."""
    from .codegen import PHASE_TOL
    vap, liq = ctx.out_stream(u, 0), ctx.out_stream(u, 1)
    fv, fl = (max(s.flow_mol, 0.0) if s is not None else 0.0 for s in (vap, liq))
    if vap is None or liq is None:
        # an outlet that is not connected in DWSIM: the rest of the feed leaves there
        total = sum(ctx.stream(i).flow_mol for i in u.inlets.values())
        fv, fl = (max(total - fl, 0.0), fl) if vap is None else (fv, max(total - fv, 0.0))
    ref = vap if vap is not None and (vap.flow_mol > 0.0 or liq is None) else liq
    vf = fv / (fv + fl) if fv + fl > 0.0 else 1.0
    if PHASE_TOL < vf < 1.0 - PHASE_TOL:
        ts = fluid.tsat(ref.pressure)
        return PureState(TWO_PHASE, ts if ts is not None else ref.temperature, ref.pressure, fv + fl, vf)
    return PureState(VAPOUR if vf > 0.5 else LIQUID, ref.temperature, ref.pressure, fv + fl, float(vf > 0.5))


def _molar(s: PureState, fluid: PureFluid, prop: str) -> float:
    """Enthalpy or entropy of a state, J/mol(/K)."""
    f, vf = getattr(fluid, prop), s.vapor_fraction
    return ((vf * f(s.temperature, s.pressure, "Vap") if vf > 0.0 else 0.0)
            + ((1.0 - vf) * f(s.temperature, s.pressure, "Liq") if vf < 1.0 else 0.0))


def _mixture_state(states: List[PureState], fluid: PureFluid, specs: str) -> PureState:
    """Adiabatic mixture at the outlet pressure of a Mixer."""
    ps = [s.pressure for s in states]
    P = max(ps) if "'maximum'" in specs else sum(ps) / len(ps) if "'average'" in specs else min(ps)
    F = sum(s.flow_mol for s in states)
    if not F > 0.0:
        return states[0]._replace(pressure=P)
    phase, T, vf = fluid.state(P, sum(s.flow_mol * _molar(s, fluid, "enthalpy") for s in states) / F)
    return PureState(phase, T, P, F, vf)


# specifications of an outlet temperature, with the outlet they belong to
TEMPERATURE_SPECS = [
    (re.compile(r"u\.(hot|cold)_side_outlet\.temperature\.fix\("), "{0}_side"),
    (re.compile(r"u\.outlet\.temperature\.fix\("), "control_volume"),
    (re.compile(r"u\.control_volume\.properties_out\[0\]\.temperature\.fix\("), "control_volume"),
    (re.compile(r"rt\.fix_temperature_change\(u,"), "control_volume"),
    (re.compile(r"rt\.fix_flash_at_inlet_temperature\(u,"), "control_volume"),
]
QUALITY_SPEC = re.compile(r"rt\.fix_outlet_vapor_fraction\(u, ([^)]+)\)")


def _adapt_spec(ctx, u, line: str, key: str, states: Dict[str, PureState]) -> str:
    m = QUALITY_SPEC.match(line)
    if m:
        # a saturated outlet: T = Tsat(P) and the specified vapour fraction, 0 and 1 included
        path, vf = f"{key}.control_volume.properties_out", float(m[1])
        states[path] = states[path]._replace(phase=TWO_PHASE, vapor_fraction=vf)
        return f"pf.fix_vapor_fraction(u.control_volume.properties_out, {vf!r})"
    for pattern, where in TEMPERATURE_SPECS:
        m = pattern.match(line)
        if not m:
            continue
        where = where.format(*m.groups())
        s = states.get(f"{key}.{where}.properties_out")
        if s is None or s.phase != TWO_PHASE:
            break
        ctx.note(f"'{u.tag}' specifies the temperature of a boiling pure fluid, which does not define its "
                 f"phase split; the vapour fraction of the DWSIM result ({s.vapor_fraction:.6g}) is fixed instead")
        return f"pf.fix_vapor_fraction(u.{where}.properties_out, {num(s.vapor_fraction)})  # DWSIM result"
    return line


def num(x: float) -> str:
    return repr(float(f"{float(x):.12g}"))


def connect(ctx, plans, arcs, feeds) -> None:
    """Find the connections that hand over a phase split, and write the note on validity."""
    from . import steam
    steam.connect(ctx, arcs)
    pure = ctx.pure
    if not pure:
        return
    supplied = {pure.state_of_port(port) for port, _ in feeds}
    for name, src, dst in [a[:3] for a in arcs] + [a for p in plans for a in p.internal_arcs]:
        path = pure.state_of_port(dst)
        a, b = pure.states.get(pure.state_of_port(src)), pure.states.get(path)
        if a is None:
            continue
        boiling = a.phase == TWO_PHASE and a.vapor_fraction not in (0.0, 1.0)
        if b is not None:
            # also for a stream in one phase, where it does nothing: PURE_STATES may be edited
            pure.links.append(name)
            supplied.add(path)
            if boiling and b.phase != TWO_PHASE:
                # behind a Recycle block that was saved with different phases on its two sides
                pure.states[path] = b._replace(phase=TWO_PHASE)
        elif boiling and not pure.has_port(dst):
            pure.links.append(name)     # a unit that holds other compounds as well
    for _, _, dst in [a[:3] for a in arcs]:
        path = pure.state_of_port(dst)
        s = pure.states.get(path)
        if s is not None and s.phase == TWO_PHASE and path not in supplied:
            pure.qualities[path] = s.vapor_fraction
            ctx.note(f"the vapour fraction of the pure stream entering {path.split('.')[0]} is fixed at the DWSIM "
                     f"value ({s.vapor_fraction:.6g}); the unit upstream does not provide it")
    names = {c.key: n for n, c in ctx.fs.compounds.items()}
    fluids = ", ".join(sorted({names[pure.packages[a][1]] for a in pure.used}))
    ctx.note(f"pure {fluids} boils, condenses or is saturated in {len(pure.units)} unit(s) "
             f"({', '.join(pure.units)}). The phase of each state there (liquid, two-phase or vapour, see "
             "PURE_STATES) is the one DWSIM found, not a result: the model is valid only while no state "
             "changes its phase. A warning after the solution names states that did")


def emit_imports(ctx) -> List[str]:
    return ([] if not ctx.pure else ["from dwsim2idaes import purefluid as pf"]) + (
        [] if not ctx.pure.steam else ["from dwsim2idaes import steam as st"])


def emit_packages(ctx, multi_pkg: bool) -> List[str]:
    """Property packages of the pure fluids, inside build_model()."""
    from . import steam
    out = steam.emit_packages(ctx)
    for attr in sorted(ctx.pure.used):
        pkg_key, comp = ctx.pure.packages[attr]
        spec = f"THERMO_PACKAGES[{pkg_key!r}]" if multi_pkg else "THERMO"
        out += ["    # one compound, two phases, no equilibrium condition: PURE_STATES closes the states",
                f"    {attr} = GenericParameterBlock(**pf.property_config({spec}, {comp!r}))"]
    return out


def emit_states(ctx) -> List[str]:
    """The table of regimes, at module level."""
    from . import steam
    head = steam.emit_states(ctx)
    if not ctx.pure:
        return head
    out = head + ["# Pure fluids that boil or condense: the phase DWSIM found in every state of the units concerned",
           "# ('liquid', 'two-phase' or 'vapour'), then T (K), P (Pa), flow (mol/s) and vapour fraction as",
           "# initial guess. The phase is an input: change it here if a state is meant to change its phase.",
           "PURE_STATES = {"]
    for path, s in ctx.pure.states.items():
        out.append(f"    {path!r}: ({s.phase!r}, {', '.join(num(v) for v in s[1:])}),")
    return out + ["}", ""]


def emit_regimes(ctx, components: List[str]) -> List[str]:
    """Regimes and ports, after the units were built and before they are connected."""
    from . import steam
    out = steam.emit_ports(ctx, components)
    if not ctx.pure:
        return out
    out += ["    # pure fluids: phase of every state", "    pf.set_regimes(m, PURE_STATES)"]
    if len(components) > 1:
        out.append(f"    components = {components!r}")
        for unit, ports in ctx.pure.ports.items():
            out.append(f"    pf.full_ports(m.fs.{unit}, components, {ports!r})")
    return out + [""]


def emit_links(ctx) -> List[str]:
    """Extra equations of two-phase connections, after the Arcs were expanded."""
    return ([f"    pf.link_phase_split(m.fs.{name})  # pure fluid, in effect if two-phase" for name in ctx.pure.links]
            + [f"    pf.fix_vapor_fraction(m.fs.{path}, {num(vf)})" for path, vf in ctx.pure.qualities.items()])


def emit_feed(ctx, port: str, s, key_of: Dict[str, str]) -> List[str]:
    """Specification of a feed that enters a pure-fluid or steam port, else nothing."""
    state = "phase={!r}, vapor_fraction={})".format
    x = {key_of[n]: float(f"{v:.12g}") for n, v in s.z.items() if n in key_of}
    head = (f"                flow_mol={num(s.flow_mol)}, temperature={num(s.temperature)}, "
            f"pressure={num(s.pressure)},")
    if ctx.pure.steam.has_port(port):
        phase = REGIME_OF[ctx.label(s) or ("V" if s.vapor_fraction > 0.5 else "L")]
        return [f"    st.fix_feed(m.fs.{port},  # {s.tag!r}", head,
                "                " + state(phase, num(s.vapor_fraction))]
    if not ctx.pure.has_port(port):
        return []
    out = [f"    pf.fix_feed(m.fs.{port},  # {s.tag!r}", head]
    if ctx.pure.states[ctx.pure.state_of_port(port)].phase != TWO_PHASE:
        return out + [f"                mole_frac={x!r})"]
    return out + [f"                mole_frac={x!r},", f"                vapor_fraction={num(s.vapor_fraction)})"]


def emit_close_loop(ctx, port: str) -> str:
    """The function that cuts a closed loop at the connection into ``port``."""
    return "st.close_loop" if ctx.pure.steam.has_port(port) else "rt.close_loop"

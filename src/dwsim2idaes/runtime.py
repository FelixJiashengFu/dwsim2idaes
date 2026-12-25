"""Helpers used by the model scripts that dwsim2idaes generates.

Nothing here knows about DWSIM files: it only works with an IDAES model and the
reference stream table (the converged DWSIM results) embedded in the script.
"""
from __future__ import annotations

import contextlib
import logging
import math
from typing import Dict, List, Optional

import pyomo.environ as pyo
from pyomo.common.collections import ComponentSet
from pyomo.core.expr.visitor import identify_variables
from pyomo.network import Arc, Port
from pyomo.util.calc_var_value import calculate_variable_from_constraint

from idaes.core.base.property_base import StateBlock
from idaes.core.solvers import get_solver
from idaes.core.util.exceptions import InitializationError
from idaes.core.util.initialization import fix_state_vars, propagate_state, solve_indexed_blocks
from idaes.core.util import model_statistics as _stats
from idaes.core.util.model_statistics import degrees_of_freedom

from . import purefluid
from .equilibrium import (
    check_equilibrium, describe_false_state, drop_excluded_root_conditions, format_equilibrium,
    seed_from_flash, stored_k_values, temperature_of_split, vle_states)
from .thermo import refresh_lee_kesler

_log = logging.getLogger("dwsim2idaes")

MIN_MOLE_FRAC = 1e-8
# Flow (mol/s) of an empty feed of a unit that can have two phases, see fix_feed()
EMPTY_FEED_FLOW = 1e-8
# name prefix of the vapour-fraction specs that fix_feed() adds for two-phase feeds
FEED_VF_PREFIX = "dwsim_feed_vapor_fraction"
# name prefix of the flash-temperature specs of fix_flash_at_inlet_temperature()
FLASH_T_PREFIX = "dwsim_flash_temperature_spec"
# A two-phase feed keeps its vapour-fraction spec only if the temperature that
# reproduces it lies within this distance of the DWSIM temperature. Over the
# DWSIM samples the shift is below 0.6 K for 38 of 44 such feeds; the outliers
# (5.7 K, 67 K, 412 K) are streams whose saved vapour fraction the IDAES
# model places in another phase region altogether.
FEED_VF_MAX_SHIFT_K = 2.0

# IPOPT's defaults push the starting point away from variable bounds and start
# with a large barrier parameter. That is right for a cold start, but here the
# starting point is the converged DWSIM solution, where phase flows sit exactly
# on their bounds (a vanished phase). These settings keep IPOPT near that point.
WARM_START = {"bound_push": 1e-8, "bound_frac": 1e-8, "mu_init": 1e-6}
# A later attempt for a whole flowsheet: a little further inside the bounds. A variable that
# starts on its bound can stop the first steps of all others, where units still disagree.
WARM_START_INSIDE = dict(WARM_START, bound_push=1e-6, bound_frac=1e-6)


# ---------------------------------------------------------------------------
# small utilities
# ---------------------------------------------------------------------------
def get(m, path: str):
    """Resolve ``"u_heater.outlet"`` relative to ``m.fs``."""
    obj = m.fs
    for part in path.split("."):
        obj = getattr(obj, part)
    return obj


def _t0(m):
    return m.fs.time.first()


def _member(port, name: str, t, idx=None):
    comp = getattr(port, name)
    return comp[t] if idx is None else comp[t, idx]


def _is_phase_outlet(port) -> bool:
    return port.local_name in ("vap_outlet", "liq_outlet")


def state_block(port, t):
    """State block behind a port, or None (e.g. the phase outlets of a Flash)."""
    if _is_phase_outlet(port):
        return None
    try:
        v = port.temperature[t]
        blk = v.parent_block()
        return blk if hasattr(blk, "phase_frac") else None
    except Exception:  # port members are expressions
        return None


def clean_composition(x: Dict[str, float], components) -> Dict[str, float]:
    """Floor zero mole fractions (log-form equilibrium needs x > 0) and renormalise."""
    xs = {j: max(float(x.get(j, 0.0)), MIN_MOLE_FRAC) for j in components}
    tot = sum(xs.values())
    return {j: v / tot for j, v in xs.items()}


# ---------------------------------------------------------------------------
# specifications
# ---------------------------------------------------------------------------
def fix_feed(port, *, flow_mol, temperature, pressure, mole_frac, vapor_fraction=None):
    """Fix a feed stream (F, T, P, x) at a unit inlet port.

    With ``vapor_fraction`` (a two-phase feed) the vapour fraction is fixed
    instead of the temperature: close to a bubble or dew point, a small
    difference between the DWSIM and IDAES property models would otherwise
    move a lot of material from one phase to the other at the given T.

    An empty feed gets a flow of ``EMPTY_FEED_FLOW`` if two phases are possible: at
    zero the phase fractions drop out of the equations, which IPOPT then refuses
    ("too few degrees of freedom").
    """
    blk = port.parent_block()
    t = blk.flowsheet().time.first()
    comps = [i[1] for i in port.mole_frac_comp.keys() if i[0] == t]
    xs = clean_composition(mole_frac, comps)
    if flow_mol == 0.0:
        phases = getattr(state_block(port, t), "phase_list", ())
        if "Vap" in phases and "Liq" in phases:
            flow_mol = EMPTY_FEED_FLOW
    port.flow_mol[t].fix(flow_mol)
    port.temperature[t].fix(temperature)
    port.pressure[t].fix(pressure)
    for j, v in xs.items():
        port.mole_frac_comp[t, j].fix(v)
    if vapor_fraction is not None:
        sb = state_block(port, t)
        if sb is None or "Vap" not in sb.phase_list or "Liq" not in sb.phase_list:
            return
        port.temperature[t].unfix()
        # The constraint lives on the flowsheet, not on the state block: IDAES'
        # state-block initialisation re-activates every constraint of the block,
        # which would undo the relaxation in _feed_vf_relaxed().
        fs = blk.flowsheet()
        name = FEED_VF_PREFIX
        while hasattr(fs, name):
            name += "_"
        # The smoothed phase split of both IDAES VLE formulations increases
        # monotonically with T, so this one equation fixes T. No bubble/dew window
        # bounds are added: with smoothing, a vapour fraction just above 0 needs T
        # slightly *below* the sharp bubble point, which such bounds would forbid.
        fs.add_component(name, pyo.Constraint(expr=sb.phase_frac["Vap"] == float(vapor_fraction)))
        # the DWSIM temperature, for solve()'s fallback to a temperature spec
        fs.add_component(name + "_tref", pyo.Param(initialize=float(temperature), mutable=True))


def close_loop(arc, *, flow_mol, mole_frac, pressure=None):
    """Fix amount and composition where a closed loop is cut open.

    The flow and mole-fraction equalities of ``arc`` are deactivated and the
    destination port gets the given values; temperature and pressure stay
    connected, so the loop is still closed energetically. ``pressure`` is for a
    loop in which no unit sets a pressure: its level is then given here as well.
    """
    blk = arc.expanded_block
    if pressure is not None:
        blk.pressure_equality.deactivate()
        for v in arc.destination.pressure.values():
            v.fix(pressure)
    for name in ("flow_mol_equality", "mole_frac_comp_equality"):
        c = getattr(blk, name, None)
        if c is None:
            raise ValueError(f"{arc.name}: no {name}; is the arc expanded?")
        c.deactivate()
    port = arc.destination
    t = arc.flowsheet().time.first() if hasattr(arc, "flowsheet") else 0.0
    for t in port.flow_mol.index_set() if hasattr(port.flow_mol, "index_set") else [t]:
        port.flow_mol[t].fix(flow_mol)
        comps = [j for (tt, j) in port.mole_frac_comp.keys() if tt == t]
        for j, v in clean_composition(mole_frac, comps).items():
            port.mole_frac_comp[t, j].fix(v)


def fix_outlet_vapor_fraction(unit, vapor_fraction: float):
    """Specify the molar vapour fraction at the outlet of a heater/cooler."""
    t = unit.flowsheet().time.first()
    sb = unit.control_volume.properties_out[t]
    vf = float(vapor_fraction)
    # a saturated outlet is specified through the dew/bubble temperature: the
    # smoothed VLE formulations only approach a vapour fraction of exactly 0 or 1
    if vf >= 1.0 - 1e-6:
        expr = sb.temperature == sb.temperature_dew[("Vap", "Liq")]
    elif vf <= 1e-6:
        expr = sb.temperature == sb.temperature_bubble[("Vap", "Liq")]
    else:
        expr = sb.phase_frac["Vap"] == vf
    unit.dwsim_vapor_fraction_spec = pyo.Constraint(expr=expr)


def fix_temperature_change(unit, delta_t: float):
    """Specify T_out - T_in for a heater/cooler."""
    t = unit.flowsheet().time.first()
    cv = unit.control_volume
    unit.dwsim_delta_t_spec = pyo.Constraint(
        expr=cv.properties_out[t].temperature - cv.properties_in[t].temperature
        == delta_t * pyo.units.K)


def fix_flash_at_inlet_temperature(unit, mixer=None):
    """Specify the flash temperature as the mass-averaged temperature of the inlets.

    ``mixer`` is the Mixer in front of a flash with several inlets. Its outlet is
    *not* at that temperature: a mixer averages enthalpy, not temperature.
    """
    if mixer is None:
        fix_temperature_change(unit, 0.0)
        return
    t = unit.flowsheet().time.first()
    tout = unit.control_volume.properties_out[t].temperature
    ins = [getattr(mixer, n + "_state")[t] for n in mixer.config.inlet_list]
    # The constraint couples two units, so it lives on the flowsheet; while the
    # units are initialised one by one, _flash_temperatures_fixed() stands in for it.
    fs = unit.flowsheet()
    name = FLASH_T_PREFIX
    while hasattr(fs, name):
        name += "_"
    fs.add_component(name, pyo.Constraint(
        expr=tout * sum(sb.flow_mass for sb in ins) == sum(sb.flow_mass * sb.temperature for sb in ins)))


def scale_pump_volume(unit, ratio: float):
    """Multiply the liquid volume a Pump uses for its fluid work by ``ratio``.

    IDAES takes the volume of the property package. ``ratio`` is the volume behind
    DWSIM's pump power over that volume, at the DWSIM state. It is a mutable
    parameter of the unit (``dwsim_volume_ratio``); 1 gives the package's volume back.
    """
    unit.dwsim_volume_ratio = pyo.Param(initialize=float(ratio), mutable=True)
    unit.fluid_work_calculation.deactivate()
    cv = unit.control_volume

    def rule(b, t):
        return b.work_fluid[t] == ((cv.properties_out[t].pressure - cv.properties_in[t].pressure)
                                   * cv.properties_out[t].flow_vol * b.dwsim_volume_ratio)

    unit.dwsim_fluid_work = pyo.Constraint(unit.flowsheet().time, rule=rule)


def fix_outlet_mass_flow(unit, outlet: str, flow_mass: float):
    """Specify the mass flow (kg/s) of one outlet of a splitter."""
    t = unit.flowsheet().time.first()
    sb = getattr(unit, outlet + "_state")[t]
    setattr(unit, f"dwsim_{outlet}_mass_flow_spec",
            pyo.Constraint(expr=sb.flow_mass == flow_mass * pyo.units.kg / pyo.units.s))


def fix_component_molar_flow(unit, outlet: str, comp: str, flow_mol: float):
    """Specify the molar flow (mol/s) of one component in a separator outlet."""
    t = unit.flowsheet().time.first()
    sb = getattr(unit, outlet + "_state")[t]
    setattr(unit, f"dwsim_{outlet}_{comp}_mol_flow_spec",
            pyo.Constraint(expr=sb.flow_mol * sb.mole_frac_comp[comp] == flow_mol * pyo.units.mol / pyo.units.s))


def fix_component_mass_flow(unit, outlet: str, comp: str, flow_mass: float):
    """Specify the mass flow (kg/s) of one component in a separator outlet."""
    t = unit.flowsheet().time.first()
    sb = getattr(unit, outlet + "_state")[t]
    mw = sb.params.get_component(comp).mw
    setattr(unit, f"dwsim_{outlet}_{comp}_mass_flow_spec",
            pyo.Constraint(expr=sb.flow_mol * sb.mole_frac_comp[comp] * mw == flow_mass * pyo.units.kg / pyo.units.s))


def fix_conversion(unit, rxn_key: str, base_comp: str, conversion: float, stoich_base: float = -1.0,
                   earlier: Optional[Dict[str, float]] = None):
    """Specify fractional conversion X of ``base_comp`` in a StoichiometricReactor.

    Enforces ``(-nu_base) * rate_reaction_extent[t, rxn_key] == X * F_in * x_{base, in}``.
    ``earlier`` maps the reactions that run before this one (a lower rank in the
    DWSIM reaction set) to their coefficients of ``base_comp``; X then refers to
    what those reactions leave of it.
    """
    t = unit.flowsheet().time.first()
    cv = unit.control_volume
    sb_in = cv.properties_in[t]
    nu = abs(float(stoich_base)) or 1.0
    cname = f"dwsim_conversion_{rxn_key}"
    while hasattr(unit, cname):
        cname += "_"
    available = sb_in.flow_mol * sb_in.mole_frac_comp[base_comp] + sum(
        float(coeff) * unit.rate_reaction_extent[t, k] for k, coeff in (earlier or {}).items())
    setattr(
        unit,
        cname,
        pyo.Constraint(
            expr=nu * unit.rate_reaction_extent[t, rxn_key] == float(conversion) * available
        ),
    )


def _free(var, path: str, what: str):
    if not var.fixed:
        raise ValueError(f"{what}: {path} is not fixed, so it cannot be exchanged for another specification")
    var.unfix()


def apply_adjust(m, manip_path: str, ctrl_path: str, target_value: float,
                 ref_path: Optional[str] = None, offset: float = 0.0, ref_scale: float = 1.0):
    """Translate a DWSIM Adjust block into a simultaneous EO equality constraint.

    Unfixes the manipulated variable and enforces either ``ctrl == target_value``
    or ``ctrl == ref_scale * ref + offset`` (referenced Adjust mode). Raises
    ``ValueError`` if the manipulated variable is not fixed: the constraint would
    then over-specify the model instead of replacing a specification.
    """
    t = _t0(m)
    manip = get(m, manip_path)
    if getattr(manip, "is_indexed", lambda: False)():
        manip = manip[t]
    _free(manip, manip_path, "Adjust")
    ctrl = get(m, ctrl_path)
    if getattr(ctrl, "is_indexed", lambda: False)():
        ctrl = ctrl[t]
    name = "dwsim_adjust_spec"
    idx = 1
    while hasattr(m.fs, name):
        idx += 1
        name = f"dwsim_adjust_spec_{idx}"
    if ref_path:
        ref = get(m, ref_path)
        if getattr(ref, "is_indexed", lambda: False)():
            ref = ref[t]
        setattr(m.fs, name, pyo.Constraint(expr=ctrl == float(ref_scale) * ref + float(offset)))
    else:
        setattr(m.fs, name, pyo.Constraint(expr=ctrl == float(target_value)))


def apply_spec(m, src_path: str, dst_path: str, scale: float = 1.0, offset: float = 0.0):
    """Translate a linear DWSIM Spec block: ``dst == scale * src + offset``.

    ``dst`` must be fixed; it is set free (see :func:`apply_adjust`).
    """
    t = _t0(m)
    dst = get(m, dst_path)
    if getattr(dst, "is_indexed", lambda: False)():
        dst = dst[t]
    _free(dst, dst_path, "Spec")
    src = get(m, src_path)
    if getattr(src, "is_indexed", lambda: False)():
        src = src[t]
    name = "dwsim_spec_constraint"
    idx = 1
    while hasattr(m.fs, name):
        idx += 1
        name = f"dwsim_spec_constraint_{idx}"
    setattr(m.fs, name, pyo.Constraint(expr=dst == float(scale) * src + float(offset)))


def set_mixer_pressure(unit, mode: str):
    """Outlet pressure rule for a Mixer built with ``MomentumMixingType.none``.

    ``mode`` is ``"average"`` or ``"maximum"`` (DWSIM's other option, the
    minimum, is IDAES' built-in behaviour).
    """
    t = unit.flowsheet().time.first()
    ps = [getattr(unit, n + "_state")[t].pressure for n in unit.config.inlet_list]
    out = unit.mixed_state[t].pressure
    if mode == "average":
        expr = out == sum(ps) / len(ps)
    elif mode == "maximum":
        eps = 1e-2 * pyo.units.Pa**2
        acc = ps[0]
        for p in ps[1:]:
            acc = 0.5 * (acc + p + ((acc - p) ** 2 + eps) ** 0.5)
        expr = out == acc
    else:
        raise ValueError(mode)
    unit.dwsim_pressure_rule = pyo.Constraint(expr=expr)


@contextlib.contextmanager
def fast_statistics():
    """Speed up IDAES' degrees-of-freedom counting.

    IDAES walks every constraint separately and re-expands shared named
    expressions each time. For cubic equations of state with many compounds
    that costs tens of seconds per call, and unit initialisation calls it
    repeatedly. Sharing one named-expression cache across the walk returns the
    same set of variables orders of magnitude faster.
    """
    original = _stats.variables_in_activated_equalities_set

    def variables_in_activated_equalities_set(block):
        cache: dict = {}
        var_set = ComponentSet()
        for c in _stats.activated_equalities_generator(block):
            var_set.update(identify_variables(c.body, named_expression_cache=cache))
        greybox = getattr(_stats, "greybox_variables", None)
        if greybox is not None:
            var_set.update(greybox(block))
        return var_set

    _stats.variables_in_activated_equalities_set = variables_in_activated_equalities_set
    try:
        yield
    finally:
        _stats.variables_in_activated_equalities_set = original


def dof(m) -> int:
    with fast_statistics():
        return degrees_of_freedom(m)


def check_dof(m):
    n = dof(m)
    if n != 0:
        raise RuntimeError(
            f"the converted model has {n} degrees of freedom (expected 0); "
            "the DWSIM specifications were not mapped one-to-one")
    return n


# ---------------------------------------------------------------------------
# initialisation from the DWSIM solution
# ---------------------------------------------------------------------------
def _set_port_guess(port, t, ref: dict):
    """Write the DWSIM stream state into the (free) variables behind a port."""
    def put(member, value, idx=None):
        try:
            v = _member(port, member, t, idx)
        except (AttributeError, KeyError):
            return
        if getattr(v, "is_variable_type", lambda: False)():
            if not v.fixed and value is not None and math.isfinite(value):
                v.set_value(value)

    put("flow_mol", max(ref["flow_mol"], 0.0))
    put("temperature", ref["temperature"])
    put("pressure", ref["pressure"])
    try:
        comps = [i[1] for i in port.mole_frac_comp.keys() if i[0] == t]
    except AttributeError:
        return
    xs = clean_composition(ref["x"], comps)
    for j, v in xs.items():
        put("mole_frac_comp", v, j)


def _set_state_guess(sb, ref: dict):
    """Also seed phase split and phase compositions when DWSIM reports them."""
    try:
        vf = ref.get("vapor_fraction")
        if vf is None or not math.isfinite(vf):
            return
        vf = min(max(vf, 0.0), 1.0)
        F = max(ref["flow_mol"], 0.0)
        if hasattr(sb, "flow_mol_phase"):
            for p, frac in (("Vap", vf), ("Liq", 1.0 - vf)):
                if p in sb.phase_list and not sb.flow_mol_phase[p].fixed:
                    sb.flow_mol_phase[p].set_value(max(F * frac, 1e-10 * max(F, 1.0)))
        for p, key in (("Vap", "y"), ("Liq", "xl")):
            comp = ref.get(key) or ref["x"]
            if p in sb.phase_list and hasattr(sb, "mole_frac_phase_comp"):
                xs = clean_composition(comp, [j for (pp, j) in sb.mole_frac_phase_comp if pp == p])
                for j, v in xs.items():
                    if not sb.mole_frac_phase_comp[p, j].fixed:
                        sb.mole_frac_phase_comp[p, j].set_value(v)
    except Exception as err:  # guesses are best effort
        _log.debug("could not seed phase guess: %s", err)


def set_initial_guess(m, streams: Dict[str, dict]):
    """Load the DWSIM solution into every stream port as an initial guess.

    Entries with a ``"block"`` key address a state block directly (used for
    states inside a unit, e.g. the two-phase mixture in a flash drum).
    """
    t = _t0(m)
    for tag, ref in streams.items():
        if "block" in ref:
            sb = get(m, ref["block"])[t]
            for name, val in (("flow_mol", ref["flow_mol"]), ("temperature", ref["temperature"]),
                              ("pressure", ref["pressure"])):
                v = getattr(sb, name)
                if not v.fixed and math.isfinite(val):
                    v.set_value(max(val, 0.0))
            xs = clean_composition(ref["x"], list(sb.mole_frac_comp.keys()))
            for j, v in xs.items():
                if not sb.mole_frac_comp[j].fixed:
                    sb.mole_frac_comp[j].set_value(v)
            _set_state_guess(sb, ref)
            continue
        for path in ref.get("ports", []):
            port = get(m, path)
            _set_port_guess(port, t, ref)
            sb = state_block(port, t)
            if sb is not None:
                _set_state_guess(sb, ref)
    refresh_lee_kesler(m)


def _data_objects(block, ctype):
    for b in (block.values() if block.is_indexed() else [block]):
        yield from b.component_data_objects(ctype, descend_into=True)


def _snapshot(unit):
    """Record values, fixed flags and activity so a failed init can be undone."""
    vs = [(v, v.value, v.fixed) for v in _data_objects(unit, pyo.Var)]
    cs = [(c, c.active) for c in _data_objects(unit, pyo.Constraint)]
    bs = [(b, b.active) for b in _data_objects(unit, pyo.Block)]
    eps = [(p, pyo.value(p)) for p in _smoothing_params(unit)]
    return vs, cs, bs, eps


def _restore(snapshot):
    vs, cs, bs, eps = snapshot
    for p, value in eps:
        p.set_value(value)
    for v, val, fixed in vs:
        v.set_value(val, skip_validation=True)
        v.fixed = fixed
    for comp, active in cs + bs:
        if comp.active != active:
            comp.activate() if active else comp.deactivate()


def _ok(results) -> bool:
    try:
        return pyo.check_optimal_termination(results)
    except Exception:
        return False


def _quiet_solve(block, options: Optional[dict] = None):
    """Solve a sub-block, returning True on success and never raising."""
    try:
        pyomo_log = logging.getLogger("pyomo")
        level = pyomo_log.level
        pyomo_log.setLevel(logging.CRITICAL)
        try:
            opt = get_solver(options=dict(WARM_START if options is None else options))
            if block.is_indexed():
                return _ok(solve_indexed_blocks(opt, [block], tee=False))
            return _ok(opt.solve(block, tee=False))
        finally:
            pyomo_log.setLevel(level)
    except Exception:
        return False


def _seed_isentropic_state(unit, t):
    """Start the isentropic state of a compressor/expander at the outlet guess."""
    iso = getattr(unit, "properties_isentropic", None)
    cv = getattr(unit, "control_volume", None)
    if iso is None or cv is None:
        return
    src, dst = cv.properties_out[t], iso[t]
    for v in src.component_data_objects(pyo.Var, descend_into=False):
        d = dst.find_component(v.local_name)
        if d is not None and not d.fixed and v.value is not None:
            d.set_value(v.value, skip_validation=True)
    ratio = getattr(unit, "ratioP", None)
    if ratio is not None and not ratio[t].fixed and pyo.value(cv.properties_in[t].pressure) > 0.0:
        ratio[t].set_value(pyo.value(src.pressure / cv.properties_in[t].pressure))


def _seed_unit_variables(unit) -> None:
    """Compute the variables of a unit that belong to no state from its equations.

    The IDAES routine of a unit sets pressure ratios, temperature differences, reaction
    extents or the running minimum pressure of a mixer itself. When the unit is solved
    without that routine they hold placeholders, or nothing, which the solver reads as 0:
    the equations then start with residuals of 1e7 although every state is right.
    """
    states = [sb for sb in unit.component_objects(pyo.Block, descend_into=True) if isinstance(sb, StateBlock)]
    of_states = {id(c) for sb in states for ctype in (pyo.Var, pyo.Constraint) for c in _data_objects(sb, ctype)}
    placeholders = {id(v): (v, v.value) for v in unit.component_data_objects(pyo.Var, descend_into=True)
                    if not v.fixed and id(v) not in of_states}
    for v, _ in placeholders.values():
        v.set_value(None)
    # the equations of the states are left out: reading their variables takes seconds
    waiting = [(con, [v for v in identify_variables(con.body, include_fixed=False) if id(v) in placeholders])
               for con in unit.component_data_objects(pyo.Constraint, active=True, descend_into=True)
               if id(con) not in of_states]
    progress = True
    while progress:
        progress, cons, waiting = False, waiting, []
        for con, variables in cons:
            unset = [v for v in variables if v.value is None]
            if len(unset) > 1:
                waiting.append((con, variables))
            elif unset:
                try:
                    calculate_variable_from_constraint(unset[0], con)
                    progress = True
                except Exception as err:
                    unset[0].set_value(None)
                    _log.debug("could not seed %s: %s", unset[0].name, str(err)[:80])
    for v, value in placeholders.values():
        if v.value is None:
            v.set_value(value, skip_validation=True)


def _seed_energy_terms(unit, t):
    """Give a free duty or work variable the value the energy balance implies."""
    cv = getattr(unit, "control_volume", None)
    bal = getattr(cv, "enthalpy_balances", None) if cv is not None else None
    if bal is None:
        return
    refresh_lee_kesler(unit)
    for name in ("heat_duty", "work_mechanical"):
        var = getattr(unit, name, None)
        # a reactor with a length has its duty per length and position: nothing to seed here
        if var is not None and t in var and not var[t].fixed:
            try:
                calculate_variable_from_constraint(var[t], bal[t])
            except Exception as err:
                _log.debug("could not seed %s of %s: %s", name, unit.name, err)
            return


def _init_state_block(sb, outlvl) -> None:
    """Initialise a state block with IPOPT's defaults, then with :data:`WARM_START`.

    The defaults move every variable 1 % of its range off its bounds.  That undoes the
    start of a trace compound (a dissolved gas has x = 1e-13 in a hot liquid), and the
    solver then stops just above its tolerance.
    """
    snapshot = _snapshot(sb)
    try:
        sb.initialize(outlvl=outlvl)
    except Exception:
        _restore(snapshot)
        sb.initialize(outlvl=outlvl, optarg=dict(WARM_START))


def hold_state(states):
    """Solve a feed state block at its present state and keep that state fixed.

    Uses the routine of IDAES and, where that fails, a flash as the starting point.
    Returns the flags for ``states.release_state``.
    """
    snapshot = _snapshot(states)
    try:
        return states.initialize(outlvl=logging.CRITICAL, hold_state=True)
    except Exception as err:
        _restore(snapshot)
        _log.debug("%s not initialised by IDAES: %s", states.name, str(err)[:120])
    flags = fix_state_vars(states, {})
    for sb in states.values():
        if seed_from_flash(sb):
            drop_excluded_root_conditions(sb)
    if not _quiet_solve(states):
        _restore(snapshot)
        raise InitializationError(f"{states.name}: neither the routine of IDAES nor a flash solves this state")
    return flags


def _square_unit_solve(unit) -> bool:
    """Solve one unit on its own with its inlets fixed at their present values."""
    freed = []
    for port in unit.component_objects(Port, descend_into=False):
        if "inlet" not in port.local_name:
            continue
        for v in port.iter_vars(fixed=False):
            v.fix()
            freed.append(v)
    try:
        return degrees_of_freedom(unit) == 0 and _quiet_solve(unit)
    finally:
        for v in freed:
            v.unfix()


def _unit_init_by_idaes(unit, outlvl) -> bool:
    """The initialisation routine of the unit itself."""
    try:
        unit.initialize(outlvl=outlvl)
        return True
    except Exception as err:
        _log.info("IDAES initialisation of %s failed (%s); solving it from the DWSIM state",
                  unit.local_name, str(err)[:200])
        return False


def _seed_unit_from_flash(unit) -> bool:
    """Flash every state in a unit at the DWSIM values loaded there, and compute the energy
    terms and auxiliaries that follow. Nothing is solved. False if a state has no flash."""
    t = unit.flowsheet().time.first()
    _seed_isentropic_state(unit, t)
    states = list(vle_states(unit))
    seeded = [seed_from_flash(sb) for sb in states]
    for sb, ok in zip(states, seeded):
        for phase in drop_excluded_root_conditions(sb) if ok else ():
            _log.info("%s: the root condition of IDAES for the phase %s excludes this split; dropped",
                      sb.name, phase)
    _seed_energy_terms(unit, t)
    _seed_unit_variables(unit)
    return bool(states) and all(seeded)


def _unit_init_from_flash(unit, outlvl=logging.WARNING) -> bool:
    """Solve a unit from a flash of every state in it."""
    return _seed_unit_from_flash(unit) and _square_unit_solve(unit)


def _unit_init_by_states(unit, outlvl) -> bool:
    """Solve every state block with a fully defined state on its own at the DWSIM values,
    with the routine of IDAES, and then the unit with its inlets fixed."""
    t = unit.flowsheet().time.first()
    for sb in unit.component_objects(pyo.Block, descend_into=True):
        if not isinstance(sb, StateBlock):
            continue
        snapshot = _snapshot(sb)
        try:
            # fixes the state at its current (DWSIM) value, solves, releases it
            _init_state_block(sb, outlvl)
        except Exception as err:
            _restore(snapshot)
            _log.debug("state block %s not initialised: %s", sb.name, str(err)[:120])
    _seed_isentropic_state(unit, t)
    _seed_energy_terms(unit, t)
    _seed_unit_variables(unit)
    return _square_unit_solve(unit)


def _feed_vf_constraints(m) -> List:
    """Constraints added by :func:`fix_feed` for two-phase feeds (spec and T window)."""
    return [c for c in m.component_objects(pyo.Constraint, descend_into=True)
            if c.local_name.startswith(FEED_VF_PREFIX)]


@contextlib.contextmanager
def _feed_vf_relaxed(m):
    """Deactivate the two-phase feed specs while units are initialised one by one.

    IDAES unit initialisation fixes every inlet state variable, temperature
    included, so an active vapour-fraction spec would over-specify the inlet.
    The feed temperature has already been made consistent with the spec by
    :func:`_seed_two_phase_feeds`; the spec is back in force for the full solve.
    """
    cons = [c for c in _feed_vf_constraints(m) if c.active]
    for c in cons:
        c.deactivate()
    try:
        yield
    finally:
        for c in cons:
            c.activate()


@contextlib.contextmanager
def _flash_temperatures_fixed(m):
    """Fix the flash temperatures given by the inlets of a mixer during unit initialisation.

    The value follows from the DWSIM states already loaded into the mixer's inlets.
    """
    fixed = []
    for c in m.component_objects(pyo.Constraint, descend_into=True):
        if not (c.local_name.startswith(FLASH_T_PREFIX) and c.active):
            continue
        for v in identify_variables(c.body, include_fixed=False):
            if v.parent_block().parent_component().local_name == "properties_out":
                calculate_variable_from_constraint(v, c)
                v.fix()
                fixed.append(v)
                break
    try:
        yield
    finally:
        for v in fixed:
            v.unfix()


def _feed_state_block(con):
    """The state block whose vapour fraction a feed spec constrains."""
    for v in identify_variables(con.body, include_fixed=False):
        if v.parent_component().local_name == "phase_frac":
            return v.parent_block()
    return None


def _solve_feed_from_flash(sb, vapor_fraction: float) -> bool:
    """Solve a feed state for the temperature that gives its vapour fraction."""
    T = temperature_of_split(sb, vapor_fraction, FEED_VF_MAX_SHIFT_K)
    if T is None:
        return False
    set_vle_smoothing(sb)             # the full solve uses the same smoothing
    sb.temperature.set_value(T)
    if not seed_from_flash(sb):
        return False
    drop_excluded_root_conditions(sb)
    sb.add_component("_dwsim_seed_vf", pyo.Constraint(expr=sb.phase_frac["Vap"] == vapor_fraction))
    try:
        return _quiet_solve(sb) and abs(pyo.value(sb.temperature) - T) < 0.1
    finally:
        sb.del_component("_dwsim_seed_vf")


def _seed_two_phase_feeds(m) -> None:
    """Move each two-phase feed's temperature to the one that gives its vapour fraction.

    The DWSIM temperature can sit on the wrong side of the IDAES bubble or dew
    point by a fraction of a kelvin. A flash finds the temperature that gives the
    vapour fraction, and the feed state block is solved from there with T free and the
    vapour fraction fixed. If that fails, the block is first initialised by IDAES at
    the DWSIM temperature.
    """
    blocks = {}
    for c in _feed_vf_constraints(m):
        sb = _feed_state_block(c)
        if sb is not None:
            blocks.setdefault(id(sb), (sb, []))[1].append(c)
    for sb, cons in blocks.values():
        temp = sb.temperature
        if temp.fixed:
            continue
        snapshot = _snapshot(sb)
        for c in cons:
            c.deactivate()
        if _solve_feed_from_flash(sb, pyo.value(cons[0].upper)):
            for c in cons:
                c.activate()
            continue
        _restore(snapshot)
        for c in cons:
            c.deactivate()
        try:
            set_vle_smoothing(sb)     # the full solve uses the same smoothing
            temp.fix()
            try:
                sb.parent_component().initialize(outlvl=logging.CRITICAL)
            except Exception as err:
                _log.debug("feed state %s not initialised at the DWSIM T: %s", sb.name, str(err)[:120])
            temp.unfix()
            # solve the state block together with its vapour-fraction spec
            sb.add_component("_dwsim_seed_vf", pyo.Constraint(
                expr=sb.phase_frac["Vap"] == pyo.value(cons[0].upper)))
            try:
                ok = _quiet_solve(sb)
            finally:
                sb.del_component("_dwsim_seed_vf")
            if not ok:
                raise RuntimeError("no temperature reproduces the vapour fraction")
        except Exception as err:
            _restore(snapshot)
            _log.info("two-phase feed %s kept the DWSIM temperature as its guess (%s)", sb.name, err)
        finally:
            for c in cons:
                c.activate()
        tref = cons[0].parent_block().find_component(cons[0].local_name + "_tref")
        if tref is not None and abs(pyo.value(temp) - pyo.value(tref)) > FEED_VF_MAX_SHIFT_K:
            # the models disagree about the phase state itself, not just about a
            # bubble point a fraction of a kelvin away: keep DWSIM's temperature
            _log.info("two-phase feed %s: the DWSIM vapour fraction needs T = %.2f K instead of "
                      "%.2f K; fixed at the DWSIM temperature", sb.name, pyo.value(temp), pyo.value(tref))
            _restore(snapshot)
            for c in cons:
                c.deactivate()
            temp.fix(pyo.value(tref))


def _internal_connections(m, streams: Dict[str, dict]) -> Dict[int, List]:
    """Connections that are not DWSIM streams, by the id of the unit they lead to.

    A converted unit can consist of several IDAES units (mixer -> drum, reactor ->
    drum). DWSIM saves no state between them, so nothing has set a starting value there.
    """
    known = {id(get(m, path)) for ref in streams.values() for path in ref.get("ports") or []}
    out: Dict[int, List] = {}
    for arc in m.fs.component_objects(Arc, descend_into=False):
        if id(arc.destination) not in known:
            out.setdefault(id(arc.destination.parent_block()), []).append(arc)
    return out


def _initialize_unit(unit, outlvl) -> bool:
    """Try the initialisation routines in turn until one ends in a phase equilibrium."""
    start = _snapshot(unit)
    false_point = None
    for routine in (_unit_init_by_idaes, _unit_init_from_flash, _unit_init_by_states):
        if routine(unit, outlvl):
            if not check_equilibrium(unit)["false_equilibrium"]:
                return True
            # solved, but to a point that is no phase equilibrium: the full solve
            # would start there and usually stay there
            false_point = false_point or _snapshot(unit)
        _restore(start)
    if false_point is not None:
        _restore(false_point)
        return True
    # The DWSIM values alone leave the bubble and dew temperatures empty. The equations of
    # the whole flowsheet could then not even be evaluated, because of this one unit.
    _seed_unit_from_flash(unit)
    return False


def _start_unit(unit, outlvl) -> bool:
    """Initialise one unit of whatever kind at the values loaded into it."""
    name = unit.local_name
    if purefluid.is_pure_unit(unit):
        snapshot = _snapshot(unit)
        if purefluid.initialize_unit(unit, outlvl):
            return True
        _restore(snapshot)
        _log.warning("could not initialise %s; continuing from the DWSIM guess", name)
        return False
    if hasattr(unit, "hold_products"):
        snapshot = _snapshot(unit)
        try:
            unit.initialize(outlvl=outlvl)
            return True
        except Exception as err:
            _restore(snapshot)
            # a column that does not solve on its own would only spoil the full solve
            unit.hold_products()
            for sb in vle_states(unit):
                seed_from_flash(sb)
            _log.warning("column %s did not converge (%s); its products are held at the DWSIM values",
                         name, str(err)[:200])
            return False
    if _initialize_unit(unit, outlvl):
        return True
    _log.warning("could not initialise %s; continuing from a flash at the DWSIM values", name)
    return False


# Two ends of a connection further apart than this are brought together by _reconcile()
RECONCILE_DT_K, RECONCILE_DF = 0.5, 1e-3
RECONCILE_PASSES = 8


def _reconcile(m) -> bool:
    """Pass calculated outlet states on to the units after them, as a sequential simulator does.

    Every unit starts at its own DWSIM inlet, so the values at both ends of a connection
    agree as far as the results in the file agree with the model. They do not where DWSIM left
    a recycle open (a stream saved at 389 K behind a column that delivers 319 K), or where
    a unit is modelled differently. Newton's method may not bridge such a gap in all units
    at once. Returns False if there is no such gap.
    """
    t = _t0(m)
    arcs = list(m.fs.component_objects(Arc, descend_into=False))
    moved = False
    with fast_statistics(), _feed_vf_relaxed(m), _flash_temperatures_fixed(m):
        for _ in range(RECONCILE_PASSES):
            units = {}
            for arc in arcs:
                try:
                    (T1, F1), (T2, F2) = ((pyo.value(p.temperature[t]), pyo.value(p.flow_mol[t]))
                                          for p in (arc.source, arc.destination))
                except (AttributeError, KeyError, ValueError):
                    continue                # not a connection between two material states
                if abs(T1 - T2) > RECONCILE_DT_K or abs(F1 - F2) > RECONCILE_DF * max(abs(F1), abs(F2)):
                    propagate_state(arc)
                    unit = arc.destination.parent_block()
                    units[id(unit)] = unit
            if not units:
                break
            moved = True
            for unit in units.values():
                before = _snapshot(unit)
                if hasattr(unit, "hold_products"):
                    try:                    # never give up a column here
                        unit.initialize(outlvl=logging.CRITICAL)
                    except Exception:
                        _restore(before)
                elif not (purefluid.initialize_unit(unit, logging.CRITICAL) if purefluid.is_pure_unit(unit)
                          else _initialize_unit(unit, logging.CRITICAL)):
                    _restore(before)
    return moved


def initialize(m, streams: Dict[str, dict], units: List[str], outlvl=logging.WARNING) -> List[str]:
    """Initialise the flowsheet without sequential decomposition.

    Because DWSIM already converged the flowsheet, every unit's inlet state is
    known. Each unit is therefore initialised on its own, at the DWSIM inlet
    conditions, in any order; recycle loops need no tearing. If a unit's own
    IDAES routine fails, or ends in a point that is no phase equilibrium, the unit is
    solved directly from the DWSIM state. Returns the units for which every attempt
    failed (the full solve may still succeed from the DWSIM guess).
    """
    relax_saturation_bounds(m)
    internal = _internal_connections(m, streams)
    set_initial_guess(m, streams)
    failed = []
    with fast_statistics():
        _seed_two_phase_feeds(m)
    with fast_statistics(), _feed_vf_relaxed(m), _flash_temperatures_fixed(m):
        # columns first: the units behind them start from the products they really deliver
        for name in sorted(units, key=lambda n: not hasattr(get(m, n), "hold_products")):
            unit = get(m, name)
            for arc in internal.get(id(unit), ()):
                propagate_state(arc)        # the part before it is already initialised
            if not _start_unit(unit, outlvl):
                failed.append(name)
            if hasattr(unit, "hold_products"):
                for arc in m.fs.component_objects(Arc, descend_into=False):
                    behind = arc.destination.parent_block()
                    if arc.source.parent_block() is unit and not hasattr(behind, "hold_products"):
                        # A saturated product leaves slightly inside its phase (column.PHASE_MARGIN_K);
                        # with IDAES' smoothing of 0.01 K the next unit would still split it.
                        propagate_state(arc)
                        set_vle_smoothing(behind)
    return failed


# Bubble, dew and equilibrium temperatures are results of the VLE formulation, not states.
# IDAES gives them the bounds of the stream temperature, but the bubble point of a stream
# with a permanent gas (H2, N2, CH4 ...) lies far below any temperature in the flowsheet:
# within those bounds its equation has no solution, and the whole model is infeasible.
# 1 K only keeps the solver away from a division by zero.
SATURATION_T_MIN_K = 1.0
_SATURATION_T = ("temperature_bubble", "temperature_dew", "_teq")


def relax_saturation_bounds(m) -> int:
    """Free the bubble, dew and equilibrium temperatures from the bounds of the stream
    temperature. Returns the number of variables changed."""
    n = 0
    for v in m.component_objects(pyo.Var, descend_into=True):
        if v.local_name in _SATURATION_T or v.local_name.startswith("_t1_"):
            for vd in v.values():
                vd.setlb(SATURATION_T_MIN_K)
                vd.setub(None)
                n += 1
    return n


# Temperature smoothing of the SmoothVLE formulation (Ideal, NRTL, UNIQUAC, Wilson):
# T_1 = smooth_max(T, T_bub, eps_1) and T_eq = smooth_min(T_1, T_dew, eps_2).
# IDAES defaults to 0.01 K and 0.0005 K. At T = T_bub that puts T_eq eps_1/2 =
# 5 mK inside the two-phase window, which for a close-boiling or nearly pure
# stream (a window of a few mK) is most of the window: a saturated liquid then
# shows a large vapour fraction and the duty is off by a latent heat. The values
# below keep the IDAES ratio eps_1/eps_2 = 20 and shrink both a hundredfold.
SMOOTH_VLE_EPS_K = (1e-4, 5e-6)


SMOOTHING_PREFIXES = ("eps_t", "eps_z", "eps_1_", "eps_2_")


def _smoothing_params(block):
    """The VLE smoothing parameters (scalar, mutable) of every state block in ``block``.

    IDAES declares them as Params with a *default* value, which Pyomo stores
    sparsely: ``component_data_objects`` does not yield them until they are set,
    so they are found through ``component_objects`` here.
    """
    blocks = block.values() if block.is_indexed() else [block]
    for b in blocks:
        for p in b.component_objects(pyo.Param, descend_into=True):
            if p.mutable and p.local_name.startswith(SMOOTHING_PREFIXES):
                yield from (p.values() if p.is_indexed() else [p])


def set_vle_smoothing(m, rel: float = 1e-4, floor: float = 1e-8,
                      smooth_vle_eps=SMOOTH_VLE_EPS_K):
    """Set the smoothing parameters of both IDAES VLE formulations.

    Complementarity VLE (cubic EoS): ``eps_t`` and ``eps_z`` have units of flow;
    IDAES uses a fixed 1e-4 mol/s, which blurs the phase boundary of a small
    stream and is needlessly sharp for a large one. Every state block gets
    ``eps = max(rel * flow, floor)``. Smooth VLE (ideal and activity-coefficient
    models): ``eps_1`` and ``eps_2`` are temperatures, set to ``smooth_vle_eps``
    (see :data:`SMOOTH_VLE_EPS_K`); ``None`` leaves them alone.
    Returns the number of parameters changed.
    """
    n = 0
    for p in _smoothing_params(m):
        name = p.parent_component().local_name
        if name.startswith(("eps_t", "eps_z")):
            try:
                flow = abs(pyo.value(p.parent_block().flow_mol))
            except Exception:
                continue
            p.set_value(max(rel * flow, floor))
        elif smooth_vle_eps is None:
            continue
        else:
            p.set_value(smooth_vle_eps[0] if name.startswith("eps_1_") else smooth_vle_eps[1])
        n += 1
    return n


def fix_two_phase_feeds_by_temperature(m) -> int:
    """Replace every two-phase feed's vapour-fraction spec by its DWSIM temperature."""
    n = 0
    for c in _feed_vf_constraints(m):
        if not c.active:
            continue
        sb = _feed_state_block(c)
        tref = c.parent_block().find_component(c.local_name + "_tref")
        if sb is None or tref is None:
            continue
        c.deactivate()
        sb.temperature.fix(pyo.value(tref))
        n += 1
    return n


def solve(m, tee: bool = False, solver: Optional[str] = None, options: Optional[dict] = None,
          smoothing: Optional[float] = 1e-4):
    """Solve the whole flowsheet simultaneously with IPOPT.

    The VLE smoothing parameters are first scaled to ``smoothing`` times each
    stream's flow (see :func:`set_vle_smoothing`) and IPOPT is warm-started
    (:data:`WARM_START`). If that does not converge, the starting point is restored and

    1. IDAES' default smoothing is tried. Where it is wider than the scaled one, the model
       is solved again with the scaled one from that solution;
    2. IPOPT starts further inside the bounds (:data:`WARM_START_INSIDE`);
    3. outlet states are passed on to the units after them where the two ends of a
       connection disagree (:func:`_reconcile`);
    4. IPOPT's cold-start defaults are used.

    ``results.dwsim2idaes_smoothing`` is ``None`` for a solution with the default
    smoothing, otherwise ``smoothing``. Pass ``options`` to give IPOPT options yourself.

    If none of that converges and two-phase feeds are fixed by their vapour
    fraction, everything is tried once more with those feeds fixed at their
    DWSIM temperature (``results.dwsim2idaes_feed_spec`` says which was used).

    The phase split of every vapour-liquid state is then compared with an independent
    flash (:func:`check_equilibrium`). If the solver ended in a point that is no phase
    equilibrium, the units around it are started again from a flash and the flowsheet
    is solved once more. ``results.dwsim2idaes_equilibrium`` holds the final check.
    """
    start = _snapshot(m)
    results = _solve_with_feed_fallback(m, tee, solver, options, smoothing)
    if not _ok(results):
        return results
    check = check_equilibrium(m)
    if check["false_equilibrium"]:
        found = _snapshot(m)
        retry = None
        try:
            _restore(start)
            with fast_statistics(), _feed_vf_relaxed(m):
                restarted = [_unit_init_from_flash(u) for u in _units_of(m, check["false_equilibrium"])]
            if any(restarted):
                retry = _solve_with_feed_fallback(m, tee, solver, options, smoothing)
        except Exception as err:
            _log.info("solving again from a flash raised %s", str(err)[:120])
        again = check_equilibrium(m) if retry is not None and _ok(retry) else None
        if again is not None and len(again["false_equilibrium"]) < len(check["false_equilibrium"]):
            results, check = retry, again
        else:
            _restore(found)
    for row in check["false_equilibrium"]:
        _log.warning("%s", describe_false_state(row))
    results.dwsim2idaes_equilibrium = check
    return results


def _units_of(m, rows) -> List:
    """The units (blocks directly on the flowsheet) that contain the given states."""
    units = {}
    for row in rows:
        block = m.find_component("fs." + row["block"])
        while block.parent_block() is not m.fs:
            block = block.parent_block()
        units[id(block)] = block
    return list(units.values())


def _solve_with_feed_fallback(m, tee, solver, options, smoothing):
    vf_specs = any(c.active for c in _feed_vf_constraints(m))
    if not vf_specs:
        results = _solve_ladder(m, tee, solver, options, smoothing)
        results.dwsim2idaes_feed_spec = "temperature"
        return results
    start = _snapshot(m)
    try:
        results = _solve_ladder(m, tee, solver, options, smoothing, quick=True)
        if _ok(results):
            results.dwsim2idaes_feed_spec = "vapor_fraction"
            return results
    except Exception as err:
        _log.info("solve with two-phase feed specs raised %s", str(err)[:120])
    _restore(start)
    n = fix_two_phase_feeds_by_temperature(m)
    results = _solve_ladder(m, tee, solver, options, smoothing)
    results.dwsim2idaes_feed_spec = "temperature"
    if _ok(results):
        _log.warning("converged only with %d two-phase feed(s) fixed at the DWSIM temperature "
                     "instead of the DWSIM vapour fraction; their phase split may differ", n)
    return results


def _solve_ladder(m, tee, solver, options, smoothing, quick=False):
    """Try the solver settings described in :func:`solve` one after another.

    ``quick`` leaves out the last ones, for a caller that has something better to try.
    """
    def attempt(opts, eps, last=False):
        """Solve from the present values; None if the solver stopped without an answer."""
        if eps is None:
            _reset_vle_smoothing(m)
        else:
            set_vle_smoothing(m, eps)
        opt = get_solver(solver, options=dict(opts)) if solver else get_solver(options=dict(opts))
        pyomo_log = logging.getLogger("pyomo")
        level = pyomo_log.level
        if not last:
            pyomo_log.setLevel(logging.CRITICAL)      # a failed first attempt is not news
        try:
            results = opt.solve(m, tee=tee, load_solutions=False)
        except Exception as err:
            if last:
                raise
            _log.info("a solve attempt raised %s; trying the next settings", str(err)[:120])
            return None
        finally:
            pyomo_log.setLevel(level)
        if len(results.solution) > 0:
            m.solutions.load_from(results)
        results.dwsim2idaes_smoothing = eps
        return results

    if options is not None:
        results = attempt(options, smoothing, last=True)
        if _ok(results):
            purefluid.warn_left_regimes(m)
        return results
    start = _snapshot(m)
    results = attempt(WARM_START, smoothing)
    if _ok(results):
        purefluid.warn_left_regimes(m)
        return results
    default, wider = None, False
    if smoothing is not None:
        # The smoothing IDAES declares is the same for every stream: wider than ours for a
        # small one, narrower for a large one. Either can be the easier problem.
        _restore(start)
        default = attempt(WARM_START, None)
        if _ok(default):
            default_point = _snapshot(m)
            wider = _default_is_wider(m, smoothing)
            # its solution is close enough to start the narrower one from
            results = attempt(WARM_START_INSIDE, smoothing) if wider else default
    if not _ok(results):
        _restore(start)
        results = attempt(WARM_START_INSIDE, smoothing)
    if not (_ok(results) or _ok(default) or quick):
        _restore(start)
        if _reconcile(m):
            results = attempt(WARM_START, smoothing)
        if not _ok(results):
            _restore(start)
            results = attempt({}, smoothing, last=True)
    if not _ok(results) and _ok(default):
        _restore(default_point)
        results = default
        _log.warning("converged only with the default VLE smoothing of IDAES; phase "
                     "fractions close to a phase boundary are approximate")
    if _ok(results):
        purefluid.warn_left_regimes(m)
    return results


def _default_is_wider(m, smoothing: float) -> bool:
    """Whether the smoothing IDAES declares blurs any state more than :func:`set_vle_smoothing`."""
    params = list(_smoothing_params(m))
    default = [pyo.value(p) for p in params]
    set_vle_smoothing(m, smoothing)
    wider = any(d > pyo.value(p) for d, p in zip(default, params))
    for d, p in zip(default, params):
        p.set_value(d)
    return wider


def _reset_vle_smoothing(m):
    """Back to the values IDAES declares (its defaults)."""
    for p in _smoothing_params(m):
        p.set_value(p.parent_component().default())


# ---------------------------------------------------------------------------
# results and comparison with DWSIM
# ---------------------------------------------------------------------------
def _val(x):
    try:
        return float(pyo.value(x))
    except Exception:
        return float("nan")


# vapour fractions this close to 0 or 1 count as a single phase
ONE_PHASE_TOL = 1e-4
# vapour fraction error of a feed above which the comparison warns
FEED_DVF_WARN = 0.01


def _is_one_phase(sb, vapor_fraction: float) -> bool:
    """True for a single phase, also if the model splits it into two identical halves."""
    if not ONE_PHASE_TOL < vapor_fraction < 1.0 - ONE_PHASE_TOL:
        return True
    if sb is None or not {"Vap", "Liq"} <= set(sb.phase_list):
        return False
    x = sb.mole_frac_phase_comp
    return len(sb.component_list) > 1 and all(
        abs(_val(x["Vap", j]) - _val(x["Liq", j])) < 1e-4 for j in sb.component_list)


def stream_results(m, streams: Dict[str, dict]) -> Dict[str, dict]:
    """IDAES stream table in the same shape as the embedded DWSIM table."""
    t = _t0(m)
    out = {}
    for tag, ref in streams.items():
        if not ref.get("ports"):
            continue                      # internal state, not a DWSIM stream
        path = ref["ports"][0]
        port = get(m, path)
        row = {
            "flow_mol": _val(port.flow_mol[t]),
            "temperature": _val(port.temperature[t]),
            "pressure": _val(port.pressure[t]),
            "x": {},
        }
        for (tt, j) in port.mole_frac_comp.keys():
            if tt == t:
                row["x"][j] = _val(port.mole_frac_comp[tt, j])
        sb = state_block(port, t)
        if path.endswith("vap_outlet"):
            row["vapor_fraction"] = 1.0
        elif path.endswith("liq_outlet"):
            row["vapor_fraction"] = 0.0
        elif sb is not None:
            row["vapor_fraction"] = purefluid.vapor_fraction(sb)
        else:
            row["vapor_fraction"] = float("nan")
        row["one_phase"] = _is_one_phase(sb, row["vapor_fraction"])
        out[tag] = row
    return out


def compare(m, streams: Dict[str, dict], flow_floor: float = 1e-6) -> List[dict]:
    """Per-stream deviations between the solved IDAES model and DWSIM."""
    res = stream_results(m, streams)
    fmax = max([abs(r["flow_mol"]) for r in streams.values() if r.get("ports")] + [1e-30])
    rows = []
    for tag, ida in res.items():
        ref = streams[tag]
        negligible = abs(ref["flow_mol"]) <= flow_floor * fmax
        dx = 0.0
        if not negligible:
            for j, v in ida["x"].items():
                delta = abs(v - ref["x"].get(j, 0.0))
                if not math.isfinite(delta):
                    dx = float("nan")
                    break
                dx = max(dx, delta)
        vf_ref = ref.get("vapor_fraction", float("nan"))
        dvf = ida["vapor_fraction"] - vf_ref
        if ref.get("supercritical") and ida["one_phase"] and not (
                ONE_PHASE_TOL < vf_ref < 1.0 - ONE_PHASE_TOL):
            # "vapour" vs "liquid" is only a label above the critical point. The flag comes
            # from mole-averaged critical constants, which a wide-boiling two-phase stream
            # can exceed, so it says nothing unless both sides have a single phase.
            dvf = 0.0
        rows.append({
            "stream": tag,
            "is_feed": bool(ref.get("is_feed")),
            "negligible_flow": negligible,
            "T_dwsim": ref["temperature"], "T_idaes": ida["temperature"],
            "dT": ida["temperature"] - ref["temperature"],
            "P_dwsim": ref["pressure"], "P_idaes": ida["pressure"],
            "dP_rel": (ida["pressure"] - ref["pressure"]) / ref["pressure"] if ref["pressure"] else float("nan"),
            "F_dwsim": ref["flow_mol"], "F_idaes": ida["flow_mol"],
            "dF_rel": (ida["flow_mol"] - ref["flow_mol"]) / fmax,
            "vf_dwsim": ref.get("vapor_fraction", float("nan")), "vf_idaes": ida["vapor_fraction"],
            "dvf": dvf,
            "dx_max": dx,
        })
    return rows


def summarize(rows: List[dict]) -> dict:
    """Worst deviations over the streams the model actually computes.

    ``max_abs_dvf_feeds`` covers the feeds: their T, P, flow and composition are fixed,
    but the phase split is still a result of the property model.
    """
    feeds = [abs(r["dvf"]) for r in rows if r["is_feed"] and not r["negligible_flow"]
             and math.isfinite(r["dvf"])]
    calc = [r for r in rows if not r["is_feed"] and not r["negligible_flow"]]

    def worst(key):
        vals = [abs(r[key]) for r in calc if math.isfinite(r[key])]
        return max(vals) if vals and len(vals) == len(calc) else float("nan")

    return {
        "streams_compared": len(calc),
        "max_abs_dT_K": worst("dT"),
        "max_rel_dT": max([abs(r["dT"]) / r["T_dwsim"] for r in calc if r["T_dwsim"]] or [0.0]),
        "max_rel_dP": worst("dP_rel"),
        "max_rel_dF": worst("dF_rel"),
        "max_abs_dvf": worst("dvf"),
        "max_abs_dx": worst("dx_max"),
        "max_abs_dvf_feeds": max(feeds, default=0.0),
    }


def name_streams(check: dict, m, streams: Dict[str, dict]) -> dict:
    """Add the DWSIM stream tag to the rows of :func:`check_equilibrium` where there is one."""
    t = _t0(m)
    tags = {}
    for tag, ref in streams.items():
        for path in ref.get("ports") or []:
            sb = state_block(get(m, path), t)
            if sb is not None:
                tags[sb.name.replace("fs.", "", 1)] = tag
    for row in check["false_equilibrium"] + check["unknown"]:
        row["stream"] = tags.get(row["block"])
    return check


def reference_vle(m, streams: Dict[str, dict]) -> List[dict]:
    """How well the property model reproduces the K-values DWSIM saved.

    One row per two-phase stream of the reference table, evaluated at the temperature,
    pressure and phase compositions of DWSIM, so it does not depend on the solution.
    A large ``deviation`` (ln K) means that results around the stream differ because
    of the property data, whatever the unit models do. The model is left as it was.
    """
    t = _t0(m)
    rows = []
    for tag, ref in streams.items():
        if not (ref.get("y") and ref.get("xl") and ref["flow_mol"] > 0.0):
            continue
        blocks = [get(m, ref["block"])[t]] if ref.get("block") else \
            [state_block(get(m, p), t) for p in ref["ports"]]
        sb = next((b for b in blocks if b is not None and b.component("_teq") is not None), None)
        gap = stored_k_values(sb, ref) if sb is not None else None
        if gap is not None:
            rows.append({"stream": tag, **gap})
    return rows


def format_reference_vle(rows: List[dict], tol: float = 0.05) -> List[str]:
    """Lines for a text report about the K-values that differ by more than ``tol``."""
    bad = [r for r in rows if abs(r["deviation"]) > tol]
    if not bad:
        return []
    lines = [f"the property model does not reproduce the K-values saved in the DWSIM file for "
             f"{len(bad)} of {len(rows)} two-phase stream(s); deviations around them come from the "
             "property data, not from the solution:"]
    return lines + [f"  {r['stream']}: K of {r['compound']} {r['stored']:.4g} in the file, {r['found']:.4g} "
                    f"with the model at the same compositions" for r in bad]


def format_comparison(rows: List[dict]) -> str:
    head = (f"{'stream':<24}{'T DWSIM':>10}{'T IDAES':>10}{'dT':>8}"
            f"{'P DWSIM':>12}{'P IDAES':>12}{'F DWSIM':>12}{'F IDAES':>12}"
            f"{'vf DW':>8}{'vf ID':>8}{'max dx':>9}")
    lines = [head, "-" * len(head)]
    for r in rows:
        mark = " (feed)" if r["is_feed"] else ""
        lines.append(
            f"{(r['stream'] + mark)[:23]:<24}{r['T_dwsim']:>10.2f}{r['T_idaes']:>10.2f}{r['dT']:>8.2f}"
            f"{r['P_dwsim']:>12.4g}{r['P_idaes']:>12.4g}{r['F_dwsim']:>12.5g}{r['F_idaes']:>12.5g}"
            f"{r['vf_dwsim']:>8.4f}{r['vf_idaes']:>8.4f}{r['dx_max']:>9.1e}")
    s = summarize(rows)
    lines.append("")
    lines.append(
        f"{s['streams_compared']} calculated streams compared: "
        f"max |dT| = {s['max_abs_dT_K']:.3g} K ({s['max_rel_dT']:.2%}), "
        f"max |dP| = {s['max_rel_dP']:.2%}, max |dF| = {s['max_rel_dF']:.2%}, "
        f"max |d vapour fraction| = {s['max_abs_dvf']:.3g}, max |dx| = {s['max_abs_dx']:.2g}")
    lines += feed_warnings(rows)
    return "\n".join(lines)


def feed_warnings(rows: List[dict]) -> List[str]:
    """One line per feed that the model puts into another phase state than DWSIM."""
    return [f"warning: feed {r['stream']} has vapour fraction {r['vf_idaes']:.4f} in the model, "
            f"{r['vf_dwsim']:.4f} in DWSIM; units it enters start from another enthalpy"
            for r in rows if r["is_feed"] and not r["negligible_flow"] and abs(r["dvf"]) > FEED_DVF_WARN]


def unit_duties(m, duties: Dict[str, dict]) -> List[dict]:
    """Compare unit duties/powers (W) with the values stored by DWSIM."""
    t = _t0(m)
    rows = []
    for tag, d in duties.items():
        unit = get(m, d["unit"])
        var = getattr(unit, d["var"])
        val = _val(var[t]) * d.get("sign", 1.0) / d.get("efficiency", 1.0)
        ref = d["dwsim"]
        rows.append({"unit": tag, "kind": d["var"], "dwsim_W": ref, "idaes_W": val,
                     "rel": (val - ref) / ref if ref else float("nan")})
    return rows


def format_duties(rows: List[dict]) -> str:
    if not rows:
        return ""
    lines = [f"{'unit':<24}{'quantity':<18}{'DWSIM [W]':>14}{'IDAES [W]':>14}{'rel. dev.':>11}",
             "-" * 81]
    for r in rows:
        lines.append(f"{r['unit'][:23]:<24}{r['kind']:<18}{r['dwsim_W']:>14.6g}{r['idaes_W']:>14.6g}{r['rel']:>11.2%}")
    return "\n".join(lines)

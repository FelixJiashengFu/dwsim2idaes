"""Water and steam: DWSIM's SteamTables package on the IAPWS-95 formulation of IDAES.

The units get the Helmholtz property package of IDAES with flow, pressure and enthalpy
as state variables. Pressure and enthalpy define water in every phase, so nothing about
phases is taken from the DWSIM result (unlike :mod:`purefluid`). DWSIM uses the
industrial formulation IAPWS-IF97; both have the same enthalpy zero (saturated liquid at
the triple point), and over the DWSIM samples they agree within 0.004 K for a given
enthalpy and pressure.

The ports carry (F, P, h). They also show temperature and mole fraction, which the
stream table reads, but which no connection equates.
"""
from __future__ import annotations

import logging
import re
from typing import Dict, List, Optional

import pyomo.environ as pyo
from pyomo.network import Port

from . import purefluid
from .purefluid import LIQUID, TWO_PHASE, VAPOUR, PureState

_log = logging.getLogger("dwsim2idaes")

PACKAGE = "SteamTables"
MODEL = "IAPWS95"
WATER_CAS = "7732-18-5"
SUPPORTED_KINDS = {
    "Heater", "Cooler", "Valve", "OrificePlate", "Pump", "Compressor", "Expander",
    "Mixer", "Splitter", "Tank", "Pipe", "HeatExchanger",
}
# IF97 and IAPWS-95 differ by a few mK in saturation temperature. A temperature closer
# to saturation than this means the saturated phase, not a point on the other side.
SATURATION_TOL_K = 0.05


# ---------------------------------------------------------------------------
# conversion
# ---------------------------------------------------------------------------
def water_of(fs, names) -> Optional[str]:
    for n in names:
        c = fs.compounds[n]
        if c.cas == WATER_CAS or n.strip().lower() == "water":
            return n
    return None


def steam_spec(fs, names) -> dict:
    """The thermo spec of a SteamTables package: water, and nothing to parametrise."""
    from .thermo import ThermoError
    water = water_of(fs, names)
    if water is None:
        raise ThermoError("property package 'SteamTables' describes water, which this flowsheet does not contain")
    c = fs.compounds[water]
    return {
        "model": MODEL, "package": PACKAGE,
        "components": {c.key: {"name": water, "mw": c.mw, "tc": c.tc, "pc": c.pc, "omega": c.omega}},
        "kij": {},
        "notes": ["property package 'SteamTables' (IAPWS-IF97) is mapped to the IAPWS-95 Helmholtz package of "
                  "IDAES; its units use pressure and enthalpy as state variables"],
    }


class SteamPlan:
    """What the conversion has collected about units on the SteamTables package."""

    def __init__(self):
        self.water = ""                             # compound key
        self.states: Dict[str, PureState] = {}      # state block path -> initial guess
        self.ports: Dict[str, List[str]] = {}       # IDAES unit -> ports with (F, P, h)
        self.boundary: List[str] = []               # those that connect to another property package

    def __bool__(self):
        return bool(self.states)

    def has_port(self, path: str) -> bool:
        unit, _, port = path.rpartition(".")
        return port in self.ports.get(unit, ())


ATTRIBUTE = "m.fs.props_steam"


def package_for(ctx, streams) -> str:
    from .codegen import ConversionError
    names = {n for s in streams if ctx.label(s) for n, x in s.z.items() if x > 1e-12}
    water = water_of(ctx.fs, names)
    if names and (len(names) > 1 or water is None):
        raise ConversionError(["property package 'SteamTables' describes pure water, but the streams "
                               + ", ".join(f"'{s.tag}'" for s in streams) + " contain " + ", ".join(sorted(names))])
    ctx.pure.steam.water = ctx.key_of[water or water_of(ctx.fs, ctx.key_of)]
    return ATTRIBUTE


def adapt_unit(ctx, u, plan) -> None:
    """Initial guesses, ports and specifications of a unit on the SteamTables package."""
    from .codegen import ConversionError
    steam = ctx.pure.steam
    if not any(ATTRIBUTE in line for line in plan.build):
        return
    if u.kind not in SUPPORTED_KINDS:
        raise ConversionError([f"{u.kind} '{u.tag}' is not supported with the property package 'SteamTables'"])
    blocks = purefluid.unit_blocks(plan)
    states: Dict[str, PureState] = {}
    own_ports: Dict[str, List[str]] = {}

    def on_steam(name, port) -> bool:
        cls, packages = blocks[name]
        return packages.get(port.split("_")[0] if cls == "HeatExchanger" else "") == ATTRIBUTE

    for ports, ids in ((plan.in_ports, u.inlets), (plan.out_ports, u.outlets)):
        for idx, port_path in ports.items():
            name, port = port_path.split(".")
            if not on_steam(name, port):
                continue
            own_ports.setdefault(name, []).append(port)
            s = ctx.stream(ids[idx])
            states[purefluid.state_path(blocks[name][0], name, port)] = PureState(
                purefluid.REGIME_OF[ctx.label(s) or "L"], s.temperature, s.pressure, s.flow_mol, s.vapor_fraction)
    for name, (cls, _) in blocks.items():
        if cls == "Mixer" and f"{name}.mixed_state" not in states and on_steam(name, "outlet"):
            ins = [s for k, s in states.items() if k.startswith(f"{name}.inlet_")]
            big = max(ins, key=lambda s: s.flow_mol)
            mixed = big._replace(flow_mol=sum(s.flow_mol for s in ins), pressure=min(s.pressure for s in ins))
            states[f"{name}.mixed_state"] = states[f"{plan.key}.control_volume.properties_in"] = mixed
        elif cls == "PressureChanger" and any("ThermodynamicAssumption.isentropic" in b for b in plan.build):
            states[f"{name}.properties_isentropic"] = states[f"{name}.control_volume.properties_out"]
    for _, a, b in plan.internal_arcs:
        for path in (a, b):
            name, port = path.split(".")
            if on_steam(name, port) and port not in own_ports.setdefault(name, []):
                own_ports[name].append(port)
    if u.kind == "Splitter":
        # equal temperatures, the default of IDAES, do not define a wet or saturated outlet
        ctx.imports.add("EnergySplittingType")
        plan.build = [b.replace("ideal_separation=False)", "ideal_separation=False,\n"
                                "        energy_split_basis=EnergySplittingType.equal_molar_enthalpy)")
                      for b in plan.build]
    plan.specs = [_adapt_spec(ctx, u, line, plan.key, states) for line in plan.specs]
    steam.ports.update(own_ports)
    steam.states.update(states)


def _adapt_spec(ctx, u, line: str, key: str, states: Dict[str, PureState]) -> str:
    """Temperatures and vapour fractions are not variables of the (F, P, h) states."""
    m = purefluid.QUALITY_SPEC.match(line)
    if m:
        if f"{key}.control_volume.properties_out" not in states:
            return line
        return f"st.fix_vapor_fraction(u.control_volume.properties_out, {float(m[1])!r})"
    for pattern, where in purefluid.TEMPERATURE_SPECS:
        m = pattern.match(line)
        if not m:
            continue
        where = where.format(*m.groups())
        s = states.get(f"{key}.{where}.properties_out")
        if s is None:
            break
        out = f"u.{where}.properties_out"
        if s.phase == TWO_PHASE:
            ctx.note(f"'{u.tag}' specifies the temperature of wet steam, which does not define its phase split; the "
                     f"vapour fraction of the DWSIM result ({s.vapor_fraction:.6g}) is fixed instead")
            return f"st.fix_vapor_fraction({out}, {purefluid.num(s.vapor_fraction)})  # DWSIM result"
        value = re.search(r"\.temperature\.fix\(([^)]+)\)(.*)$", line)
        if value:
            return f"st.fix_temperature({out}, {value[1]}, phase={s.phase!r}){value[2]}"
        break                                       # a temperature difference works with expressions too
    return line


def connect(ctx, arcs) -> None:
    """Find the connections between a steam unit and one on another property package."""
    from .codegen import ConversionError
    steam = ctx.pure.steam
    if not steam:
        return
    by_tag = {s.tag: s for s in ctx.fs.streams.values()}
    for _, src, dst, tag in arcs:
        if steam.has_port(src) == steam.has_port(dst):
            continue
        s = by_tag[tag]
        if ctx.label(s) == "2":
            raise ConversionError([f"the wet-steam stream '{tag}' connects units on different property packages; "
                                   "temperature and pressure do not define its phase split"])
        steam.boundary.append(src if steam.has_port(src) else dst)
        ctx.note(f"stream '{tag}' passes from one property package to another; as in DWSIM its temperature and "
                 "pressure are carried over, so its enthalpy changes with the reference state")


def emit_states(ctx) -> List[str]:
    if not ctx.pure.steam:
        return []
    out = ["# States of the units on steam tables: phase, T (K), P (Pa), flow (mol/s) and vapour fraction of",
           "# the DWSIM result. Only an initial guess: pressure and enthalpy define every phase of water.",
           "STEAM_STATES = {"]
    for path, s in ctx.pure.steam.states.items():
        out.append(f"    {path!r}: ({s.phase!r}, {', '.join(purefluid.num(v) for v in s[1:])}),")
    return out + ["}", ""]


def emit_packages(ctx) -> List[str]:
    if not ctx.pure.steam:
        return []
    return ["    # water by IAPWS-95; state variables flow, pressure and enthalpy",
            f"    {ATTRIBUTE} = st.steam_properties()"]


def emit_ports(ctx, components: List[str]) -> List[str]:
    steam = ctx.pure.steam
    if not steam:
        return []
    out = ["    # steam tables: initial guesses and ports", "    st.set_guesses(m, STEAM_STATES)"]
    for unit, ports in steam.ports.items():
        own = [p for p in ports if f"{unit}.{p}" not in steam.boundary]
        other = [p for p in ports if p not in own]
        if own:
            out.append(f"    st.steam_ports(m.fs.{unit}, {steam.water!r}, {own!r})")
        if other:
            out.append(f"    st.boundary_ports(m.fs.{unit}, {steam.water!r}, {other!r}, {components!r})")
    return out + [""]


# ---------------------------------------------------------------------------
# building the model
# ---------------------------------------------------------------------------
def steam_properties():
    """IAPWS-95 water with (flow_mol, enth_mol, pressure) as state variables."""
    from idaes.models.properties.general_helmholtz import (
        AmountBasis, HelmholtzParameterBlock, PhaseType, StateVars)
    return HelmholtzParameterBlock(pure_component="h2o", phase_presentation=PhaseType.MIX,
                                   state_vars=StateVars.PH, amount_basis=AmountBasis.MOLE)


def is_steam_state(sb) -> bool:
    return hasattr(sb, "vapor_frac") and hasattr(sb, "enth_mol_sat_phase")


def set_guesses(m, states: Dict[str, tuple]) -> None:
    from . import runtime as rt
    for path, record in states.items():
        sb = rt.get(m, path)[m.fs.time.first()]
        sb.dwsim_regime = None                      # every phase is possible
        sb.dwsim_guess = PureState(*record)


def shown_only(port, name, index_set, **kwds):
    """Expansion rule of a port member that is for display: no equation in an Arc."""


def _replace_port(unit, name: str):
    old = unit.component(name)
    members, doc = dict(old.vars), old.doc
    unit.del_component(old)
    port = Port(noruleinit=True, doc=doc)
    unit.add_component(name, port)
    return port, members


def steam_ports(unit, water: str, ports: List[str]) -> None:
    """Let the ports of a steam unit show T and x next to their state variables F, P and h."""
    time = unit.flowsheet().time
    for name in ports:
        blocks = _port_state(unit, name)
        port, members = _replace_port(unit, name)
        # T last: it counts as fixed as soon as P and h are
        for k in ("flow_mol", "enth_mol", "pressure"):
            port.add(members[k], k)
        port.add(pyo.Reference(blocks[:].temperature), "temperature", rule=shown_only)
        x = pyo.Expression(time, [water], rule=lambda *_: 1.0)
        unit.add_component(name + "_mole_frac_comp", x)
        port.add(x, "mole_frac_comp", rule=shown_only)


def boundary_ports(unit, water: str, ports: List[str], components: List[str]) -> None:
    """Ports of a steam unit with the (F, T, P, x) variables of the other property packages."""
    from . import runtime as rt
    time = unit.flowsheet().time
    x = rt.clean_composition({water: 1.0}, components)
    for name in ports:
        blocks = _port_state(unit, name)
        port, members = _replace_port(unit, name)
        port.add(members["flow_mol"], "flow_mol")
        port.add(members["pressure"], "pressure")
        if "inlet" in name:
            T = pyo.Var(time, initialize=298.15, units=pyo.units.K)
            unit.add_component(name + "_temperature", T)
            unit.add_component(name + "_temperature_equation", pyo.Constraint(
                time, rule=lambda _, t: blocks[t].temperature == T[t]))
            xs = pyo.Var(time, components, bounds=(1e-20, 1.001), initialize=lambda _, t, j: x[j])
        else:
            T = pyo.Reference(blocks[:].temperature)
            xs = pyo.Expression(time, components, rule=lambda _, t, j: x[j])
        unit.add_component(name + "_mole_frac_comp", xs)
        port.add(T, "temperature")
        port.add(xs, "mole_frac_comp")
        if "inlet" in name:
            for t in time:
                blocks[t].dwsim_received = xs[t, water]     # see purefluid.invalid_states()


def _port_state(unit, name: str):
    for v in unit.component(name).vars["enth_mol"].values():
        return v.parent_block().parent_component()
    raise KeyError(name)


# ---------------------------------------------------------------------------
# specifications
# ---------------------------------------------------------------------------
def enthalpy(sb, temperature: float, pressure: float, phase: str, vapor_fraction: float) -> float:
    """Molar enthalpy (J/mol) of water in a given phase, by the functions of ``sb``."""
    params = sb.params
    if phase == TWO_PHASE:
        return params.htpx(p=pressure * pyo.units.Pa, x=vapor_fraction)
    x = 1.0 if phase == VAPOUR else 0.0
    if pressure < pyo.value(params.pressure_crit):
        ts = saturation_temperature(sb, pressure)
        beyond = ts - temperature if phase == VAPOUR else temperature - ts
        if beyond > -1e-6:
            if beyond > SATURATION_TOL_K:
                _log.warning("%s: %s water at %.2f K and %.4g Pa lies %.2f K beyond saturation; the saturated "
                             "phase is used", sb.name, phase, temperature, pressure, beyond)
            return params.htpx(p=pressure * pyo.units.Pa, x=x)
    return params.htpx(T=temperature * pyo.units.K, p=pressure * pyo.units.Pa)


def saturation_temperature(sb, pressure: float) -> float:
    from idaes.models.properties.general_helmholtz import HelmholtzThermoExpressions
    return pyo.value(HelmholtzThermoExpressions(sb.params, sb.params).T_sat(pressure * pyo.units.Pa))


def fix_feed(port, *, flow_mol, temperature, pressure, phase, vapor_fraction):
    """Fix a steam or water feed: its enthalpy is that of the DWSIM T, P and phase."""
    t = port.parent_block().flowsheet().time.first()
    sb = port.enth_mol[t].parent_block()
    port.flow_mol[t].fix(flow_mol)
    port.pressure[t].fix(pressure)
    port.enth_mol[t].fix(enthalpy(sb, temperature, pressure, phase, vapor_fraction))


def _add_spec(sb, name: str, expr) -> None:
    states = sb.parent_component()
    states.parent_block().add_component(f"dwsim_{states.local_name}_{name}_spec", pyo.Constraint(expr=expr))


def fix_vapor_fraction(states, vapor_fraction: float) -> None:
    """Specify the vapour fraction of a state: its enthalpy between the saturated phases."""
    vf = float(vapor_fraction)
    for sb in states.values():
        _add_spec(sb, "vapor_fraction", sb.enth_mol
                  == (1.0 - vf) * sb.enth_mol_sat_phase["Liq"] + vf * sb.enth_mol_sat_phase["Vap"])


def fix_temperature(states, temperature: float, phase: str) -> None:
    """Specify the temperature of a single-phase state.

    At saturation the temperature does not define the enthalpy; a DWSIM temperature that
    is the saturation temperature then specifies the saturated ``phase``.
    """
    for sb in states.values():
        g = sb.dwsim_guess
        if (g.pressure < pyo.value(sb.params.pressure_crit)
                and abs(saturation_temperature(sb, g.pressure) - temperature) < SATURATION_TOL_K):
            fix_vapor_fraction(states, 0.0 if phase == LIQUID else 1.0)
            return
        _add_spec(sb, "temperature", sb.temperature == temperature * pyo.units.K)


def close_loop(arc, *, flow_mol, mole_frac=None, pressure=None):
    """Fix the amount of water circulating in a closed loop (see :func:`runtime.close_loop`)."""
    arc.expanded_block.flow_mol_equality.deactivate()
    for v in arc.destination.flow_mol.values():
        v.fix(flow_mol)
    if pressure is not None:
        arc.expanded_block.pressure_equality.deactivate()
        for v in arc.destination.pressure.values():
            v.fix(pressure)


def seed(sb) -> None:
    """Write the DWSIM state into the free variables of a steam state block."""
    g = sb.dwsim_guess
    for var, value in ((sb.flow_mol, g.flow_mol), (sb.pressure, g.pressure)):
        if not var.fixed:
            var.set_value(value, skip_validation=True)
    if not sb.enth_mol.fixed:
        sb.enth_mol.set_value(enthalpy(sb, g.temperature, g.pressure, g.phase, g.vapor_fraction))

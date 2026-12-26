"""Turn a DWSIM :class:`~dwsim2idaes.ir.Flowsheet` into an IDAES model script."""
from __future__ import annotations

import functools
import math
import pprint
import re
from copy import copy
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple, Union

from . import __version__
from .density import liquid_molar_volume
from .ir import Flowsheet, Reaction, Stream, Unit, sanitize
from .packages import with_used_packages
from .reactors_eq import equilibrium_reactor
from .shortcut import shortcut_column
from .thermo import SUPPORTED_PACKAGES, ThermoError, thermo_spec
from .kinetics import REACTORS as KINETIC_REACTORS, blocker as kinetic_blocker, kinetic_reactor
from . import purefluid

# units that only pass a material stream through (tear/recycle blocks)
PASSTHROUGH = {"Recycle"}
# objects that carry no material and are ignored (unless translate_controllers=True)
LOGICAL = {
    "Adjust", "Spec", "EnergyRecycle", "PIDController", "PythonController", "LevelGauge",
    "AnalogGauge", "DigitalGauge", "Input", "Switch", "ControllerBlock",
}


# A stream counts as single-phase when the other phase holds less than this molar
# fraction (flash outlets in DWSIM are saturated only to the flash tolerance).
PHASE_TOL = 1e-4
# A feed whose DWSIM vapour fraction lies strictly inside (TWO_PHASE_FEED_VF,
# 1 - TWO_PHASE_FEED_VF) is fixed by its vapour fraction instead of its
# temperature: near a bubble or dew point the phase split, and so the enthalpy,
# is far more sensitive to T than the small bubble-point offset between models.
# Not when DWSIM found a second liquid or a solid: that vapour fraction is not
# one a vapour-liquid model can reproduce.
TWO_PHASE_FEED_VF = 1e-6
# A pump keeps the liquid volume of the converted property package when that agrees
# with the density DWSIM saved to within this relative difference.
PUMP_DENSITY_TOL = 0.01
# DWSIM's simplex search returns a conversion that no reactant limits as the
# requested value to rounding error; a larger gap means it was lowered.
CONVERSION_TOL = 1e-6
# A reactant counts as used up when less than the first share of it is left. The second
# is what the model leaves: a mole fraction of zero lies on its bound and has no logarithm.
REACTANT_GONE = 1e-4
REACTANT_LEFT = 1e-6


class ConversionError(Exception):
    """The flowsheet cannot be converted; ``problems`` lists the reasons."""

    def __init__(self, problems: List[str]):
        self.problems = list(problems)
        super().__init__("; ".join(self.problems))


@dataclass
class UnitPlan:
    key: str
    tag: str
    kind: str
    idaes: str = ""
    build: List[str] = field(default_factory=list)
    specs: List[str] = field(default_factory=list)
    in_ports: Dict[int, str] = field(default_factory=dict)
    out_ports: Dict[int, str] = field(default_factory=dict)
    init: List[str] = field(default_factory=list)
    internal_arcs: List[Tuple[str, str, str]] = field(default_factory=list)
    duty: Optional[dict] = None
    # further duties under their own name, for units that have more than one
    duties: Dict[str, dict] = field(default_factory=dict)
    # guesses for states inside the unit: block path -> (streams in, T, P, vapour, liquid)
    internal: Dict[str, dict] = field(default_factory=dict)     # "pressure" only if it is not the outlets'


@dataclass
class Conversion:
    code: str
    flowsheet: Flowsheet
    thermo: dict
    streams: Dict[str, dict]
    units: List[UnitPlan]
    notes: List[str]
    cut_units: List[str]
    ignored_units: List[str]
    thermo_packages: Dict[str, dict] = field(default_factory=dict)
    reactions: Dict[str, dict] = field(default_factory=dict)
    columns: Dict[str, dict] = field(default_factory=dict)      # unit key -> column data
    # Recycle blocks that were not closed (see column_convert.unsteady_recycles): tag -> reason
    open_recycles: Dict[str, str] = field(default_factory=dict)
    # converted units whose saved DWSIM streams do not close the mass balance:
    # unit tag -> (mass out - mass in) / max(mass in, mass out)
    reference_imbalance: Dict[str, float] = field(default_factory=dict)

    def summary(self) -> str:
        if len(self.thermo_packages) > 1:
            models = ", ".join(f"{k}:{v['model']}" for k, v in self.thermo_packages.items())
            pkg_str = f"property models [{models}]"
        else:
            pkg_str = f"property model {self.thermo['model']}"
        n_streams = sum(bool(s.get("ports")) for s in self.streams.values())
        lines = [f"{len(self.units)} unit operations, {n_streams} material streams, "
                 f"{len(self.thermo['components'])} compounds, {pkg_str}"]
        for u in self.units:
            lines.append(f"  {u.tag:<24} {u.kind:<20} -> {u.idaes}")
        for n in self.notes:
            lines.append(f"  note: {n}")
        return "\n".join(lines)


def _num(x: float) -> str:
    return repr(float(f"{float(x):.12g}"))


class _Ctx:
    def __init__(self, fs: Flowsheet, phase_mode: str = "auto",
                 pkg_key_of: Optional[Dict[str, str]] = None,
                 default_pkg_key: str = "",
                 key_of: Optional[Dict[str, str]] = None):
        self.fs = fs
        self.notes: List[str] = []
        self.kinetics: Dict[str, dict] = {}     # kinetic reactors: unit key -> rate laws, mesh, start profile
        self.pipe_curves = {}                   # Pipe id -> checked, bounded OpenFOAM pressure curve
        self.imports: set = set()
        self.phase_mode = phase_mode
        self.pkg_key_of = pkg_key_of or {}
        self.default_pkg_key = default_pkg_key
        self.key_of = key_of or {n: c.key for n, c in fs.compounds.items()}
        self.thermo_packages: Dict[str, dict] = {}      # set by convert() before the handlers run
        # set of (pkg_key, phase_mode) tuples needed in build_model()
        self.phase_sets: set = set()
        self.pure = purefluid.PurePlan()
        self.loop_pressure: Dict[str, float] = {}       # closed loops without a pressure level
        self.reactions: Dict[str, dict] = {}
        self.thermo_packages: Dict[str, dict] = {}      # set by convert() before the handlers run
        self.columns: Dict[str, dict] = {}              # unit key -> data of its MeshColumn
        flows = [s.flow_mol for s in fs.streams.values() if math.isfinite(s.flow_mol)]
        self.fmax = max(flows + [1e-30])

    # -- property block naming ----------------------------------------------
    def pkg_key_for(self, package_id: str) -> str:
        if package_id and package_id in self.pkg_key_of:
            return self.pkg_key_of[package_id]
        return self.default_pkg_key

    def _props_attr(self, pkg_key: str, mode: str) -> str:
        suffix = {"VLE": "", "Vap": "_vap", "Liq": "_liq"}[mode]
        if not pkg_key:
            return f"m.fs.props{suffix}"
        return f"m.fs.props_{pkg_key}{suffix}"

    # -- phase set selection ------------------------------------------------
    def label(self, s: Stream) -> str:
        """'V', 'L', '2' (two-phase) or '' (negligible flow) from the DWSIM result."""
        if not (s.flow_mol > 1e-9 * self.fmax):
            return ""
        if s.vapor_fraction >= 1.0 - PHASE_TOL:
            return "V"
        if s.vapor_fraction <= PHASE_TOL:
            return "L"
        return "2"

    def pseudo_critical(self, s: Stream) -> Tuple[float, float]:
        tc = sum(x * self.fs.compounds[n].tc for n, x in s.z.items() if n in self.fs.compounds)
        pc = sum(x * self.fs.compounds[n].pc for n, x in s.z.items() if n in self.fs.compounds)
        return tc, pc

    def supercritical(self, s: Stream) -> bool:
        tc, pc = self.pseudo_critical(s)
        return s.pressure > pc or s.temperature > tc

    def props(self, streams: List[Optional[Stream]], force_vle: bool = False,
              package_id: str = "", pure: bool = False) -> str:
        """Property block for a unit, chosen from the phases DWSIM found.

        ``pure``: the unit can work with a package of one compound, so a pure fluid
        that boils or condenses there may get one (see :mod:`purefluid`).
        """
        ss = [s for s in streams if s is not None]
        if not package_id:
            for s in ss:
                if s.package_id and s.package_id in self.pkg_key_of:
                    package_id = s.package_id
                    break
        pkg_key = self.pkg_key_for(package_id)
        own = purefluid.package_for(self, ss, pkg_key, saturated=force_vle, pure=pure)
        if own:
            return own
        labels = {self.label(s) for s in ss} - {""}
        if force_vle or self.phase_mode == "vle" or "2" in labels or not labels:
            mode = "VLE"
        elif labels == {"V"}:
            mode = "Vap"
        elif labels == {"L"}:
            mode = "Liq"
        elif all(s.pressure > self.pseudo_critical(s)[1] for s in ss if self.label(s)):
            mode = "Vap"          # above the critical pressure there is one fluid root
        else:
            mode = "VLE"
        self.phase_sets.add((pkg_key, mode))
        return self._props_attr(pkg_key, mode)

    def unit_props(self, u: Unit, force_vle: bool = False) -> str:
        ss = [self.fs.streams[i] for i in list(u.inlets.values()) + list(u.outlets.values())]
        force_vle = force_vle or purefluid.isentropic_point_is_wet(self, u)
        return self.props(ss, force_vle, package_id=u.package_id, pure=u.kind in purefluid.SUPPORTED_KINDS)

    def unit_thermo(self, u: Unit) -> Optional[dict]:
        """Translated property data of the package ``unit_props`` picks for a unit."""
        ids = [u.package_id] + [self.fs.streams[i].package_id
                                for i in list(u.inlets.values()) + list(u.outlets.values())]
        pid = next((i for i in ids if i in self.pkg_key_of), "")
        return self.thermo_packages.get(self.pkg_key_for(pid) or "default")

    def efficiency(self, u: Unit, name: str, default: float) -> float:
        """An efficiency stored in percent, as a fraction."""
        pct = self.f(u, name)
        if math.isfinite(pct) and pct > 0.0:
            return pct / 100.0
        self.note(f"{u.kind} '{u.tag}': the file has no usable efficiency ({name}); {default:g} % is assumed")
        return default / 100.0

    def note(self, msg: str):
        if msg not in self.notes:
            self.notes.append(msg)

    def stream(self, sid: str) -> Stream:
        return self.fs.streams[sid]

    def f(self, unit: Unit, name: str, default: float = float("nan")) -> float:
        v = unit.params.get(name)
        if v is None or isinstance(v, (list, dict)):
            return default
        try:
            x = float(v)
        except ValueError:
            return default
        return default if math.isnan(x) else x

    def s(self, unit: Unit, name: str, default: str = "") -> str:
        v = unit.params.get(name)
        return default if v is None or isinstance(v, (list, dict)) else str(v)

    def energy_power(self, unit: Unit) -> Optional[float]:
        for eid in unit.energy:
            p = self.fs.energy_streams[eid].power
            if math.isfinite(p):
                return p
        return None

    def out_stream(self, unit: Unit, idx: int = 0) -> Optional[Stream]:
        sid = unit.outlets.get(idx)
        return self.fs.streams[sid] if sid else None

    def in_stream(self, unit: Unit, idx: int = 0) -> Optional[Stream]:
        sid = unit.inlets.get(idx)
        return self.fs.streams[sid] if sid else None


def _require(ctx: _Ctx, unit: Unit, n_in: Optional[int] = None, n_out: Optional[int] = None):
    if n_in is not None and len(unit.inlets) != n_in:
        raise ConversionError([f"{unit.kind} '{unit.tag}' has {len(unit.inlets)} connected inlet(s), expected {n_in}"])
    if n_out is not None and len(unit.outlets) != n_out:
        raise ConversionError([f"{unit.kind} '{unit.tag}' has {len(unit.outlets)} connected outlet(s), expected {n_out}"])


# ---------------------------------------------------------------------------
# unit handlers
# ---------------------------------------------------------------------------
def _heater(ctx: _Ctx, u: Unit, cooler: bool = False) -> UnitPlan:
    _require(ctx, u, 1, 1)
    ctx.imports.add("Heater")
    out = ctx.out_stream(u)
    mode = ctx.s(u, "CalcMode", "OutletTemperature")
    vf_spec = ctx.f(u, "OutletVaporFraction", out.vapor_fraction)
    vf_ok = 0.0 <= vf_spec <= 1.0 and abs(vf_spec - out.vapor_fraction) < 1e-3
    p = UnitPlan(u.key, u.tag, u.kind, idaes="Heater")
    props = ctx.unit_props(u, force_vle=(mode == "OutletVaporFraction" and vf_ok))
    p.build.append(f"m.fs.{u.key} = Heater(property_package={props}, has_pressure_change=True)")
    p.in_ports, p.out_ports, p.init = {0: f"{u.key}.inlet"}, {0: f"{u.key}.outlet"}, [u.key]
    eff = ctx.efficiency(u, "Eficiencia", 100.0)
    sign = -1.0 if cooler else 1.0
    dp = ctx.f(u, "DeltaP", 0.0)
    sp = p.specs
    sp.append(f"u.deltaP.fix({_num(-dp)})  # Pa (DWSIM pressure drop {dp:g} Pa)")
    if mode == "OutletTemperature":
        sp.append(f"u.outlet.temperature.fix({_num(ctx.f(u, 'OutletTemperature', out.temperature))})  # K")
    elif mode in ("HeatAdded", "HeatRemoved", "HeatAddedRemoved"):
        q = ctx.f(u, "DeltaQ", 0.0) * 1000.0 * eff * sign
        sp.append(f"u.heat_duty.fix({_num(q)})  # W into the fluid")
    elif mode == "EnergyStream":
        e = ctx.energy_power(u)
        if e is None:
            e = ctx.f(u, "DeltaQ", 0.0) * 1000.0
        sp.append(f"u.heat_duty.fix({_num(e * eff)})  # W, from the attached energy stream")
        if cooler:
            ctx.note(f"cooler '{u.tag}' takes its duty from an energy stream; DWSIM adds that energy "
                     "to the fluid, and so does the converted model")
    elif mode == "TemperatureChange":
        dt = ctx.f(u, "DeltaT", 0.0)
        sp.append(f"rt.fix_temperature_change(u, {_num(dt)})  # K, T_out - T_in")
    elif mode == "OutletVaporFraction" and not vf_ok:
        sp.append(f"u.outlet.temperature.fix({_num(out.temperature)})  # K, DWSIM result")
        ctx.note(f"'{u.tag}' specifies an outlet vapour fraction of "
                 f"{ctx.f(u, 'OutletVaporFraction', float('nan')):g} but the DWSIM result has "
                 f"{out.vapor_fraction:.4g}; the outlet temperature is fixed at the DWSIM result instead")
    elif mode == "OutletVaporFraction":
        vf = ctx.f(u, "OutletVaporFraction", out.vapor_fraction)
        sp.append(f"rt.fix_outlet_vapor_fraction(u, {_num(vf)})")
        if vf <= 0.0 or vf >= 1.0:
            ctx.note(f"'{u.tag}' specifies a saturated outlet (vapour fraction {vf:g}); the converted "
                     f"model sets the outlet temperature to the {'dew' if vf >= 1 else 'bubble'} point")
    else:
        raise ConversionError([f"{u.kind} '{u.tag}': calculation mode '{mode}' is not supported"])
    dq = ctx.f(u, "DeltaQ")
    if math.isfinite(dq):
        p.duty = {"unit": u.key, "var": "heat_duty", "dwsim": dq * 1000.0, "sign": sign, "efficiency": eff}
        if mode == "EnergyStream" and cooler:
            p.duty["sign"] = 1.0
    return p


def _cooler(ctx: _Ctx, u: Unit) -> UnitPlan:
    return _heater(ctx, u, cooler=True)


def _valve(ctx: _Ctx, u: Unit) -> UnitPlan:
    _require(ctx, u, 1, 1)
    ctx.imports.update({"PressureChanger", "ThermodynamicAssumption"})
    p = UnitPlan(u.key, u.tag, u.kind, idaes="PressureChanger (isenthalpic)")
    p.build.append(
        f"m.fs.{u.key} = PressureChanger(property_package={ctx.unit_props(u)}, compressor=False,\n"
        f"        thermodynamic_assumption=ThermodynamicAssumption.adiabatic)")
    p.in_ports, p.out_ports, p.init = {0: f"{u.key}.inlet"}, {0: f"{u.key}.outlet"}, [u.key]
    mode = ctx.s(u, "CalcMode", "OutletPressure")
    out = ctx.out_stream(u)
    if mode == "DeltaP":
        p.specs.append(f"u.deltaP.fix({_num(-ctx.f(u, 'DeltaP', 0.0))})  # Pa")
    else:
        pout = ctx.f(u, "OutletPressure", out.pressure)
        if mode != "OutletPressure":
            pout = out.pressure
            ctx.note(f"valve '{u.tag}' uses a Kv/Cv model ({mode}); the outlet pressure is fixed at the "
                     "DWSIM result instead")
        p.specs.append(f"u.outlet.pressure.fix({_num(pout)})  # Pa")
    return p


def _orifice_plate(ctx: _Ctx, u: Unit) -> UnitPlan:
    _require(ctx, u, 1, 1)
    ctx.imports.update({"PressureChanger", "ThermodynamicAssumption"})
    p = UnitPlan(u.key, u.tag, u.kind, idaes="PressureChanger (isenthalpic orifice)")
    p.build.append(
        f"m.fs.{u.key} = PressureChanger(property_package={ctx.unit_props(u)}, compressor=False,\n"
        f"        thermodynamic_assumption=ThermodynamicAssumption.adiabatic)")
    p.in_ports, p.out_ports, p.init = {0: f"{u.key}.inlet"}, {0: f"{u.key}.outlet"}, [u.key]
    inl, out = ctx.in_stream(u), ctx.out_stream(u)
    dp = ctx.f(u, "OverallPressureDrop")
    if not math.isfinite(dp):
        dp = ctx.f(u, "OrificePressureDrop")
    if math.isfinite(dp) and dp >= 0.0 and abs((inl.pressure - dp) - out.pressure) <= max(1.0, 0.02 * inl.pressure):
        p.specs.append(f"u.deltaP.fix({_num(-dp)})  # Pa (orifice permanent pressure drop)")
    else:
        p.specs.append(f"u.outlet.pressure.fix({_num(out.pressure)})  # Pa (DWSIM orifice result)")
    ctx.note(f"orifice plate '{u.tag}': permanent pressure drop is fixed from the DWSIM ISO-5167 result")
    return p


def _pump(ctx: _Ctx, u: Unit) -> UnitPlan:
    _require(ctx, u, 1, 1)
    ctx.imports.add("Pump")
    p = UnitPlan(u.key, u.tag, u.kind, idaes="Pump")
    p.build.append(f"m.fs.{u.key} = Pump(property_package={ctx.unit_props(u)})")
    p.in_ports, p.out_ports, p.init = {0: f"{u.key}.inlet"}, {0: f"{u.key}.outlet"}, [u.key]
    eff = ctx.efficiency(u, "Eficiencia", 75.0)
    mode = ctx.s(u, "CalcMode", "Delta_P")
    out, inl = ctx.out_stream(u), ctx.in_stream(u)
    p.specs.append(f"u.efficiency_pump.fix({_num(eff)})")
    if mode == "Delta_P":
        p.specs.append(f"u.deltaP.fix({_num(ctx.f(u, 'DeltaP', out.pressure - inl.pressure))})  # Pa")
    elif mode == "OutletPressure":
        p.specs.append(f"u.outlet.pressure.fix({_num(ctx.f(u, 'Pout', out.pressure))})  # Pa")
    else:
        p.specs.append(f"u.outlet.pressure.fix({_num(out.pressure)})  # Pa")
        ctx.note(f"pump '{u.tag}' is specified by {mode}; the outlet pressure is fixed at the DWSIM "
                 "result instead")
    _pump_volume(ctx, u, p, eff)
    dq = ctx.f(u, "DeltaQ")
    if math.isfinite(dq):
        p.duty = {"unit": u.key, "var": "work_mechanical", "dwsim": dq * 1000.0}
    return p


def _pump_volume(ctx: _Ctx, u: Unit, p: UnitPlan, eff: float) -> None:
    """Let the pump use the density DWSIM used for its power.

    DWSIM: power = dP * mass flow / (rho * efficiency), where rho is a density saved
    with the inlet stream: that of its liquid phase, in files up to DWSIM 6 that of
    the whole stream (a trace of vapour already lowers it by some percent). Depending
    on the package options it is a cubic-EoS, Rackett, COSTALD or correlation value,
    so no single formula reproduces it, while the file holds the number itself. The
    model's own volume is scaled by the ratio at the DWSIM state, which keeps its
    dependence on temperature, pressure and composition for other operating points.
    """
    inl, out = ctx.in_stream(u), ctx.out_stream(u)
    spec = ctx.unit_thermo(u)
    mw = sum(x * ctx.fs.compounds[n].mw for n, x in inl.z.items() if n in ctx.fs.compounds) / 1000.0
    if spec is None or not ctx.label(inl) or not mw > 0.0:
        return
    # the IDAES pump takes the volume at its outlet
    v = liquid_molar_volume(spec, {ctx.key_of[n]: x for n, x in inl.z.items() if n in ctx.key_of},
                            out.temperature, out.pressure)
    if v is None:
        ctx.note(f"pump '{u.tag}': the liquid volume of the {spec['model']} model could not be compared with the "
                 "density DWSIM saved, so the power can differ from DWSIM")
        return
    saved = [d for d in (inl.liquid_density, inl.density) if math.isfinite(d) and d > 0.0]
    if not saved:
        ctx.note(f"pump '{u.tag}': the file holds no liquid density for its inlet; the power follows the "
                 f"{spec['model']} liquid volume ({mw / v:.4g} kg/m3) and can differ from DWSIM")
        return
    power = ctx.f(u, "DeltaQ") * 1000.0 * eff
    implied = (out.pressure - inl.pressure) * inl.flow_mass / power if power > 0.0 else saved[0]
    rho = min(saved, key=lambda d: abs(d - implied))
    if abs(implied / rho - 1.0) > PUMP_DENSITY_TOL:
        ctx.note(f"pump '{u.tag}': the saved power belongs to a density of {implied:.4g} kg/m3, not to the "
                 f"{rho:.4g} kg/m3 saved with its inlet; the converted model follows the saved density, so its "
                 "power deviates from the saved one")
    ratio = (mw / rho) / v
    if abs(ratio - 1.0) <= PUMP_DENSITY_TOL:
        return
    p.specs.append(f"rt.scale_pump_volume(u, {_num(ratio)})  # DWSIM: {rho:.6g} kg/m3")
    ctx.note(f"pump '{u.tag}': DWSIM takes the density saved with the inlet for the power, {rho:.4g} kg/m3; the "
             f"{spec['model']} model gives {mw / v:.4g} kg/m3; the pump's liquid volume is scaled by "
             f"{ratio:.4f} (calibrated on the DWSIM result), so its power check does not test the density")


def _compressor(ctx: _Ctx, u: Unit, expander: bool = False) -> UnitPlan:
    _require(ctx, u, 1, 1)
    ctx.imports.update({"PressureChanger", "ThermodynamicAssumption"})
    what = "expander" if expander else "compressor"
    p = UnitPlan(u.key, u.tag, u.kind, idaes=f"PressureChanger (isentropic {what})")
    p.build.append(
        f"m.fs.{u.key} = PressureChanger(property_package={ctx.unit_props(u)}, compressor={not expander},\n"
        f"        thermodynamic_assumption=ThermodynamicAssumption.isentropic)")
    p.in_ports, p.out_ports, p.init = {0: f"{u.key}.inlet"}, {0: f"{u.key}.outlet"}, [u.key]
    eff = ctx.efficiency(u, "AdiabaticEfficiency", 75.0)
    if ctx.s(u, "ProcessPath", "Adiabatic") != "Adiabatic":
        ctx.note(f"{what} '{u.tag}' follows a polytropic path in DWSIM; the converted model uses the "
                 "equivalent adiabatic (isentropic) efficiency stored in the file")
    mode = ctx.s(u, "CalcMode", "OutletPressure")
    out = ctx.out_stream(u)
    sign = -1.0 if expander else 1.0
    p.specs.append(f"u.efficiency_isentropic.fix({_num(eff)})")
    if mode == "OutletPressure":
        p.specs.append(f"u.outlet.pressure.fix({_num(ctx.f(u, 'POut', out.pressure))})  # Pa")
    elif mode == "Delta_P":
        p.specs.append(f"u.deltaP.fix({_num(sign * ctx.f(u, 'DeltaP', 0.0))})  # Pa")
    elif mode in ("PowerRequired", "PowerGenerated", "EnergyStream"):
        w = ctx.f(u, "DeltaQ", 0.0) * 1000.0
        if mode == "EnergyStream" and ctx.energy_power(u) is not None:
            w = ctx.energy_power(u)
        p.specs.append(f"u.work_mechanical.fix({_num(sign * w)})  # W")
    else:
        p.specs.append(f"u.outlet.pressure.fix({_num(out.pressure)})  # Pa")
        ctx.note(f"{what} '{u.tag}' is specified by {mode}; the outlet pressure is fixed at the DWSIM "
                 "result instead")
    dq = ctx.f(u, "DeltaQ")
    if math.isfinite(dq):
        # DWSIM stores the power an expander generates, IDAES the work done on the fluid
        p.duty = {"unit": u.key, "var": "work_mechanical", "dwsim": dq * 1000.0, "sign": sign}
    return p


def _expander(ctx: _Ctx, u: Unit) -> UnitPlan:
    return _compressor(ctx, u, expander=True)


def _mixer_build(ctx: _Ctx, key: str, n_in: int, behaviour: str, props: str) -> Tuple[List[str], List[str], List[str]]:
    """Return (build lines, spec lines, inlet names) for a Mixer."""
    ctx.imports.update({"Mixer", "MomentumMixingType"})
    names = [f"inlet_{i + 1}" for i in range(n_in)]
    specs: List[str] = []
    if n_in == 1:
        mom = "equality"
    elif behaviour == "Minimum":
        mom = "minimize"
    else:
        mom = "none"
        specs.append(f"rt.set_mixer_pressure(m.fs.{key}, {behaviour.lower()!r})")
    build = [f"m.fs.{key} = Mixer(property_package={props}, inlet_list={names!r},\n"
             f"        momentum_mixing_type=MomentumMixingType.{mom})"]
    return build, specs, names


def _mixer(ctx: _Ctx, u: Unit) -> UnitPlan:
    _require(ctx, u, None, 1)
    if not u.inlets:
        raise ConversionError([f"Mixer '{u.tag}' has no inlet"])
    p = UnitPlan(u.key, u.tag, u.kind, idaes="Mixer")
    behaviour = ctx.s(u, "PressureCalculation", "Minimum")
    idxs = sorted(u.inlets)
    build, specs, names = _mixer_build(ctx, u.key, len(idxs), behaviour, ctx.unit_props(u))
    p.build, p.specs = build, [s.replace(f"m.fs.{u.key}", "u") for s in specs]
    p.in_ports = {i: f"{u.key}.{n}" for i, n in zip(idxs, names)}
    p.out_ports, p.init = {0: f"{u.key}.outlet"}, [u.key]
    return p


def _splitter(ctx: _Ctx, u: Unit) -> UnitPlan:
    _require(ctx, u, 1, None)
    idxs = sorted(u.outlets)
    if not idxs:
        raise ConversionError([f"Splitter '{u.tag}' has no outlet"])
    ctx.imports.update({"Separator", "SplittingType"})
    p = UnitPlan(u.key, u.tag, u.kind, idaes="Separator (total flow split)")
    names = [f"outlet_{i + 1}" for i in idxs]
    p.build.append(
        f"m.fs.{u.key} = Separator(property_package={ctx.unit_props(u)}, outlet_list={names!r},\n"
        f"        split_basis=SplittingType.totalFlow, ideal_separation=False)")
    p.in_ports, p.init = {0: f"{u.key}.inlet"}, [u.key]
    p.out_ports = {i: f"{u.key}.{n}" for i, n in zip(idxs, names)}
    mode = ctx.s(u, "OperationMode", "SplitRatios")
    inl = ctx.in_stream(u)
    ratios = _split_ratios(u)
    for k, (i, n) in enumerate(zip(idxs[:-1], names[:-1])):
        out = ctx.stream(u.outlets[i])
        if mode == "SplitRatios" and i < len(ratios) and math.isfinite(ratios[i]):
            p.specs.append(f"u.split_fraction[0, {n!r}].fix({_num(ratios[i])})")
            saved = out.flow_mol / inl.flow_mol if inl.flow_mol > 0.0 else ratios[i]
            if math.isfinite(saved) and abs(saved - ratios[i]) > REFERENCE_MASS_TOL:
                ctx.note(f"splitter '{u.tag}': the specified split ratio {ratios[i]:g} for '{out.tag}' is used, "
                         f"but the saved streams have {saved:.4g}")
        elif mode == "StreamMassFlowSpec":
            w = ctx.f(u, "StreamFlowSpec" if k == 0 else "Stream2FlowSpec", out.flow_mass)
            p.specs.append(f"rt.fix_outlet_mass_flow(u, {n!r}, {_num(w)})  # kg/s")
        elif mode == "StreamMoleFlowSpec":
            w = ctx.f(u, "StreamFlowSpec" if k == 0 else "Stream2FlowSpec", out.flow_mol)
            p.specs.append(f"u.{n}.flow_mol.fix({_num(w)})  # mol/s")
        else:
            frac = out.flow_mol / inl.flow_mol if inl.flow_mol else 0.0
            p.specs.append(f"u.split_fraction[0, {n!r}].fix({_num(frac)})  # from the DWSIM result")
            ctx.note(f"splitter '{u.tag}': no usable specification for outlet '{out.tag}' (mode {mode}); the "
                     "split fraction is taken from the DWSIM result")
    return p


def _split_ratios(u: Unit) -> List[float]:
    """Split ratios by outlet connector. DWSIM loads the ``SplitRatios`` list;
    ``Ratios`` repeats it as one comma-separated string. The last connected outlet
    gets the rest, whatever its stored ratio says."""
    raw = u.params.get("SplitRatios") or u.params.get("Ratios") or []
    if isinstance(raw, str):
        raw = raw.split(",")
    out = []
    for r in raw:
        try:
            out.append(float(r))
        except (TypeError, ValueError):
            out.append(float("nan"))
    return out


# DWSIM unit names of the component separator's flow specifications -> SI
_LB = 0.45359237            # kg
_FLOW_UNITS = {
    "MolarFlow": {
        "": 1.0, "mol/s": 1.0, "mol/min": 1 / 60, "mol/h": 1 / 3600, "mol/d": 1 / 86400,
        "kmol/s": 1e3, "kmol/min": 1e3 / 60, "kmol/h": 1e3 / 3600, "kmol/d": 1e3 / 86400,
        "lbmol/s": 1e3 * _LB, "lbmol/min": 1e3 * _LB / 60, "lbmol/h": 1e3 * _LB / 3600,
        "lbmol/d": 1e3 * _LB / 86400,
    },
    "MassFlow": {
        "": 1.0, "kg/s": 1.0, "kg/min": 1 / 60, "kg/h": 1 / 3600, "kg/d": 1 / 86400,
        "g/s": 1e-3, "g/min": 1e-3 / 60, "g/h": 1e-3 / 3600, "g/d": 1e-3 / 86400,
        "t/h": 1e3 / 3600, "t/d": 1e3 / 86400,
        "lb/s": _LB, "lb/min": _LB / 60, "lb/h": _LB / 3600, "lb/d": _LB / 86400,
        "lbm/s": _LB, "lbm/min": _LB / 60, "lbm/h": _LB / 3600, "lbm/d": _LB / 86400,
    },
}


def _flow_unit_factor(u: Unit, kind: str, unit: str, value: float) -> float:
    """SI value of one ``unit``. An empty unit is SI; nothing is nothing in any unit."""
    factor = _FLOW_UNITS[kind].get(unit.strip().lower())
    if factor is None:
        if value == 0.0:
            return 1.0
        raise ConversionError([f"ComponentSeparator '{u.tag}': the unit '{unit}' of a {kind} "
                               "specification is not known"])
    return factor


def _component_separator(ctx: _Ctx, u: Unit) -> UnitPlan:
    _require(ctx, u, 1, 2)
    idxs = sorted(u.outlets)
    if set(idxs) != {0, 1}:
        raise ConversionError([f"ComponentSeparator '{u.tag}' must have outlets 0 and 1 connected"])
    ctx.imports.update({"Separator", "SplittingType", "EnergySplittingType"})
    p = UnitPlan(u.key, u.tag, u.kind, idaes="Separator (component flow split)")
    props = ctx.unit_props(u)
    names = ["outlet_1", "outlet_2"]
    p.build.append(
        f"m.fs.{u.key} = Separator(property_package={props}, outlet_list={names!r},\n"
        f"        split_basis=SplittingType.componentFlow, ideal_separation=False,\n"
        f"        energy_split_basis=EnergySplittingType.equal_temperature)")
    p.in_ports, p.init = {0: f"{u.key}.inlet"}, [u.key]
    p.out_ports = {0: f"{u.key}.outlet_1", 1: f"{u.key}.outlet_2"}

    inl = ctx.in_stream(u)
    out0, out1 = ctx.out_stream(u, 0), ctx.out_stream(u, 1)
    spec_idx = int(ctx.f(u, "SpecifiedStreamIndex", 0.0) or 0)
    target_out = "outlet_1" if spec_idx == 0 else "outlet_2"

    raw_specs = u.params.get("SeparationSpecs")
    by_comp: Dict[str, dict] = {}
    if isinstance(raw_specs, list):
        for item in raw_specs:
            if isinstance(item, dict) and item.get("CompID"):
                by_comp[item["CompID"]] = item

    used_fallback = False
    for cname, ckey in ctx.key_of.items():
        sp_rec = by_comp.get(cname)
        if sp_rec is not None:
            kind = str(sp_rec.get("SepSpec", "PercentInletMolarFlow"))
            try:
                val = float(sp_rec.get("SpecValue", 0.0))
            except (TypeError, ValueError):
                val = float("nan")
            if kind in ("PercentInletMolarFlow", "PercentInletMassFlow") and math.isfinite(val):
                frac = min(max(val / 100.0, 1e-8), 1.0 - 1e-8)
                p.specs.append(f"u.split_fraction[0, {target_out!r}, {ckey!r}].fix({_num(frac)})")
                continue
            if kind in ("MolarFlow", "MassFlow") and math.isfinite(val):
                val *= _flow_unit_factor(u, kind, str(sp_rec.get("SpecUnit", "")), val)
                if val == 0.0:
                    # the same floor as a 0 % specification: a mole fraction cannot be exactly 0
                    p.specs.append(f"u.split_fraction[0, {target_out!r}, {ckey!r}].fix(1e-08)")
                    continue
            if kind == "MolarFlow" and math.isfinite(val):
                p.specs.append(f"rt.fix_component_molar_flow(u, {target_out!r}, {ckey!r}, {_num(val)})  # mol/s")
                continue
            if kind == "MassFlow" and math.isfinite(val):
                p.specs.append(f"rt.fix_component_mass_flow(u, {target_out!r}, {ckey!r}, {_num(val)})  # kg/s")
                continue
        # Fallback: compute component molar split from converged DWSIM outlet flows
        fin = inl.flow_mol * inl.z.get(cname, 0.0)
        fout = (out0 if spec_idx == 0 else out1).flow_mol * (out0 if spec_idx == 0 else out1).z.get(cname, 0.0)
        frac = min(max(fout / fin, 1e-8), 1.0 - 1e-8) if fin > 1e-12 else 0.5
        p.specs.append(f"u.split_fraction[0, {target_out!r}, {ckey!r}].fix({_num(frac)})  # from DWSIM result")
        used_fallback = True
    if used_fallback:
        ctx.note(f"component separator '{u.tag}': missing component specs were inferred from converged DWSIM outlet flows")
    return p


def _tank(ctx: _Ctx, u: Unit) -> UnitPlan:
    _require(ctx, u, None, 1)
    idxs = sorted(u.inlets)
    if not idxs:
        raise ConversionError([f"Tank '{u.tag}' has no inlet"])
    ctx.imports.add("Heater")
    props = ctx.unit_props(u)
    p = UnitPlan(u.key, u.tag, u.kind, idaes="Heater (steady-state tank)")
    p.build.append(f"m.fs.{u.key} = Heater(property_package={props}, has_pressure_change=True)")
    if len(idxs) > 1:
        mk = u.key + "_mix"
        build, specs, names = _mixer_build(ctx, mk, len(idxs), "Minimum", props)
        p.build = build + p.build
        p.specs += specs
        p.in_ports = {i: f"{mk}.{n}" for i, n in zip(idxs, names)}
        p.internal_arcs.append((u.key + "_feed", f"{mk}.outlet", f"{u.key}.inlet"))
        p.init = [mk, u.key]
        p.idaes = "Mixer + Heater (steady-state tank)"
    else:
        p.in_ports = {idxs[0]: f"{u.key}.inlet"}
        p.init = [u.key]
    p.out_ports = {0: f"{u.key}.outlet"}
    dp = ctx.f(u, "DeltaP", 0.0)
    dq = ctx.f(u, "DeltaQ", 0.0)
    p.specs.append(f"u.deltaP.fix({_num(-dp)})  # Pa")
    p.specs.append(f"u.heat_duty.fix({_num(dq * 1000.0)})  # W (steady-state tank)")
    return p


def _pipe(ctx: _Ctx, u: Unit) -> UnitPlan:
    _require(ctx, u, 1, 1)
    ctx.imports.add("Heater")
    inl, out = ctx.in_stream(u), ctx.out_stream(u)
    p = UnitPlan(u.key, u.tag, u.kind, idaes="Heater (pipe ΔP + thermal duty)")
    p.build.append(f"m.fs.{u.key} = Heater(property_package={ctx.unit_props(u)}, has_pressure_change=True)")
    p.in_ports, p.out_ports, p.init = {0: f"{u.key}.inlet"}, {0: f"{u.key}.outlet"}, [u.key]
    curve = ctx.pipe_curves.get(u.id)
    if curve is None:
        dp_actual = out.pressure - inl.pressure
        p.specs.append(f"u.deltaP.fix({_num(dp_actual)})  # Pa (from converged DWSIM pipe hydraulics)")
        ctx.note(f"pipe '{u.tag}': hydraulic pressure drop and thermal profile are mapped to fixed ΔP and duty/Tout")
    else:
        p.idaes = "Heater (OpenFOAM pressure curve)"
        p.build.extend(curve.model_lines(u.key, inl.flow_mol))
        ctx.note(f"pipe '{u.tag}': OpenFOAM smooth-pipe drop {curve.drop_pa:.7g} Pa × "
                 f"(F/F0)^{curve.exponent:.6g} on [{curve.lower:g}, {curve.upper:g}], "
                 f"maximum fit error {100 * curve.max_error:.4g}%. D={curve.diameter_m:g} m, "
                 f"L={curve.length_m:g} m. Frozen inlet composition, density {curve.density_kg_m3:g} kg/m3, "
                 f"viscosity {curve.viscosity_pa_s:g} Pa s.")
    calc_hb = ctx.s(u, "CalculateHeatBalance", "false").lower() == "true"
    dq = ctx.f(u, "DeltaQ")
    if calc_hb and math.isfinite(dq):
        p.specs.append(f"u.heat_duty.fix({_num(dq * 1000.0)})  # W")
        p.duty = {"unit": u.key, "var": "heat_duty", "dwsim": dq * 1000.0}
    elif math.isfinite(out.temperature) and abs(out.temperature - inl.temperature) > 1e-4:
        p.specs.append(f"u.outlet.temperature.fix({_num(out.temperature)})  # K (from DWSIM pipe result)")
    else:
        p.specs.append("u.heat_duty.fix(0.0)  # adiabatic pipe")
    return p


def _reached_conversion(u: Unit, rxn: Reaction) -> Optional[float]:
    """Conversion (0 to 1) of the base reactant DWSIM saved for ``rxn``."""
    raw = u.params.get("ReactionConversions")
    for item in raw if isinstance(raw, list) else []:
        if isinstance(item, dict) and item.get("ID") == rxn.id:
            try:
                val = float(item.get("text", "nan"))
            except ValueError:
                return None
            if -1e-9 <= val <= 1.0 + 1e-9:
                return min(max(val, 0.0), 1.0)
    return None


def _conversion(ctx: _Ctx, u: Unit, rxn: Reaction) -> float:
    """Fractional conversion of the base reactant to use for ``rxn``.

    The expression is the specification, always in percent. DWSIM lowers the
    conversion when another reactant runs out, and an expression may depend on
    temperature; the conversion it actually reached is then the one to reproduce.
    """
    where = f"Reactor_Conversion '{u.tag}': reaction '{rxn.name}'"
    try:
        spec = float(rxn.expression) / 100.0
    except ValueError:
        spec = float("nan")
    reached = _reached_conversion(u, rxn)
    if math.isfinite(spec):
        if not 0.0 <= spec <= 1.0:
            raise ConversionError([f"{where} has a conversion of {rxn.expression} %, outside 0 to 100 %"])
        if reached is None or abs(reached - spec) <= CONVERSION_TOL:
            return spec
        ctx.note(f"{where} specifies {100 * spec:g} % conversion of {rxn.base_reactant} but DWSIM reached "
                 f"{100 * reached:.6g} % (it lowers a conversion when another reactant runs out); the "
                 "reached value is fixed")
        return reached
    if reached is None:
        raise ConversionError([f"{where} has non-constant conversion '{rxn.expression}'"])
    ctx.note(f"{where} computes its conversion from '{rxn.expression}'; the {100 * reached:.6g} % DWSIM "
             "reached is fixed and does not follow the temperature")
    return reached


def _reacting_share(ctx: _Ctx, u: Unit, rxn: Reaction, first: bool) -> float:
    """Part of the base reactant (0 to 1) that a conversion in DWSIM refers to.

    A reaction set to the vapour or the liquid phase converts only what the reactor's
    inlet holds of the base reactant in that phase; "Mixture" means all of it. Later
    rank groups (``first`` False) start from a state DWSIM does not save.
    """
    phase = rxn.phase.lower()
    if phase not in ("vapor", "liquid"):
        return 1.0
    where = f"Reactor_Conversion '{u.tag}': reaction '{rxn.name}'"
    total = vapor = 0.0
    for s in (ctx.stream(i) for i in u.inlets.values()):
        n, state = s.flow_mol * s.z.get(rxn.base_reactant, 0.0), ctx.label(s)
        total += n
        if state == "V":
            vapor += n
        elif state == "2":
            vapor += s.flow_mol * s.vapor_fraction * s.vapor.x.get(rxn.base_reactant, 0.0)
    if not total > 0.0:
        return 1.0
    share = min(max(vapor / total, 0.0), 1.0)
    if phase == "liquid":
        share = 1.0 - share
    if share > 1.0 - PHASE_TOL:
        return 1.0
    if not first:
        ctx.note(f"{where} runs only in the {phase} phase and after other reactions; how much of "
                 f"{rxn.base_reactant} is in that phase then is not saved, so its conversion is applied to all of it")
        return 1.0
    ctx.note(f"{where} runs only in the {phase} phase, which holds {100 * share:.4g} % of the {rxn.base_reactant} "
             "at the inlet; DWSIM's conversion refers to that part, so the converted model fixes the conversion of "
             "the whole stream that follows at the DWSIM state (it does not follow the phase split)")
    return share


def _conversion_reactor(ctx: _Ctx, u: Unit) -> UnitPlan:
    if not u.inlets:
        raise ConversionError([f"Reactor_Conversion '{u.tag}' has no inlet"])
    if not u.outlets:
        raise ConversionError([f"Reactor_Conversion '{u.tag}' has no outlet"])
    rset_id = ctx.s(u, "ReactionSetID", "")
    rids: List[str] = []
    ranks: Dict[str, int] = {}
    if rset_id and rset_id in ctx.fs.reaction_sets:
        entries = [e for e in ctx.fs.reaction_sets[rset_id].reactions if e.get("active", True)]
        rids = [e["reaction_id"] for e in entries]
        ranks = {e["reaction_id"]: e.get("rank", 0) for e in entries}
    if not rids:
        rids = [rid for rid, r in ctx.fs.reaction_defs.items() if r.reaction_type == "Conversion"]
    rxns = [ctx.fs.reaction_defs[rid] for rid in rids if rid in ctx.fs.reaction_defs]
    rxns = [r for r in rxns if r.reaction_type == "Conversion"]
    if not rxns:
        raise ConversionError([f"Reactor_Conversion '{u.tag}' references no Conversion reaction definitions"])

    inl_idxs = sorted(u.inlets)
    out0 = ctx.out_stream(u, 0)
    out1 = ctx.out_stream(u, 1)
    active_outs = [(i, ctx.out_stream(u, i)) for i in sorted(u.outlets)
                   if ctx.out_stream(u, i) is not None and ctx.label(ctx.out_stream(u, i))]
    two_out = (out0 is not None and out1 is not None and ctx.label(out0) and ctx.label(out1))

    props = ctx.unit_props(u, force_vle=two_out)
    # Determine which phase carries the stoichiometry in IDAES GenericReactionParameterBlock
    rxn_phase = "Liq" if props.endswith("_liq") else "Vap"
    rxn_entries: Dict[str, dict] = {}
    conv_specs: List[Tuple[str, Reaction, float]] = []
    used_rkeys: set = set()
    for r in rxns:
        base = r.base_reactant
        if base not in ctx.key_of or base not in r.stoichiometry or r.stoichiometry[base] >= 0:
            raise ConversionError([f"Reactor_Conversion '{u.tag}': reaction '{r.name}' has invalid base reactant '{base}'"])
        conv = _conversion(ctx, u, r)
        conv *= _reacting_share(ctx, u, r, first=ranks.get(r.id, 0) == min(ranks.get(q.id, 0) for q in rxns))
        rkey = sanitize(r.name or r.id)
        while rkey in used_rkeys:
            rkey += "_2"
        used_rkeys.add(rkey)
        stoich = {ctx.key_of[c]: float(nu) for c, nu in r.stoichiometry.items() if c in ctx.key_of}
        r_phase = rxn_phase
        if not props.endswith("_vap") and not props.endswith("_liq"):
            r_phase = "Liq" if r.phase.lower().startswith("liq") else "Vap"
        rxn_entries[rkey] = {
            "phase": r_phase,
            "stoichiometry": stoich,
            # IDAES dh_rxn_ref is per unit of reaction extent (reaction as written);
            # DWSIM's ReactionHeat is per mole of base reactant consumed.
            "dh_rxn_ref": float(r.reaction_heat) * abs(float(r.stoichiometry[base])),
        }
        conv_specs.append((rkey, r, conv))

    rxn_pkg_key = u.key + "_rxn_pkg"
    ctx.reactions[rxn_pkg_key] = {"property_package": props, "reactions": rxn_entries}
    ctx.imports.update({"StoichiometricReactor", "GenericReactionParameterBlock"})

    p = UnitPlan(u.key, u.tag, u.kind, idaes="StoichiometricReactor")
    rxn_unit_key = (u.key + "_rxn") if two_out else u.key
    p.build.append(
        f"m.fs.{rxn_pkg_key} = GenericReactionParameterBlock(\n"
        f"        property_package={props}, **build_reaction_config(REACTIONS[{rxn_pkg_key!r}]))"
    )
    if len(inl_idxs) > 1:
        mk = u.key + "_mix"
        m_build, m_specs, m_names = _mixer_build(ctx, mk, len(inl_idxs), "Minimum", props)
        p.build = m_build + p.build
        p.specs += m_specs
        p.in_ports = {i: f"{mk}.{n}" for i, n in zip(inl_idxs, m_names)}
        p.internal_arcs.append((u.key + "_feed", f"{mk}.outlet", f"{rxn_unit_key}.inlet"))
        p.init.append(mk)
    else:
        p.in_ports = {inl_idxs[0]: f"{rxn_unit_key}.inlet"}

    p.build.append(
        f"m.fs.{rxn_unit_key} = StoichiometricReactor(property_package={props},\n"
        f"        reaction_package=m.fs.{rxn_pkg_key}, has_heat_of_reaction=True,\n"
        f"        has_heat_transfer=True, has_pressure_change=True)"
    )
    p.init.append(rxn_unit_key)

    if two_out:
        ctx.imports.add("Flash")
        p.build.append(
            f"m.fs.{u.key} = Flash(property_package={props}, has_heat_transfer=True, has_pressure_change=True)"
        )
        p.internal_arcs.append((u.key + "_sep", f"{rxn_unit_key}.outlet", f"{u.key}.inlet"))
        p.out_ports = {0: f"{u.key}.vap_outlet", 1: f"{u.key}.liq_outlet"}
        p.init.append(u.key)
        p.idaes = "StoichiometricReactor + Flash"
        # the mixture DWSIM splits into the two outlets is not saved as a stream
        products = {"inlets": [out0.id, out1.id], "vapor": out0.id, "liquid": out1.id}
        for path in (f"{rxn_unit_key}.control_volume.properties_out", f"{u.key}.control_volume.properties_in",
                     f"{u.key}.control_volume.properties_out"):
            p.internal[path] = products
    else:
        out_idx = active_outs[0][0] if active_outs else sorted(u.outlets)[0]
        p.out_ports = {out_idx: f"{rxn_unit_key}.outlet"}

    ref_out = out0 if (out0 is not None and ctx.label(out0)) else (out1 or out0)
    dp = ctx.f(u, "DeltaP", 0.0)
    ru = f"m.fs.{rxn_unit_key}" if two_out else "u"
    p.specs.append(f"{ru}.deltaP.fix({_num(-dp)})  # Pa")
    limited = _limiting_reactants(ctx, u, conv_specs, ranks)
    for rkey, r, conv in conv_specs:
        base, conv = limited.get(rkey, (r.base_reactant, conv))
        # DWSIM runs the rank groups one after another: a conversion refers to the
        # reactant that all lower ranks left (or made). The share of a reactant that runs
        # out also counts what its own rank makes of it, see _limiting_reactants().
        earlier = {k: float(q.stoichiometry[base]) for k, q, _ in conv_specs if base in q.stoichiometry
                   and (ranks.get(q.id, 0) < ranks.get(r.id, 0)
                        or rkey in limited and ranks.get(q.id, 0) == ranks.get(r.id, 0) and q.stoichiometry[base] > 0)}
        p.specs.append(
            f"rt.fix_conversion({ru}, {rkey!r}, {ctx.key_of[base]!r}, {_num(conv)}, "
            f"stoich_base={_num(r.stoichiometry[base])}" + (f", earlier={earlier!r})" if earlier else ")")
        )
    mode = ctx.s(u, "ReactorOperationMode", "Adiabatic")
    if mode == "Adiabatic":
        q = sum(e for e in (ctx.fs.energy_streams[i].power for i in u.energy) if math.isfinite(e))
        if q:
            p.specs.append(f"{ru}.heat_duty.fix({_num(q)})  # W, from the attached energy stream")
            groups = len({ranks.get(r.id, 0) for _, r, _ in conv_specs})
            ctx.note(f"reactor '{u.tag}' is adiabatic but has an energy stream of {q / 1000.0:g} kW; DWSIM adds "
                     "that energy to the products" + (", and so does the converted model" if groups == 1 else
                     f" after each of the {groups} rank groups, the converted model only once"))
        else:
            p.specs.append(f"{ru}.heat_duty.fix(0.0)  # adiabatic conversion reactor")
    elif mode == "Isothermic":
        p.specs.append(f"rt.fix_temperature_change({ru}, 0.0)  # isothermal conversion reactor")
    else:
        tout = ctx.f(u, "OutletTemperature", ref_out.temperature if ref_out else 298.15)
        p.specs.append(f"{ru}.outlet.temperature.fix({_num(tout)})  # K")
    if two_out:
        p.specs.append("u.heat_duty.fix(0.0)")
        p.specs.append("u.deltaP.fix(0.0)")
    dq = ctx.f(u, "DeltaQ")
    if math.isfinite(dq) and mode != "Adiabatic":
        p.duty = {"unit": rxn_unit_key, "var": "heat_duty", "dwsim": dq * 1000.0}
        if len({ranks.get(r.id, 0) for _, r, _ in conv_specs}) > 1:
            implied = _implied_reactor_duty(ctx, u, conv_specs, ranks)
            if math.isfinite(implied) and abs(implied - dq * 1000.0) > 0.01 * abs(implied):
                p.duty["dwsim"] = implied
                ctx.note(
                    f"reactor '{u.tag}': the saved duty of {dq:.5g} kW does not match the saved streams, which "
                    f"with the heats of reaction need {implied / 1000.0:.5g} kW (seen for reactions of "
                    "different rank); the converted duty is compared with the latter")
    return p


def _limiting_reactants(ctx: _Ctx, u: Unit, conv_specs, ranks: Dict[str, int]) -> Dict[str, Tuple[str, float]]:
    """Reactions to specify through a reactant that runs out: ``{key: (reactant, conversion of it)}``.

    DWSIM lowers conversions until no reactant becomes negative. As conversions of the
    base reactants, the reached values are only consistent with the exact inlet they were
    computed for: with any more base reactant, as from a recycle DWSIM left unconverged
    by 1e-4, the reactions of the model ask for more of the other reactant than there is.
    """
    n: Dict[str, float] = {}
    for sid in u.inlets.values():
        s = ctx.stream(sid)
        for c, x in s.z.items():
            n[c] = n.get(c, 0.0) + max(s.flow_mol, 0.0) * x
    out: Dict[str, Tuple[str, float]] = {}
    for rank in sorted({ranks.get(r.id, 0) for _, r, _ in conv_specs}):
        group = [(k, r, conv * max(n.get(r.base_reactant, 0.0), 0.0) / abs(r.stoichiometry[r.base_reactant]))
                 for k, r, conv in conv_specs if ranks.get(r.id, 0) == rank]

        def moles(c, sign):
            """What the reactions of this rank make (1) or use up (-1) of a compound."""
            return sum(max(sign * r.stoichiometry.get(c, 0.0), 0.0) * extent for _, r, extent in group)

        # what another reaction of the group makes of a reactant is there for the others
        there = {c: n.get(c, 0.0) + moles(c, 1) for c in ctx.key_of}
        used = {c: moles(c, -1) / v for c, v in there.items() if v > 0}
        for c in sorted(used, key=used.get, reverse=True):
            users = [(k, r, extent) for k, r, extent in group if r.stoichiometry.get(c, 0.0) < 0 and k not in out]
            if used[c] < 1.0 - REACTANT_GONE or all(r.base_reactant == c for _, r, _ in users):
                continue
            for k, r, extent in users:
                out[k] = (c, -r.stoichiometry[c] * extent / there[c] * (1.0 - REACTANT_LEFT) / used[c])
            ctx.note(f"reactor '{u.tag}': {c} runs out; the reactions that use it are specified by their share of it "
                     "(" + ", ".join(f"{r.name} {100 * out[k][1]:.4g} %" for k, r, _ in users) + "), so that no "
                     f"change of the inlet can ask for more of it than there is; {REACTANT_LEFT:g} of it is left over"
                     + (f"; the conversions in the file ask for {used[c]:.4g} times what there is, so all of them "
                        "are lowered by that factor" if used[c] > 1.0 + REACTANT_GONE else ""))
        for _, r, extent in group:
            for c, nu in r.stoichiometry.items():
                n[c] = n.get(c, 0.0) + nu * extent
    return out


def _implied_reactor_duty(ctx: _Ctx, u: Unit, conv_specs, ranks: Dict[str, int]) -> float:
    """Reactor duty (W) from the saved streams: H_out - H_in + sum(ReactionHeat * converted base).

    This is DWSIM's own energy balance. For reactors with a single rank the saved
    DeltaQ fulfils it; DWSIM saves other values when it runs several rank groups.
    """
    def enthalpy(ids):
        ss = [ctx.stream(i) for i in ids]
        return sum(s.enth_mass * s.flow_mass for s in ss if ctx.label(s))

    n: Dict[str, float] = {}
    for sid in u.inlets.values():
        s = ctx.stream(sid)
        for c, x in s.z.items():
            n[c] = n.get(c, 0.0) + s.flow_mol * x
    q = enthalpy(u.outlets.values()) - enthalpy(u.inlets.values())
    for rank in sorted({ranks.get(r.id, 0) for _, r, _ in conv_specs}):
        left = dict(n)
        for _, r, conv in conv_specs:
            if ranks.get(r.id, 0) != rank:
                continue
            reacted = conv * left.get(r.base_reactant, 0.0)
            q += r.reaction_heat * reacted
            for c, nu in r.stoichiometry.items():
                n[c] = n.get(c, 0.0) + nu * reacted / abs(r.stoichiometry[r.base_reactant])
    return q


def _vessel(ctx: _Ctx, u: Unit) -> UnitPlan:
    ctx.imports.add("Flash")
    idxs = sorted(u.inlets)
    if not idxs:
        raise ConversionError([f"Vessel '{u.tag}' has no inlet"])
    liq2 = ctx.out_stream(u, 2)
    if liq2 is not None and liq2.flow_mol > 1e-9 * max(ctx.stream(u.inlets[idxs[0]]).flow_mol, 1e-30):
        raise ConversionError([f"Vessel '{u.tag}' separates a second liquid phase (three-phase "
                               "separation is not supported yet)"])
    p = UnitPlan(u.key, u.tag, u.kind, idaes="Flash")
    props = ctx.unit_props(u, force_vle=True)
    p.build.append(f"m.fs.{u.key} = Flash(property_package={props}, has_heat_transfer=True,\n"
                   f"        has_pressure_change=True)")
    behaviour = ctx.s(u, "PressureCalculation", "Minimum")
    if len(idxs) > 1:
        mk = u.key + "_mix"
        build, specs, names = _mixer_build(ctx, mk, len(idxs), behaviour, props)
        p.build = build + p.build
        p.specs += specs
        p.in_ports = {i: f"{mk}.{n}" for i, n in zip(idxs, names)}
        p.internal_arcs.append((u.key + "_feed", f"{mk}.outlet", f"{u.key}.inlet"))
        p.init = [mk, u.key]
        p.idaes = "Mixer + Flash"
    else:
        p.in_ports = {idxs[0]: f"{u.key}.inlet"}
        p.init = [u.key]
    p.out_ports = {0: f"{u.key}.vap_outlet", 1: f"{u.key}.liq_outlet"}
    for i in u.outlets:
        if i not in (0, 1) and not (i == 2 and liq2 is not None):
            raise ConversionError([f"Vessel '{u.tag}': unexpected outlet connector {i}"])
    vap, liq = ctx.out_stream(u, 0), ctx.out_stream(u, 1)
    inside = {"inlets": [u.inlets[i] for i in idxs], "vapor": vap.id if vap else None,
              "liquid": liq.id if liq else None}
    p.internal[f"{u.key}.control_volume.properties_out"] = inside
    if len(idxs) > 1:
        # The mixture in front of the flash is not a DWSIM stream. Without a guess a
        # cubic VLE state can settle on a single phase there, so it starts from the
        # phases that leave the vessel.
        ps = [ctx.stream(u.inlets[i]).pressure for i in idxs]
        p_mix = {"Average": sum(ps) / len(ps), "Maximum": max(ps)}.get(behaviour, min(ps))
        for path in (f"{u.key}_mix.mixed_state", f"{u.key}.control_volume.properties_in"):
            p.internal[path] = dict(inside, pressure=p_mix)
    over_t = ctx.s(u, "OverrideT", "false").lower() == "true"
    over_p = ctx.s(u, "OverrideP", "false").lower() == "true"
    ref = ctx.out_stream(u, 0) or ctx.out_stream(u, 1)
    # Files written before DWSIM had calculation modes store none. A vessel without
    # overrides was then a pressure-enthalpy flash that receives the energy stream.
    # The overrides switch any stored mode off.
    mode = "" if over_t or over_p else ctx.s(u, "CalculationMode", "")
    dq = ctx.f(u, "DeltaQ")
    q = ctx.energy_power(u)
    if q is None:
        q = dq * 1000.0 if math.isfinite(dq) else 0.0
    mixer = f"m.fs.{u.key}_mix" if len(idxs) > 1 else "None"
    fix_p = "u.deltaP.fix(0.0)"
    if over_p:
        fix_p = (f"u.control_volume.properties_out[0].pressure.fix("
                 f"{_num(ctx.f(u, 'FlashPressure', ref.pressure))})  # Pa")
    if over_t:
        t = ctx.f(u, "FlashTemperature", ref.temperature)
        p.specs.append(f"u.control_volume.properties_out[0].temperature.fix({_num(t)})  # K, specified flash temperature")
    elif over_p or (mode == "Legacy" and len(idxs) > 1):
        p.specs.append(f"rt.fix_flash_at_inlet_temperature(u, {mixer})  # DWSIM: T-P flash at the "
                       "mass-averaged inlet temperature")
    elif mode == "HeatingCoolingIsothermic":
        # the energy stream changes the pressure instead of the temperature
        p.specs.append("rt.fix_temperature_change(u, 0.0)  # DWSIM: heating or cooling at constant temperature")
        fix_p = f"u.heat_duty.fix({_num(q)})  # W, from the attached energy stream"
    elif mode in ("Adiabatic", "Legacy") or abs(q) < 1e-3:
        p.specs.append("u.heat_duty.fix(0.0)  # adiabatic flash")
    else:
        p.specs.append(f"u.heat_duty.fix({_num(q)})  # W, from the attached energy stream")
    p.specs.append(fix_p)
    if math.isfinite(dq) and abs(dq) > 1e-6:
        p.duty = {"unit": u.key, "var": "heat_duty", "dwsim": dq * 1000.0}
    return p


def _heat_exchanger(ctx: _Ctx, u: Unit) -> UnitPlan:
    _require(ctx, u, 2, 2)
    if set(u.inlets) != {0, 1} or set(u.outlets) != {0, 1}:
        raise ConversionError([f"HeatExchanger '{u.tag}': both sides must be connected"])
    ctx.imports.update({"HeatExchanger", "HeatExchangerFlowPattern", "delta_temperature_underwood_callback"})
    s_in = {i: ctx.stream(u.inlets[i]) for i in (0, 1)}
    s_out = {i: ctx.stream(u.outlets[i]) for i in (0, 1)}
    hot = 0 if s_in[0].temperature >= s_in[1].temperature else 1
    cold = 1 - hot
    co = ctx.s(u, "FlowDir", "CounterCurrent") == "CoCurrent"
    p = UnitPlan(u.key, u.tag, u.kind, idaes="HeatExchanger (0D, LMTD)")
    hot_props = ctx.props([s_in[hot], s_out[hot]], package_id=s_in[hot].package_id or u.package_id, pure=True)
    cold_props = ctx.props([s_in[cold], s_out[cold]], package_id=s_in[cold].package_id or u.package_id, pure=True)
    p.build.append(
        f"m.fs.{u.key} = HeatExchanger(\n"
        f"        hot_side={{\"property_package\": {hot_props}, \"has_pressure_change\": True}},\n"
        f"        cold_side={{\"property_package\": {cold_props}, \"has_pressure_change\": True}},\n"
        f"        delta_temperature_callback=delta_temperature_underwood_callback,\n"
        f"        flow_pattern=HeatExchangerFlowPattern.{'cocurrent' if co else 'countercurrent'})")
    p.in_ports = {hot: f"{u.key}.hot_side_inlet", cold: f"{u.key}.cold_side_inlet"}
    p.out_ports = {hot: f"{u.key}.hot_side_outlet", cold: f"{u.key}.cold_side_outlet"}
    p.init = [u.key]
    if ctx.f(u, "Q", 0.0) * 1000.0 < -1e-3:
        raise ConversionError([f"HeatExchanger '{u.tag}': the DWSIM result transfers {-ctx.f(u, 'Q'):.4g} kW from "
                               "the cold to the hot side, which the IDAES 0D exchanger cannot represent"])
    th1, th2, tc1, tc2 = s_in[hot].temperature, s_out[hot].temperature, s_in[cold].temperature, s_out[cold].temperature
    d1, d2 = (th1 - tc1, th2 - tc2) if co else (th1 - tc2, th2 - tc1)
    if not (d1 > 0 and d2 > 0):
        raise ConversionError([f"HeatExchanger '{u.tag}': the DWSIM result has a temperature cross "
                               "(no valid LMTD), which the IDAES 0D exchanger cannot represent"])
    dph, dpc = ctx.f(u, "HotSidePressureDrop", 0.0), ctx.f(u, "ColdSidePressureDrop", 0.0)
    sp = p.specs
    sp.append(f"u.hot_side.deltaP.fix({_num(-dph)})  # Pa")
    sp.append(f"u.cold_side.deltaP.fix({_num(-dpc)})  # Pa")
    area = ctx.f(u, "Area", 1.0)
    f_lmtd = ctx.f(u, "LMTD_F", 1.0) or 1.0
    ucoef = ctx.f(u, "OverallCoefficient", 0.0) * f_lmtd
    q = ctx.f(u, "Q", 0.0) * 1000.0
    mode = ctx.s(u, "CalculationMode", "CalcTempHotOut")
    defined = ctx.s(u, "DefinedTemperature", "Cold_Fluid")
    fix_tc = f"u.cold_side_outlet.temperature.fix({_num(ctx.f(u, 'ColdSideOutletTemperature', tc2))})  # K"
    fix_th = f"u.hot_side_outlet.temperature.fix({_num(ctx.f(u, 'HotSideOutletTemperature', th2))})  # K"
    fix_a = f"u.area.fix({_num(area)})  # m2"
    fix_u = f"u.overall_heat_transfer_coefficient.fix({_num(ucoef)})  # W/m2/K"
    if mode == "CalcTempHotOut":
        sp += [fix_tc, fix_a]
    elif mode == "CalcTempColdOut":
        sp += [fix_th, fix_a]
    elif mode == "CalcBothTemp":
        sp += [f"u.heat_duty.fix({_num(q)})  # W", fix_a]
    elif mode == "CalcBothTemp_UA":
        sp += [fix_u, fix_a]
    elif mode == "CalcArea":
        sp += [fix_u, fix_th if defined == "Hot_Fluid" else fix_tc]
    else:
        sp += [f"u.cold_side_outlet.temperature.fix({_num(tc2)})  # K, DWSIM result", fix_a]
        ctx.note(f"heat exchanger '{u.tag}' is specified by {mode}; the cold outlet temperature is "
                 "fixed at the DWSIM result instead")
    if f_lmtd != 1.0 and "overall_heat_transfer_coefficient" in "\n".join(sp):
        ctx.note(f"heat exchanger '{u.tag}': the LMTD correction factor {f_lmtd:g} is folded into U")
    loss = ctx.f(u, "HeatLoss", 0.0) * 1000.0
    if not math.isfinite(loss):
        loss = 0.0
    if loss != 0.0:
        # DWSIM: the energy lost to the surroundings leaves the exchanger, so
        # hot-side heat + cold-side heat = -loss instead of 0
        p.build += [
            f"m.fs.{u.key}.heat_loss = pyo.Var(m.fs.time, initialize={_num(loss)}, units=pyo.units.W)",
            f"m.fs.{u.key}.heat_loss.fix()",
            f"m.fs.{u.key}.unit_heat_balance.deactivate()",
            f"m.fs.{u.key}.unit_heat_balance_with_loss = pyo.Constraint(m.fs.time, rule=lambda b, t:\n"
            f"        0 == b.hot_side.heat[t] + b.cold_side.heat[t] + b.heat_loss[t])"]
        ctx.note(f"heat exchanger '{u.tag}': the heat loss of {loss / 1000:g} kW is kept as a fixed "
                 "loss to the surroundings")
    # IDAES heat_duty is the heat the cold side receives
    q_cold = q - loss if mode == "CalcTempColdOut" else q
    p.duty = {"unit": u.key, "var": "heat_duty", "dwsim": q_cold}
    return p


def _column(ctx: _Ctx, u: Unit) -> UnitPlan:
    from .column_convert import plan_column
    return plan_column(ctx, u)


def _column_blocker(fs: Flowsheet, u: Unit) -> Optional[str]:
    """Why a column has to stay cut; None for other units and for columns that can be converted."""
    if u.kind not in COLUMN_KINDS:
        return None
    from .column_convert import blocker
    return blocker(fs, u)


# Not every unit of these classes is a column that can be converted (CapeOpenUO is any
# CAPE-OPEN unit), so they count as supported per unit: see _column_blocker().
COLUMN_KINDS = ("AbsorptionColumn", "CapeOpenUO", "DistillationColumn")

HANDLERS: Dict[str, Callable[[_Ctx, Unit], UnitPlan]] = {
    "Heater": _heater,
    "Cooler": _cooler,
    "Valve": _valve,
    "OrificePlate": _orifice_plate,
    "Pump": _pump,
    "Compressor": _compressor,
    "Expander": _expander,
    "Mixer": _mixer,
    "Splitter": _splitter,
    "ComponentSeparator": _component_separator,
    "ShortcutColumn": shortcut_column,
    "Reactor_Equilibrium": equilibrium_reactor,
    "Reactor_Gibbs": equilibrium_reactor,
    "Tank": _tank,
    "Pipe": _pipe,
    "Vessel": _vessel,
    "Reactor_CSTR": kinetic_reactor,
    "Reactor_PFR": kinetic_reactor,
    "HeatExchanger": _heat_exchanger,
    "Reactor_Conversion": _conversion_reactor,
    **dict.fromkeys(COLUMN_KINDS, _column),
}

SUPPORTED_UNITS = sorted(HANDLERS)


def has_handler(fs: Flowsheet, u: Unit) -> bool:
    """Whether this unit (not just its class) can be translated; see :data:`COLUMN_KINDS`."""
    return u.kind in HANDLERS and not _column_blocker(fs, u)


# ---------------------------------------------------------------------------
# Optional Adjust / Spec translation into native EO equality constraints
# ---------------------------------------------------------------------------
_STREAM_PROP_MAP = {
    "PROP_MS_0": "temperature",
    "PROP_MS_1": "pressure",
    "PROP_MS_3": "flow_mol",
    "Temperature": "temperature",
    "Pressure": "pressure",
    "MolarFlow": "flow_mol",
}

# DWSIM property code -> (variable of the converted unit, factor), where the value
# DWSIM shows is factor * variable (SI, but powers in kW and efficiencies in %).
# The powers of heaters, coolers, compressors and expanders also carry the sign and
# efficiency of the unit's duty record.
_UNIT_PROP_MAP = {
    "PROP_HT_0": ("deltaP", -1.0),
    "PROP_HT_2": ("outlet.temperature", 1.0),
    "PROP_HT_3": ("heat_duty", 1e-3),
    "PROP_CL_0": ("deltaP", -1.0),
    "PROP_CL_2": ("outlet.temperature", 1.0),
    "PROP_CL_3": ("heat_duty", 1e-3),
    "PROP_CO_0": ("deltaP", 1.0),
    "PROP_CO_1": ("efficiency_isentropic", 100.0),
    "PROP_CO_3": ("work_mechanical", 1e-3),
    "PROP_CO_4": ("outlet.pressure", 1.0),
    "PROP_TU_0": ("deltaP", -1.0),
    "PROP_TU_1": ("efficiency_isentropic", 100.0),
    "PROP_TU_3": ("work_mechanical", 1e-3),
    "PROP_TU_4": ("outlet.pressure", 1.0),
    "PROP_PU_0": ("deltaP", 1.0),
    "PROP_PU_1": ("efficiency_pump", 100.0),
    "PROP_PU_3": ("work_mechanical", 1e-3),
    "PROP_PU_5": ("outlet.pressure", 1.0),
    "PROP_VA_1": ("deltaP", -1.0),
    "PROP_VA_2": ("outlet.pressure", 1.0),
    "OutletTemperature": ("outlet.temperature", 1.0),
    "OutletPressure": ("outlet.pressure", 1.0),
    "POut": ("outlet.pressure", 1.0),
}


@dataclass
class _ControllerVar:
    path: str                   # below m.fs
    factor: float               # DWSIM value = factor * variable
    fixed: bool                 # fixed by a specification of the converted model
    feed: bool = False          # belongs to a feed, so it is specified one way or another


def _resolve_controller_var(obj_info: dict, fs: Flowsheet, plans: Dict[str, UnitPlan],
                            stream_ports: Dict[str, List[str]], feed_ids=frozenset()) -> Optional[_ControllerVar]:
    if not isinstance(obj_info, dict):
        return None
    oid = obj_info.get("ID", "")
    prop = obj_info.get("Property", "")
    if oid in fs.streams and oid in stream_ports and prop in _STREAM_PROP_MAP:
        name = _STREAM_PROP_MAP[prop]
        path, factor = f"{stream_ports[oid][0]}.{name}", 1.0
        if oid in feed_ids:
            # a two-phase feed is fixed by its vapour fraction, not its temperature
            by_vf = name == "temperature" and _vapor_fraction_feed(fs.streams[oid])
            return _ControllerVar(path, factor, fixed=not by_vf, feed=True)
    elif oid in plans and prop in _UNIT_PROP_MAP:
        name, factor = _UNIT_PROP_MAP[prop]
        path = f"{plans[oid].key}.{name}"
        duty = plans[oid].duty
        if name in ("heat_duty", "work_mechanical"):
            if not duty:
                return None
            factor *= duty.get("sign", 1.0) / duty.get("efficiency", 1.0)
    else:
        return None
    unit_key, _, member = path.partition(".")
    fixed = any(line.startswith(f"u.{member}.fix(") for plan in plans.values() if plan.key == unit_key
                for line in plan.specs)
    return _ControllerVar(path, factor, fixed)


def _parse_linear_spec(expr: str) -> Optional[Tuple[float, float]]:
    """Parse simple linear DWSIM Spec expressions of the form ``a * X + b`` (or ``X + b``)."""
    s = expr.strip().replace(" ", "")
    if not s:
        return None
    if s in ("X", "x"):
        return 1.0, 0.0
    try:
        m = re.fullmatch(r"([+-]?[\d.eE+-]+)\*[xX]([+-][\d.eE+-]+)?", s)
        if m:
            return float(m.group(1)), float(m.group(2) or 0.0)
        m = re.fullmatch(r"[xX]([+-][\d.eE+-]+)", s)
        if m:
            return 1.0, float(m.group(1))
        m = re.fullmatch(r"([+-]?[\d.eE+-]+)\+[xX]", s)
        if m:
            return 1.0, float(m.group(1))
    except ValueError:
        pass                    # e.g. "100-2*X"
    return None


# Quantity (in DWSIM's unit system) of the variables a controller can refer to, and its SI unit there
_CONTROLLER_UNITS = {
    "temperature": ("temperature", "K"),
    "pressure": ("pressure", "Pa"),
    "flow_mol": ("molarflow", "mol/s"),
    "deltaP": ("deltaP", "Pa"),
    "heat_duty": ("heatflow", "kW"),
    "work_mechanical": ("heatflow", "kW"),
}


def _spec_unit_problem(fs: Flowsheet, src: _ControllerVar, dst: _ControllerVar,
                       lin: Tuple[float, float]) -> Optional[str]:
    """Why a Spec expression cannot be used with SI values; None if it can.

    DWSIM evaluates it with X, and stores the result, in the unit system selected
    in the file (an Adjust block keeps its target in SI).
    """
    units = []
    for var in (src, dst):
        quantity, si = _CONTROLLER_UNITS.get(var.path.rpartition(".")[2], ("", ""))
        units.append((quantity, fs.display_units.get(quantity) or si, si))
    if all(unit == si for _, unit, si in units):
        return None
    same = units[0][:2] == units[1][:2]
    # units with a zero of their own (C, F, gauge pressures) allow no factor either
    if same and (lin == (1.0, 0.0) or (lin[1] == 0.0 and units[0][0] != "temperature"
                                       and not units[0][1].endswith("g"))):
        return None
    return ("its expression holds for the units selected in the file, "
            + " and ".join(dict.fromkeys(unit for _, unit, _ in units if unit)))


def _translate_controllers(ctx: _Ctx, ignored: List[Unit], plans: Dict[str, UnitPlan],
                           stream_ports: Dict[str, List[str]], feed_ids=frozenset()) -> List[str]:
    """Adjust and Spec blocks as equality constraints that each replace one specification.

    The model stays square only if the variable that is set free was fixed before,
    and it is solvable only if the constrained variable was not. Blocks that do not
    fit keep the DWSIM values, with a note.
    """
    lines: List[str] = []
    freed = set()

    def resolve(u: Unit, name: str) -> Optional[_ControllerVar]:
        return _resolve_controller_var(u.params.get(name), ctx.fs, plans, stream_ports, feed_ids)

    def keep(u: Unit, why: str):
        ctx.note(f"{u.kind} block '{u.tag}' could not be translated automatically ({why}); kept at DWSIM value")

    for u in ignored:
        if u.kind == "Adjust":
            manip = resolve(u, "ManipulatedObjectData")
            ctrl = resolve(u, "ControlledObjectData")
            val = ctx.f(u, "AdjustValue")
            ref_flag = ctx.s(u, "Referenced", "false").lower() == "true"
            ref = resolve(u, "ReferencedObjectData") if ref_flag else None
            if not manip or not ctrl or not math.isfinite(val) or (ref_flag and not ref):
                keep(u, "one of its variables has no counterpart in the converted model")
            elif not manip.fixed or manip.path in freed:
                keep(u, f"the manipulated variable {manip.path} is calculated by the converted model, not specified")
            elif (ctrl.fixed or ctrl.feed) and ctrl.path not in freed:
                keep(u, f"the controlled variable {ctrl.path} is itself specified")
            else:
                freed.add(manip.path)
                if ref:
                    scale = ref.factor / ctrl.factor
                    lines.append(
                        f"rt.apply_adjust(m, {manip.path!r}, {ctrl.path!r}, 0.0, ref_path={ref.path!r}, "
                        f"offset={_num(val / ctrl.factor)}"
                        + (f", ref_scale={_num(scale)}" if scale != 1.0 else "") + f")  # Adjust {u.tag!r}")
                else:
                    lines.append(f"rt.apply_adjust(m, {manip.path!r}, {ctrl.path!r}, {_num(val / ctrl.factor)})"
                                 f"  # Adjust {u.tag!r}")
                ctx.note(f"Adjust block '{u.tag}' translated into a simultaneous EO equality constraint")
        elif u.kind == "Spec":
            src, dst = resolve(u, "SourceObjectData"), resolve(u, "TargetObjectData")
            lin = _parse_linear_spec(ctx.s(u, "Expression", ""))
            if not src or not dst or lin is None:
                keep(u, "its expression is not linear in X" if lin is None else
                     "one of its variables has no counterpart in the converted model")
            elif not dst.fixed or dst.path in freed:
                keep(u, f"the target variable {dst.path} is calculated by the converted model, not specified")
            elif unit_problem := _spec_unit_problem(ctx.fs, src, dst, lin):
                keep(u, unit_problem)
            else:
                freed.add(dst.path)
                scale, offset = lin
                lines.append(
                    f"rt.apply_spec(m, {src.path!r}, {dst.path!r}, scale={_num(scale * src.factor / dst.factor)}, "
                    f"offset={_num(offset / dst.factor)})  # Spec {u.tag!r}"
                )
                ctx.note(f"Spec block '{u.tag}' translated into linear EO constraint dst = {scale:g}*src + {offset:g}")
    return lines


# ---------------------------------------------------------------------------
# conversion
# ---------------------------------------------------------------------------
def _blocker(fs: Flowsheet, u: Unit) -> Optional[str]:
    """Why this particular unit cannot be converted although its kind is supported."""
    if str(u.params.get("OverrideCalculationRoutine", "")).lower() == "true":
        return "a custom script replaces its calculation routine in DWSIM"
    if u.kind in KINETIC_REACTORS:
        return kinetic_blocker(fs, u)
    ctx = _Ctx(fs)
    ins = [fs.streams[i] for i in u.inlets.values() if i in fs.streams]
    outs = [fs.streams[i] for i in u.outlets.values() if i in fs.streams]
    if u.kind == "Pump" and ins and ctx.label(ins[0]) in ("V", "2"):
        return ("its inlet contains vapour; DWSIM then applies the incompressible-liquid formula "
                "to a gas, which the IDAES Pump does not reproduce")
    if u.kind not in purefluid.SUPPORTED_KINDS and purefluid.changes_phase(ctx, ins + outs):
        return ("a pure fluid changes phase across it; temperature and pressure do not fix the phase "
                "split of a pure fluid in the IDAES vapour-liquid formulation")
    if u.kind in ("Compressor", "Expander") and ins and outs:
        s_in = ins[0]
        if (ctx.label(s_in) in ("V", "L") and ctx.label(outs[0]) == "2"
                and s_in.pressure > ctx.pseudo_critical(s_in)[1]):
            return ("a dense single-phase inlet above the critical pressure expands into two phases; "
                    "the inlet entropy is not unique in the IDAES vapour-liquid formulation, so the "
                    "isentropic calculation does not converge")
    return None


def analyze(fs: Flowsheet) -> dict:
    """Classify a flowsheet without converting it (used by ``inspect``)."""
    fs = with_used_packages(fs, HANDLERS)
    kinds: Dict[str, int] = {}
    for u in fs.units.values():
        kinds[u.kind] = kinds.get(u.kind, 0) + 1
    unsupported = sorted({u.kind for u in fs.units.values()
                          if u.kind not in PASSTHROUGH and u.kind not in LOGICAL and not has_handler(fs, u)})
    pk_ids = {u.package_id for u in fs.units.values() if u.kind in HANDLERS and u.package_id}
    pk_ids |= {s.package_id for s in fs.streams.values() if s.package_id}
    pk_kinds = sorted({fs.packages[i].kind for i in pk_ids if i in fs.packages}) or \
        sorted({p.kind for p in list(fs.packages.values())[:1]})
    bad_pk = [k for k in pk_kinds if k not in SUPPORTED_PACKAGES]
    return {
        "unit_kinds": kinds,
        "unsupported_units": unsupported,
        "package_kinds": pk_kinds,
        "unsupported_packages": bad_pk,
        "multiple_packages": len(pk_kinds) > 1,
        "convertible": not unsupported and not bad_pk and len(pk_kinds) >= 1,
    }


# DWSIM closes a steady-state unit's mass balance to its flash tolerance; a larger
# gap in the saved streams means the stored state is not a converged steady state
# (a dynamic-simulation snapshot, or a file saved before the solver finished).
REFERENCE_MASS_TOL = 1e-3


def _stream_mass_flow(fs: Flowsheet, s: Stream) -> float:
    if math.isfinite(s.flow_mass):
        return s.flow_mass
    mw = sum(x * fs.compounds[n].mw for n, x in s.z.items() if n in fs.compounds)
    return s.flow_mol * mw / 1000.0


# The outlet of a Recycle block is the last guess of the solver for its inlet. 160 of the
# 168 blocks in the DWSIM samples agree within 0.09 K and 1 % of the flow; the others were
# saved before the loop had converged (0.6 to 335 K, or 1.4 to 94 % of the flow).
RECYCLE_T_TOL = 0.1
RECYCLE_F_TOL = 0.01
RECYCLE_VF_TOL = 0.01       # a boiling pure fluid keeps its temperature


def open_recycle(fs: Flowsheet, u: Unit) -> Optional[str]:
    """How far the two sides of a Recycle block are apart in the file, or None if they agree.

    The converted model has no such block: its loop is closed, so everything in it moves
    by what is missing here.
    """
    a, b = (fs.streams.get(ports.get(0, "")) for ports in (u.inlets, u.outlets))
    if a is None or b is None:
        return None
    dt = b.temperature - a.temperature
    scale = max(abs(a.flow_mol), abs(b.flow_mol))
    df = (b.flow_mol - a.flow_mol) / scale if scale > 0.0 else 0.0
    dvf = b.vapor_fraction - a.vapor_fraction if scale > 0.0 else 0.0
    if not (math.isfinite(dt) and math.isfinite(df)) or (
            abs(dt) <= RECYCLE_T_TOL and abs(df) <= RECYCLE_F_TOL and not abs(dvf) > RECYCLE_VF_TOL):
        return None
    dh = b.enth_mass * _stream_mass_flow(fs, b) - a.enth_mass * _stream_mass_flow(fs, a)
    return (f"{dt:+.2f} K, {df:+.2%} of the flow"
            + (f", {dvf:+.3f} vapour fraction" if abs(dvf) > RECYCLE_VF_TOL else "")
            + (f" and {dh / 1000.0:+.4g} kW" if math.isfinite(dh) else ""))


def reference_mass_imbalance(fs: Flowsheet, u: Unit) -> Optional[float]:
    """(mass out - mass in) / max(in, out) of the saved DWSIM streams around ``u``."""
    def gap(in_ids, out_ids):
        ins = [fs.streams[i] for i in in_ids if i in fs.streams]
        outs = [fs.streams[i] for i in out_ids if i in fs.streams]
        if not ins or not outs:
            return None
        m_in = sum(_stream_mass_flow(fs, s) for s in ins)
        m_out = sum(_stream_mass_flow(fs, s) for s in outs)
        scale = max(abs(m_in), abs(m_out))
        if not (math.isfinite(m_in) and math.isfinite(m_out)) or scale <= 0.0:
            return None
        return (m_out - m_in) / scale

    if u.kind == "HeatExchanger" and set(u.inlets) == set(u.outlets) == {0, 1}:
        # the two sides are separate balances (DWSIM connector i in -> connector i out);
        # a gap on the small side would vanish in the sum over both
        gaps = [g for g in (gap([u.inlets[i]], [u.outlets[i]]) for i in (0, 1)) if g is not None]
        return max(gaps, key=abs) if gaps else None
    return gap(list(u.inlets.values()), list(u.outlets.values()))


def _check_ports(ctx: _Ctx, u: Unit, plan: UnitPlan) -> None:
    """Every connected stream that carries material needs a port of the converted unit."""
    for what, streams, ports in (("inlet", u.inlets, plan.in_ports), ("outlet", u.outlets, plan.out_ports)):
        for idx, sid in sorted(streams.items()):
            if idx not in ports and (what == "inlet" or ctx.label(ctx.stream(sid))):
                raise ConversionError([f"{u.kind} '{u.tag}': {what} connector {idx} is not mapped"])


def _cut_columns_on_failure(convert_fn):
    """If the flowsheet converts without its columns only, convert it without them.

    A column brings in its own streams, compounds and property package. With ``cut_unsupported`` a
    problem there must cost the column, not the rest of the flowsheet.
    """
    @functools.wraps(convert_fn)
    def wrapper(fs, cut_unsupported=False, phases="auto", translate_controllers=False, columns=True,
                *, openfoam_results=(), feed_pipes=()):
        kw = dict(cut_unsupported=cut_unsupported, phases=phases, translate_controllers=translate_controllers,
                  openfoam_results=tuple(openfoam_results), feed_pipes=tuple(feed_pipes))
        try:
            return convert_fn(fs, columns=columns, **kw)
        except ConversionError as err:
            if not (cut_unsupported and columns is True and any(
                    u.kind in COLUMN_KINDS and has_handler(fs, u) for u in fs.units.values())):
                raise
            try:
                return convert_fn(fs, columns=f"with it the flowsheet cannot be converted: {'; '.join(err.problems)[:200]}",
                                  **kw)
            except ConversionError:
                raise err from None
    return wrapper


@_cut_columns_on_failure
def convert(fs: Flowsheet, cut_unsupported: bool = False, phases: str = "auto",
            translate_controllers: bool = False, columns: Union[bool, str] = True,
            *, openfoam_results=(), feed_pipes=()) -> Conversion:
    """Convert ``fs``; raise :class:`ConversionError` if that is not possible.

    With ``cut_unsupported=True`` unit operations that have no IDAES mapping
    are removed and the streams they produce become fixed feeds at their DWSIM
    values, so the rest of the flowsheet can still be converted.

    ``phases="auto"`` (default) gives every unit the smallest phase set that
    covers what DWSIM found around it (vapour only, liquid only or VLE);
    ``phases="vle"`` uses the full vapour-liquid package everywhere. A unit in
    which a pure fluid boils or condenses gets a package of its own either way
    (see :mod:`purefluid`).

    With ``translate_controllers=True``, supported DWSIM ``Adjust`` and linear
    ``Spec`` blocks are converted into simultaneous Pyomo equality constraints.

    ``columns=False`` treats every distillation and absorption column as unsupported; a string
    does the same and is given as the reason.

    ``openfoam_results`` is an iterable of checked pipe studies from
    ``openfoam.read_results``. Only those pipes replace their fixed pressure drop.
    ``feed_pipes`` explicitly adds a new adiabatic line on each selected liquid feed.
    """
    if phases not in ("auto", "vle"):
        raise ValueError("phases must be 'auto' or 'vle'")
    curves, design_outlets = {}, set()
    if openfoam_results or feed_pipes:
        from .openfoam.coupling import add_feed_pipes, pipe_curves
        curves = pipe_curves(fs, openfoam_results)
        if feed_pipes:
            fs, added, design_outlets = add_feed_pipes(fs, feed_pipes)
            curves.update(added)
    fs = with_used_packages(fs, HANDLERS)
    problems: List[str] = []

    no_column = {uid: r for uid, r in ((uid, _column_blocker(fs, u)) for uid, u in fs.units.items()) if r}
    if columns is not True:
        no_column = {uid: no_column.get(uid) or columns or "columns were switched off"
                     for uid, u in fs.units.items() if u.kind in COLUMN_KINDS}
    blocked = {uid: _blocker(fs, u) for uid, u in fs.units.items()
               if u.kind in HANDLERS and u.kind not in COLUMN_KINDS}
    converted = {uid: u for uid, u in fs.units.items()
                 if u.kind in HANDLERS and not blocked.get(uid) and uid not in no_column}
    ignored = [u for u in fs.units.values() if u.kind in LOGICAL]
    unsupported = [u for u in fs.units.values()
                   if (u.kind not in HANDLERS and u.kind not in PASSTHROUGH and u.kind not in LOGICAL)
                   or u.id in no_column]
    if unsupported and not cut_unsupported:
        kinds = sorted({u.kind for u in unsupported})
        problems.append("unsupported unit operations: " + ", ".join(
            f"{k} ({', '.join(u.tag for u in unsupported if u.kind == k)})" for k in kinds))
        problems += [f"{fs.units[uid].kind} '{fs.units[uid].tag}': {why}" for uid, why in no_column.items()]
    early_notes: List[str] = list(fs.notes)
    for u in unsupported:
        if u.id in no_column:
            early_notes.append(f"{u.kind} '{u.tag}' was cut out ({no_column[u.id]}): its outlet streams are feeds "
                               "fixed at the DWSIM values")
            continue
        early_notes.append(f"{u.kind} '{u.tag}' is not supported and was cut out: its outlet streams are "
                           "feeds fixed at the DWSIM values")
    for uid, reason in blocked.items():
        if not reason:
            continue
        u = fs.units[uid]
        if not cut_unsupported:
            problems.append(f"{u.kind} '{u.tag}' cannot be converted: {reason}")
        early_notes.append(f"{u.kind} '{u.tag}' was cut out ({reason}): its outlet streams are feeds fixed at "
                           "the DWSIM values")
        unsupported.append(u)
    if not translate_controllers:
        for u in ignored:
            if u.kind in ("Adjust", "Spec"):
                early_notes.append(f"{u.kind} block '{u.tag}' is not translated; the variable it manipulates keeps "
                                   "its converged DWSIM value")
    if not converted:
        problems.append("the flowsheet contains no supported unit operation")
    if problems:
        raise ConversionError(problems)

    open_recycles: Dict[str, str] = {}          # Recycle blocks to leave open: unit id -> reason

    def resolve_source(s: Stream, depth: int = 0) -> Optional[Tuple[Unit, int]]:
        if s.source is None or depth > 50 or s.source in open_recycles:
            return None
        src = fs.units[s.source]
        if src.kind in PASSTHROUGH:
            up = src.inlets.get(0)
            return resolve_source(fs.streams[up], depth + 1) if up else None
        if s.source in converted:
            return src, s.source_port
        return None

    # ---- property packages (single OR multi-package) ----------------------
    active_streams: Dict[str, Stream] = {}
    for u in converted.values():
        for sid in list(u.inlets.values()) + list(u.outlets.values()):
            active_streams[sid] = fs.streams[sid]
    for s in fs.streams.values():
        if resolve_source(s) is not None:
            active_streams[s.id] = s
    pk_ids = [u.package_id for u in converted.values() if u.package_id]
    pk_ids += [s.package_id for s in active_streams.values() if s.package_id]
    pk_ids = [i for i in dict.fromkeys(pk_ids) if i in fs.packages]
    if not pk_ids:
        pk_ids = list(fs.packages)[:1]
    if not pk_ids:
        raise ConversionError(["the file defines no property package"])

    for s in active_streams.values():
        if not (math.isfinite(s.temperature) and math.isfinite(s.pressure) and math.isfinite(s.flow_mol)):
            problems.append(f"stream '{s.tag}' has no calculated state in the file (was the flowsheet solved?)")
        if s.liquid2_fraction > 1e-6:
            early_notes.append(f"DWSIM found two liquid phases in stream '{s.tag}'; the IDAES model has a single "
                               "liquid phase, so results around it will deviate")
        if s.solid_fraction > 1e-6:
            early_notes.append(f"DWSIM found a solid phase in stream '{s.tag}'; solids are not modelled")
    if problems:
        raise ConversionError(problems)

    present = [n for n in fs.compounds
               if any(s.z.get(n, 0.0) > 1e-12 for s in active_streams.values())]
    dropped = [n for n in fs.compounds if n not in present]
    if dropped:
        early_notes.append("compounds absent from every converted stream were left out: " + ", ".join(dropped))
    if not present:
        raise ConversionError(["no compound has a non-zero mole fraction in any stream"])

    # Compare actual translated data, not just the EOS family. Two PR
    # packages may legitimately carry different binary parameters.
    specs: Dict[str, dict] = {}
    aliases: Dict[str, str] = {}
    for pid in pk_ids:
        try:
            spec = thermo_spec(fs, fs.packages[pid], present)
        except ThermoError as e:
            raise ConversionError([str(e)]) from e
        early_notes.extend(spec.pop("notes"))
        original = next((k for k, v in specs.items() if v == spec), None)
        if original is None:
            specs[pid] = spec
        aliases[pid] = original if original is not None else pid

    thermo_packages: Dict[str, dict] = {}
    pkg_key_of: Dict[str, str] = {}
    if len(specs) == 1:
        thermo_packages["default"] = specs[pk_ids[0]]
        pkg_key_of = dict.fromkeys(pk_ids, "")
    else:
        for pid, spec in specs.items():
            pkg = fs.packages[pid]
            base = sanitize(pkg.tag or pkg.kind).lower()
            key = base
            suffix = 2
            # _liq and _vap are reserved for phase-specific block names.
            while key in thermo_packages or key.endswith(("_liq", "_vap")):
                key = f"{base}_{suffix}"
                suffix += 1
            thermo_packages[key] = spec
            pkg_key_of[pid] = key
        for pid, original in aliases.items():
            pkg_key_of[pid] = pkg_key_of[original]
        names = ", ".join(f"{k}={v['model']}" for k, v in thermo_packages.items())
        early_notes.append(f"multi-package flowsheet: built {len(specs)} independent property packages ({names})")
    if len(specs) < len(pk_ids):
        early_notes.append(f"{len(pk_ids)} package instances share {len(specs)} distinct translated parameter sets")
    default_pkg_key = pkg_key_of[pk_ids[0]]
    thermo = specs[pk_ids[0]]

    key_of = {n: fs.compounds[n].key for n in present}
    ctx = _Ctx(fs, phases, pkg_key_of=pkg_key_of, default_pkg_key=default_pkg_key, key_of=key_of)
    ctx.thermo_packages = thermo_packages
    ctx.pipe_curves = curves
    for n in early_notes:
        ctx.note(n)

    # ---- units ------------------------------------------------------------
    ctx.pure.thermo = thermo_packages
    plans: Dict[str, UnitPlan] = {}
    for uid, u in list(converted.items()):
        before = {k: copy(v) for k, v in vars(ctx).items() if isinstance(v, (dict, list, set))}
        try:
            plan = HANDLERS[u.kind](ctx, u)
            _check_ports(ctx, u, plan)
            purefluid.adapt_unit(ctx, u, plan, thermo_packages)
            plans[uid] = plan
        except ConversionError as e:
            # nothing of a unit that is left out may stay behind in the script
            vars(ctx).update(before)
            if not cut_unsupported:
                problems.extend(e.problems)
                continue
            del converted[uid]
            unsupported.append(u)
            ctx.note(f"{u.kind} '{u.tag}' was cut out ({'; '.join(e.problems)}): its outlet streams "
                     "are feeds fixed at the DWSIM values")
    if problems:
        raise ConversionError(problems)
    if not converted:
        raise ConversionError(["no unit operation is left to convert"])
    if ctx.pipe_curves.keys() - plans.keys():
        raise ConversionError(["a Pipe selected for OpenFOAM feedback was cut out of the model"])
    if any(fs.streams[sid].sink not in plans for sid in design_outlets):
        raise ConversionError(["a new feed pipe would lead to an unconverted unit"])

    def connected_source(s: Stream) -> Optional[Tuple[Unit, int]]:
        """Like resolve_source, but None for an empty outlet the converted unit does not have."""
        src = resolve_source(s)
        return src if src is not None and src[1] in plans[src[0].id].out_ports else None

    if any(u.kind in COLUMN_KINDS for u in converted.values()):
        from .column_convert import unsteady_recycles
        open_recycles.update(unsteady_recycles(fs, converted, resolve_source))
        for uid, why in open_recycles.items():
            ctx.note(f"recycle '{fs.units[uid].tag}' is left open, its outlet is a feed fixed at the DWSIM values: {why}")

    # ---- connectivity -----------------------------------------------------
    arcs: List[Tuple[str, str, str, str]] = []          # (name, src port, dst port, tag)
    feeds: List[Tuple[str, Stream]] = []                # (dst port, stream)
    stream_ports: Dict[str, List[str]] = {}
    feed_ids = set()
    used_arc = set()
    for uid, u in converted.items():
        plan = plans[uid]
        for idx, sid in sorted(u.inlets.items()):
            s = fs.streams[sid]
            dst = plan.in_ports[idx]
            src = connected_source(s)
            if src is None:
                empty = resolve_source(s)
                if empty is not None:
                    ctx.note(f"stream '{s.tag}' from {empty[0].kind} '{empty[0].tag}' is empty in DWSIM and has "
                             f"no counterpart in the converted unit; '{u.tag}' gets it as a feed without flow")
                if s.flow_mol == 0.0:
                    ctx.note(f"feed '{s.tag}' is empty; if '{u.tag}' can have two phases its flow is fixed at 1e-08 "
                             "mol/s instead of 0, because an empty stream has no phase split")
                feeds.append((dst, s))
                feed_ids.add(sid)
                stream_ports.setdefault(sid, []).append(dst)
                if s.spec_type != "Temperature_and_Pressure" and s.source is None:
                    ctx.note(f"feed '{s.tag}' is specified by {s.spec_type} in DWSIM; the converted "
                             "model fixes its pressure and temperature (if two-phase: vapour fraction) at the DWSIM values")
            else:
                su, sidx = src
                sp = plans[su.id].out_ports[sidx]
                name = s.key
                while name in used_arc:
                    name += "_x"
                used_arc.add(name)
                arcs.append((name, sp, dst, s.tag))
                stream_ports.setdefault(sid, []).append(dst)
    for s in fs.streams.values():
        src = connected_source(s)
        if src is not None:
            su, sidx = src
            stream_ports.setdefault(s.id, []).insert(0, plans[su.id].out_ports[sidx])

    purefluid.connect(ctx, plans.values(), arcs, feeds)
    closures = _close_loops(ctx, converted, plans, arcs, feeds)
    controller_lines = _translate_controllers(ctx, ignored, plans, stream_ports, feed_ids) if translate_controllers else []

    streams: Dict[str, dict] = {}
    tags_seen = set()
    for sid, ports in stream_ports.items():
        s = fs.streams[sid]
        tag = s.tag
        while tag in tags_seen:
            tag += "'"
        tags_seen.add(tag)
        entry = {
            "ports": ports,
            "is_feed": sid in feed_ids,
            "temperature": s.temperature, "pressure": s.pressure, "flow_mol": s.flow_mol,
            "vapor_fraction": s.vapor_fraction,
            "x": {key_of[n]: v for n, v in s.z.items() if n in key_of},
        }
        if sid in design_outlets:
            entry["design_only"] = True
        if ctx.supercritical(s):
            entry["supercritical"] = True
        if PHASE_TOL < s.vapor_fraction < 1 - PHASE_TOL:
            entry["y"] = {key_of[n]: v for n, v in s.vapor.x.items() if n in key_of}
            entry["xl"] = {key_of[n]: v for n, v in s.liquid.x.items() if n in key_of}
        streams[tag] = entry

    # DWSIM allows several units with the same tag, but results are looked up by tag
    label: Dict[str, str] = {}
    for uid, plan in plans.items():
        tag = plan.tag
        while tag in label.values():
            tag += "'"
        label[uid] = tag
        if tag != plan.tag:
            ctx.note(f"more than one unit is called '{plan.tag}'; {plan.key} is reported as \"{tag}\"")

    # states inside units (the two-phase mixture in a flash drum)
    for uid, plan in plans.items():
        for k, (path, d) in enumerate(plan.internal.items()):
            ins = [fs.streams[i] for i in d["inlets"]]
            vap = fs.streams[d["vapor"]] if d["vapor"] else None
            liq = fs.streams[d["liquid"]] if d["liquid"] else None
            ftot = sum(s.flow_mol for s in ins)
            if ftot <= 0:
                continue
            z = {n: sum(s.flow_mol * s.z.get(n, 0.0) for s in ins) / ftot for n in key_of}
            ref = vap if (vap is not None and vap.flow_mol > 0) else liq
            fv = vap.flow_mol if vap is not None else 0.0
            entry = {
                "block": path, "temperature": ref.temperature, "pressure": d.get("pressure", ref.pressure),
                "flow_mol": ftot, "vapor_fraction": min(max(fv / ftot, 0.0), 1.0),
                "x": {key_of[n]: v for n, v in z.items()},
            }
            if vap is not None and liq is not None and vap.flow_mol > 0 and liq.flow_mol > 0:
                entry["y"] = {key_of[n]: v for n, v in vap.z.items() if n in key_of}
                entry["xl"] = {key_of[n]: v for n, v in liq.z.items() if n in key_of}
            streams["(inside) " + label[uid] + (f" #{k + 1}" if k else "")] = entry

    for u in fs.units.values():
        out = fs.streams.get(u.outlets.get(0, "")) if u.kind in PASSTHROUGH else None
        gap = open_recycle(fs, u) if out is not None and resolve_source(out) and out.sink in converted else None
        if gap:
            ctx.note(f"recycle block '{u.tag}' is not converged in the saved DWSIM result (outlet against inlet: "
                     f"{gap}); the converted loop is closed, so its results differ from DWSIM by that much")

    imbalance = {}
    for uid in plans:
        rel = reference_mass_imbalance(fs, fs.units[uid])
        if rel is not None and abs(rel) > REFERENCE_MASS_TOL:
            imbalance[label[uid]] = rel
    if imbalance:
        worst = max(imbalance, key=lambda k: abs(imbalance[k]))
        ctx.note(f"the saved DWSIM results do not close the mass balance of {len(imbalance)} unit(s) "
                 f"(worst: '{worst}', {imbalance[worst]:+.2%}); the file does not hold a converged "
                 "steady state there (a dynamic-simulation snapshot or an unconverged recycle), so deviations "
                 "around these units measure the reference, not the conversion")

    duties = {label[uid]: p.duty for uid, p in plans.items() if p.duty}
    code = _emit(
        ctx, fs, thermo, thermo_packages, list(plans.values()), arcs, feeds, streams,
        duties, key_of, closures, controller_lines,
    )
    return Conversion(
        code=code, flowsheet=fs, thermo=thermo, streams=streams,
        units=list(plans.values()), notes=ctx.notes,
        cut_units=[u.tag for u in unsupported], ignored_units=[u.tag for u in ignored],
        thermo_packages=thermo_packages, reactions=ctx.reactions, columns=ctx.columns,
        open_recycles={fs.units[uid].tag: why for uid, why in open_recycles.items()},
        reference_imbalance=imbalance,
    )


def _vapor_fraction_feed(s: Stream) -> bool:
    """Is a feed fixed by its vapour fraction instead of its temperature? See TWO_PHASE_FEED_VF."""
    return (s.liquid2_fraction <= PHASE_TOL and s.solid_fraction <= PHASE_TOL
            and math.isfinite(s.vapor_fraction)
            and TWO_PHASE_FEED_VF < s.vapor_fraction < 1.0 - TWO_PHASE_FEED_VF)


def _close_loops(ctx, converted, plans, arcs, feeds) -> List[Tuple[str, Stream]]:
    """Find groups of units that no feed reaches (closed loops, e.g. a refrigerant
    cycle) and pick one connection in each where the amount and composition are fixed."""
    # The two sides of a heat exchanger exchange heat, not material: a feed on one side
    # does not supply the other, so each side counts as a unit of its own here.
    port_unit = {}
    for uid, plan in plans.items():
        for port in list(plan.in_ports.values()) + list(plan.out_ports.values()):
            side = port.split(".")[-1].split("_side_")[0] if "_side_" in port else ""
            port_unit[port] = (uid, side)
    succ: Dict[tuple, set] = {node: set() for node in port_unit.values()}
    for _, sp, dp, _ in arcs:
        su, du = port_unit.get(sp), port_unit.get(dp)
        if su and du:
            succ[su].add(du)
    reached = set()
    todo = [port_unit[d] for d, _ in feeds if d in port_unit]
    while todo:
        u = todo.pop()
        if u in reached:
            continue
        reached.add(u)
        todo.extend(succ[u] - reached)
    out: List[Tuple[str, Stream]] = []
    closed = set()
    by_tag = {s.tag: s for s in ctx.fs.streams.values()}
    for name, sp, dp, tag in arcs:
        su, du = port_unit.get(sp), port_unit.get(dp)
        if su in reached or su in closed or du in closed or su is None:
            continue
        out.append((name, by_tag[tag]))
        stack = [du]
        loop = set()
        while stack:
            u = stack.pop()
            if u in closed:
                continue
            closed.add(u)
            loop.add(u)
            stack.extend(succ[u] - closed)
        ctx.note(f"the units around stream '{tag}' form a closed loop without a feed; its flow and "
                 "composition are fixed at the DWSIM values")
        if not any("pressure.fix(" in line for u, _ in loop for line in plans[u].specs):
            # pressure differences alone leave the level open and one equation too many
            ctx.loop_pressure[name] = by_tag[tag].pressure
            ctx.note(f"no unit in the closed loop around '{tag}' sets a pressure; the pressure of that stream is "
                     "fixed at the DWSIM value")
    return out


# ---------------------------------------------------------------------------
# code emission
# ---------------------------------------------------------------------------
_IMPORT_LINES = {
    "Heater": "from idaes.models.unit_models import Heater",
    "Mixer": "from idaes.models.unit_models import Mixer",
    "MomentumMixingType": "from idaes.models.unit_models import MomentumMixingType",
    "ShortcutColumn": "from dwsim2idaes.shortcut import ShortcutColumn",
    "fix_equilibrium": "from dwsim2idaes.reactors_eq import fix_equilibrium",
    "Separator": "from idaes.models.unit_models import Separator",
    "SplittingType": "from idaes.models.unit_models.separator import SplittingType",
    "EnergySplittingType": "from idaes.models.unit_models.separator import EnergySplittingType",
    "Flash": "from idaes.models.unit_models import Flash",
    "KineticPFR": "from dwsim2idaes.kinetics import KineticPFR",
    "KineticCSTR": "from dwsim2idaes.kinetics import KineticCSTR",
    "build_rate_config": "from dwsim2idaes.kinetics import build_rate_config",
    "Pump": "from idaes.models.unit_models import Pump",
    "PressureChanger": "from idaes.models.unit_models import PressureChanger",
    "ThermodynamicAssumption": "from idaes.models.unit_models.pressure_changer import ThermodynamicAssumption",
    "HeatExchanger": "from idaes.models.unit_models import HeatExchanger",
    "HeatExchangerFlowPattern": "from idaes.models.unit_models.heat_exchanger import HeatExchangerFlowPattern",
    "delta_temperature_underwood_callback":
        "from idaes.models.unit_models.heat_exchanger import delta_temperature_underwood_callback",
    "StoichiometricReactor": "from idaes.models.unit_models import StoichiometricReactor",
    "GenericReactionParameterBlock":
        "from idaes.models.properties.modular_properties import GenericReactionParameterBlock",
    "MeshColumn": "from dwsim2idaes.column import (\n    MeshColumn, column_property_config, format_profile_deviations, "
                  "mark_held_streams,\n    profile_deviations, solve_with_columns)",
}


def _literal(name: str, obj) -> str:
    return f"{name} = " + pprint.pformat(obj, width=100, sort_dicts=False, compact=True)


def _emit(ctx, fs, thermo, thermo_packages, plans, arcs, feeds, streams, duties,
          key_of, closures=(), controller_lines=()) -> str:
    multi_pkg = len(thermo_packages) > 1
    L: List[str] = []
    a = L.append
    a('IDAES model of the DWSIM flowsheet %r.' % fs.source_file)
    a("")
    a(f"Generated by dwsim2idaes {__version__}. Units are SI (K, Pa, mol/s, W).")
    a("Run this file to build, initialise and solve the model and to compare the")
    a("result with the DWSIM solution stored in the original file; import it and")
    a("call ``build_model()`` to use the flowsheet in your own optimisation study.")
    if ctx.notes:
        a("")
        a("Conversion notes:")
        for n in ctx.notes:
            a("  * " + n)
    # Keep filenames and notes as data even for multiline, quoted tags.
    doc = "\n".join(L) + "\n"
    escaped = doc.replace("\\", "\\\\").replace('"', '\\"')
    L[:] = ['"""' + escaped + '"""']
    a("import logging")
    a("from math import inf, nan")
    a("")
    a("import pyomo.environ as pyo")
    a("from pyomo.network import Arc")
    a("")
    a("from idaes.core import FlowsheetBlock")
    a("from idaes.models.properties.modular_properties import GenericParameterBlock")
    for k in sorted(ctx.imports):
        a(_IMPORT_LINES[k])
    a("")
    a("from dwsim2idaes import runtime as rt")
    if ctx.reactions:
        a("from dwsim2idaes.thermo import build_property_config, build_reaction_config")
    else:
        a("from dwsim2idaes.thermo import build_property_config")
    L.extend(purefluid.emit_imports(ctx))
    a("")
    if multi_pkg:
        a("# Property packages read from the DWSIM file (multi-package flowsheet).")
        a(_literal("THERMO_PACKAGES", thermo_packages))
        a(f"THERMO = THERMO_PACKAGES[{ctx.default_pkg_key!r}]")
    else:
        a("# Property data read from the DWSIM file (compound constants, correlations, BIPs).")
        a(_literal("THERMO", thermo))
    a("")
    if ctx.kinetics:
        a("# Kinetic reactors: the saved rate laws in SI units and, for a plug-flow reactor, the")
        a("# collocation mesh (relative volume) and the profile the solution starts from.")
        a(_literal("KINETICS", ctx.kinetics))
        a("")
    if ctx.reactions:
        a("# Stoichiometric reaction sets read from the DWSIM file.")
        a(_literal("REACTIONS", ctx.reactions))
        a("")
    if ctx.columns:
        a("# Columns: specifications and the stage profile stored in the file, which is the starting")
        a("# point of the solution and the reference for validation. Stage 1 is the top.")
        a(_literal("COLUMNS", ctx.columns))
        a("")
    a("# Converged DWSIM stream results: used as the initial guess and as the reference")
    a("# for validation. 'ports' is where the stream lives in the IDAES flowsheet")
    a("# (first the port that produces it, then the ports that consume it).")
    a(_literal("STREAMS", streams))
    a("")
    duties = dict(duties)
    for p in plans:
        for name, rec in p.duties.items():
            while duties.get(name, rec) is not rec:          # DWSIM allows two units with one tag
                name += "'"
            duties[name] = rec
    a("# Duties and powers reported by DWSIM (W), for validation.")
    a(_literal("DUTIES", duties))
    a("")
    L.extend(purefluid.emit_states(ctx))
    a(_literal("UNITS", [n for p in plans for n in p.init]))
    a("")
    a("")
    a("def build_model():")
    a('    """Build the flowsheet: property package(s), unit models and connections."""')
    a(f"    m = pyo.ConcreteModel(name={fs.name!r})")
    a("    m.fs = FlowsheetBlock(dynamic=False)")
    sets = ctx.phase_sets or (set() if ctx.pure or ctx.pure.steam else {(ctx.default_pkg_key, "VLE")})
    order_mode = {"VLE": 0, "Vap": 1, "Liq": 2}
    for pkg_key, mode in sorted(sets, key=lambda x: (x[0], order_mode[x[1]])):
        attr = ctx._props_attr(pkg_key, mode)
        spec_expr = f"THERMO_PACKAGES[{pkg_key!r}]" if multi_pkg else "THERMO"
        if mode == "VLE":
            a(f"    {attr} = GenericParameterBlock(**build_property_config({spec_expr}))")
        elif mode == "Vap":
            a("    # vapour-only variant for units where DWSIM found no liquid")
            a(f'    {attr} = GenericParameterBlock(**build_property_config({spec_expr}, phases="Vap"))')
        else:
            a("    # liquid-only variant for units where DWSIM found no vapour")
            a(f'    {attr} = GenericParameterBlock(**build_property_config({spec_expr}, phases="Liq"))')
    L.extend(purefluid.emit_packages(ctx, multi_pkg))
    a("")
    for p in plans:
        a(f"    # {p.kind} {p.tag!r}")
        for line in p.build:
            a("    " + line)
    a("")
    L.extend(purefluid.emit_regimes(ctx, list(key_of.values())))
    a("    # connections (one Arc per DWSIM material stream; recycle blocks vanish)")
    for p in plans:
        for name, src, dst in p.internal_arcs:
            a(f"    m.fs.{name} = Arc(source=m.fs.{src}, destination=m.fs.{dst})")
    for name, src, dst, tag in arcs:
        a(f"    m.fs.{name} = Arc(source=m.fs.{src}, destination=m.fs.{dst})  # {tag!r}")
    a('    pyo.TransformationFactory("network.expand_arcs").apply_to(m)')
    L.extend(purefluid.emit_links(ctx))
    a("    return m")
    a("")
    a("")
    a("def set_specifications(m):")
    a('    """Fix the same degrees of freedom that are specified in DWSIM."""')
    a("    # feed streams")
    for dst, s in feeds:
        special = purefluid.emit_feed(ctx, dst, s, key_of)
        if special:
            L.extend(special)
            continue
        a(f"    rt.fix_feed(m.fs.{dst},  # {s.tag!r}")
        a(f"                flow_mol={_num(s.flow_mol)}, temperature={_num(s.temperature)}, "
          f"pressure={_num(s.pressure)},")
        x = {key_of[n]: float(f"{v:.12g}") for n, v in s.z.items() if n in key_of}
        if _vapor_fraction_feed(s):
            # two-phase feed: fix DWSIM's phase split, not T (see rt.fix_feed)
            a(f"                mole_frac={x!r},")
            a(f"                vapor_fraction={_num(s.vapor_fraction)})")
        else:
            a(f"                mole_frac={x!r})")
    if closures:
        a("")
        a("    # closed loops without a feed: the circulating amount is not fixed by the")
        a("    # steady-state balances, so it is set to the DWSIM value at one stream")
    for arc, s in closures:
        x = {key_of[n]: float(f"{v:.12g}") for n, v in s.z.items() if n in key_of}
        close = purefluid.emit_close_loop(ctx, next(d for n, _, d, _ in arcs if n == arc))
        level = f", pressure={_num(ctx.loop_pressure[arc])}" if arc in ctx.loop_pressure else ""
        a(f"    {close}(m.fs.{arc}, flow_mol={_num(s.flow_mol)}, mole_frac={x!r}{level})  # {s.tag!r}")
    for p in plans:
        if not p.specs:
            continue
        a("")
        a(f"    # {p.kind} {p.tag!r}")
        a(f"    u = m.fs.{p.key}")
        for line in p.specs:
            a("    " + line)
    if controller_lines:
        a("")
        a("    # translated Adjust / Spec controller constraints")
        for line in controller_lines:
            a("    " + line)
    a("")
    a("")
    a("def initialize(m, outlvl=logging.WARNING):")
    a('    """Initialise every unit at its DWSIM inlet state (no tear streams needed)."""')
    a("    return rt.initialize(m, STREAMS, UNITS, outlvl=outlvl)")
    a("")
    a("")
    a("def build_and_solve(tee=False):")
    a("    m = build_model()")
    a("    set_specifications(m)")
    a("    rt.check_dof(m)")
    a("    initialize(m)")
    if ctx.columns:
        a("    # holds a column at its DWSIM products if the flowsheet does not converge with it")
        a("    results = solve_with_columns(m, COLUMNS, tee=tee)")
    else:
        a("    results = rt.solve(m, tee=tee)")
    a("    return m, results")
    a("")
    a("")
    a('if __name__ == "__main__":')
    a("    m, results = build_and_solve()")
    a('    print("solver:", results.solver.termination_condition)')
    if ctx.columns:
        a("    rows = mark_held_streams(rt.compare(m, STREAMS), m, COLUMNS, STREAMS)")
        a("    print(rt.format_comparison(rows))")
        a("    print()")
        a("    print(format_profile_deviations(profile_deviations(m, COLUMNS)))")
    else:
        a("    print(rt.format_comparison(rt.compare(m, STREAMS)))")
    a("    print()")
    a("    print(rt.format_duties(rt.unit_duties(m, DUTIES)))")
    return "\n".join(L) + "\n"

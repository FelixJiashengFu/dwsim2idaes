"""Compare the results stored in a DWSIM file with the converted property model.

A solved flowsheet mixes every cause of a deviation: the property model, the unit
models, and a reference that was never converged. Here nothing is solved. The property
packages the converter builds are evaluated at the temperatures, pressures and
compositions saved in the file, and the saved unit specifications and duties are
compared with the saved streams around each unit. Every finding has an ``origin``:

* ``"model"``: the converted property model does not reproduce the K-values, the phase
  split, the enthalpy or the duty that DWSIM saved;
* ``"file"``: two numbers inside the file contradict each other, so a deviation there
  says nothing about the conversion.
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from pyomo.common.numeric_types import native_types
from pyomo.environ import value

from .codegen import LOGICAL, PASSTHROUGH, REFERENCE_MASS_TOL, reference_mass_imbalance
from .ir import Flowsheet, Stream, Unit
from .thermo import (
    CUBIC_MODELS, ThermoError, build_property_config, refresh_lee_kesler, thermo_spec)

# default limits, see audit_flowsheet()
LIMITS = {
    # largest |ln(K_model / K_file)| over the compounds of a two-phase stream
    "k_value": 0.05,
    # vapour fraction from a flash with the converted model against the stored one
    "phase": 0.01,
    # J/mol; about 1 K of the sensible heat of a light gas or 0.3 % of a heat of vaporisation
    "enthalpy": 100.0,
    # duty from the enthalpies of the converted model against the stored streams, relative
    "duty": 0.05,
    # stored duty against the stored enthalpies of the streams, relative
    "balance": 0.01,
}
# a stream has two phases if its vapour fraction is this far from 0 and 1
TWO_PHASE_VF = 1e-3
# the smallest gap of an energy balance worth reporting, J per mole of feed
ENERGY_FLOOR = 5.0
# a recycle block passes its stream on with DWSIM's convergence tolerance
RECYCLE_TOL = 0.01
NEGLIGIBLE_FLOW = 1e-9
# a stream with a compound above this mole fraction is a pure fluid
PURE = 1.0 - 1e-6

EXIT_AGREES, EXIT_MODEL, EXIT_NOTHING, EXIT_FILE = 0, 1, 2, 3


# ---------------------------------------------------------------------------
# result
# ---------------------------------------------------------------------------
@dataclass
class Audit:
    """Outcome of :func:`audit_flowsheet`; all values in SI units.

    ``streams`` has a row per checked stream and ``units`` a row per check of a unit.
    ``defaults`` lists parameters the file lacks and the value used instead, and
    ``skipped`` what was not checked, with the reason.
    """
    file: str
    dwsim_version: str
    models: Dict[str, str]
    limits: Dict[str, float]
    streams: List[dict] = field(default_factory=list)
    units: List[dict] = field(default_factory=list)
    defaults: List[str] = field(default_factory=list)
    skipped: List[dict] = field(default_factory=list)

    @property
    def findings(self) -> List[dict]:
        """Every number outside its limit: ``{origin, where, check, stored, found, ...}``."""
        out = []
        for s in self.streams:
            for check in s["failed"]:
                out.append(dict(s["checks"][check], origin="model", where=s["stream"], check=check,
                                made_by=s["made_by"]))
        for u in self.units:
            if not u["ok"]:
                out.append({**{k: v for k, v in u.items() if k not in ("unit", "ok")}, "where": u["unit"]})
        return out

    @property
    def exit_code(self) -> int:
        """0: all within the limits, 1: the property model deviates, 3: only the file
        contradicts itself, 2: no stored result could be compared with a converted model."""
        if not any(s["checks"] for s in self.streams):
            return EXIT_NOTHING
        origins = {f["origin"] for f in self.findings}
        return EXIT_MODEL if "model" in origins else EXIT_FILE if origins else EXIT_AGREES

    def to_dict(self) -> dict:
        return {
            "file": self.file, "dwsim_version": self.dwsim_version, "models": self.models,
            "limits": self.limits, "exit_code": self.exit_code, "findings": self.findings,
            "streams": self.streams, "units": self.units, "defaults": self.defaults,
            "skipped": self.skipped,
        }

    def report(self, verbose: bool = False) -> str:
        return "\n".join(_format(self, verbose))


# ---------------------------------------------------------------------------
# the converted property package at stored states
# ---------------------------------------------------------------------------
def _evaluate(expr, known: dict) -> float:
    """Like ``pyomo.environ.value``, but computes every named expression once.

    The enthalpy of a cubic equation of state refers to a(T) of each compound in every
    term of its double sums; with twenty compounds Pyomo needs seconds for one number.
    """
    if expr.__class__ in native_types:
        return expr
    if not expr.is_expression_type():
        return value(expr)
    named = expr.is_named_expression_type()
    if named and id(expr) in known:
        return known[id(expr)]
    result = expr._apply_operation([_evaluate(a, known) for a in expr.args])
    if named:
        known[id(expr)] = result
    return result


class _Package:
    """One converted property package, evaluated without solving any equation.

    The numbers come from the expressions of an IDAES state block, not from formulas
    of this module, so they are those of the model the converter writes.
    """

    def __init__(self, spec: dict, names: List[str], fs: Flowsheet):
        import pyomo.environ as pyo
        from idaes.core import FlowsheetBlock
        from idaes.models.properties.modular_properties import GenericParameterBlock

        self.model = spec["model"]
        self.key = {n: fs.compounds[n].key for n in names}
        m = pyo.ConcreteModel()
        m.fs = FlowsheetBlock(dynamic=False)
        m.fs.props = GenericParameterBlock(**build_property_config(spec))
        m.fs.state = m.fs.props.build_state_block([0], defined_state=True)
        self._m, self.sb = m, m.fs.state[0]     # the block dies with its model

    def composition(self, x: Dict[str, float]) -> Optional[Dict[str, float]]:
        """Mole fractions by model compound, normalised; None if there are none."""
        out = {key: max(x.get(n, 0.0), 0.0) for n, key in self.key.items()}
        total = sum(out.values())
        return {k: v / total for k, v in out.items()} if total > 0.5 else None

    def _set(self, var, value):
        var.set_value(value, skip_validation=True)

    def set_state(self, s: Stream, z: Dict[str, float]):
        sb = self.sb
        self._set(sb.temperature, s.temperature)
        self._set(sb.pressure, s.pressure)
        self._set(sb.flow_mol, 1.0)
        for j, v in z.items():
            self._set(sb.mole_frac_comp[j], v)

    def phase_enthalpy(self, phase: str, x: Dict[str, float]) -> float:
        """J/mol at the temperature and pressure set last."""
        logs = self.sb.component("log_mole_frac_phase_comp")
        for j, v in x.items():
            v = max(v, 1e-30)           # some mixing rules take its logarithm
            self._set(self.sb.mole_frac_phase_comp[phase, j], v)
            if logs is not None:
                self._set(logs[phase, j], math.log(v))
        refresh_lee_kesler(self.sb)     # its densities are variables; nothing is solved here
        return float(_evaluate(self.sb.enth_mol_phase[phase], {}))

    def enthalpy(self, s: Stream) -> float:
        """Molar enthalpy of a stream with the phase split DWSIM saved, J/mol."""
        z = self.composition(s.z)
        if z is None:
            raise ValueError("no composition")
        self.set_state(s, z)
        vf = min(max(s.vapor_fraction, 0.0), 1.0)
        if vf >= 1.0 - 1e-6:
            return self.phase_enthalpy("Vap", z)
        if vf <= 1e-6:
            return self.phase_enthalpy("Liq", z)
        y, x = self.composition(s.vapor.x), self.composition(s.liquid.x)
        if y is None or x is None:
            raise ValueError("no phase compositions")
        return vf * self.phase_enthalpy("Vap", y) + (1.0 - vf) * self.phase_enthalpy("Liq", x)

    def equilibrium(self, s: Stream, k_limit: float) -> dict:
        """K-values at the stored phase compositions, and a flash at the stored T, P, z.

        ``saturated`` replaces ``phase`` for a pure fluid whose K-value is within
        ``k_limit`` of 1: its T and P do not fix the split. Vapour pressures that differ
        by 1 % (0.3 K) would otherwise turn all of its vapour into liquid.
        """
        import numpy as np
        from .equilibrium import compare_split, fugacity_model, k_value_gap
        z = self.composition(s.z)
        if z is None:
            raise ValueError("no composition")
        self.set_state(s, z)
        model = fugacity_model(self.sb)
        T, comps, vf = s.temperature, model.comps, s.vapor_fraction
        out: dict = {}
        x = y = None
        zs = np.array([max(z[j], 1e-60) for j in comps])
        two_phase = TWO_PHASE_VF < vf < 1.0 - TWO_PHASE_VF
        pure, ln_k = int(zs.argmax()), 0.0
        if zs[pure] > PURE:
            ln_k = float((model.ln_phi(T, "Liq", zs) - model.ln_phi(T, "Vap", zs))[pure])
            if two_phase and ln_k != 0.0:       # 0: one compressibility root, no two phases
                out["k_value"] = {"compound": comps[pure], "stored": 1.0,
                                  "found": math.exp(min(ln_k, 700.0)), "deviation": ln_k}
        elif two_phase:
            xd, yd = self.composition(s.liquid.x), self.composition(s.vapor.x)
            if xd is not None and yd is not None:
                x, y = (np.array([d[j] for j in comps]) for d in (xd, yd))
                gap = k_value_gap(model, T, x, y)
                if gap is not None:
                    out["k_value"] = gap
        try:
            found, same = compare_split(model, T, zs, vf, x, y)
        except ArithmeticError:         # not converged, close to a critical point
            return out
        if not same and 0.0 < abs(ln_k) <= k_limit:
            out["saturated"] = True
            return out
        if found.phase == "fluid":
            # one compressibility root: "vapour" and "liquid" are only names for it
            out["phase"] = {"stored": vf, "found": vf if same else None,
                            "deviation": 0.0 if same else None}
        else:
            out["phase"] = {"stored": vf, "found": found.vapor_fraction,
                            "deviation": 0.0 if same else found.vapor_fraction - vf}
        return out


def _packages(fs: Flowsheet, audit: Audit) -> Dict[str, _Package]:
    """Build every package that a stream or a unit of the file refers to."""
    used = [s.package_id for s in fs.streams.values()] + [u.package_id for u in fs.units.values()]
    ids = [i for i in dict.fromkeys(used) if i in fs.packages]
    if not ids:
        ids = list(fs.packages)[:1]
    out: Dict[str, _Package] = {}
    built: List[Tuple[dict, _Package]] = []

    def present(streams) -> List[str]:
        return [n for n in fs.compounds if any(s.z.get(n, 0.0) > 1e-12 for s in streams)]

    for pid in ids:
        pkg = fs.packages[pid]
        label = pkg.tag or pkg.kind
        names = present(fs.streams.values())
        if not names:
            continue
        try:
            try:
                spec = thermo_spec(fs, pkg, names)
            except ThermoError:
                # The converter gives every package all compounds and stops here. One that
                # it cannot describe need not be in the streams of this package.
                names = present([s for s in fs.streams.values() if _package_id(fs, s.package_id) == pid])
                if not names:
                    raise
                spec = thermo_spec(fs, pkg, names)
            notes = spec.pop("notes")
            same = next((p for known, p in built if known == spec), None)
            new = same is None
            if new:
                same = _Package(spec, names, fs)
        except ThermoError as err:
            audit.skipped.append({"what": f"property package {label}", "reason": str(err)})
            continue
        except Exception as err:        # one package IDAES cannot build must not end the audit
            audit.skipped.append({"what": f"property package {label}",
                                  "reason": f"IDAES could not build it: {str(err)[:200]}"})
            continue
        if new:
            built.append((spec, same))
            audit.defaults.extend(d for d in notes + _defaults(spec) if d not in audit.defaults)
        out[pid] = same
        audit.models[label if label not in audit.models else f"{label} ({pid})"] = same.model
    return out


def _package_id(fs: Flowsheet, package_id: str) -> str:
    """The converter falls back to the first package of the file."""
    return package_id if package_id in fs.packages else next(iter(fs.packages), "")


def _defaults(spec: dict) -> List[str]:
    """Parameters the file does not have, with what the model uses instead."""
    out = []
    comps = spec["components"]
    for prop, form, text in (("psat", "lee_kesler", "vapour pressure from the Lee-Kesler equation"),
                             ("dens_liq", "rackett", "liquid density from the Rackett equation")):
        names = [c["name"] for c in comps.values() if (c.get(prop) or {}).get("form") == form]
        if names:
            out.append(f"no correlation in the file, {text}: " + ", ".join(names))
    model = spec["model"]
    keys = list(comps)
    pairs = [(a, b) for i, a in enumerate(keys) for b in keys[i + 1:]]
    if model in CUBIC_MODELS:
        table = spec.get("kij", {})
        known = {frozenset(k.split("|")) for k, v in table.items() if v}
        what = f"{model} pairs have k_ij = 0"
    elif model in ("NRTL", "UNIQUAC", "Wilson"):        # parameters per pair of compounds
        table = spec.get(model.lower(), {})
        known = {frozenset(k.split("|")) for k, rec in table.items()
                 if any(v for name, v in rec.items() if name != "alpha12")}
        what = f"pairs have no {model} parameters and are treated as ideal"
    else:
        return out
    missing = [f"{a}/{b}" for a, b in pairs if frozenset((a, b)) not in known]
    if missing:
        out.append(f"{len(missing)} of {len(pairs)} {what}: " + ", ".join(missing[:6])
                   + (", ..." if len(missing) > 6 else ""))
    return out


# ---------------------------------------------------------------------------
# streams
# ---------------------------------------------------------------------------
def _flowing(s: Optional[Stream], fmax: float) -> bool:
    return (s is not None and s.flow_mol > NEGLIGIBLE_FLOW * fmax and math.isfinite(s.flow_mol)
            and math.isfinite(s.temperature) and s.temperature > 0.0 and s.pressure > 0.0)


def _other_phases(s: Stream) -> str:
    """Why the vapour-liquid model cannot describe a stream, or ''."""
    if s.liquid2_fraction > 1e-6:
        return "DWSIM found a second liquid phase"
    if s.solid_fraction > 1e-6:
        return "DWSIM found a solid phase"
    return ""


def _molar_mass(fs: Flowsheet, s: Stream) -> float:
    """kg/mol; NaN for a stream saved without a composition."""
    total = sum(v for n, v in s.z.items() if n in fs.compounds)
    if not total > 0.0:
        return float("nan")
    return sum(v * fs.compounds[n].mw for n, v in s.z.items() if n in fs.compounds) / total / 1000.0


def _mass_flow(fs: Flowsheet, s: Stream) -> float:
    """kg/s, the basis of the stored enthalpies. The stored value comes first: molar flow
    times molar mass differs from it where the mole fractions do not add up to 1 and
    where DWSIM took another molar mass (CoolProp's incompressible fluids)."""
    return s.flow_mass if s.flow_mass > 0.0 else s.flow_mol * _molar_mass(fs, s)


def _stores_enthalpies(fs: Flowsheet) -> bool:
    """False for a file written by another program that left them at zero."""
    return any(math.isfinite(s.enth_mass) and s.enth_mass != 0.0 for s in fs.streams.values())


def _check_streams(fs: Flowsheet, packages: Dict[str, _Package], audit: Audit, fmax: float):
    """Fill ``audit.streams`` and return the model enthalpies, J/mol, by stream id."""
    enthalpy: Dict[str, float] = {}
    has_enthalpy = _stores_enthalpies(fs)
    if not has_enthalpy:
        audit.skipped.append({"what": "enthalpies and energy balances",
                              "reason": "the file stores an enthalpy of zero for every stream"})
    for s in fs.streams.values():
        if not _flowing(s, fmax):
            continue
        reason = _other_phases(s)
        package = packages.get(_package_id(fs, s.package_id))
        if reason or package is None:
            if reason:
                audit.skipped.append({"what": f"stream {s.tag}", "reason": reason})
            continue
        checks: Dict[str, dict] = {}
        try:
            checks.update(package.equilibrium(s, audit.limits["k_value"]))
            if checks.pop("saturated", False):
                audit.skipped.append({"what": f"phase split of stream {s.tag}",
                                      "reason": "a pure fluid within the K-value limit of its boiling point, "
                                                "where temperature and pressure do not fix the split"})
            elif "phase" not in checks:
                audit.skipped.append({"what": f"phase split of stream {s.tag}",
                                      "reason": "the flash did not converge (near a critical point?)"})
        except NotImplementedError:
            pass                        # a single-phase package has no phase split to compare
        except Exception as err:
            audit.skipped.append({"what": f"phase split of stream {s.tag}", "reason": str(err)[:120]})
        if has_enthalpy:
            try:
                h = package.enthalpy(s)
                enthalpy[s.id] = h
                stored = s.enth_mass * _molar_mass(fs, s)
                if math.isfinite(stored) and math.isfinite(h):
                    checks["enthalpy"] = {"stored": stored, "found": h, "deviation": h - stored}
            except Exception as err:
                audit.skipped.append({"what": f"enthalpy of stream {s.tag}", "reason": str(err)[:120]})
        failed = []
        for name, c in checks.items():
            c["limit"] = audit.limits[name]
            if c["deviation"] is None or abs(c["deviation"]) > c["limit"]:
                failed.append(name)
        maker = fs.units.get(s.source) if s.source else None
        audit.streams.append({
            "stream": s.tag, "made_by": maker.kind if maker else None, "model": package.model,
            "temperature": s.temperature, "pressure": s.pressure, "flow_mol": s.flow_mol,
            "vapor_fraction": s.vapor_fraction, "checks": checks, "failed": failed})
    return enthalpy


# ---------------------------------------------------------------------------
# units
# ---------------------------------------------------------------------------
def _number(u: Unit, name: str) -> float:
    try:
        return float(u.params.get(name))
    except (TypeError, ValueError):
        return float("nan")


def _flag(u: Unit, name: str) -> bool:
    return str(u.params.get(name, "")).lower() == "true"


def _reaction_heat(fs: Flowsheet, u: Unit, ins: List[Stream], outs: List[Stream]) -> Optional[float]:
    """Heat of the reactions, W, from the change of the stored component flows.

    DWSIM's stream enthalpies have no heats of formation, so the energy balance of a
    reactor carries the heat of reaction as a term of its own. None if the active
    reactions of the unit do not explain the change of composition, or explain it in
    more than one way.
    """
    import numpy as np
    rset = fs.reaction_sets.get(str(u.params.get("ReactionSetID", "")))
    reactions = [fs.reaction_defs[e["reaction_id"]] for e in (rset.reactions if rset else [])
                 if e["active"] and e["reaction_id"] in fs.reaction_defs]
    reactions = [r for r in reactions if r.stoichiometry.get(r.base_reactant)]
    if not reactions:
        return None
    names = list(fs.compounds)
    change = np.array([sum(s.flow_mol * s.z.get(n, 0.0) for s in outs)
                       - sum(s.flow_mol * s.z.get(n, 0.0) for s in ins) for n in names])
    # per mole of base reactant consumed, the basis of DWSIM's heat of reaction
    nu = np.array([[r.stoichiometry.get(n, 0.0) / abs(r.stoichiometry[r.base_reactant])
                    for r in reactions] for n in names])
    consumed, _, rank, _ = np.linalg.lstsq(nu, change, rcond=None)
    if rank < len(reactions) or np.abs(nu @ consumed - change).max() > 1e-3 * max(np.abs(change).max(), 1e-30):
        return None
    return float(sum(r.reaction_heat * n for r, n in zip(reactions, consumed)))


# Reactors whose stored duty is the enthalpy change of the streams plus a constant heat
# per mole of base reactant. DWSIM integrates it along the length of a plug-flow reactor
# instead, and a Gibbs reactor has no reactions, so those two have no rule here.
_REACTORS = {"Reactor_Conversion", "Reactor_Equilibrium", "Reactor_CSTR"}


def _stored_duty(u: Unit) -> Optional[float]:
    """Heat and work into the fluid according to the unit itself, W; None if unknown."""
    duty = _number(u, "DeltaQ") * 1000.0
    if u.kind in ("Valve", "Mixer", "Splitter", "OrificePlate"):
        return 0.0
    if u.kind in ("Heater", "Cooler"):
        efficiency = _number(u, "Eficiencia") / 100.0
        duty *= efficiency if efficiency > 0.0 else 1.0
        # in this mode DWSIM adds the energy stream to the fluid, in a cooler as well
        return -duty if u.kind == "Cooler" and u.params.get("CalcMode") != "EnergyStream" else duty
    if u.kind == "Expander":
        return -duty
    if u.kind in ("Pump", "Compressor", "Pipe"):
        return duty
    if u.kind in ("Vessel", "Tank"):
        return duty if math.isfinite(duty) else 0.0
    if u.kind == "ComponentSeparator":
        return -_number(u, "EnergyImb") * 1000.0
    if u.kind in _REACTORS:
        return 0.0 if u.params.get("ReactorOperationMode") == "Adiabatic" else duty
    return None


def _specs(u: Unit, ins: Dict[int, Stream], outs: Dict[int, Stream]):
    """``(name, stored specification, the same from the streams, limit, unit of measure)``."""
    s_in = ins[min(ins)] if ins else None
    s_out = max(outs.values(), key=lambda s: s.flow_mol) if outs else None
    if s_in is None or s_out is None:
        return
    mode = str(u.params.get("CalcMode", ""))
    dp, p_tol = s_in.pressure - s_out.pressure, 1.0 + 1e-3 * s_in.pressure
    t_tol = 0.05
    if u.kind in ("Heater", "Cooler"):
        yield "pressure drop", _number(u, "DeltaP"), dp, p_tol, "Pa"
        if mode == "OutletTemperature":
            yield "outlet temperature", _number(u, "OutletTemperature"), s_out.temperature, t_tol, "K"
        elif mode == "TemperatureChange":
            yield "temperature change", _number(u, "DeltaT"), s_out.temperature - s_in.temperature, t_tol, "K"
        elif mode == "OutletVaporFraction":
            yield "outlet vapour fraction", _number(u, "OutletVaporFraction"), s_out.vapor_fraction, 1e-3, ""
    elif u.kind in ("Pump", "Compressor", "Expander", "Valve"):
        if mode == "OutletPressure":
            name = {"Pump": "Pout", "Valve": "OutletPressure"}.get(u.kind, "POut")
            yield "outlet pressure", _number(u, name), s_out.pressure, p_tol, "Pa"
        elif mode in ("Delta_P", "DeltaP"):
            change = dp if u.kind in ("Valve", "Expander") else -dp
            yield "pressure change", _number(u, "DeltaP"), change, p_tol, "Pa"
    elif u.kind == "Vessel":
        if _flag(u, "OverrideT"):
            yield "flash temperature", _number(u, "FlashTemperature"), s_out.temperature, t_tol, "K"
        if _flag(u, "OverrideP"):
            yield "flash pressure", _number(u, "FlashPressure"), s_out.pressure, p_tol, "Pa"
    elif u.kind.startswith("Reactor_"):
        reactor = u.params.get("ReactorOperationMode")
        if reactor == "OutletTemperature":
            yield "outlet temperature", _number(u, "OutletTemperature"), s_out.temperature, t_tol, "K"
        elif reactor == "Isothermic" and len(ins) == 1:
            yield "temperature change", 0.0, s_out.temperature - s_in.temperature, t_tol, "K"
    elif u.kind == "Splitter" and u.params.get("OperationMode") == "SplitRatios":
        # a list, or a comma-separated text next to the list in files of older versions
        ratios = u.params.get("SplitRatios") or u.params.get("Ratios") or []
        ratios = ratios.split(",") if isinstance(ratios, str) else ratios
        for i, s in outs.items():
            try:
                yield f"split ratio {i + 1}", float(ratios[i]), s.flow_mol / s_in.flow_mol, 1e-3, ""
            except (TypeError, ValueError, IndexError):
                continue


def _row(u: Unit, check: str, stored: float, found: float, limit: float, measure: str, origin: str) -> dict:
    gap = found - stored
    return {"unit": u.tag, "kind": u.kind, "check": check, "stored": stored, "found": found,
            "deviation": gap, "limit": limit, "measure": measure, "origin": origin, "ok": abs(gap) <= limit}


def _check_units(fs: Flowsheet, packages: Dict[str, _Package], audit: Audit, fmax: float,
                 enthalpy: Dict[str, float]):
    """Fill the unit rows of ``audit``; ``enthalpy`` is the model's, J/mol by stream id."""
    limits = audit.limits
    has_enthalpy = _stores_enthalpies(fs)
    no_rule: Counter = Counter()
    mixed: List[str] = []

    def package_of(package_id: str):
        """Two packages of a file with the same data are one package here."""
        pid = _package_id(fs, package_id)
        return id(packages[pid]) if pid in packages else pid

    for u in fs.units.values():
        if u.kind in LOGICAL:
            continue
        ins, outs = ({i: fs.streams[sid] for i, sid in ports.items() if _flowing(fs.streams.get(sid), fmax)}
                     for ports in (u.inlets, u.outlets))
        if not ins or not outs:
            continue
        if u.kind in PASSTHROUGH:
            a, b = ins[min(ins)], outs[min(outs)]
            for name, attr, measure in (("temperature", "temperature", "K"), ("pressure", "pressure", "Pa"),
                                        ("molar flow", "flow_mol", "mol/s")):
                va, vb = getattr(a, attr), getattr(b, attr)
                audit.units.append(_row(u, f"{name} passed on", va, vb, RECYCLE_TOL * abs(va), measure, "file"))
            continue

        gap = reference_mass_imbalance(fs, u)
        if gap is not None:
            audit.units.append(_row(u, "mass balance", 0.0, gap, REFERENCE_MASS_TOL, "of the flow", "file"))
        for name, stored, found, limit, measure in _specs(u, ins, outs):
            if math.isfinite(stored) and math.isfinite(found):
                audit.units.append(_row(u, name, stored, found, limit, measure, "file"))

        def balance(what, a: List[Stream], b: List[Stream], stored: Optional[float], extra: float = 0.0,
                    package: str = u.package_id):
            """Enthalpy out minus in: stored duty, stored streams, streams with the model."""
            if not has_enthalpy:
                return
            if len({package_of(i) for i in [package] + [s.package_id for s in a + b]}) > 1:
                # DWSIM computes the unit with one package and its streams with others
                mixed.append(u.tag)
                return
            feed = sum(s.flow_mol for s in a)
            m_in, m_out = (sum(_mass_flow(fs, s) for s in side) for side in (a, b))
            file_q = sum(s.enth_mass * _mass_flow(fs, s) for s in b) \
                - sum(s.enth_mass * _mass_flow(fs, s) for s in a) + extra
            if stored is not None and math.isfinite(stored) and math.isfinite(file_q):
                limit = max(limits["balance"] * max(abs(stored), abs(extra)), ENERGY_FLOOR * feed)
                if abs(m_out - m_in) <= REFERENCE_MASS_TOL * max(m_in, m_out):
                    # a gap the mass balance accepts carries an enthalpy with an arbitrary zero
                    limit += abs(m_out - m_in) * max(abs(s.enth_mass) for s in a + b)
                audit.units.append(_row(u, what, stored, file_q, limit, "W", "file"))
            missing = float("nan")      # no enthalpy: outside the model, see audit.skipped
            model_q = sum(_mass_flow(fs, s) * enthalpy.get(s.id, missing) / _molar_mass(fs, s) for s in b) \
                - sum(_mass_flow(fs, s) * enthalpy.get(s.id, missing) / _molar_mass(fs, s) for s in a) + extra
            if math.isfinite(file_q) and math.isfinite(model_q):
                limit = max(limits["duty"] * abs(file_q), limits["enthalpy"] * feed)
                audit.units.append(_row(u, what, file_q, model_q, limit, "W", "model"))

        if u.kind == "HeatExchanger" and set(ins) == set(outs) == {0, 1}:
            hot = 0 if ins[0].temperature >= ins[1].temperature else 1
            cold = 1 - hot
            q, loss = _number(u, "Q") * 1000.0, _number(u, "HeatLoss") * 1000.0
            loss = loss if math.isfinite(loss) else 0.0
            # DWSIM stores the heat of the side it computes first
            q_cold = q - loss if u.params.get("CalculationMode") == "CalcTempColdOut" else q
            # the converter prefers the package of the entering stream here
            for side, what, stored in ((cold, "heat into the cold side", q_cold),
                                       (hot, "heat into the hot side", -(q_cold + loss))):
                balance(what, [ins[side]], [outs[side]], stored,
                        package=ins[side].package_id or u.package_id)
            continue
        extra = 0.0
        stored = _stored_duty(u)
        if u.kind in _REACTORS:
            heat = _reaction_heat(fs, u, list(ins.values()), list(outs.values()))
            if heat is None:
                audit.skipped.append({"what": f"energy balance of {u.kind} {u.tag}",
                                      "reason": "its reactions do not determine the change of composition"})
                continue
            extra = heat
        if stored is None:
            no_rule[u.kind] += 1
            continue
        balance("energy balance", list(ins.values()), list(outs.values()), stored, extra)
    if mixed:
        audit.skipped.append({"what": "energy balance of " + ", ".join(dict.fromkeys(mixed)),
                              "reason": "the unit and its streams use different property packages"})
    for kind, n in sorted(no_rule.items()):
        audit.skipped.append({"what": f"energy balance of {n} x {kind}",
                              "reason": "no rule for the stored duty of this unit"})


# ---------------------------------------------------------------------------
# entry points
# ---------------------------------------------------------------------------
def check_audit_limits(limits: Dict[str, float]) -> None:
    for name, value in limits.items():
        if name not in LIMITS:
            raise ValueError(f"unknown metric {name!r}, choose from {', '.join(LIMITS)}")
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} limit must be finite and nonnegative")


def audit_flowsheet(fs: Flowsheet, limits: Optional[Dict[str, float]] = None) -> Audit:
    """Check the stored results of ``fs`` against the converted property packages.

    ``limits`` overrides entries of :data:`LIMITS`. Works for a flowsheet that cannot be
    converted as a whole: a property package or stream outside the converter's reach is
    listed in ``skipped``. The flowsheet is not changed and no equation is solved.
    """
    limits = dict(limits or {})
    check_audit_limits(limits)
    audit = Audit(file=fs.source_file, dwsim_version=fs.dwsim_version, models={}, limits={**LIMITS, **limits})
    flows = [s.flow_mol for s in fs.streams.values() if math.isfinite(s.flow_mol)]
    fmax = max(flows, default=0.0)
    packages = _packages(fs, audit)
    enthalpy = _check_streams(fs, packages, audit, fmax)
    _check_units(fs, packages, audit, fmax, enthalpy)
    return audit


def audit_file(path, limits: Optional[Dict[str, float]] = None) -> Audit:
    """:func:`audit_flowsheet` for a ``.dwxmz`` or ``.dwxml`` file."""
    from .reader import read_flowsheet
    return audit_flowsheet(read_flowsheet(str(path)), limits)


# ---------------------------------------------------------------------------
# text report
# ---------------------------------------------------------------------------
_STREAM_CHECKS = (
    ("k_value", "K-values", "|ln K ratio|", "{:.3g}"),
    ("phase", "phase split", "vapour fraction", "{:.3g}"),
    ("enthalpy", "enthalpy", "J/mol", "{:.4g}"),
)


# units that run code from outside DWSIM and write the results into their outlets
_FOREIGN = {"CapeOpenUO", "CustomUO", "ExcelUO", "FlowsheetUO"}


def _describe(f: dict) -> str:
    """One finding in words."""
    where, check = f["where"], f["check"]
    if f.get("made_by") in _FOREIGN:
        where += f" (written by a {f['made_by']}, which may use another property model)"
    if check == "k_value":
        return (f"{where}: K of {f['compound']} is {f['stored']:.4g} in the file and {f['found']:.4g} with the "
                f"converted model at the same compositions ({math.expm1(f['deviation']):+.1%})")
    if check == "phase":
        found = "a single fluid phase" if f["found"] is None else f"{f['found']:.4f}"
        return f"{where}: vapour fraction {f['stored']:.4f} in the file, a flash with the converted model gives {found}"
    if check == "enthalpy":
        return (f"{where}: enthalpy {f['stored']:.0f} J/mol in the file, {f['found']:.0f} J/mol with the "
                f"converted model ({f['deviation']:+.0f})")
    if check == "mass balance":
        return f"{where} ({f['kind']}): mass out minus mass in is {f['found']:+.2%} of the flow"
    unit = f" {f['measure']}" if f["measure"] else ""
    first, second = (("stored with the unit", "from the streams around it") if f["origin"] == "file" else
                     ("with the stored enthalpies", "with those of the converted model"))
    return f"{where} ({f['kind']}): {check} {f['stored']:.6g}{unit} {first}, {f['found']:.6g}{unit} {second}"


def _format(a: Audit, verbose: bool) -> List[str]:
    lines = [f"{a.file}  (DWSIM {a.dwsim_version or 'unknown version'})",
             "property models: " + (", ".join(f"{k} -> {v}" for k, v in a.models.items()) or "none")]
    for name, label, measure, spec in _STREAM_CHECKS:
        rows = [(s["stream"], s["checks"][name]) for s in a.streams if name in s["checks"]]
        if not rows:
            lines.append(f"  {label:<14} nothing to compare")
            continue
        bad = sum(name in s["failed"] for s in a.streams)
        size = [(math.inf if c["deviation"] is None else abs(c["deviation"]), tag) for tag, c in rows]
        worst, tag = max(size, key=lambda t: t[0])
        lines.append(f"  {label:<14} {len(rows) - bad} of {len(rows)} streams within {a.limits[name]:g} {measure}; "
                     f"largest {spec.format(worst)} ({tag})")
    for origin, label in (("model", "duties"), ("file", "file itself")):
        rows = [u for u in a.units if u["origin"] == origin]
        bad = sum(not u["ok"] for u in rows)
        lines.append(f"  {label:<14} " + (f"{len(rows) - bad} of {len(rows)} unit checks agree" if rows
                                         else "nothing to compare"))
    for origin, title in (("model", "The converted property model differs from the DWSIM results:"),
                          ("file", "The file contradicts itself (deviations there do not measure the conversion):")):
        found = [f for f in a.findings if f["origin"] == origin]
        if found:
            lines += ["", title] + ["  " + _describe(f) for f in found]
    if a.defaults:
        lines += ["", "Parameters and assumptions of the converted model:"] + ["  " + d for d in a.defaults]
    if a.skipped:
        lines += ["", "Not checked:"] + [f"  {s['what']}: {s['reason']}" for s in a.skipped]
    if verbose:
        lines += ["", f"{'stream':<22}{'T [K]':>9}{'P [Pa]':>11}{'vf':>8}{'vf model':>10}{'|ln K|':>9}"
                      f"{'h file':>11}{'h model':>11}", "-" * 91]
        for s in a.streams:
            c = s["checks"]

            def cell(check, key, spec, width):
                value = c.get(check, {}).get(key)
                return "-".rjust(width) if value is None else format(value, spec).rjust(width)

            k = abs(c["k_value"]["deviation"]) if "k_value" in c else None
            lines.append(f"{s['stream'][:21]:<22}{s['temperature']:>9.2f}{s['pressure']:>11.4g}"
                         f"{s['vapor_fraction']:>8.4f}" + cell("phase", "found", ".4f", 10)
                         + ("-".rjust(9) if k is None else f"{k:>9.2g}")
                         + cell("enthalpy", "stored", ".0f", 11) + cell("enthalpy", "found", ".0f", 11))
        lines += ["", f"{'unit':<22}{'check':<26}{'against':<10}{'stored':>13}{'found':>13}", "-" * 84]
        for u in a.units:
            against = "streams" if u["origin"] == "file" else "model"
            lines.append(f"{u['unit'][:21]:<22}{u['check'][:25]:<26}{against:<10}{u['stored']:>13.5g}"
                         f"{u['found']:>13.5g}" + ("" if u["ok"] else "  DIFFERS"))
    verdict = {EXIT_AGREES: "the converted property model reproduces the stored results",
               EXIT_MODEL: "the converted property model deviates from the stored results",
               EXIT_FILE: "the property model agrees, but the file contradicts itself",
               EXIT_NOTHING: "no stored stream could be compared with a converted property model"}[a.exit_code]
    return lines + ["", "result: " + verdict]

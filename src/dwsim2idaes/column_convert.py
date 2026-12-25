"""Turn DWSIM's stored columns into the plain-data description :class:`column.MeshColumn` takes.

Two sources: DWSIM's own ``DistillationColumn``/``AbsorptionColumn`` and ChemSep columns
(:mod:`chemsep`). Both save the specifications and the converged stage profile. The
specifications become the model; the profile is the starting point and the reference.
"""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from typing import Dict, List, Optional, Tuple

import numpy as np

from . import chemsep
from .ir import Flowsheet, PropertyPackage, Stream, Unit

COLUMN_KINDS = ("AbsorptionColumn", "CapeOpenUO", "DistillationColumn")
NATIVE_KINDS = ("AbsorptionColumn", "DistillationColumn")

# mol/s per unit; "@ SC" is a gas volume at DWSIM's standard conditions with 23.69 m3/kmol
# (3000 m3/d @ SC is saved together with a calculated value of 1.46569110 mol/s)
_SC = 1.0 / 0.02369
_MOLE_FLOW = {"": 1.0, "mol/s": 1.0, "mol/h": 1 / 3600.0, "kmol/s": 1e3, "kmol/h": 1 / 3.6, "kmol/d": 1 / 86.4,
              "lbmol/h": 453.59237 / 3600.0, "m3/d @ SC": _SC / 86400.0, "m3/h @ SC": _SC / 3600.0}
_MASS_FLOW = {"": 1.0, "kg/s": 1.0, "kg/h": 1 / 3600.0, "g/s": 1e-3, "kg/d": 1 / 86400.0, "t/h": 1 / 3.6,
              "lb/h": 0.45359237 / 3600.0, "lbm/h": 0.45359237 / 3600.0}
_DUTY = {"": 1e3, "kW": 1e3, "W": 1.0, "MW": 1e6, "kJ/h": 1 / 3.6, "kcal/h": 4184.0 / 3600.0, "BTU/h": 1055.056 / 3600.0}

# Median over the stages of the largest |ln K_model - ln K_stored| of the components that matter.
K_CLOSE = 1e-3            # as good as the digits of a stored profile: nothing to calibrate
MAX_X_ERROR = 0.01        # median error in mole fraction beyond which the model does not describe the stored column
MAX_X_ERROR_STAGE = 0.1   # and on any stage: many equal stages of a pinch hide the others from the median
K_TRACE = 0.1             # a trace compound off by more than this is calibrated as well
MAX_OFFSET = 3.0          # ln K, reached by dissolved gases only
HEAT_CLOSE = 1e-3         # part of the internal heat flow that a stage balance may miss without an offset
MAX_HEAT_OFFSET = 0.05    # above it the missing heat is an error of the stored result and is not reproduced
MAX_HEAT_GAP = 0.25       # and above this the stored profile is no solution at all
MAX_IMBALANCE = 0.01      # part of the feed that a stage of the stored profile may lose or gain
MAX_RECYCLE_DT = 2.0      # K between the two sides of a Recycle block
MIN_PASSAGE = 1e-3        # part of a circulating compound that has to pass through the loop
MAX_LOOP_GAP = 0.02       # part of a compound that may vanish between the feeds and the products of a recycle loop
TRACE = 1e-3              # part of the feed below which a compound that the profile lost can be left out
NEGLIGIBLE = 1e-8         # mole fraction below which a compound is left out of the stages
_SIGNIFICANT = 1e-3       # mole fraction from which a component counts in that measure
PHASE_TOL = 1e-4          # as in codegen: a feed with less of the other phase is single-phase


class ColumnError(Exception):
    """The column cannot be rebuilt; the text says why."""


# ---------------------------------------------------------------------------
# reading DWSIM's own columns
# ---------------------------------------------------------------------------
def _num(text: Optional[str]) -> float:
    from .reader import _f
    return _f(text)


def _array(text: Optional[str]) -> Optional[List[float]]:
    """``{328.56; 328.55; ...}``"""
    body = (text or "").strip().strip("{}")
    return [_num(v) for v in body.split(";")] if body else None


def read_native_column(obj: ET.Element) -> dict:
    """The nested fields of a DWSIM column that ``reader`` does not keep (called while reading the file)."""
    stages, by_id = [], {}
    for k, s in enumerate(obj.findall("Stages/Stage")):
        stages.append({"pressure": _num(s.findtext("P")), "efficiency": _num(s.findtext("Efficiency")),
                       "duty": _num(s.findtext("Q/Value"))})
        by_id[(s.findtext("ID") or "").strip()] = k
    for k, s in enumerate(obj.findall("Stages/Stage")):
        by_id.setdefault((s.findtext("Name") or "").strip(), k)      # old files refer to the stage name
    streams = []
    for m in obj.findall("MaterialStreams/MaterialStream"):
        streams.append({"stream": (m.findtext("StreamID") or "").strip(),
                        "role": (m.findtext("StreamBehavior") or "").strip(),
                        "phase": (m.findtext("StreamPhase") or "").strip(),
                        "stage": by_id.get((m.findtext("AssociatedStage") or "").strip())})
    specs = {}
    for s in obj.findall("Specs/Spec"):
        specs[s.get("ID") or ""] = {"type": (s.findtext("SType") or "").strip(), "value": _num(s.findtext("SpecValue")),
                                    "unit": (s.findtext("SpecUnit") or "").strip(),
                                    "component": (s.findtext("ComponentID") or "").strip()}
    results = {}
    res = obj.find("Results")
    if res is not None:
        results["compounds"] = (res.findtext("compids") or "").strip()
        for tag in ("Tf", "Vf", "Lf", "VSSf", "LSSf"):
            results[tag] = _array(res.findtext(tag))
        for tag in ("xf", "yf", "Kf"):
            e = res.find(tag)
            results[tag] = [_array(row.text) for row in e] if e is not None else None
    return {"stages": stages, "streams": streams, "specs": specs, "results": results}


def _split_names(text: str, known) -> List[str]:
    """``compids`` is comma-joined, and names such as 1,4-dioxane contain commas themselves."""
    out: List[str] = []
    while text:
        fits = [n for n in known if text == n or text.startswith(n + ",")]
        if not fits:
            raise ColumnError(f"unknown compound in the stored profile ('{text[:40]}')")
        name = max(fits, key=len)
        out.append(name)
        text = text[len(name) + 1:]
    return out


# ---------------------------------------------------------------------------
# can this column be converted at all?  (cheap: no property package is built)
# ---------------------------------------------------------------------------
def blocker(fs: Flowsheet, u: Unit) -> Optional[str]:
    """Why the column ``u`` has to stay cut, or None."""
    try:
        if u.kind == "CapeOpenUO":
            _chemsep(u)
        else:
            _native_blocker(u)
            _package_blocker(fs, u)
        for sid in (*u.inlets.values(), *u.outlets.values()):
            s = fs.streams[sid]
            if not (math.isfinite(s.temperature) and math.isfinite(s.pressure) and math.isfinite(s.flow_mol)):
                raise ColumnError(f"stream '{s.tag}' has no calculated state in the file")
    except ColumnError as err:
        return str(err)
    return None


def _package_blocker(fs: Flowsheet, u: Unit) -> None:
    """A property package that cannot be translated costs this column, not the whole flowsheet."""
    from .thermo import ThermoError, thermo_spec
    if u.package_id not in fs.packages:
        return
    try:
        thermo_spec(fs, fs.packages[u.package_id], _split_names(u.params["Column"]["results"]["compounds"],
                                                                list(fs.compounds)))
    except ThermoError as err:
        raise ColumnError(str(err)) from err


def _chemsep(u: Unit) -> chemsep.ChemSepColumn:
    if str(u.params.get("OverrideCalculationRoutine", "")).lower() == "true":
        raise ColumnError("a custom script replaces its calculation routine in DWSIM")
    text = chemsep.extract(u.params.get("PersistedData"))
    if text is None:
        raise ColumnError("only ChemSep columns are supported among the CAPE-OPEN unit operations")
    try:
        col = chemsep.parse(text)
    except chemsep.ChemSepError as err:
        raise ColumnError(f"its ChemSep data cannot be used: {err}") from err
    reason = chemsep.unsupported_reason(col)
    if reason:
        raise ColumnError(reason)
    return col


def _native_blocker(u: Unit) -> None:
    data = u.params.get("Column")
    flag = {k: str(u.params.get(k, "")).lower() == "true"
            for k in ("OverrideCalculationRoutine", "ReboiledAbsorber", "RefluxedAbsorber")}
    if flag["OverrideCalculationRoutine"]:
        raise ColumnError("a custom script replaces its calculation routine in DWSIM")
    if not isinstance(data, dict) or not data["stages"]:
        raise ColumnError("the file holds no stage data for it")
    if u.kind == "AbsorptionColumn" and u.params.get("OperationMode") == "Extractor":
        raise ColumnError("liquid-liquid extraction is not supported")
    if flag["ReboiledAbsorber"] or flag["RefluxedAbsorber"]:
        raise ColumnError("reboiled and refluxed absorbers of DWSIM are not supported yet")
    if any(math.isfinite(s["efficiency"]) and abs(s["efficiency"] - 1.0) > 1e-9 for s in data["stages"]):
        raise ColumnError("it uses stage efficiencies other than 1")
    if any(math.isfinite(s["duty"]) and s["duty"] != 0.0 for s in data["stages"]):
        raise ColumnError("it has side heaters or coolers")
    r = data["results"]
    N = len(data["stages"])
    for tag in ("Tf", "Vf", "Lf"):
        v = r.get(tag)
        if not v or len(v) != N or not all(math.isfinite(q) for q in v):
            raise ColumnError("the file holds no converged stage profile")
    for tag in ("xf", "yf"):
        v = r.get(tag)
        if not v or len(v) != N or any(row is None or len(row) != len(v[0]) or not all(map(math.isfinite, row))
                                       for row in v):
            raise ColumnError("the file holds no converged stage profile")
    if any(m["role"] in ("Feed", "Sidedraw") and m["stage"] is None and m["stream"] in u.inlets.values()
           for m in data["streams"]):
        raise ColumnError("a feed is not assigned to a stage")
    if u.kind == "DistillationColumn":
        for sid in ("C", "R"):
            if sid not in data["specs"]:
                raise ColumnError("its specifications are missing")


# ---------------------------------------------------------------------------
# common description of both kinds
# ---------------------------------------------------------------------------
class _Column:
    """Everything the two readers have in common, components still under their DWSIM names."""

    def __init__(self, source: str):
        self.source = source
        self.names: List[str] = []
        self.condenser = self.reboiler = "none"
        self.efficiency = 1.0
        self.energy = "enthalpy"
        self.pressure: List[float] = []
        self.temperature: List[float] = []
        self.vapor: List[float] = []            # vapour leaving stage j upwards or as top product
        self.liquid: List[float] = []
        self.distillate = 0.0                   # liquid distillate
        self.x: np.ndarray = np.zeros((0, 0))
        self.y: np.ndarray = np.zeros((0, 0))
        self.k: Optional[np.ndarray] = None     # stored K-values
        self.feeds: List[dict] = []             # stream, connector, stage, split, inlet, at_stage, start, ...
        self.products: List[dict] = []          # port, stream, connector, phase, stage, temperature
        self.draws: Dict[str, dict] = {}
        self.specs: List[dict] = []
        self.duty: Dict[str, float] = {}        # as DWSIM stores it, W, sign as stored
        self.notes: List[str] = []

    @property
    def n(self) -> int:
        return len(self.pressure)


def _connector(ports: Dict[int, str], stream_id: str) -> Optional[int]:
    return next((k for k, sid in sorted(ports.items()) if sid == stream_id), None)


def _component_flows(s: Stream, names: List[str]) -> np.ndarray:
    return s.flow_mol * np.array([s.z.get(n, 0.0) for n in names])


def _native(fs: Flowsheet, u: Unit) -> _Column:
    data = u.params["Column"]
    r = data["results"]
    c = _Column("DWSIM")
    c.names = _split_names(r["compounds"], list(fs.compounds))
    c.pressure = [s["pressure"] for s in data["stages"]]
    N = c.n
    c.temperature = list(r["Tf"])
    c.vapor = [max(v, 0.0) for v in r["Vf"]]
    c.liquid = [max(v, 0.0) for v in r["Lf"]]
    c.x, c.y = np.array(r["xf"], dtype=float), np.array(r["yf"], dtype=float)
    if c.x.shape != (N, len(c.names)) or c.y.shape != c.x.shape:
        raise ColumnError("the stored stage compositions do not match the compound list")
    k = r.get("Kf")
    if k and len(k) == N and all(row is not None and len(row) == len(c.names) for row in k):
        c.k = np.array(k, dtype=float)
    dist = u.kind == "DistillationColumn"
    lss = r.get("LSSf") or [0.0] * N
    kind = u.params.get("CondenserType", "Total_Condenser")
    if dist:
        c.condenser = {"Total_Condenser": "total", "Partial_Condenser": "partial_mixed",
                       "Full_Reflux": "partial"}.get(kind, "")
        if not c.condenser:
            raise ColumnError(f"unknown condenser type '{kind}'")
        c.reboiler = "partial"
        c.distillate = lss[0] if math.isfinite(lss[0]) else 0.0
        if c.condenser == "total":
            c.vapor[0] = 0.0                    # DWSIM keeps a 5e-4 mol/s placeholder here
    roles = {"Distillate": "distillate", "OverheadVapor": "overhead", "BottomsLiquid": "bottoms"}
    for m in data["streams"]:
        s = fs.streams.get(m["stream"])
        role = m["role"]
        if role == "Feed":
            port = _connector(u.inlets, m["stream"])
            if s is None or port is None:
                continue
            c.feeds.append({"stream": s, "connector": port, "stage": m["stage"] + 1, "split": "stage", "inlet": "port"})
            continue
        port = _connector(u.outlets, m["stream"])
        if role == "Sidedraw":
            if s is None or port is None:
                continue
            name = f"side_{len(c.draws) + 1}"
            phase = "Vap" if m["phase"] == "V" else "Liq"
            c.draws[name] = {"stage": m["stage"] + 1, "phase": phase, "flow": s.flow_mol}
            c.products.append({"port": name, "stream": s, "connector": port, "phase": phase, "stage": m["stage"] + 1})
        elif role in roles and s is not None and port is not None:
            name = roles[role]
            if name == "overhead" and c.condenser == "total" or name == "distillate" and c.condenser == "partial":
                continue
            c.products.append({"port": name, "stream": s, "connector": port,
                               "phase": "Vap" if name == "overhead" else "Liq", "stage": N if name == "bottoms" else 1})
        elif role not in roles:
            raise ColumnError(f"stream role '{role}' is not supported")
    if dist:
        for sid, section in (("C", "condenser"), ("R", "reboiler")):
            c.specs.append(_native_spec(data["specs"][sid], section, c.names, fs))
        if c.condenser == "partial_mixed":
            c.specs.append({"section": "condenser", "type": "vapor_flow", "value": c.vapor[0], "component": None})
        for key, field in (("condenser", "CondenserDuty"), ("reboiler", "ReboilerDuty")):
            q = _num(u.params.get(field))
            if math.isfinite(q):
                c.duty[key] = q * 1e3
    return c


def _native_spec(s: dict, section: str, names: List[str], fs: Flowsheet) -> dict:
    kind, value, unit, comp = s["type"], s["value"], s["unit"], s["component"]
    if not math.isfinite(value):
        raise ColumnError(f"the {section} specification has no value")

    def factor(table, what):
        if unit not in table:
            raise ColumnError(f"unknown unit '{unit}' of the {section} specification ({what})")
        return table[unit]

    out = {"section": section, "component": None}
    if kind == "Stream_Ratio":
        out.update(type="ratio", value=value)
    elif kind == "Product_Molar_Flow_Rate":
        out.update(type="product_flow", value=value * factor(_MOLE_FLOW, "molar flow"))
    elif kind == "Product_Mass_Flow_Rate":
        out.update(type="product_mass_flow", value=value * factor(_MASS_FLOW, "mass flow"))
    elif kind == "Heat_Duty":
        out.update(type="duty", value=value * factor(_DUTY, "duty"))
    elif kind in ("Component_Fraction", "Component_Molar_Flow_Rate"):
        if comp not in names:
            raise ColumnError(f"the {section} specification names the unknown compound '{comp}'")
        if kind == "Component_Fraction":
            if unit != "M":
                raise ColumnError(f"the {section} specifies a composition that is not a mole fraction")
            out.update(type="mole_fraction", value=value, component=comp)
        else:
            out.update(type="component_flow", value=value * factor(_MOLE_FLOW, "molar flow"), component=comp)
    else:
        raise ColumnError(f"{section} specification '{kind}' is not supported")
    return out


def _match(flows: List[np.ndarray], streams: List[Tuple[int, Stream]], names, what: str) -> List[Tuple[int, Stream]]:
    """Assign ChemSep's feeds or products to the streams on the flowsheet by their component flows."""
    left = list(streams)
    out = []
    for k, f in enumerate(flows):
        if not left:
            raise ColumnError(f"it has more {what}s than connected streams")
        gap = [float(np.abs(_component_flows(s, names) - f).max()) for _, s in left]
        # equal streams keep the port order
        best = min(range(len(left)), key=lambda q: (round(gap[q] / max(f.sum(), 1e-30), 6), q))
        if gap[best] > 0.02 * max(f.sum(), 1e-30):
            raise ColumnError(f"{what} {k + 1} of its stored profile differs from the stream on the flowsheet by "
                              f"{gap[best] / max(f.sum(), 1e-30):.0%}: the profile belongs to an older state")
        out.append(left.pop(best))
    return out


def _from_chemsep(fs: Flowsheet, u: Unit, cs: chemsep.ChemSepColumn) -> _Column:
    c = _Column("ChemSep")
    by_cas = {q.cas: n for n, q in fs.compounds.items() if q.cas}
    for name, cas in zip(cs.names, cs.cas):
        match = name if name in fs.compounds else by_cas.get(cas)
        if match is None:
            raise ColumnError(f"compound '{name}' is not on the flowsheet")
        c.names.append(match)
    c.pressure, c.temperature = list(cs.pressure), list(cs.temperature)
    c.vapor, c.liquid = list(cs.vapor), list(cs.liquid)
    c.x, c.y, c.k = np.array(cs.x), np.array(cs.y), np.array(cs.k_values)
    c.efficiency = cs.efficiency
    c.energy = "constant_molar_overflow" if cs.own_thermo and cs.enthalpy == "none" else "enthalpy"
    N = c.n
    c.condenser, c.reboiler = cs.condenser, cs.reboiler
    vapor_side = [s for s in cs.sides if s.stage == 1 and s.phase == "Vap"]
    if cs.condenser in ("total", "partial_mixed"):
        # ChemSep prints the liquid distillate in the vapour column of stage 1
        c.distillate, c.vapor[0] = c.vapor[0], sum(s.flow for s in vapor_side)
        if not vapor_side:
            c.condenser = "total"               # "partial (L & V)" without a vapour draw: a bubble-point liquid

    ins = [(k, fs.streams[sid]) for k, sid in sorted(u.inlets.items()) if math.isfinite(fs.streams[sid].flow_mol)]
    outs = [(k, fs.streams[sid]) for k, sid in sorted(u.outlets.items()) if math.isfinite(fs.streams[sid].flow_mol)]
    feeds = _match([f.flow * np.array(f.z) for f in cs.feeds], ins, c.names, "feed")
    if len(ins) != len(cs.feeds):
        raise ColumnError(f"it has {len(cs.feeds)} feeds but {len(ins)} connected streams")

    def phase(vf):
        return "Vap" if vf >= 1.0 - PHASE_TOL else "Liq" if vf <= PHASE_TOL else "two_phase"

    for f, (port, s) in zip(cs.feeds, feeds):
        split = {"split": "above", "split-below": "below", "not-split": "stage"}.get(f.split)
        if split is None:
            raise ColumnError(f"unknown feed option '{f.split}'")
        vf_stage = f.vapor_fraction if f.flash_vapor_fraction is None else f.flash_vapor_fraction
        flashed = f.flash_vapor_fraction is not None
        d = {"stream": s, "connector": port, "stage": f.stage, "split": split, "inlet": phase(f.vapor_fraction),
             "at_stage": phase(vf_stage), "vapor_fraction": vf_stage, "start": {}}
        if split == "stage" and c.energy == "enthalpy":
            d["at_stage"] = "Liq"               # nothing is separated: only the enthalpy matters
        if d["at_stage"] == "two_phase":
            if (f.stage == 1 and c.condenser != "none" and split == "above"
                    or f.stage == N and c.reboiler != "none" and split == "below"):
                raise ColumnError("a two-phase feed enters the condenser or the reboiler")
            y, x = (f.flash_y, f.flash_x) if flashed else (f.y, f.x)
            d["start"]["at_stage"] = {
                "temperature": f.flash_temperature if flashed else f.temperature, "pressure": c.pressure[f.stage - 1],
                "vapor_fraction": vf_stage, "y": y or f.z, "x": x or f.z}
        if d["inlet"] == "two_phase":
            d["start"]["inlet"] = {"temperature": f.temperature, "pressure": f.pressure,
                                   "vapor_fraction": f.vapor_fraction, "y": f.y or f.z, "x": f.x or f.z}
        c.feeds.append(d)

    products = [(("overhead" if cs.top.phase == "Vap" else "distillate"), cs.top), ("bottoms", cs.bottom)]
    n_side = 0
    for s in cs.sides:
        if s in vapor_side:
            products.append(("overhead", s))
            continue
        n_side += 1
        c.draws[f"side_{n_side}"] = {"stage": s.stage, "phase": s.phase, "flow": s.flow}
        products.append((f"side_{n_side}", s))
    if len(vapor_side) > 1:
        raise ColumnError("it has several vapour products from the condenser")
    matched = _match([p.flow * np.array(p.z) for _, p in products], outs, c.names, "product")
    for (name, p), (port, s) in zip(products, matched):
        # DWSIM flashes the products again with its own package, usually at given vapour fraction
        mode = "stage"
        if abs(s.temperature - p.temperature) > 0.02:
            if s.vapor_fraction <= 0.1:
                mode = "bubble"
            elif s.vapor_fraction >= 0.9:
                mode = "dew"
        c.products.append({"port": name, "stream": s, "connector": port, "phase": p.phase, "stage": p.stage,
                           "temperature": mode})

    for section, spec in (("condenser", cs.condenser_spec), ("reboiler", cs.reboiler_spec)):
        if spec is None:
            continue
        kind, value, comp = spec
        c.specs.append({"section": section, "type": kind, "value": value,
                        "component": None if comp is None or kind not in ("mole_fraction", "recovery")
                        else c.names[comp]})
    if c.condenser == "partial_mixed":
        c.specs.append({"section": "condenser", "type": "vapor_flow", "value": c.vapor[0], "component": None})
    if c.energy == "enthalpy":
        for key, q in (("condenser", cs.condenser_duty), ("reboiler", cs.reboiler_duty)):
            if math.isfinite(q) and getattr(c, key) != "none":
                c.duty[key] = q
    return c


# ---------------------------------------------------------------------------
# thermodynamics of a ChemSep column
# ---------------------------------------------------------------------------
def chemsep_thermo(fs: Flowsheet, cs: chemsep.ChemSepColumn, names: List[str], notes: List[str]) -> dict:
    """Property data of ChemSep's own model as a thermo spec for ``column.column_property_config``."""
    from . import correlations as corr
    from .thermo import R_CAL, ThermoError, thermo_spec
    key = {n: fs.compounds[n].key for n in names}
    idx = {k: n for k, n in enumerate(names)}
    pairs = {m: {p: v for p, v in table.items() if p[0] in idx and p[1] in idx} for m, table in cs.bip.items()}
    kind = {"PR": "PengRobinson", "PR78": "PengRobinson1978", "SRK": "SRK"}[cs.cubic] if cs.k_model == "eos" else "Raoult"
    pkg = PropertyPackage(id="", kind=kind)
    if cs.k_model == "eos":
        pkg.kij = {f"{idx[i]}|{idx[j]}": v[0] for (i, j), v in pairs.get("kij", {}).items()}
    try:
        spec = thermo_spec(fs, pkg, names)
    except ThermoError as err:
        raise ColumnError(str(err)) from err
    for n in spec.pop("notes"):
        if "Pitzer" in n:
            notes.append(n)
    if cs.k_model == "eos":
        if cs.enthalpy not in (cs.cubic,):
            notes.append(f"its enthalpy option '{cs.enthalpy}' is replaced by the {cs.cubic} departure functions")
        return spec
    activity = "ideal" if cs.k_model == "raoult" else cs.activity
    par: dict = {"activity": activity, "enthalpy": "excess" if cs.enthalpy == "excess" else "ideal"}
    if cs.k_model == "gamma_phi" and cs.vapor_model != "ideal gas":
        notes.append(f"its {cs.vapor_model} equation of state for the vapour is replaced by an ideal gas in the K-values")
    if cs.enthalpy in ("PR", "PR78", "SRK"):
        notes.append(f"its {cs.enthalpy} enthalpies are replaced by ideal-gas enthalpy minus heat of vaporisation")
    to_cal = R_CAL / chemsep.R_GAS              # thermo's functions take cal/mol
    if activity == "nrtl":
        par["nrtl"] = {f"{key[idx[i]]}|{key[idx[j]]}": {
            "A12": v[0] * to_cal, "A21": v[1] * to_cal, "B12": 0.0, "B21": 0.0, "C12": 0.0, "C21": 0.0, "alpha12": v[2]}
            for (i, j), v in pairs.get("nrtl", {}).items()}
    elif activity == "wilson":
        par["wilson"] = {f"{key[idx[i]]}|{key[idx[j]]}": {"A12": v[0] * to_cal, "A21": v[1] * to_cal}
                         for (i, j), v in pairs.get("wilson", {}).items()}
        T = float(np.mean(cs.temperature))
        par["volume"] = {}
        for n in names:
            q, e = fs.compounds[n], spec["components"][key[n]]
            par["volume"][key[n]] = 1.0 / float(corr.dens_liq_value(e["dens_liq"], min(T, 0.95 * q.tc), q.tc, q.pc))
    elif activity == "uniquac":
        r, q = {}, {}
        for n in names:
            r[key[n]], q[key[n]] = fs.compounds[n].uniquac_r, fs.compounds[n].uniquac_q
            if not (r[key[n]] > 0 and q[key[n]] > 0):
                raise ColumnError(f"compound '{n}' has no UNIQUAC r and q")
        par.update(r=r, q=q, q_prime={key[n]: UNIQUAC_Q_PRIME.get(fs.compounds[n].cas, q[key[n]])
                                      if cs.uniquac_q_prime else q[key[n]] for n in names})
        table = {}
        for (i, j), v in pairs.get("uniquac", {}).items():
            table[f"{key[idx[i]]}|{key[idx[j]]}"], table[f"{key[idx[j]]}|{key[idx[i]]}"] = v[0], v[1]
        par["uniquac"] = table
    elif activity in ("unifac", "modified_unifac"):
        g = dict(cs.unifac)
        par.update(groups=g, order=[key[n] for n in names])
    spec["column_liquid"] = par
    return spec


# q' of water and the alcohols in the modified UNIQUAC equation: T. F. Anderson and
# J. M. Prausnitz, Ind. Eng. Chem. Process Des. Dev. 17 (1978) 552. All others keep q.
UNIQUAC_Q_PRIME = {"7732-18-5": 1.00, "67-56-1": 0.96, "64-17-5": 0.92, "71-23-8": 0.89, "67-63-0": 0.89,
                   "71-36-3": 0.88, "78-83-1": 0.88, "71-41-0": 1.15, "111-27-3": 1.78}


# ---------------------------------------------------------------------------
# checks against the stored profile
# ---------------------------------------------------------------------------
def _k_deviation(ln_k, c: _Column) -> Tuple[float, float, float, float]:
    """Median and maximum over the stages of the worst |d ln K| of the significant components.

    Third and fourth value: the median and the maximum of what this means in mole fractions,
    min(x, y) |d ln K|. A wrong K-value of a dissolved gas or of a heavy absorbent changes next to
    nothing, one of a main component does.
    """
    worst, moved = [], []
    for j in range(c.n):
        sel = (np.maximum(c.x[j], c.y[j]) > _SIGNIFICANT) & (c.k[j] > 0)
        if sel.any():
            d = np.abs(ln_k[j][sel] - np.log(c.k[j][sel]))
            worst.append(d.max())
            moved.append((np.minimum(c.x[j][sel], c.y[j][sel]) * d).max())
    if not worst:
        return 0.0, 0.0, 0.0, 0.0
    return float(np.median(worst)), float(np.max(worst)), float(np.median(moved)), float(np.max(moved))


def _feed_states(c: _Column) -> List[Tuple[float, float, np.ndarray, np.ndarray]]:
    """T, P, x, y of every feed on arrival and after the flash to its stage, two entries per feed."""
    out = []
    for f in c.feeds:
        s, start = f["stream"], f.get("start") or {}
        z = np.array([s.z.get(n, 0.0) for n in c.names])
        z = z / z.sum()
        x = y = z
        T = s.temperature
        if "inlet" in start:                   # ChemSep's own flash of the stream, at another T if vf was given
            T, x, y = start["inlet"]["temperature"], np.array(start["inlet"]["x"]), np.array(start["inlet"]["y"])
        elif f["inlet"] == "port" and PHASE_TOL < s.vapor_fraction < 1.0 - PHASE_TOL:
            x, y = (np.array([p.x.get(n, 0.0) for n in c.names]) for p in (s.liquid, s.vapor))
        out.append((T, s.pressure, x, y))
        at = start.get("at_stage")
        out.append((at["temperature"], at["pressure"], np.array(at["x"]), np.array(at["y"])) if at else out[-1])
    return out


def _feed_flows(c: _Column, h_v, h_l) -> Tuple[np.ndarray, np.ndarray]:
    """Component flows and enthalpies the feeds bring to stages 1...N (rows 0 and N+1: past the column).

    The counterpart of ``MeshColumn._build_feeds`` at the stored states; ``h_v`` and ``h_l`` belong
    to :func:`_feed_states`.
    """
    N = c.n
    flows, heat = np.zeros((N + 2, len(c.names))), np.zeros(N + 2)
    for k, ((_, _, x0, y0), (_, _, x1, y1)) in enumerate(zip(*[iter(_feed_states(c))] * 2)):
        f, s = c.feeds[k], c.feeds[k]["stream"]
        n = _component_flows(s, c.names)
        total, stage = float(n.sum()), f["stage"]
        vf = {"Liq": 0.0, "Vap": 1.0}.get(f["inlet"], min(max(s.vapor_fraction, 0.0), 1.0))
        if f["inlet"] == "two_phase" and not PHASE_TOL < vf < 1.0 - PHASE_TOL:
            vf = f["start"]["inlet"]["vapor_fraction"]     # DWSIM sees one phase, so the model flashes at T
        h_in = (vf * h_v[2 * k] if vf > 0 else 0.0) + ((1.0 - vf) * h_l[2 * k] if vf < 1 else 0.0)
        above = stage - 1 if f["split"] == "above" else stage
        below = stage + 1 if f["split"] == "below" else stage
        above = max(above, 1) if c.condenser != "none" else above
        below = min(below, N) if c.reboiler != "none" else below
        at = f.get("at_stage", "Liq") if f["inlet"] != "port" else "Liq"
        if at != "two_phase":
            j = above if at == "Vap" else below
            flows[j] += n
            heat[j] += total * h_in
            continue
        hv, hl, vf = h_v[2 * k + 1], h_l[2 * k + 1], f["vapor_fraction"]
        flows[above] += total * vf * y1
        flows[below] += total * (1.0 - vf) * x1
        if c.energy == "enthalpy":
            vf = min(max((h_in - hl) / (hv - hl), 0.0), 1.0)      # what the adiabatic flash of the model gives
            heat[above] += total * vf * hv
            heat[below] += total * (1.0 - vf) * hl
    return flows, heat


def _closure(c: _Column, h_v, h_l) -> Tuple[float, List[float]]:
    """What the balances of the stored profile leave over: component flows, heat flow per stage.

    Component flows on the worst stage, relative to the feed; the heat in W that every stage lacks,
    which on the end stages is the duty. ``h_v`` and ``h_l`` are the molar enthalpies on the stages and
    in the feed states.
    """
    N = c.n
    flows, heat_in = _feed_flows(c, h_v[N:], h_l[N:])
    U, W = np.zeros(N), np.zeros(N)
    for d in c.draws.values():
        (W if d["phase"] == "Vap" else U)[d["stage"] - 1] += d["flow"]
    U[0] += c.distillate
    V, L = np.array(c.vapor), np.array(c.liquid)
    vapor_bottoms = c.reboiler == "total_vapor"
    x_out, h_out = c.x.copy(), np.array(h_l[:N])
    if vapor_bottoms:
        x_out[-1], h_out[-1] = c.y[-1], h_v[N - 1]
    feed = max(float(flows.sum()), 1e-30)
    mass, heat = 0.0, [0.0] * N
    for j in range(N):
        net = flows[j + 1] - (V[j] + W[j]) * c.y[j] - (L[j] + U[j]) * x_out[j]
        q = heat_in[j + 1] - (V[j] + W[j]) * h_v[j] - (L[j] + U[j]) * h_out[j]
        if j + 1 < N:
            net = net + V[j + 1] * c.y[j + 1]
            q += V[j + 1] * h_v[j + 1]
        if j > 0:
            net = net + L[j - 1] * x_out[j - 1]
            q += L[j - 1] * h_out[j - 1]
        mass = max(mass, float(np.abs(net).max()) / feed)
        heat[j] = -float(q)
    return mass, heat


def _lost_traces(c: _Column) -> Dict[str, str]:
    """Traces that the stored profile lost: compound -> product port they should have left with.

    DWSIM accepts a profile although a trace is not balanced. Hydrogen in a total condenser is the
    typical case: if all of it had to dissolve, the bubble point would be 60 K lower than stored.
    """
    if not c.feeds:
        return {}
    fed = sum(_component_flows(f["stream"], c.names) for f in c.feeds)
    V, L = c.vapor[0], c.liquid[-1]
    made = c.distillate * c.x[0] + V * c.y[0] + L * (c.y[-1] if c.reboiler == "total_vapor" else c.x[-1])
    for d in c.draws.values():
        made = made + d["flow"] * (c.y if d["phase"] == "Vap" else c.x)[d["stage"] - 1]
    top = "distillate" if c.condenser == "total" else "overhead"
    volatile = np.median(c.k, axis=0) > 1.0
    return {n: top if volatile[i] else "bottoms" for i, n in enumerate(c.names)
            if NEGLIGIBLE < fed[i] / fed.sum() < TRACE and abs(fed[i] - made[i]) > 0.5 * fed[i]}


def _trace_deviation(ln_k, c: _Column) -> Dict[str, float]:
    """Median |d ln K| of every compound over the stages where a K-value is stored."""
    out = {}
    for i, name in enumerate(c.names):
        sel = (np.maximum(c.x[:, i], c.y[:, i]) > 1e-12) & (c.k[:, i] > 0)
        out[name] = float(np.median(np.abs(ln_k[sel, i] - np.log(c.k[sel, i])))) if sel.any() else 0.0
    return out


def _calibrate(ln_k, c: _Column) -> Tuple[Dict[str, List[float]], float]:
    """Per component ``ln K_stored - ln K_model = a + b (1/T - 1/Tm)``, weighted by the amount present."""
    T = np.array(c.temperature)
    Tm = float(T.mean())
    u = 1.0 / T - 1.0 / Tm
    out = {}
    for i, name in enumerate(c.names):
        size = np.maximum(c.x[:, i], c.y[:, i])
        sel = (size > 1e-12) & (c.k[:, i] > 0)
        if not sel.any():
            out[name] = [0.0, 0.0]
            continue
        d, v, w = np.log(c.k[sel, i]) - ln_k[sel, i], u[sel], np.sqrt(size[sel])
        a, b = float(np.average(d, weights=w)), 0.0
        # a slope needs a temperature range; without one it would only amplify rounding
        if len(d) > 3 and np.ptp(v) > 2e-6:
            b, a = (float(q) for q in np.polyfit(v, d, 1, w=w))
        out[name] = [a, b]
    return out, Tm


def _offsets(ln_k, c: _Column) -> np.ndarray:
    """``ln K_stored - ln K_model`` on every stage, zero for compounds that are not there."""
    out = np.zeros_like(ln_k)
    for j in range(c.n):
        # with an efficiency of 1, y/x carries more digits than the printed K-values
        exact = abs(c.efficiency - 1.0) < 1e-9 and not (
            j == 0 and c.condenser == "total" or j == c.n - 1 and c.reboiler == "total_liquid")
        for i in range(len(c.names)):
            x, y, k = c.x[j, i], c.y[j, i], c.k[j, i]
            if min(x, y) > 1e-6 and exact:
                k = y / x
            if max(x, y) > 1e-9 and k > 0:
                out[j, i] = math.log(k) - ln_k[j, i]
    return np.clip(out, -MAX_OFFSET, MAX_OFFSET)


def _corrected(ln_k, c: _Column, table, Tm):
    out = ln_k.copy()
    for i, name in enumerate(c.names):
        out[:, i] += table[name][0] + table[name][1] * (1.0 / np.array(c.temperature) - 1.0 / Tm)
    return out


def _stored_spec(c: _Column, s: dict, fs: Flowsheet) -> float:
    """The value the stored profile has for a specification."""
    top = s["section"] == "condenser"
    N = c.n
    if top:
        flows = c.distillate * c.x[0] + c.vapor[0] * c.y[0]
        ref, inner, T = (c.distillate if c.condenser in ("total", "partial_mixed") else c.vapor[0]), c.liquid[0], c.temperature[0]
    else:
        flows = c.liquid[-1] * (c.y[-1] if c.reboiler == "total_vapor" else c.x[-1])
        ref, inner, T = c.liquid[-1], c.vapor[-1], c.temperature[-1]
    total = float(flows.sum())
    feeds = sum(_component_flows(f["stream"], c.names) for f in c.feeds)
    i = c.names.index(s["component"]) if s["component"] else None
    kind = s["type"]
    if kind == "ratio":
        return inner / ref if ref else float("nan")
    if kind == "product_flow":
        return total
    if kind == "product_mass_flow":
        return float(sum(q * fs.compounds[n].mw for q, n in zip(flows, c.names))) / 1e3
    if kind == "internal_flow":
        return inner
    if kind == "vapor_flow":
        return c.vapor[0]
    if kind == "temperature":
        return T
    if kind == "mole_fraction":
        return float(flows[i] / total) if total else float("nan")
    if kind == "component_flow":
        return float(flows[i])
    if kind == "recovery":
        return float(flows[i] / feeds[i]) if feeds[i] else float("nan")
    if kind == "feed_fraction":
        return total / float(feeds.sum())
    if kind == "duty":
        return c.duty.get(s["section"], float("nan"))
    return float("nan")


def _check_specs(c: _Column, fs: Flowsheet, duties: Dict[str, float]) -> None:
    """Replace specifications that do not determine the column or do not belong to the stored results.

    ``duties`` are those that the stored profile needs according to its enthalpy balance.
    """
    from .column import SPEC_NAMES
    kinds = {s["section"]: s["type"] for s in c.specs if s["type"] != "vapor_flow"}
    flowish = ("product_flow", "feed_fraction")
    both = [kinds.get("condenser"), kinds.get("reboiler")]
    redundant = all(k in flowish for k in both) or both == ["product_mass_flow", "product_mass_flow"]
    for s in c.specs:
        stored = _stored_spec(c, s, fs)
        what = f"{s['section']} {s['type'].replace('_', ' ')}"
        if s["section"] == "condenser" and redundant and s["type"] != "vapor_flow":
            ratio = _stored_spec(c, dict(s, type="ratio"), fs)
            if not math.isfinite(ratio):
                raise ColumnError("both products are specified by their flow, and the stored reflux ratio is undefined")
            c.notes.append(f"both product flows are specified, which leaves the reflux open (they add up to the feed); "
                           f"the {what} is replaced by the reflux ratio {ratio:.5g} of the stored profile")
            s.update(type="ratio", value=ratio, component=None)
            continue
        edge = s["type"] in ("mole_fraction", "recovery") and not 0.0 < s["value"] < 1.0
        if edge:
            # 0 or 1 cannot be reached with a finite number of stages
            flow = _stored_spec(c, dict(s, type="product_flow"), fs)
            c.notes.append(f"the {what} of {s['component']} is specified as {s['value']:g}, which no finite column reaches; "
                           f"it is replaced by the product flow {flow:.6g} mol/s of the stored profile")
            s.update(type="product_flow", value=flow, component=None)
            continue
        if s["type"] == "duty":
            # the file repeats the specified duty as the result, even if the profile belongs to another one
            stored = duties.get(s["section"], float("nan"))
            if stored * s["value"] < 0:        # the sign DWSIM saves depends on its version, as in UnitPlan.duties
                s["value"] = -s["value"]
        if math.isfinite(stored) and abs(stored - s["value"]) > 0.02 * max(abs(s["value"]), abs(stored)):
            c.notes.append(f"the {what} is specified as {s['value']:.5g}, but the stored profile and the streams around the "
                           f"column belong to {stored:.5g}: the file was changed after the last run. The model uses "
                           f"{stored:.5g} to reproduce the stored results; fix {SPEC_NAMES[s['section'], s['type']]} at "
                           f"{s['value']:.7g} for the specification")
            s["value"] = stored
    seen = {s["type"] for s in c.specs if s["type"] != "vapor_flow"}
    if len(seen) == 1 and seen <= set(flowish) and len([s for s in c.specs if s["type"] != "vapor_flow"]) == 2:
        raise ColumnError("its two specifications are not independent")


# ---------------------------------------------------------------------------
# recycles through columns
# ---------------------------------------------------------------------------
def unsteady_recycles(fs: Flowsheet, converted: Dict[str, Unit], resolve_source) -> Dict[str, str]:
    """Recycle blocks around columns that the stored results do not close: unit id -> reason.

    The typical case is a solvent loop. DWSIM stops when the recycled stream changes little, and does
    not see that 0.002 mol/s of make-up enter while 0.0001 mol/s leave with the products. A closed
    model has to find the steady state of that make-up, which can be far from the stored one. So the
    balance over all units between feeds and products is made for every compound; where it is open,
    the recycle stays a specified stream, as the solvent rate is in a design.

    It stays one as well if a compound circulates a thousand times faster than it enters and leaves:
    even with a closed balance, one percent of that trickle would decide about the solvent rate. And
    the two sides of the block itself must not differ, which DWSIM leaves in an unfinished file.
    """
    names = list(fs.compounds)

    def flows(s: Stream) -> np.ndarray:
        return _component_flows(s, names) if math.isfinite(s.flow_mol) else np.zeros(len(names))

    after: Dict[str, set] = {uid: set() for uid in converted}
    gap, fed, used = np.zeros(len(names)), np.zeros(len(names)), set()
    for uid, u in converted.items():
        reacting = u.kind.startswith("Reactor")
        for sid in u.inlets.values():
            s = fs.streams[sid]
            src = resolve_source(s)
            gap += 0.0 if reacting else flows(s)
            if src is None:
                fed += flows(s)
                continue
            after[src[0].id].add(uid)
            while s.source not in converted:
                block = fs.units[s.source]
                before = fs.streams[block.inlets[0]]
                gap += flows(before) - flows(s)
                s = before
            used.add(s.id)
        for sid in u.outlets.values():
            gap -= 0.0 if reacting else flows(fs.streams[sid])
    made = sum((flows(fs.streams[sid]) for u in converted.values() for sid in u.outlets.values() if sid not in used),
               np.zeros(len(names)))
    through = np.maximum(fed, made)
    largest = max([float(flows(s).max(initial=0.0)) for s in fs.streams.values()] + [1e-30])
    off = [i for i in range(len(names)) if abs(gap[i]) > MAX_LOOP_GAP * through[i] and abs(gap[i]) > 1e-8 * largest]

    def reachable(start: str) -> set:
        seen, todo = set(), [start]
        while todo:
            for nxt in after[todo.pop()] - seen:
                seen.add(nxt)
                todo.append(nxt)
        return seen

    reach = {uid: reachable(uid) for uid in converted}
    out = {}
    for uid, block in fs.units.items():
        if block.kind != "Recycle" or not block.inlets or not block.outlets:
            continue
        s, back = fs.streams[block.inlets[min(block.inlets)]], fs.streams[block.outlets[min(block.outlets)]]
        src, sink = resolve_source(s), back.sink
        while sink is not None and sink not in converted and fs.units[sink].kind == "Recycle" and fs.units[sink].outlets:
            sink = fs.streams[fs.units[sink].outlets[min(fs.units[sink].outlets)]].sink
        if src is None or sink not in converted:
            continue
        a, inside = src[0].id, reach[sink] | {sink}
        if a not in inside or not any(converted[c].kind in COLUMN_KINDS and a in reach[c] | {c} for c in inside):
            continue
        circulating = flows(back)
        carried = [k for k in off if circulating[k] > 0]
        trapped = [k for k in range(len(names)) if circulating[k] > 0.01 * back.flow_mol
                   and through[k] < MIN_PASSAGE * circulating[k]]
        if abs(s.temperature - back.temperature) > MAX_RECYCLE_DT:
            out[uid] = (f"the stored results are not steady, its outlet is stored at {back.temperature:.2f} K and its "
                        f"inlet at {s.temperature:.2f} K")
        elif carried:
            i = max(carried, key=lambda k: abs(gap[k]) / max(through[k], 1e-30))
            out[uid] = (f"the stored results are not steady, {fed[i]:.4g} mol/s of {names[i]} enter and {made[i]:.4g} leave "
                        f"with {abs(gap[i]):.3g} mol/s {'lost' if gap[i] > 0 else 'gained'} on the way")
        elif trapped:
            i = max(trapped, key=lambda k: circulating[k])
            out[uid] = (f"{circulating[i]:.4g} mol/s of {names[i]} circulate, but only {through[i]:.3g} mol/s enter and "
                        "leave; the balance of that small flow would decide about the circulation")
    return out


# ---------------------------------------------------------------------------
# the handler
# ---------------------------------------------------------------------------
def _digits(v: float, n: int = 10) -> float:
    return float(f"{float(v):.{n}g}")


def plan_column(ctx, u: Unit):
    """Handler for ``codegen.HANDLERS``: the :class:`UnitPlan` of a column."""
    from .codegen import ConversionError, UnitPlan
    try:
        return _plan(ctx, u, UnitPlan)
    except ColumnError as err:
        raise ConversionError([f"{u.kind} '{u.tag}': {err}"]) from err
    except ConversionError:
        raise
    except Exception as err:
        # anything unforeseen in a damaged or unusual column must end in a cut, not in a crash
        raise ConversionError([f"{u.kind} '{u.tag}': its stage model could not be built "
                               f"({type(err).__name__}: {str(err)[:120]})"]) from err


def _plan(ctx, u: Unit, UnitPlan):
    from .column import SPEC_NAMES, column_property_config, evaluate_profile
    from .thermo import build_property_config
    fs: Flowsheet = ctx.fs
    cs = _chemsep(u) if u.kind == "CapeOpenUO" else None
    if cs is None:
        _native_blocker(u)
    c = _from_chemsep(fs, u, cs) if cs is not None else _native(fs, u)
    if not c.feeds:
        raise ColumnError("it has no connected feed")
    needed = {"bottoms"} | ({"distillate"} if c.condenser in ("total", "partial_mixed") else set()) \
        | ({"overhead"} if c.condenser in ("none", "partial", "partial_mixed") else set())
    have = {p["port"] for p in c.products}
    if needed - have:
        raise ColumnError(f"no stream is connected to its product(s) {', '.join(sorted(needed - have))}")
    lost = [i for i in u.outlets if i not in {p["connector"] for p in c.products}]
    if lost:
        raise ColumnError(f"outlet connector {lost[0]} belongs to no product of the stored profile")
    lost = [i for i in u.inlets if i not in {f["connector"] for f in c.feeds}]
    if lost:
        raise ColumnError(f"inlet connector {lost[0]} belongs to no feed of the stored profile")

    if c.k is None:
        with np.errstate(divide="ignore", invalid="ignore"):
            c.k = np.where(c.x > 0, c.y / np.where(c.x > 0, c.x, 1.0), 0.0)

    # --- components: those of the column that occur in the converted streams --------------
    # A compound that is nowhere above the noise only spoils the scaling of the equations.
    in_feed = np.max([[f["stream"].z.get(n, 0.0) for n in c.names] for f in c.feeds], axis=0)
    size = np.maximum(np.maximum(c.x.max(axis=0), c.y.max(axis=0)), in_feed)
    for n, v in zip(c.names, size):
        if n not in ctx.key_of and v > NEGLIGIBLE:
            raise ColumnError(f"compound '{n}' is on its stages but in no converted stream")
    lost = _lost_traces(c)
    keep = [k for k, n in enumerate(c.names) if n in ctx.key_of and size[k] > NEGLIGIBLE and n not in lost]
    if lost:
        c.notes.append(f"{', '.join(lost)}: a trace in the feed that the stored profile does not balance, so left out of the "
                       f"stage equations; it leaves with the {' / '.join(sorted(set(lost.values())))}")
    traces = [n for n, v in zip(c.names, size) if n in ctx.key_of and 0.0 < v <= NEGLIGIBLE]
    if traces:
        c.notes.append(f"{', '.join(traces)}: at most {NEGLIGIBLE:g} on every stage, so left out of the stage equations "
                       "and sent to the bottoms")
    for s in [f["stream"] for f in c.feeds] + [p["stream"] for p in c.products]:
        alien = [n for n, v in s.z.items() if v > 1e-6 and n not in c.names and s.flow_mol > 0]
        if alien:
            raise ColumnError(f"stream '{s.tag}' contains {alien[0]}, which the column does not know")
    if len(keep) < 2:
        raise ColumnError("it separates fewer than two compounds")
    if len(keep) < len(c.names):
        if cs is not None and cs.unifac:
            cs.unifac = dict(cs.unifac, nu=[cs.unifac["nu"][k] for k in keep])
        if cs is not None:
            order = {old: new for new, old in enumerate(keep)}
            cs.bip = {m: {(order[i], order[j]): v for (i, j), v in t.items() if i in order and j in order}
                      for m, t in cs.bip.items()}
        c.names = [c.names[k] for k in keep]
        c.x, c.y = c.x[:, keep], c.y[:, keep]
        c.k = c.k[:, keep] if c.k is not None else None
        for f in c.feeds:
            for state in (f.get("start") or {}).values():
                for q in ("x", "y"):
                    state[q] = [state[q][k] for k in keep]
    keys = [ctx.key_of[n] for n in c.names]

    # --- property packages of the stages ---------------------------------------------------
    pkg_key = ctx.pkg_key_for(u.package_id)
    own = cs is not None and cs.own_thermo
    if own:
        thermo = chemsep_thermo(fs, cs, c.names, c.notes)
        cfg_liq, cfg_vap = (column_property_config(thermo, p) for p in ("Liq", "Vap"))
        model = {"eos": cs.cubic, "raoult": "Raoult"}.get(cs.k_model, cs.activity.replace("_", " ").upper())
    else:
        thermo = None
        spec = ctx.thermo_packages[pkg_key] if pkg_key in ctx.thermo_packages else ctx.thermo_packages["default"]
        cfg_liq, cfg_vap = (build_property_config(spec, phases=p) for p in ("Liq", "Vap"))
        model = spec["model"]

    # --- the stored profile through these packages ------------------------------------------
    T_f, P_f, x_f, y_f = zip(*_feed_states(c))
    ref = evaluate_profile(cfg_liq, cfg_vap, keys, [*c.temperature, *T_f], [*c.pressure, *P_f],
                           np.vstack([c.x, x_f]), np.vstack([c.y, y_f]))
    ref["ln_k"] = ref["ln_k"][:c.n]
    if not np.isfinite(ref["ln_k"]).all():
        raise ColumnError("the property model has no K-values at the stored stage states")
    raw = _k_deviation(ref["ln_k"], c)
    correction, Tm, fit = None, None, raw
    if raw[0] > K_CLOSE or raw[1] > 10 * K_CLOSE:
        # Half a percent in K moves an azeotropic column by several percent in composition, so DWSIM's
        # own packages are calibrated as well when the converted package misses their digits.
        correction, Tm = _calibrate(ref["ln_k"], c)
        fit = _k_deviation(_corrected(ref["ln_k"], c, correction, Tm), c)
        if fit[0] >= raw[0]:
            correction, Tm, fit = None, None, raw
    traces = []
    if correction is None:
        # A gas dissolved in traces does not show in that measure, but with a vapour pressure
        # extrapolated far beyond its critical point it can still ruin the bubble point.
        off = _trace_deviation(ref["ln_k"], c)
        traces = [n for n in c.names if off[n] > K_TRACE]
        if traces:
            table, Tm = _calibrate(ref["ln_k"], c)
            correction = {n: table[n] if n in traces else [0.0, 0.0] for n in c.names}
    if fit[2] > MAX_X_ERROR:
        raise ColumnError(f"the {model} model does not reproduce its stored K-values (median |d ln K| = {fit[0]:.2g}, "
                          f"about {fit[2]:.2g} in mole fraction)")
    used = ref["ln_k"] if correction is None else _corrected(ref["ln_k"], c, correction, Tm)
    worst_stage = _k_deviation(used, c)[3]
    if worst_stage > MAX_X_ERROR_STAGE:
        # An offset of that size would replace the model on this stage instead of correcting it.
        raise ColumnError(f"the {model} model does not reproduce its stored K-values on every stage (an error of about "
                          f"{worst_stage:.2g} in mole fraction on the worst one)")
    if traces:
        c.notes.append(f"K-values of {', '.join(traces)} alone calibrated to the stored stage profile, two constants each; "
                       f"the {model} model is off by a median |d ln K| of {max(off[n] for n in traces):.2g} there")
    elif correction is not None:
        c.notes.append(f"K-values calibrated to the stored stage profile, two constants per compound: median |d ln K| "
                       f"{raw[0]:.2g} -> {fit[0]:.2g}, worst stage {fit[1]:.2g}")
    if (correction is None or traces) and raw[0] > K_CLOSE:
        c.notes.append(f"the {model} model differs from the stored stage K-values by a median |d ln K| of {raw[0]:.2g}")

    mass, heat_offset = _closure(c, ref["h_vapor"], ref["h_liquid"])
    if mass > MAX_IMBALANCE:
        raise ColumnError(f"its stored stage profile is not a steady state: a stage loses or gains {mass:.2g} of the feed")
    # What calibration leaves over is small, but recycles through azeotropic columns multiply it. Kept
    # as a constant per stage, the stored profile is the base case and the model answers to changes.
    k_offset = None
    if raw[0] > K_CLOSE or raw[1] > 10 * K_CLOSE:
        k_offset = _offsets(used, c)
    start: Dict[str, float] = {}
    for section, j in (("condenser", 0), ("reboiler", -1)):
        if getattr(c, section) != "none":
            start[section], heat_offset[j] = heat_offset[j], 0.0
    if c.energy != "enthalpy" or not all(map(math.isfinite, [*heat_offset, *start.values()])):
        start, heat_offset = {}, [0.0] * c.n
    heat = max(map(abs, heat_offset)) / (max(max(c.vapor), 1e-30) * 3.0e4)
    if heat > MAX_HEAT_GAP:
        raise ColumnError(f"its stored stage profile misses the enthalpy balance of a stage by {heat:.0%} of the internal "
                          "heat flow")
    if heat > MAX_HEAT_OFFSET:
        worst = 1 + max(range(c.n), key=lambda j: abs(heat_offset[j]))
        c.notes.append(f"the stored profile misses the enthalpy balance of stage {worst} by {heat:.1%} of the internal heat "
                       "flow (often a feed that ChemSep or DWSIM flashed differently); this is not reproduced, so internal "
                       "flows and duties will deviate")
    if heat <= HEAT_CLOSE or heat > MAX_HEAT_OFFSET:
        heat_offset = None
    if k_offset is not None or heat_offset is not None:
        parts = [f"ln K (median of the worst compound {fit[0]:.2g})"] if k_offset is not None else []
        parts += [f"heat (up to {heat:.2%} of the internal heat flow)"] if heat_offset is not None else []
        c.notes.append(f"anchored to the stored stage profile: what the {model} model still misses in {' and '.join(parts)} "
                       "is kept as a constant offset per stage, so the base case is no test of the model; "
                       f"m.fs.{u.key}.anchor.set_value(0) removes the offsets")
    _check_specs(c, fs, start)

    # --- plan -----------------------------------------------------------------------------------
    p = UnitPlan(u.key, u.tag, u.kind, idaes=f"MeshColumn ({c.n} stages, {model})")
    packages: Dict[str, str] = {}
    column: dict = {"tag": u.tag, "source": c.source, "components": keys, "pressure": [_digits(v) for v in c.pressure],
                    "condenser": c.condenser, "reboiler": c.reboiler, "energy": c.energy, "efficiency": c.efficiency,
                    "feeds": {}, "products": {}, "side_draws": c.draws}
    for k, f in enumerate(c.feeds):
        s, name = f["stream"], f"feed_{k + 1}"
        packages[name] = ctx.props([s], package_id=s.package_id if s.package_id in ctx.pkg_key_of else u.package_id)
        entry = {q: f[q] for q in ("stage", "split", "inlet", "at_stage", "vapor_fraction") if q in f}
        entry.update(flow=_digits(s.flow_mol), z={ctx.key_of[n]: _digits(v) for n, v in s.z.items() if n in ctx.key_of})
        if f.get("start"):
            entry["start"] = {q: {a: [_digits(b) for b in v] if isinstance(v, list) else _digits(v)
                                  for a, v in st.items()} for q, st in f["start"].items()}
        column["feeds"][name] = entry
        p.in_ports[f["connector"]] = f"{u.key}.{name}"
    reference = {}
    for d in c.products:
        s, name, mode = d["stream"], d["port"], d.get("temperature", "stage")
        pid = s.package_id if s.package_id in ctx.pkg_key_of else u.package_id
        key, phase = ctx.pkg_key_for(pid), {"bubble": "Liq", "dew": "Vap"}.get(mode, d["phase"])
        if own and mode == "stage" and 0.02 < s.vapor_fraction < 0.98:
            # DWSIM keeps the stage temperature, at which its own package finds two phases
            packages[name] = ctx.props([s], force_vle=True, package_id=pid)
        else:
            # What leaves a stage is saturated: exactly on the phase boundary, where a two-phase state
            # given by T and P is undetermined for a nearly pure product. So it gets one phase only.
            ctx.phase_sets.add((key, phase))
            packages[name] = ctx._props_attr(key, phase)
            if s.flow_mol > 0 and abs(s.vapor_fraction - (phase == "Vap")) > 0.02:
                ctx.note(f"column '{u.tag}': DWSIM's flash finds a vapour fraction of {s.vapor_fraction:.3g} in its product "
                         f"'{s.tag}'; the model delivers it as saturated {'vapour' if phase == 'Vap' else 'liquid'}")
        if mode != "stage":
            ctx.phase_sets.update({(key, "Liq"), (key, "Vap")})
            packages[f"{name}_liquid"], packages[f"{name}_vapor"] = (ctx._props_attr(key, q) for q in ("Liq", "Vap"))
        column["products"][name] = {"stage": d["stage"], "phase": d["phase"], "temperature": mode}
        apart = s.temperature - c.temperature[d["stage"] - 1]
        if packages[name] == ctx._props_attr(key, "VLE") and mode == "stage" and s.flow_mol > 0:
            # its split follows from T, and ChemSep prints stage temperatures with two decimals only
            column["products"][name]["temperature_offset"] = _digits(apart)
        elif mode == "stage" and abs(apart) > 0.05 and s.flow_mol > 0:
            # colder liquid or hotter vapour is possible, the other way round the product would change its phase
            keep = (apart > 0) == (phase == "Vap")
            if keep:
                column["products"][name]["temperature_offset"] = _digits(apart)
            ctx.note(f"column '{u.tag}': its product '{s.tag}' is stored {apart:+.2f} K away from the temperature of its stage; "
                     + ("this difference is kept" if keep else "it leaves at the stage temperature, where it is saturated"))
        p.out_ports[d["connector"]] = f"{u.key}.{name}"
        reference[name] = {"flow_mol": s.flow_mol, "temperature": s.temperature, "pressure": s.pressure,
                           "x": {ctx.key_of[n]: _digits(v) for n, v in s.z.items() if n in ctx.key_of}}
        if packages[name] == ctx._props_attr(key, "VLE") and 0.0 < s.vapor_fraction < 1.0:
            reference[name]["vapor_fraction"] = s.vapor_fraction
    column["reference"] = reference
    column["specs"] = [dict(s, value=_digits(s["value"], 12), component=ctx.key_of.get(s["component"])) for s in c.specs]
    if lost:
        column["left_out"] = {ctx.key_of[n]: port for n, port in lost.items() if n in ctx.key_of}
    if correction is not None:
        column["k_correction"] = {ctx.key_of[n]: [_digits(a), _digits(b)] for n, (a, b) in correction.items()}
        column["k_correction_temperature"] = _digits(Tm)
    if k_offset is not None:
        column["k_offset"] = [[_digits(v, 7) for v in row] for row in k_offset]
    if heat_offset is not None:
        column["heat_offset"] = [_digits(v, 7) for v in heat_offset]
    column["profile"] = {
        "temperature": [_digits(v) for v in c.temperature], "vapor": [_digits(v) for v in c.vapor],
        "liquid": [_digits(v) for v in c.liquid], "distillate": _digits(c.distillate),
        "x": [[_digits(v) for v in row] for row in c.x], "y": [[_digits(v) for v in row] for row in c.y]}
    column["profile"].update({f"{k}_duty": _digits(v) for k, v in start.items()})
    if own:
        column["thermo"] = thermo

    ctx.imports.add("MeshColumn")
    if own:
        liq, vap = f"m.fs.{u.key}_liq", f"m.fs.{u.key}_vap"
        p.build.append("# ChemSep's own thermodynamics, one parameter block per phase")
        p.build += [f"{a} = GenericParameterBlock(**column_property_config(COLUMNS[{u.key!r}][\"thermo\"], \"{q}\"))"
                    for a, q in ((liq, "Liq"), (vap, "Vap"))]
    else:
        ctx.phase_sets.update({(pkg_key, "Liq"), (pkg_key, "Vap")})
        liq, vap = ctx._props_attr(pkg_key, "Liq"), ctx._props_attr(pkg_key, "Vap")
    ports = ", ".join(f'"{k}": {v}' for k, v in packages.items())
    p.build.append(f"m.fs.{u.key} = MeshColumn(liquid_package={liq}, vapor_package={vap},\n"
                   f"        port_packages={{{ports}}},\n"
                   f"        column=COLUMNS[{u.key!r}])")
    p.init = [u.key]
    p.specs.append(f"u.pressure_top.fix({_digits(c.pressure[0], 12)!r})  # Pa, stage 1")
    if abs(c.efficiency - 1.0) > 1e-9:
        p.specs.append(f"u.efficiency.fix({c.efficiency!r})  # Murphree, vapour")
    for name, d in c.draws.items():
        p.specs.append(f"u.side_draw_flow[{name!r}].fix({_digits(d['flow'], 12)!r})  # mol/s, stage {d['stage']}")
    unit_of = {"product_flow": "mol/s", "internal_flow": "mol/s", "vapor_flow": "mol/s", "component_flow": "mol/s",
               "product_mass_flow": "kg/s", "temperature": "K", "duty": "W into the column"}
    said = []
    for s in column["specs"]:
        var = SPEC_NAMES[s["section"], s["type"]]
        text = ", ".join(q for q in (unit_of.get(s["type"], ""), s["component"] or "") if q)
        p.specs.append(f"u.{var}.fix({s['value']!r})" + (f"  # {text}" if text else ""))
        said.append(f"{var} = {s['value']:.6g}" + (f" {text}" if text else ""))
    for section, stored in c.duty.items():
        calc = start.get(section)
        if calc is None or stored == 0.0:
            continue
        if abs(abs(stored) - abs(calc)) > 0.1 * abs(calc):
            ctx.note(f"column '{u.tag}': the stored {section} duty is {abs(stored):.4g} W, but its stored stage profile needs "
                     f"{abs(calc):.4g} W; the duty comparison shows this difference")
        # the sign DWSIM saves depends on its version; the enthalpy balance of the stage tells which it is
        p.duties[f"{u.tag} ({section})"] = {"unit": u.key, "var": f"{section}_duty", "dwsim": stored,
                                            "sign": 1.0 if stored * calc > 0 else -1.0}
    ctx.columns[u.key] = column
    ctx.note(f"column '{u.tag}' ({c.source}, {c.n} stages, {model}) is solved from its specifications"
             + (f" ({'; '.join(said)})" if said else "") + "; the stored stage profile is only the starting point")
    for n in c.notes:
        ctx.note(f"column '{u.tag}': {n}")
    if any(f.get("at_stage") == "two_phase" and c.energy != "enthalpy" for f in c.feeds):
        ctx.note(f"column '{u.tag}' has constant molar overflow in ChemSep; the vapour fraction of its feed(s) on the "
                 "stage is fixed at the stored value")
    elif c.energy != "enthalpy":
        ctx.note(f"column '{u.tag}' has constant molar overflow in ChemSep, so it has no condenser and reboiler duties")
    if any(d.get("temperature", "stage") != "stage" for d in c.products):
        ctx.note(f"column '{u.tag}': DWSIM flashes its products again with the flowsheet's property package; they leave "
                 "as saturated liquid or vapour at the temperature of that package, not at the stage temperature")
    return p

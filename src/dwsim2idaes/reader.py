"""Read DWSIM flowsheet files (``.dwxmz`` zipped XML or ``.dwxml`` plain XML)."""
from __future__ import annotations

import io
import math
import os
import zipfile
import zlib
import xml.etree.ElementTree as ET
from typing import Dict, Optional

from .ir import (
    Compound,
    Correlation,
    EnergyStream,
    Flowsheet,
    PhaseState,
    PropertyPackage,
    Reaction,
    ReactionSet,
    Stream,
    Unit,
    sanitize,
)
from .kinetics import read_kinetics

# DWSIM phase indices inside a material stream
_PH_MIX, _PH_LIQ, _PH_VAP, _PH_LIQ1, _PH_LIQ2, _PH_SOLID = "0", "1", "2", "3", "4", "7"
_PH_LIQ3, _PH_AQUEOUS = "5", "6"

_PACKAGE_KINDS = {
    "PengRobinsonPropertyPackage": "PengRobinson",
    "PengRobinson1978PropertyPackage": "PengRobinson1978",
    "SRKPropertyPackage": "SRK",
    "SoaveRedlichKwongPropertyPackage": "SRK",
    "RaoultPropertyPackage": "Raoult",
    "NRTLPropertyPackage": "NRTL",
    "UNIQUACPropertyPackage": "UNIQUAC",
    "WilsonPropertyPackage": "Wilson",
    "UNIFACPropertyPackage": "UNIFAC",
    "MODFACPropertyPackage": "MODFAC",
}

_MAX_XML_BYTES = 400 * 1024 * 1024


class DwsimReadError(Exception):
    pass


def _f(text: Optional[str], default: float = float("nan")) -> float:
    """Parse a DWSIM number. Files are written with invariant culture, but a
    few old ones use a decimal comma."""
    if text is None:
        return default
    t = text.strip()
    if not t:
        return default
    try:
        return float(t)
    except ValueError:
        pass
    if t.count(",") == 1 and "." not in t:
        try:
            return float(t.replace(",", "."))
        except ValueError:
            pass
    low = t.lower()
    if low in ("nan", "-nan"):
        return float("nan")
    if low in ("infinity", "+infinity", "∞"):
        return float("inf")
    if low in ("-infinity", "-∞"):
        return float("-inf")
    return default


def _b(text: Optional[str]) -> bool:
    return (text or "").strip().lower() == "true"


def load_xml(path: str) -> ET.Element:
    """Return the XML root of a DWSIM file. No external entities are resolved
    (ElementTree never does) and the uncompressed size is capped."""
    if not os.path.isfile(path):
        raise DwsimReadError(f"file not found: {path}")
    with open(path, "rb") as fh:
        head = fh.read(4)
    if head[:2] == b"PK":
        with zipfile.ZipFile(path) as z:
            xmls = [i for i in z.infolist() if i.filename.lower().endswith((".xml", ".dwxml"))]
            if not xmls:
                raise DwsimReadError("archive contains no XML flowsheet")
            info = max(xmls, key=lambda i: i.file_size)
            if info.file_size > _MAX_XML_BYTES:
                raise DwsimReadError("flowsheet XML is unreasonably large")
            data = z.read(info)
        return ET.parse(io.BytesIO(data)).getroot()
    if os.path.getsize(path) > _MAX_XML_BYTES:
        raise DwsimReadError("flowsheet XML is unreasonably large")
    return ET.parse(path).getroot()


def _unique(key: str, used: set) -> str:
    base, n = key, 2
    while key.lower() in used:
        key = f"{base}_{n}"
        n += 1
    used.add(key.lower())
    return key


def _corr(c: ET.Element, eq_tag: str, prefix: str, tmin: str = "", tmax: str = "") -> Correlation:
    return Correlation(
        eq=(c.findtext(eq_tag) or "").strip(),
        A=_f(c.findtext(prefix + "A"), 0.0),
        B=_f(c.findtext(prefix + "B"), 0.0),
        C=_f(c.findtext(prefix + "C"), 0.0),
        D=_f(c.findtext(prefix + "D"), 0.0),
        E=_f(c.findtext(prefix + "E"), 0.0),
        tmin=_f(c.findtext(tmin), None) if tmin else None,
        tmax=_f(c.findtext(tmax), None) if tmax else None,
    )


def _groups(c: ET.Element, tag: str) -> Optional[Dict[int, int]]:
    """Group counts of a compound, ``{stored subgroup id: count}``; None if the file has no such list."""
    e = c.find(tag)
    if e is None:
        return None
    out: Dict[int, int] = {}
    for item in e.findall("Item"):
        gid, n = _f(item.get("GroupID")), _f(item.get("Value"))
        # an entry that is no pair of integers must not vanish or be rounded into another group:
        # id -1 is unknown to every table and stops the conversion
        gid, n = (int(gid), int(n)) if gid.is_integer() and n.is_integer() else (-1, 1)
        if n != 0:
            out[gid] = out.get(gid, 0) + n
    return out


def _read_compounds(root: ET.Element, fs: Flowsheet) -> None:
    used: set = set()
    for c in root.findall("Compounds/Compound"):
        name = (c.findtext("Name") or "").strip()
        if not name:
            continue
        mw_val = _f(c.findtext("Molar_Weight"), 0.0)
        hf_kj_kg = _f(c.findtext("IG_Enthalpy_of_Formation_25C"), 0.0)
        gf_kj_kg = _f(c.findtext("IG_Gibbs_Energy_of_Formation_25C"), 0.0)
        fs.compounds[name] = Compound(
            name=name,
            key=_unique(sanitize(name), used),
            cas=(c.findtext("CAS_Number") or "").strip(),
            formula=(c.findtext("Formula") or "").strip(),
            db=(c.findtext("OriginalDB") or c.findtext("CurrentDB") or "").strip(),
            mw=mw_val,
            tc=_f(c.findtext("Critical_Temperature"), 0.0),
            pc=_f(c.findtext("Critical_Pressure"), 0.0),
            omega=_f(c.findtext("Acentric_Factor"), 0.0),
            zra=_f(c.findtext("Z_Rackett"), 0.0),
            nbp=_f(c.findtext("Normal_Boiling_Point"), 0.0),
            uniquac_r=_f(c.findtext("UNIQUAC_R"), 0.0),
            uniquac_q=_f(c.findtext("UNIQUAC_Q"), 0.0),
            unifac_groups=_groups(c, "UNIFACGroups"),
            modfac_groups=_groups(c, "MODFACGroups"),
            ig_hf=(hf_kj_kg * mw_val) if (math.isfinite(hf_kj_kg) and mw_val > 0) else 0.0,
            ig_gf=(gf_kj_kg * mw_val) if (math.isfinite(gf_kj_kg) and mw_val > 0) else 0.0,
            is_petroleum_fraction=(c.findtext("IsPF") or "0").strip() == "1"
            or (c.findtext("IsHYPO") or "0").strip() == "1",
            cp_ig=_corr(c, "IdealgasCpEquation", "Ideal_Gas_Heat_Capacity_Const_"),
            psat=_corr(c, "VaporPressureEquation", "Vapor_Pressure_Constant_",
                       "Vapor_Pressure_TMIN", "Vapor_Pressure_TMAX"),
            hvap=_corr(c, "VaporizationEnthalpyEquation", "HVap_", "HVap_TMIN", "HVap_TMAX"),
            dens_liq=_corr(c, "LiquidDensityEquation", "Liquid_Density_Const_",
                           "Liquid_Density_Tmin", "Liquid_Density_Tmax"),
        )


def _read_packages(root: ET.Element, fs: Flowsheet) -> None:
    cas_to_name = {c.cas: c.name for c in fs.compounds.values() if c.cas}
    for p in root.findall("PropertyPackages/PropertyPackage"):
        pid = (p.findtext("ID") or "").strip()
        cls = (p.findtext("Type") or "").split(".")[-1]
        kind = _PACKAGE_KINDS.get(cls, cls.replace("PropertyPackage", "") or cls)
        pkg = PropertyPackage(id=pid, kind=kind, tag=(p.findtext("Tag") or "").strip())
        for child in p:
            if len(child) == 0 and child.text and child.tag not in ("ID", "Type", "Tag", "ComponentDescription"):
                pkg.options[child.tag] = child.text.strip()
        # DWSIM before 5.8 keeps its package settings in <Parameters><Parameter ID="PP_..." Value="..."/>
        for q in p.findall("Parameters/Parameter"):
            if q.get("ID") and q.get("Value") is not None:
                pkg.options.setdefault(q.get("ID").strip(), q.get("Value").strip())
        # Cubic binary interaction parameters (k_ij)
        for block_tag in ("InteractionParameters", "InteractionParameters_PR"):
            for ip in p.findall(f"{block_tag}/InteractionParameter"):
                a, b = ip.get("Compound1"), ip.get("Compound2")
                if a in fs.compounds and b in fs.compounds and ip.get("Value") is not None:
                    v = _f(ip.get("Value"), 0.0)
                    if not math.isnan(v):
                        pkg.kij[f"{a}|{b}"] = v
        # NRTL interaction parameters (A12, A21, B12, B21, C12, C21, alpha12)
        for block_tag in ("InteractionParameters_NRTL", "InteractionParameters"):
            for ip in p.findall(f"{block_tag}/InteractionParameter"):
                a, b = ip.get("Compound1"), ip.get("Compound2")
                if a in fs.compounds and b in fs.compounds and (
                    ip.get("alpha12") is not None or (block_tag == "InteractionParameters_NRTL" and ip.get("A12") is not None)
                ):
                    rec = {
                        "A12": _f(ip.get("A12"), 0.0),
                        "A21": _f(ip.get("A21"), 0.0),
                        "B12": _f(ip.get("B12"), 0.0),
                        "B21": _f(ip.get("B21"), 0.0),
                        "C12": _f(ip.get("C12"), 0.0),
                        "C21": _f(ip.get("C21"), 0.0),
                        "alpha12": _f(ip.get("alpha12"), 0.3),
                    }
                    pkg.nrtl[f"{a}|{b}"] = {k: (0.0 if math.isnan(v) else v) for k, v in rec.items()}
        # UNIQUAC interaction parameters (A12, A21, B12, B21, C12, C21)
        for ip in p.findall("InteractionParameters_UNIQUAC/InteractionParameter"):
            a, b = ip.get("Compound1"), ip.get("Compound2")
            if a in fs.compounds and b in fs.compounds:
                rec = {
                    "A12": _f(ip.get("A12"), 0.0),
                    "A21": _f(ip.get("A21"), 0.0),
                    "B12": _f(ip.get("B12"), 0.0),
                    "B21": _f(ip.get("B21"), 0.0),
                    "C12": _f(ip.get("C12"), 0.0),
                    "C21": _f(ip.get("C21"), 0.0),
                }
                pkg.uniquac[f"{a}|{b}"] = {k: (0.0 if math.isnan(v) else v) for k, v in rec.items()}
        # Wilson interaction parameters (A12, A21 keyed by CAS1/CAS2 or Compound1/Compound2)
        for ip in p.findall("InteractionParameters_Wilson/InteractionParameter"):
            a = ip.get("Compound1") or cas_to_name.get(ip.get("CAS1", ""), "")
            b = ip.get("Compound2") or cas_to_name.get(ip.get("CAS2", ""), "")
            if a in fs.compounds and b in fs.compounds:
                a12 = _f(ip.get("A12"), 0.0)
                a21 = _f(ip.get("A21"), 0.0)
                pkg.wilson[f"{a}|{b}"] = {
                    "A12": 0.0 if math.isnan(a12) else a12,
                    "A21": 0.0 if math.isnan(a21) else a21,
                }
        fs.packages[pid] = pkg


def _read_reactions(root: ET.Element, fs: Flowsheet) -> None:
    for r in root.findall("Reactions/Reaction"):
        rid = (r.findtext("ID") or "").strip()
        if not rid:
            continue
        stoich: Dict[str, float] = {}
        base = (r.findtext("BaseReactant") or "").strip()
        for c in r.findall("Compounds/Compound"):
            cname = (c.get("Name") or "").strip()
            if not cname:
                continue
            sc = _f(c.get("StoichCoeff"), 0.0)
            if math.isfinite(sc) and sc != 0.0:
                stoich[cname] = sc
            if not base and _b(c.get("IsBaseReactant")):
                base = cname
        # DWSIM's ReactionHeat is the ideal-gas heat of reaction at 25 C in kJ/kmol
        # (= J/mol) per mole of *base reactant* consumed: its reaction editor stores
        # sum(nu_i * Hf_i[kJ/kg] * MW_i) / |nu_base|, and Reactor_Conversion adds
        # ReactionHeat * |dN_base| / 1000 kW.  ReactionHeatCO is a CAPE-OPEN copy in
        # the same unit.  It is NOT kJ/kg, so it must not be multiplied by a molar mass.
        rh_raw = _f(r.findtext("ReactionHeat"))
        rh_co = _f(r.findtext("ReactionHeatCO"))
        if math.isfinite(rh_raw) and rh_raw != 0.0:
            dh_j_mol = rh_raw
        elif math.isfinite(rh_co) and rh_co != 0.0:
            dh_j_mol = rh_co
        elif base in stoich and stoich[base] != 0.0 and all(c in fs.compounds for c in stoich):
            dh_j_mol = sum(nu * fs.compounds[c].ig_hf for c, nu in stoich.items()) / abs(stoich[base])
        else:
            dh_j_mol = 0.0
        approach = _f(r.findtext("Approach"), 0.0)
        fs.reaction_defs[rid] = Reaction(
            id=rid,
            name=(r.findtext("Name") or rid).strip(),
            reaction_type=(r.findtext("ReactionType") or "Conversion").strip(),
            base_reactant=base,
            phase=(r.findtext("ReactionPhase") or "Vapor").strip(),
            kinetics=read_kinetics(r, _f),
            stoichiometry=stoich,
            expression=(r.findtext("Expression") or "").strip(),
            reaction_heat=dh_j_mol,
            k_type=(r.findtext("KExprType") or "").strip(),
            k_value=_f(r.findtext("ConstantKeqValue")),
            k_basis=(r.findtext("ReactionBasis") or "").strip(),
            k_approach=approach if math.isfinite(approach) else 0.0,
        )
    for rs in root.findall("ReactionSets/ReactionSet"):
        rsid = (rs.findtext("ID") or "").strip()
        if not rsid:
            continue
        entries = []
        for item in rs.findall("Reactions/Reaction"):
            rid = (item.get("ReactionID") or "").strip()
            if rid:
                entries.append({
                    "reaction_id": rid,
                    "rank": int(_f(item.get("Rank"), 0.0) or 0),
                    "active": _b(item.get("IsActive") or "true"),
                })
        entries.sort(key=lambda e: e["rank"])
        fs.reaction_sets[rsid] = ReactionSet(
            id=rsid,
            name=(rs.findtext("Name") or rsid).strip(),
            reactions=entries,
        )
    fs.reactions = len(fs.reaction_defs)


def _phase(obj: ET.Element, pid: str) -> Optional[ET.Element]:
    for ph in obj.findall("Phases/Phase"):
        if (ph.findtext("ID") or "").strip() == pid:
            return ph
    return None


def _phase_props(ph: Optional[ET.Element]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    if ph is None:
        return out
    for props in ph.findall("Properties"):
        if len(props):
            for c in props:
                if c.tag != "Type":
                    out[c.tag] = _f(c.text)
    return out


def _phase_x(ph: Optional[ET.Element]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    if ph is None:
        return out
    for c in ph.findall("Compounds/Compound"):
        n = (c.findtext("Name") or "").strip()
        x = _f(c.findtext("MoleFraction"), 0.0)
        out[n] = 0.0 if math.isnan(x) else x
    return out


def _read_stream(obj: ET.Element, sid: str) -> Stream:
    mix = _phase_props(_phase(obj, _PH_MIX))
    vap_ph, liq_ph = _phase(obj, _PH_VAP), _phase(obj, _PH_LIQ)
    vap, liq = _phase_props(vap_ph), _phase_props(liq_ph)
    liq2, sol = _phase_props(_phase(obj, _PH_LIQ2)), _phase_props(_phase(obj, _PH_SOLID))

    def frac(d):
        v = d.get("molarfraction", 0.0)
        return 0.0 if (v is None or math.isnan(v)) else v

    s = Stream(id=sid, tag=sid, key=sid)
    s.temperature = mix.get("temperature", float("nan"))
    s.pressure = mix.get("pressure", float("nan"))
    s.flow_mol = mix.get("molarflow", float("nan"))
    s.flow_mass = mix.get("massflow", float("nan"))
    h = mix.get("enthalpy", float("nan"))           # kJ/kg
    s.enth_mass = h * 1000.0
    s.density = mix.get("density", float("nan"))    # kg/m3
    s.z = _phase_x(_phase(obj, _PH_MIX))
    s.vapor = PhaseState(fraction=frac(vap), x=_phase_x(vap_ph))
    s.liquid = PhaseState(fraction=frac(liq), x=_phase_x(liq_ph))
    s.vapor_fraction = s.vapor.fraction
    s.liquid_density = liq.get("density", float("nan"))      # kg/m3
    s.liquid_viscosity = liq.get("viscosity", float("nan"))  # Pa s, not kinematic_viscosity
    s.liquid2_fraction = frac(liq2)
    s.liquid3_fraction = frac(_phase_props(_phase(obj, _PH_LIQ3)))
    s.aqueous_fraction = frac(_phase_props(_phase(obj, _PH_AQUEOUS)))
    s.solid_fraction = frac(sol)
    s.spec_type = (obj.findtext("SpecType") or "Temperature_and_Pressure").strip()
    s.package_id = (obj.findtext("PropertyPackage") or "").strip()
    s.calculated = _b(obj.findtext("Calculated"))
    return s


_SKIP_PARAM_TAGS = {
    "Type", "ComponentDescription", "ComponentName", "Name", "Name2", "Annotation",
    "ErrorMessage", "LastUpdated", "DynamicProperties", "DynamicPropertiesDescriptions",
    "DynamicPropertiesUnitTypes", "AttachedUtilities", "PropertyPackage", "EditorState",
}


# Tags older DWSIM versions wrote, and the property DWSIM itself loads them into.
_LEGACY_PARAM_TAGS = {
    "EficienciaAdiabatica": "AdiabaticEfficiency",       # Compressor, Expander
}


def _unit_params(obj: ET.Element) -> dict:
    """Scalar fields plus simple lists (e.g. splitter ratios) of a unit.

    A list whose items have attributes becomes a list of dicts; an item's text,
    if it has any, is kept under ``"text"`` (``<Reaction ID="..">0.95</Reaction>``).
    """
    params: dict = {}
    for c in obj:
        if c.tag in _SKIP_PARAM_TAGS:
            continue
        if len(c) == 0:
            if c.text is not None and c.text.strip() != "":
                params[c.tag] = c.text.strip()
            elif c.attrib:
                params[c.tag] = dict(c.attrib)
        else:
            kids = list(c)
            if all(len(k) == 0 for k in kids) and len(kids) <= 200:
                if all(k.attrib for k in kids):
                    params[c.tag] = [
                        dict(k.attrib, text=k.text.strip()) if (k.text or "").strip() else dict(k.attrib)
                        for k in kids]
                else:
                    params[c.tag] = [(k.text or "").strip() for k in kids]
    for old, new in _LEGACY_PARAM_TAGS.items():
        if old in params:
            params[new] = params[old]
    if (obj.findtext("Type") or "").endswith(".Pipe"):
        # DWSIM.UnitOperations/UnitOperations/Pipe.vb, Calculate: DI in inches,
        # Comprimento and Elevacao in m. For fittings DI can mean something else.
        # Keep the native type for the hydraulics eligibility check. Never import
        # the large, potentially stale, per-increment simulation results.
        params["PipeSections"] = [
            dict(kind=(sec.findtext("TipoSegmento") or "").strip(),
                 count=_f(sec.findtext("Quantidade")),
                 diameter_m=_f(sec.findtext("DI")) * 0.0254,
                 length_m=_f(sec.findtext("Comprimento")),
                 rise_m=_f(sec.findtext("Elevacao")),
                 material=(sec.findtext("Material") or "").strip(),
                 roughness_m=_f(sec.findtext("PipeWallRugosity")))
            for sec in obj.findall("Profile/Sections/Section")
        ]
    return params


# A flow below this is rounding noise in DWSIM's own mass balance.
_EMPTY_MASS_FLOW = 1e-9     # kg/s


def _fix_empty_streams(fs: Flowsheet) -> None:
    """Give outlets that carry nothing a zero flow instead of +/-infinity.

    DWSIM computes the molar flow of an outlet without composition as mass flow
    divided by a molar mass of zero. A leftover of 1e-15 kg/s then becomes an
    infinite molar flow, while temperature and pressure are fine. The stream gets
    the composition of the material entering its source unit, because a mole
    fraction vector has to sum to one even when nothing flows.
    """
    for s in fs.streams.values():
        if not (math.isinf(s.flow_mol) and abs(s.flow_mass) < _EMPTY_MASS_FLOW
                and sum(s.z.values()) < 1e-9):
            continue
        s.flow_mol = s.flow_mass = 0.0
        src = fs.units.get(s.source) if s.source else None
        ins = [fs.streams[i] for i in src.inlets.values()] if src else []
        ins = [i for i in ins if math.isfinite(i.flow_mol) and i.flow_mol > 0.0]
        ftot = sum(i.flow_mol for i in ins)
        if ftot > 0.0:
            s.z = {n: sum(i.flow_mol * i.z.get(n, 0.0) for i in ins) / ftot for n in ins[0].z}
        fs.notes.append(f"stream '{s.tag}' is saved with an infinite molar flow but no mass flow and no "
                        "composition; it is treated as empty")


def read_flowsheet(path: str) -> Flowsheet:
    """Parse a DWSIM file into a :class:`Flowsheet`."""
    try:
        root = load_xml(path)
    except (OSError, zipfile.BadZipFile, zlib.error, ET.ParseError, RuntimeError, LookupError, EOFError) as err:
        raise DwsimReadError(f"invalid XML or archive: {err}") from err
    if root.find("SimulationObjects") is None or root.find("GraphicObjects") is None:
        raise DwsimReadError("not a DWSIM flowsheet (no SimulationObjects/GraphicObjects)")

    fs = Flowsheet(name=os.path.splitext(os.path.basename(path))[0], source_file=os.path.basename(path))
    fs.dwsim_version = (root.findtext("GeneralInfo/BuildVersion") or "").strip()
    for tag in ("SelectedUnitSystem1", "SelectedUnitSystem"):
        for c in root.findall(f"Settings/{tag}/*"):
            fs.display_units.setdefault(c.tag, (c.text or "").strip())
    _read_compounds(root, fs)
    _read_packages(root, fs)
    _read_reactions(root, fs)

    # --- graphic objects: tags and connectivity --------------------------------
    tags: Dict[str, str] = {}
    gtypes: Dict[str, str] = {}
    gobjs: Dict[str, ET.Element] = {}
    for g in root.find("GraphicObjects"):
        gid = (g.findtext("Name") or "").strip()
        if not gid:
            continue
        tags[gid] = (g.findtext("Tag") or "").strip() or gid
        gtypes[gid] = (g.findtext("ObjectType") or "").strip()
        gobjs[gid] = g

    used: set = set()
    for obj in root.find("SimulationObjects"):
        oid = (obj.findtext("Name") or "").strip()
        cls = (obj.findtext("Type") or "").split(".")[-1]
        tag = tags.get(oid, oid)
        if cls == "MaterialStream":
            s = _read_stream(obj, oid)
            s.tag, s.key = tag, _unique("s_" + sanitize(tag), used)
            fs.streams[oid] = s
        elif cls == "EnergyStream":
            fs.energy_streams[oid] = EnergyStream(
                id=oid, tag=tag, key=_unique("e_" + sanitize(tag), used),
                power=_f(obj.findtext("EnergyFlow")) * 1000.0)        # kW -> W
        else:
            fs.units[oid] = Unit(
                id=oid, tag=tag, key=_unique("u_" + sanitize(tag), used), kind=cls,
                params=_unit_params(obj),
                package_id=(obj.findtext("PropertyPackage") or "").strip(),
                calculated=_b(obj.findtext("Calculated")))
            if cls in ("DistillationColumn", "AbsorptionColumn"):
                from .column_convert import read_native_column
                fs.units[oid].params["Column"] = read_native_column(obj)     # stages, specs, profile

    # --- connectivity -----------------------------------------------------------
    for uid, unit in fs.units.items():
        g = gobjs.get(uid)
        if g is None:
            continue
        for i, c in enumerate(g.find("InputConnectors") if g.find("InputConnectors") is not None else []):
            if (c.get("IsAttached") or "").lower() != "true":
                continue
            src = c.get("AttachedFromObjID", "")
            if src in fs.streams:
                unit.inlets[i] = src
                fs.streams[src].sink, fs.streams[src].sink_port = uid, i
            elif src in fs.energy_streams and src not in unit.energy:
                unit.energy.append(src)
        for i, c in enumerate(g.find("OutputConnectors") if g.find("OutputConnectors") is not None else []):
            if (c.get("IsAttached") or "").lower() != "true":
                continue
            dst = c.get("AttachedToObjID", "")
            if dst in fs.streams:
                unit.outlets[i] = dst
                fs.streams[dst].source, fs.streams[dst].source_port = uid, i
            elif dst in fs.energy_streams and dst not in unit.energy:
                unit.energy.append(dst)
        ec = g.find("EnergyConnector")
        for c in (ec if ec is not None else []):
            if (c.get("IsAttached") or "").lower() == "true":
                dst = c.get("AttachedToObjID", "")
                if dst in fs.energy_streams and dst not in unit.energy:
                    unit.energy.append(dst)
    _fix_empty_streams(fs)
    return fs

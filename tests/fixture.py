"""Write small, synthetic DWSIM flowsheet files for the tests.

The files contain only the XML elements dwsim2idaes reads. Compound constants
are the ChemSep values DWSIM ships for methane and propane. The stream results
are not produced by DWSIM: they are the converged values of the converted
IDAES model (rounded), so the solve test is a regression test of the whole
pipeline, while the comparisons against real DWSIM results live in
``validation/`` and need the DWSIM sample files.
"""
from __future__ import annotations

import zipfile
import xml.etree.ElementTree as ET

COMPOUNDS = {
    "Methane": {
        "CAS_Number": "74-82-8", "Formula": "CH4", "OriginalDB": "ChemSep", "CurrentDB": "ChemSep",
        "Molar_Weight": "16.04246", "Critical_Temperature": "190.56", "Critical_Pressure": "4599000",
        "Acentric_Factor": "0.011", "Z_Rackett": "0.2876", "Normal_Boiling_Point": "111.66",
        "IsPF": "0", "IsHYPO": "0",
        "IdealgasCpEquation": "16", "VaporPressureEquation": "101",
        "VaporizationEnthalpyEquation": "106", "LiquidDensityEquation": "105",
        "Vapor_Pressure_TMIN": "83.65", "Vapor_Pressure_TMAX": "191.03",
        "HVap_TMIN": "90.67", "HVap_TMAX": "190.55",
        "Liquid_Density_Tmin": "90.68", "Liquid_Density_Tmax": "191.04",
        "Ideal_Gas_Heat_Capacity_Const_A": "33151.9", "Ideal_Gas_Heat_Capacity_Const_B": "-1220.001",
        "Ideal_Gas_Heat_Capacity_Const_C": "12.0907", "Ideal_Gas_Heat_Capacity_Const_D": "-0.000384791",
        "Ideal_Gas_Heat_Capacity_Const_E": "9.896403E-08",
        "Vapor_Pressure_Constant_A": "39.98844", "Vapor_Pressure_Constant_B": "-1337.308",
        "Vapor_Pressure_Constant_C": "-3.580049", "Vapor_Pressure_Constant_D": "3.20698E-05",
        "Vapor_Pressure_Constant_E": "2",
        "HVap_A": "14418000", "HVap_B": "2.3055", "HVap_C": "-5.4199", "HVap_D": "5.658",
        "HVap_E": "-2.1286",
        "Liquid_Density_Const_A": "1.894", "Liquid_Density_Const_B": "0.23603",
        "Liquid_Density_Const_C": "191.05", "Liquid_Density_Const_D": "0.21974",
        "Liquid_Density_Const_E": "0",
    },
    "Propane": {
        "CAS_Number": "74-98-6", "Formula": "CH3CH2CH3", "OriginalDB": "ChemSep", "CurrentDB": "ChemSep",
        "Molar_Weight": "44.09562", "Critical_Temperature": "369.83", "Critical_Pressure": "4248000",
        "Acentric_Factor": "0.152", "Z_Rackett": "0.2763", "Normal_Boiling_Point": "231.02",
        "IsPF": "0", "IsHYPO": "0",
        "IdealgasCpEquation": "16", "VaporPressureEquation": "101",
        "VaporizationEnthalpyEquation": "106", "LiquidDensityEquation": "105",
        "Vapor_Pressure_TMIN": "85.47", "Vapor_Pressure_TMAX": "371.25",
        "HVap_TMIN": "85.44", "HVap_TMAX": "369.85",
        "Liquid_Density_Tmin": "85.47", "Liquid_Density_Tmax": "369.85",
        "Ideal_Gas_Heat_Capacity_Const_A": "37840.4", "Ideal_Gas_Heat_Capacity_Const_B": "-445.5789",
        "Ideal_Gas_Heat_Capacity_Const_C": "11.83871", "Ideal_Gas_Heat_Capacity_Const_D": "0.000653764",
        "Ideal_Gas_Heat_Capacity_Const_E": "-2.200137E-07",
        "Vapor_Pressure_Constant_A": "55.2725", "Vapor_Pressure_Constant_B": "-3396.946",
        "Vapor_Pressure_Constant_C": "-5.423393", "Vapor_Pressure_Constant_D": "8.953731E-06",
        "Vapor_Pressure_Constant_E": "2",
        "HVap_A": "30459000", "HVap_B": "1.2001", "HVap_C": "-2.1107", "HVap_D": "1.9732",
        "HVap_E": "-0.65316",
        "Liquid_Density_Const_A": "1.3186", "Liquid_Density_Const_B": "0.27005",
        "Liquid_Density_Const_C": "369.86", "Liquid_Density_Const_D": "0.27852",
        "Liquid_Density_Const_E": "0",
        "UNIQUAC_R": "2.4766", "UNIQUAC_Q": "2.236",
    },
    "Ethanol": {
        "CAS_Number": "64-17-5", "Formula": "C2H5OH", "OriginalDB": "ChemSep", "CurrentDB": "ChemSep",
        "Molar_Weight": "46.06844", "Critical_Temperature": "513.92", "Critical_Pressure": "6148000",
        "Acentric_Factor": "0.643558", "Z_Rackett": "0.2494", "Normal_Boiling_Point": "351.44",
        "UNIQUAC_R": "2.5755", "UNIQUAC_Q": "2.588",
        "IsPF": "0", "IsHYPO": "0",
        "IdealgasCpEquation": "4", "VaporPressureEquation": "101",
        "VaporizationEnthalpyEquation": "106", "LiquidDensityEquation": "0",
        "Vapor_Pressure_TMIN": "159.05", "Vapor_Pressure_TMAX": "513.92",
        "Ideal_Gas_Heat_Capacity_Const_A": "9014.0", "Ideal_Gas_Heat_Capacity_Const_B": "214.1",
        "Ideal_Gas_Heat_Capacity_Const_C": "-0.0839", "Ideal_Gas_Heat_Capacity_Const_D": "1.373e-6",
        "Ideal_Gas_Heat_Capacity_Const_E": "0",
        "Vapor_Pressure_Constant_A": "73.304", "Vapor_Pressure_Constant_B": "-7122.3",
        "Vapor_Pressure_Constant_C": "-7.1424", "Vapor_Pressure_Constant_D": "2.8853e-6",
        "Vapor_Pressure_Constant_E": "2",
        "HVap_A": "55789000", "HVap_B": "0.31245", "HVap_C": "0", "HVap_D": "0", "HVap_E": "0",
        "Liquid_Density_Const_A": "0", "Liquid_Density_Const_B": "0",
        "Liquid_Density_Const_C": "0", "Liquid_Density_Const_D": "0", "Liquid_Density_Const_E": "0",
    },
    "Water": {
        "CAS_Number": "7732-18-5", "Formula": "H2O", "OriginalDB": "ChemSep", "CurrentDB": "ChemSep",
        "Molar_Weight": "18.01528", "Critical_Temperature": "647.096", "Critical_Pressure": "22064000",
        "Acentric_Factor": "0.344861", "Z_Rackett": "0.2338", "Normal_Boiling_Point": "373.15",
        "UNIQUAC_R": "0.92", "UNIQUAC_Q": "1.40",
        "IsPF": "0", "IsHYPO": "0",
        "IdealgasCpEquation": "4", "VaporPressureEquation": "101",
        "VaporizationEnthalpyEquation": "106", "LiquidDensityEquation": "0",
        "Vapor_Pressure_TMIN": "273.16", "Vapor_Pressure_TMAX": "647.096",
        "Ideal_Gas_Heat_Capacity_Const_A": "32240.0", "Ideal_Gas_Heat_Capacity_Const_B": "1.924",
        "Ideal_Gas_Heat_Capacity_Const_C": "0.01055", "Ideal_Gas_Heat_Capacity_Const_D": "-3.596e-6",
        "Ideal_Gas_Heat_Capacity_Const_E": "0",
        "Vapor_Pressure_Constant_A": "73.649", "Vapor_Pressure_Constant_B": "-7258.2",
        "Vapor_Pressure_Constant_C": "-7.3037", "Vapor_Pressure_Constant_D": "4.1653e-6",
        "Vapor_Pressure_Constant_E": "2",
        "HVap_A": "52053000", "HVap_B": "0.3199", "HVap_C": "-0.212", "HVap_D": "0.25795", "HVap_E": "0",
        "Liquid_Density_Const_A": "0", "Liquid_Density_Const_B": "0",
        "Liquid_Density_Const_C": "0", "Liquid_Density_Const_D": "0", "Liquid_Density_Const_E": "0",
    },
    "Hydrogen": {
        "CAS_Number": "1333-74-0", "Formula": "H2", "OriginalDB": "ChemSep", "CurrentDB": "ChemSep",
        "Molar_Weight": "2.01588", "Critical_Temperature": "33.19", "Critical_Pressure": "1313000",
        "Acentric_Factor": "-0.216", "Z_Rackett": "0.306", "Normal_Boiling_Point": "20.39",
        "UNIQUAC_R": "0.416", "UNIQUAC_Q": "0.571",
        "IsPF": "0", "IsHYPO": "0",
        "IdealgasCpEquation": "3", "VaporPressureEquation": "101",
        "VaporizationEnthalpyEquation": "0", "LiquidDensityEquation": "0",
        "Ideal_Gas_Heat_Capacity_Const_A": "27140.0", "Ideal_Gas_Heat_Capacity_Const_B": "9.274",
        "Ideal_Gas_Heat_Capacity_Const_C": "-0.01381", "Ideal_Gas_Heat_Capacity_Const_D": "0",
        "Ideal_Gas_Heat_Capacity_Const_E": "0",
        "Vapor_Pressure_Constant_A": "12.69", "Vapor_Pressure_Constant_B": "-94.896",
        "Vapor_Pressure_Constant_C": "1.1125", "Vapor_Pressure_Constant_D": "0.00032915",
        "Vapor_Pressure_Constant_E": "2",
        "HVap_A": "0", "HVap_B": "0", "HVap_C": "0", "HVap_D": "0", "HVap_E": "0",
        "Liquid_Density_Const_A": "0", "Liquid_Density_Const_B": "0",
        "Liquid_Density_Const_C": "0", "Liquid_Density_Const_D": "0", "Liquid_Density_Const_E": "0",
    },
    "Propylene": {
        "CAS_Number": "115-07-1", "Formula": "C3H6", "OriginalDB": "ChemSep", "CurrentDB": "ChemSep",
        "Molar_Weight": "42.07974", "Critical_Temperature": "364.85", "Critical_Pressure": "4600000",
        "Acentric_Factor": "0.142", "Z_Rackett": "0.277", "Normal_Boiling_Point": "225.46",
        "UNIQUAC_R": "2.247", "UNIQUAC_Q": "2.024",
        "IsPF": "0", "IsHYPO": "0",
        "IdealgasCpEquation": "4", "VaporPressureEquation": "101",
        "VaporizationEnthalpyEquation": "0", "LiquidDensityEquation": "0",
        "Ideal_Gas_Heat_Capacity_Const_A": "3710.0", "Ideal_Gas_Heat_Capacity_Const_B": "234.5",
        "Ideal_Gas_Heat_Capacity_Const_C": "-0.116", "Ideal_Gas_Heat_Capacity_Const_D": "2.205e-5",
        "Ideal_Gas_Heat_Capacity_Const_E": "0",
        "Vapor_Pressure_Constant_A": "52.23", "Vapor_Pressure_Constant_B": "-3192.0",
        "Vapor_Pressure_Constant_C": "-5.004", "Vapor_Pressure_Constant_D": "8.4e-6",
        "Vapor_Pressure_Constant_E": "2",
        "HVap_A": "0", "HVap_B": "0", "HVap_C": "0", "HVap_D": "0", "HVap_E": "0",
        "Liquid_Density_Const_A": "0", "Liquid_Density_Const_B": "0",
        "Liquid_Density_Const_C": "0", "Liquid_Density_Const_D": "0", "Liquid_Density_Const_E": "0",
    },
}

PACKAGE_ID = "PP-test"


def _sub(parent, tag, text=None, **attrib):
    e = ET.SubElement(parent, tag, {k: str(v) for k, v in attrib.items()})
    if text is not None:
        e.text = str(text)
    return e


def _phase(parent, pid, props, x):
    ph = _sub(parent, "Phase")
    _sub(ph, "ID", pid)
    pr = _sub(ph, "Properties")
    for k, v in props.items():
        _sub(pr, k, repr(float(v)))
    comps = _sub(ph, "Compounds")
    for n, v in x.items():
        c = _sub(comps, "Compound")
        _sub(c, "Name", n)
        _sub(c, "MoleFraction", repr(float(v)))


def stream(sid, tag, T, P, F, z, vf, h=0.0, y=None, x=None, spec="Temperature_and_Pressure", pkg=PACKAGE_ID):
    """A material stream record (T in K, P in Pa, F in mol/s, h in kJ/kg)."""
    return dict(id=sid, tag=tag, T=T, P=P, F=F, z=z, vf=vf, h=h, y=y or z, x=x or z, spec=spec, pkg=pkg)


def unit(uid, tag, cls, inlets, outlets, pkg=PACKAGE_ID, **params):
    """A unit operation; ``cls`` is the DWSIM class name, e.g. 'Heater'."""
    return dict(id=uid, tag=tag, cls=cls, inlets=inlets, outlets=outlets, pkg=pkg, params=params)


def build_xml(streams, units, compounds=("Methane", "Propane"), kij=None, package="PengRobinson",
              nrtl=None, uniquac=None, wilson=None, extra_packages=None, reactions=None, reaction_sets=None):
    root = ET.Element("DWSIM_Simulation_Data")
    gi = _sub(root, "GeneralInfo")
    _sub(gi, "BuildVersion", "8.8.3.0")
    sim = _sub(root, "SimulationObjects")
    gfx = _sub(root, "GraphicObjects")
    pps = _sub(root, "PropertyPackages")

    def _add_pkg(pid, pkg_kind, tag, kij_d=None, nrtl_d=None, uniq_d=None, wils_d=None):
        pp = _sub(pps, "PropertyPackage")
        _sub(pp, "ID", pid)
        _sub(pp, "Type", f"DWSIM.Thermodynamics.PropertyPackages.{pkg_kind}PropertyPackage")
        _sub(pp, "Tag", tag)
        if kij_d:
            ips = _sub(pp, "InteractionParameters")
            for (a, b), v in kij_d.items():
                _sub(ips, "InteractionParameter", Compound1=a, Compound2=b, Value=v)
        if nrtl_d:
            ips = _sub(pp, "InteractionParameters_NRTL")
            for (a, b), rec in nrtl_d.items():
                _sub(ips, "InteractionParameter", Compound1=a, Compound2=b, **rec)
        if uniq_d:
            ips = _sub(pp, "InteractionParameters_UNIQUAC")
            for (a, b), rec in uniq_d.items():
                _sub(ips, "InteractionParameter", Compound1=a, Compound2=b, **rec)
        if wils_d:
            ips = _sub(pp, "InteractionParameters_Wilson")
            for (a, b), rec in wils_d.items():
                _sub(ips, "InteractionParameter",
                     CAS1=COMPOUNDS[a]["CAS_Number"], CAS2=COMPOUNDS[b]["CAS_Number"], **rec)

    _add_pkg(PACKAGE_ID, package, package, kij_d=kij, nrtl_d=nrtl, uniq_d=uniquac, wils_d=wilson)
    for ep in (extra_packages or []):
        _add_pkg(ep["id"], ep["kind"], ep.get("tag", ep["kind"]),
                 kij_d=ep.get("kij"), nrtl_d=ep.get("nrtl"), uniq_d=ep.get("uniquac"), wils_d=ep.get("wilson"))

    cs = _sub(root, "Compounds")
    for n in compounds:
        c = _sub(cs, "Compound")
        _sub(c, "Name", n)
        for k, v in COMPOUNDS[n].items():
            _sub(c, k, v)

    if reactions:
        rxns_el = _sub(root, "Reactions")
        for rx in reactions:
            r = _sub(rxns_el, "Reaction")
            _sub(r, "ID", rx["id"])
            _sub(r, "Name", rx["name"])
            _sub(r, "ReactionType", rx.get("type", "Conversion"))
            _sub(r, "BaseReactant", rx["base"])
            _sub(r, "ReactionPhase", rx.get("phase", "Vapor"))
            _sub(r, "Expression", rx.get("expression", "50"))
            # as DWSIM saves it: kJ/kmol per mole of base reactant; DWSIM files carry 0
            # in ReactionHeatCO unless the CAPE-OPEN interface copied the value
            _sub(r, "ReactionHeat", rx.get("dh_rxn", 0.0))
            _sub(r, "ReactionHeatCO", rx.get("dh_rxn_co", 0.0))
            rc = _sub(r, "Compounds")
            for cname, nu in rx["stoich"].items():
                _sub(rc, "Compound", Name=cname, StoichCoeff=nu,
                     IsBaseReactant=("True" if cname == rx["base"] else "False"))
    if reaction_sets:
        rsets_el = _sub(root, "ReactionSets")
        for rs in reaction_sets:
            s_el = _sub(rsets_el, "ReactionSet")
            _sub(s_el, "ID", rs["id"])
            _sub(s_el, "Name", rs.get("name", rs["id"]))
            rl = _sub(s_el, "Reactions")
            for idx, rid in enumerate(rs["reactions"]):
                _sub(rl, "Reaction", Key=rid, ReactionID=rid, Rank=idx, IsActive="True")

    mw = {n: float(COMPOUNDS[n]["Molar_Weight"]) for n in compounds}
    for s in streams:
        o = _sub(sim, "SimulationObject")
        _sub(o, "Type", "DWSIM.Thermodynamics.Streams.MaterialStream")
        _sub(o, "Name", s["id"])
        _sub(o, "SpecType", s["spec"])
        _sub(o, "PropertyPackage", s.get("pkg", PACKAGE_ID))
        _sub(o, "Calculated", "true")
        phs = _sub(o, "Phases")
        mmw = sum(mw[n] * v for n, v in s["z"].items())
        _phase(phs, "0", {"temperature": s["T"], "pressure": s["P"], "molarflow": s["F"],
                          "massflow": s["F"] * mmw / 1000.0, "enthalpy": s["h"]}, s["z"])
        _phase(phs, "1", {"molarfraction": 1.0 - s["vf"]}, s["x"])
        _phase(phs, "2", {"molarfraction": s["vf"]}, s["y"])
    for u in units:
        o = _sub(sim, "SimulationObject")
        _sub(o, "Type", f"DWSIM.UnitOperations.UnitOperations.{u['cls']}")
        _sub(o, "Name", u["id"])
        _sub(o, "PropertyPackage", u.get("pkg", PACKAGE_ID))
        _sub(o, "Calculated", "true")
        for k, v in u["params"].items():
            if isinstance(v, dict):
                _sub(o, k, **v)
            elif isinstance(v, (list, tuple)):
                e = _sub(o, k)
                for item in v:
                    if isinstance(item, dict):
                        _sub(e, "Item", **item)
                    else:
                        _sub(e, "double", item)
            elif v is not None:
                _sub(o, k, v)

    feeds_to = {}
    made_by = {}
    for u in units:
        for i, sid in enumerate(u["inlets"]):
            feeds_to[sid] = (u["id"], i)
        for i, sid in enumerate(u["outlets"]):
            made_by[sid] = (u["id"], i)
    for s in streams:
        g = _sub(gfx, "GraphicObject")
        _sub(g, "Name", s["id"])
        _sub(g, "Tag", s["tag"])
        _sub(g, "ObjectType", "MaterialStream")
        ic, oc = _sub(g, "InputConnectors"), _sub(g, "OutputConnectors")
        if s["id"] in made_by:
            _sub(ic, "Connector", IsAttached="True", AttachedFromObjID=made_by[s["id"]][0])
        if s["id"] in feeds_to:
            _sub(oc, "Connector", IsAttached="True", AttachedToObjID=feeds_to[s["id"]][0])
    for u in units:
        g = _sub(gfx, "GraphicObject")
        _sub(g, "Name", u["id"])
        _sub(g, "Tag", u["tag"])
        _sub(g, "ObjectType", u["cls"])
        ic, oc = _sub(g, "InputConnectors"), _sub(g, "OutputConnectors")
        for sid in u["inlets"]:
            if sid is None:
                _sub(ic, "Connector", IsAttached="False")
            else:
                _sub(ic, "Connector", IsAttached="True", AttachedFromObjID=sid)
        for sid in u["outlets"]:
            if sid is None:
                _sub(oc, "Connector", IsAttached="False")
            else:
                _sub(oc, "Connector", IsAttached="True", AttachedToObjID=sid)
    return ET.ElementTree(root)


def write(path, streams, units, zipped=None, **kw):
    """Write a .dwxml (plain) or .dwxmz (zipped) file and return its path."""
    tree = build_xml(streams, units, **kw)
    path = str(path)
    if zipped or (zipped is None and path.endswith(".dwxmz")):
        import io
        buf = io.BytesIO()
        tree.write(buf, encoding="utf-8", xml_declaration=True)
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("flowsheet.xml", buf.getvalue())
    else:
        tree.write(path, encoding="utf-8", xml_declaration=True)
    return path


# ---------------------------------------------------------------------------
# a cooler followed by a flash drum (methane/propane, Peng-Robinson)
# ---------------------------------------------------------------------------
Z = {"Methane": 0.6, "Propane": 0.4}


def cooler_flash(path, outlet_T=230.0, guesses=None):
    """FEED -> COOLER (outlet temperature spec, 50 kPa drop) -> S2 -> FLASH -> VAP / LIQ.

    ``guesses`` overrides the stored "DWSIM" results of the calculated streams.
    """
    g = {
        # converged values of the converted model at outlet_T = 230 K
        "S2": dict(T=outlet_T, P=1.95e6, F=10.0, vf=0.544359),
        "VAP": dict(T=outlet_T, P=1.95e6, F=5.44359, vf=1.0,
                    z={"Methane": 0.934189, "Propane": 0.065811}),
        "LIQ": dict(T=outlet_T, P=1.95e6, F=4.55641, vf=0.0,
                    z={"Methane": 0.200741, "Propane": 0.799259}),
    }
    for k, v in (guesses or {}).items():
        g[k].update(v)
    streams = [
        stream("MAT-feed", "FEED", 300.0, 2.0e6, 10.0, Z, 1.0),
        stream("MAT-s2", "S2", g["S2"]["T"], g["S2"]["P"], g["S2"]["F"], Z, g["S2"]["vf"]),
        stream("MAT-vap", "VAP", g["VAP"]["T"], g["VAP"]["P"], g["VAP"]["F"], g["VAP"]["z"], 1.0),
        stream("MAT-liq", "LIQ", g["LIQ"]["T"], g["LIQ"]["P"], g["LIQ"]["F"], g["LIQ"]["z"], 0.0),
    ]
    units = [
        unit("COOL-1", "COOLER", "Cooler", ["MAT-feed"], ["MAT-s2"],
             CalcMode="OutletTemperature", OutletTemperature=outlet_T, DeltaP=50000, Eficiencia=100),
        unit("FLASH-1", "FLASH", "Vessel", ["MAT-s2"], ["MAT-vap", "MAT-liq"]),
    ]
    return write(path, streams, units, kij={("Methane", "Propane"): 0.0119})


# ---------------------------------------------------------------------------
# a vapour-only network: valve, compressor, mixer, splitter, heat exchanger
# ---------------------------------------------------------------------------
def gas_network(path, heat_loss_kw=0.0):
    """Methane-rich gas, all streams above their dew point (vapour-only package).

    A -> VALVE -> B -> COMP -> C --\\
                                    MIX -> E -> SPLIT -> F (hot side of HX) -> H
    D (second feed) ---------------/              \\-> G
    COLD (feed, cold side of HX) -> HX -> COLD_OUT

    Stream values are rough guesses: the test checks balances and specs only.
    """
    zg = {"Methane": 0.95, "Propane": 0.05}
    streams = [
        stream("MAT-a", "A", 300.0, 3.0e6, 5.0, zg, 1.0),
        stream("MAT-b", "B", 290.0, 1.0e6, 5.0, zg, 1.0),
        stream("MAT-c", "C", 380.0, 2.5e6, 5.0, zg, 1.0),
        stream("MAT-d", "D", 350.0, 2.5e6, 3.0, zg, 1.0),
        stream("MAT-e", "E", 370.0, 2.5e6, 8.0, zg, 1.0),
        stream("MAT-f", "F", 370.0, 2.5e6, 4.8, zg, 1.0),
        stream("MAT-g", "G", 370.0, 2.5e6, 3.2, zg, 1.0),
        stream("MAT-h", "H", 330.0, 2.45e6, 4.8, zg, 1.0),
        stream("MAT-cold", "COLD", 280.0, 1.0e6, 6.0, zg, 1.0),
        stream("MAT-coldout", "COLD_OUT", 320.0, 0.98e6, 6.0, zg, 1.0),
    ]
    units = [
        unit("VALV-1", "VALVE", "Valve", ["MAT-a"], ["MAT-b"], CalcMode="OutletPressure",
             OutletPressure=1.0e6),
        unit("COMP-1", "COMP", "Compressor", ["MAT-b"], ["MAT-c"], CalcMode="OutletPressure",
             POut=2.5e6, AdiabaticEfficiency=75, ProcessPath="Adiabatic"),
        unit("MIX-1", "MIX", "Mixer", ["MAT-c", "MAT-d"], ["MAT-e"], PressureCalculation="Minimum"),
        unit("SPLT-1", "SPLIT", "Splitter", ["MAT-e"], ["MAT-f", "MAT-g"], OperationMode="SplitRatios",
             Ratios=[0.6, 0.4]),
        unit("HX-1", "HX", "HeatExchanger", ["MAT-f", "MAT-cold"], ["MAT-h", "MAT-coldout"],
             CalculationMode="CalcTempHotOut", ColdSideOutletTemperature=320.0, Area=10.0,
             HotSidePressureDrop=50000, ColdSidePressureDrop=20000, FlowDir="CounterCurrent",
             HeatLoss=heat_loss_kw),
    ]
    return write(path, streams, units, kij={("Methane", "Propane"): 0.0119})


# ---------------------------------------------------------------------------
# non-ideal Ethanol / Water flash (NRTL, UNIQUAC, or Wilson)
# ---------------------------------------------------------------------------
def ethanol_water_flash(path, package="NRTL", flash_T=355.5):
    z = {"Ethanol": 0.35, "Water": 0.65}
    streams = [
        stream("MAT-in", "FEED", 330.0, 101325.0, 10.0, z, 0.0),
        stream("MAT-heated", "HEATED", flash_T, 101325.0, 10.0, z, 0.35),
        stream("MAT-vap", "DISTILLATE", flash_T, 101325.0, 3.5, {"Ethanol": 0.56, "Water": 0.44}, 1.0),
        stream("MAT-liq", "BOTTOMS", flash_T, 101325.0, 6.5, {"Ethanol": 0.24, "Water": 0.76}, 0.0),
    ]
    units = [
        unit("HT-1", "PREHEAT", "Heater", ["MAT-in"], ["MAT-heated"],
             CalcMode="OutletTemperature", OutletTemperature=flash_T, DeltaP=0.0, Eficiencia=100),
        unit("FL-1", "FLASH", "Vessel", ["MAT-heated"], ["MAT-vap", "MAT-liq"]),
    ]
    kw = {"compounds": ("Ethanol", "Water"), "package": package}
    if package == "NRTL":
        kw["nrtl"] = {("Ethanol", "Water"): dict(A12=-109.63, A21=1332.31, B12=0.0, B21=0.0, C12=0.0, C21=0.0, alpha12=0.3031)}
    elif package == "UNIQUAC":
        kw["uniquac"] = {("Ethanol", "Water"): dict(A12=44.3, A21=297.6, B12=0.0, B21=0.0, C12=0.0, C21=0.0)}
    elif package == "Wilson":
        kw["wilson"] = {("Ethanol", "Water"): dict(A12=382.3, A21=955.5)}
    return write(path, streams, units, **kw)


# ---------------------------------------------------------------------------
# Propane dehydrogenation conversion reactor: C3H8 -> C3H6 + H2
# ---------------------------------------------------------------------------
def conversion_reactor_flowsheet(path, mode="Isothermic", conv_pct=60.0, dh_rxn=124300.0, nu=1.0):
    """``dh_rxn``: DWSIM ReactionHeat, kJ/kmol (= J/mol) per mole of Propane converted.
    ``nu`` scales all stoichiometric coefficients (the base reactant's becomes -nu)."""
    z_in = {"Propane": 0.90, "Propylene": 0.05, "Hydrogen": 0.05}
    # At 60% conversion of 9.0 mol/s Propane: 5.4 mol/s reacts -> C3H8=3.6, C3H6=5.9, H2=5.9 (F=15.4)
    z_out = {"Propane": 3.6 / 15.4, "Propylene": 5.9 / 15.4, "Hydrogen": 5.9 / 15.4}
    streams = [
        stream("MAT-feed", "FEED", 850.0, 2.0e5, 10.0, z_in, 1.0),
        stream("MAT-prod", "PRODUCT", 850.0, 1.9e5, 15.4, z_out, 1.0),
    ]
    units = [
        unit("RX-1", "PDH_REACTOR", "Reactor_Conversion", ["MAT-feed"], ["MAT-prod"],
             ReactionSetID="RS-1", ReactorOperationMode=mode, OutletTemperature=850.0,
             DeltaP=10000.0),
    ]
    reactions = [dict(
        id="R-PDH", name="PDH", type="Conversion", base="Propane", phase="Vapor",
        expression=str(conv_pct), dh_rxn=dh_rxn,
        stoich={"Propane": -nu, "Propylene": nu, "Hydrogen": nu},
    )]
    reaction_sets = [dict(id="RS-1", name="Default", reactions=["R-PDH"])]
    return write(
        path, streams, units,
        compounds=("Propane", "Propylene", "Hydrogen"),
        package="PengRobinson",
        reactions=reactions,
        reaction_sets=reaction_sets,
    )

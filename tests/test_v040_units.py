"""Regression tests for the v0.4.0 fixes of the unit handlers and unit parameters.

Efficiencies, vessel duties, conversion reactors, splitters, component separators,
pump power, exchanger direction, controllers, duplicate tags and empty outlets.
The file layouts follow what DWSIM writes; all numbers are synthetic.
"""
import math
import xml.etree.ElementTree as ET

import pyomo.environ as pyo
import pytest
from idaes.core.solvers import get_solver

import fixture
from dwsim2idaes import ConversionError, convert, convert_file, load_module, read_flowsheet, validate
from dwsim2idaes import runtime as rt
from dwsim2idaes.codegen import _UNIT_PROP_MAP
from dwsim2idaes.density import liquid_molar_volume
from dwsim2idaes.thermo import thermo_spec

need_ipopt = pytest.mark.skipif(
    not get_solver().available(exception_flag=False), reason="ipopt unavailable"
)

KIJ = {("Methane", "Propane"): 0.0119}
GAS = {"Methane": 0.95, "Propane": 0.05}
MW = {n: float(c["Molar_Weight"]) / 1000.0 for n, c in fixture.COMPOUNDS.items()}   # kg/mol


# ---------------------------------------------------------------------------
# file builders
# ---------------------------------------------------------------------------
def write(path, streams, units, *edits, **kw):
    """A synthetic flowsheet; ``edits`` change the XML root before it is written."""
    if "compounds" not in kw:
        kw.setdefault("kij", KIJ)
    tree = fixture.build_xml(streams, units, **kw)
    for edit in edits:
        edit(tree.getroot())
    tree.write(str(path), encoding="utf-8", xml_declaration=True)
    return str(path)


def sim_object(root, oid):
    return next(o for o in root.find("SimulationObjects") if o.findtext("Name") == oid)


def add_list(uid, tag, items):
    """<tag><Item attr=..>text</Item>...</tag> below a unit; items are (text, attributes)."""
    def edit(root):
        e = ET.SubElement(sim_object(root, uid), tag)
        for text, attrib in items:
            ET.SubElement(e, "Item", attrib).text = text
    return edit


def set_phase_property(sid, phase, name, value):
    def edit(root):
        for ph in sim_object(root, sid).findall("Phases/Phase"):
            if ph.findtext("ID") == phase:
                props = ph.find("Properties")
                e = props.find(name)
                (ET.SubElement(props, name) if e is None else e).text = str(value)
    return edit


def add_energy_stream(uid, power_kw, eid="EN-1", tag="E1"):
    """An energy stream connected to an inlet connector of unit ``uid``."""
    def edit(root):
        o = ET.SubElement(root.find("SimulationObjects"), "SimulationObject")
        for k, v in (("Type", "DWSIM.UnitOperations.Streams.EnergyStream"), ("Name", eid),
                     ("EnergyFlow", repr(power_kw))):
            ET.SubElement(o, k).text = v
        g = ET.SubElement(root.find("GraphicObjects"), "GraphicObject")
        for k, v in (("Name", eid), ("Tag", tag), ("ObjectType", "EnergyStream")):
            ET.SubElement(g, k).text = v
        unit = next(x for x in root.find("GraphicObjects") if x.findtext("Name") == uid)
        ET.SubElement(unit.find("InputConnectors"), "Connector", IsAttached="True", AttachedFromObjID=eid)
    return edit


def gas(sid, tag, T, P, F=5.0, z=GAS, vf=1.0, **kw):
    return fixture.stream(sid, tag, T, P, F, z, vf, **kw)


# ---------------------------------------------------------------------------
# DWB-02: efficiencies
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("cls", ["Compressor", "Expander"])
def test_legacy_efficiency_tag_is_read(tmp_path, cls):
    p_out = 2.5e6 if cls == "Compressor" else 4e5
    path = write(tmp_path / "c.dwxml", [gas("A", "IN", 300.0, 1e6), gas("B", "OUT", 370.0, p_out)],
                 [fixture.unit("K", "MACHINE", cls, ["A"], ["B"], CalcMode="OutletPressure", POut=p_out,
                               EficienciaAdiabatica=100)])
    fs = read_flowsheet(path)
    assert fs.unit_by_tag("MACHINE").params["AdiabaticEfficiency"] == "100"
    conv = convert(fs)
    assert "u.efficiency_isentropic.fix(1.0)" in conv.code
    assert not any("efficiency" in n for n in conv.notes)


def test_assumed_efficiency_is_reported(tmp_path):
    path = write(tmp_path / "c.dwxml", [gas("A", "IN", 300.0, 1e6), gas("B", "OUT", 370.0, 2.5e6)],
                 [fixture.unit("K", "COMP", "Compressor", ["A"], ["B"], CalcMode="OutletPressure", POut=2.5e6)])
    conv = convert_file(path)
    assert "u.efficiency_isentropic.fix(0.75)" in conv.code
    assert any("'COMP'" in n and "no usable efficiency" in n and "75 %" in n for n in conv.notes)


# ---------------------------------------------------------------------------
# DWB-05, DWB-06: heat duty and temperature of vessels
# ---------------------------------------------------------------------------
# converged flash results of the converted model: (T, P, feed) -> vapour and liquid (flow, x_methane)
_FLASH = {
    (240.0, 1.95e6, 10.0): ((5.85686, 0.901746), (4.14314, 0.173444)),
    (230.0, 1.2e6, 10.0): ((6.11299, 0.904429), (3.88701, 0.121233)),
    (253.3333, 1.2e6, 15.0): ((11.36617, 0.765805), (3.63383, 0.081383)),
}


def _vessel(path, *edits, inlets=1, out_T=240.0, out_P=1.95e6, **params):
    """A drum with a two-phase feed (230 K, 10 mol/s) and optionally a warm one (300 K, 5 mol/s)."""
    feeds = [fixture.stream("F0", "FEED0", 230.0, 1.95e6, 10.0, fixture.Z, 0.544359),
             fixture.stream("F1", "FEED1", 300.0, 1.95e6, 5.0, fixture.Z, 1.0)][:inlets]
    (fv, yv), (fl, xl) = _FLASH.get((out_T, out_P, 5.0 + 5.0 * inlets), _FLASH[240.0, 1.95e6, 10.0])
    streams = feeds + [
        fixture.stream("V", "VAP", out_T, out_P, fv, {"Methane": yv, "Propane": 1.0 - yv}, 1.0),
        fixture.stream("L", "LIQ", out_T, out_P, fl, {"Methane": xl, "Propane": 1.0 - xl}, 0.0),
    ]
    unit = fixture.unit("D", "DRUM", "Vessel", [f["id"] for f in feeds], ["V", "L"], **params)
    return write(path, streams, [unit], *edits)


@pytest.mark.solve
@need_ipopt
def test_vessel_receives_its_energy_stream(tmp_path):
    conv = convert_file(_vessel(tmp_path / "v.dwxml", add_energy_stream("D", 25.0), DeltaQ=25.0))
    assert "u.heat_duty.fix(25000.0)" in conv.code and "adiabatic flash" not in conv.code
    v = validate(conv, keep_model=True)
    assert v.optimal and v.degrees_of_freedom == 0
    drum = v.model.fs.u_DRUM
    h = drum.control_volume
    dh = pyo.value(sum(h.properties_out[0].enth_mol_phase[p] * h.properties_out[0].flow_mol_phase[p]
                       - h.properties_in[0].enth_mol_phase[p] * h.properties_in[0].flow_mol_phase[p]
                       for p in ("Vap", "Liq")))
    assert dh == pytest.approx(25000.0, rel=1e-6)
    # an adiabatic flash of this feed at its own pressure would stay at the feed temperature
    assert pyo.value(h.properties_out[0].temperature - h.properties_in[0].temperature) > 3.0
    (row,) = v.duties
    assert (row["unit"], row["dwsim_W"]) == ("DRUM", 25000.0)


def test_vessel_duty_without_energy_stream_object(tmp_path):
    # the saved DeltaQ is enough
    assert "u.heat_duty.fix(-3788.0)" in convert_file(_vessel(tmp_path / "v.dwxml", DeltaQ=-3.788)).code
    conv = convert_file(_vessel(tmp_path / "w.dwxml", DeltaQ=0.0))
    assert "u.heat_duty.fix(0.0)  # adiabatic flash" in conv.code
    assert conv.units[0].duty is None


def test_vessel_with_specified_temperature_reports_its_duty(tmp_path):
    conv = convert_file(_vessel(tmp_path / "v.dwxml", add_energy_stream("D", 12.5), OverrideT="true",
                                OverrideP="false", FlashTemperature=240.0, DeltaQ=12.5))
    assert "properties_out[0].temperature.fix(240.0)" in conv.code and "heat_duty.fix" not in conv.code
    assert conv.units[0].duty == {"unit": "u_DRUM", "var": "heat_duty", "dwsim": 12500.0}


@pytest.mark.solve
@need_ipopt
@pytest.mark.parametrize("inlets", [1, 2])
def test_pressure_override_flashes_at_the_inlet_temperature(tmp_path, inlets):
    path = _vessel(tmp_path / "v.dwxml", inlets=inlets, OverrideP="true", OverrideT="false",
                   FlashPressure=1.2e6, FlashTemperature=298.15, out_T=230.0 if inlets == 1 else 253.3333,
                   out_P=1.2e6, DeltaQ=20.0)
    conv = convert_file(path)
    assert "adiabatic flash" not in conv.code
    v = validate(conv, keep_model=True)
    assert v.optimal and v.degrees_of_freedom == 0
    out = v.model.fs.u_DRUM.control_volume.properties_out[0]
    # same composition in both feeds (10 mol/s at the first, 5 mol/s at the second temperature)
    port = v.model.fs.u_DRUM.inlet if inlets == 1 else v.model.fs.u_DRUM_mix.inlet_1
    t1 = pyo.value(port.temperature[0])
    want = t1 if inlets == 1 else (10.0 * t1 + 5.0 * 300.0) / 15.0
    assert pyo.value(out.temperature) == pytest.approx(want, abs=1e-5)
    assert pyo.value(out.pressure) == pytest.approx(1.2e6)
    assert pyo.value(v.model.fs.u_DRUM.heat_duty[0]) > 1000.0        # the pressure drop evaporates liquid


@pytest.mark.solve
@need_ipopt
def test_mixture_in_front_of_a_vessel_does_not_settle_on_one_phase(tmp_path):
    # 230 K two-phase + 300 K vapour: without a guess for the unsaved mixture the drum's
    # inlet became a single phase and this adiabatic flash "warmed" the feed by 23 K
    path = _vessel(tmp_path / "v.dwxml", inlets=2, out_T=253.3333, out_P=1.2e6, DeltaQ=0.0)
    v = validate(convert_file(path), keep_model=True)
    assert v.optimal
    drum = v.model.fs.u_DRUM.control_volume
    assert pyo.value(v.model.fs.u_DRUM_mix.mixed_state[0].phase_frac["Vap"]) == pytest.approx(0.6822, abs=1e-3)
    assert pyo.value(drum.properties_in[0].phase_frac["Vap"]) == pytest.approx(0.6822, abs=1e-3)
    assert pyo.value(drum.properties_out[0].temperature - drum.properties_in[0].temperature) == pytest.approx(0, abs=1e-3)


def test_vessel_calculation_modes(tmp_path):
    def specs(mode, inlets=1, **kw):
        path = _vessel(tmp_path / f"{mode}{inlets}.dwxml", add_energy_stream("D", 7.0), inlets=inlets,
                       CalculationMode=mode, DeltaQ=7.0, **kw)
        return convert_file(path).units[0].specs

    assert any(s.startswith("u.heat_duty.fix(7000.0)") for s in specs("HeatingCoolingIsobaric"))
    assert "u.deltaP.fix(0.0)" in specs("HeatingCoolingIsobaric")
    # DWSIM's Adiabatic mode does not use the energy stream
    assert any(s.startswith("u.heat_duty.fix(0.0)") for s in specs("Adiabatic"))
    iso = specs("HeatingCoolingIsothermic")
    assert any(s.startswith("rt.fix_temperature_change(u, 0.0)") for s in iso)
    assert any(s.startswith("u.heat_duty.fix(7000.0)") for s in iso) and "u.deltaP.fix(0.0)" not in iso
    assert any("fix_flash_at_inlet_temperature(u, m.fs.u_DRUM_mix)" in s for s in specs("Legacy", inlets=2))
    # the overrides win over the mode
    assert any("properties_out[0].temperature.fix(240.0)" in s for s in
               specs("Adiabatic", OverrideT="true", FlashTemperature=240.0))


# ---------------------------------------------------------------------------
# DWB-07, DWB-08, DWB-09: conversion reactors
# ---------------------------------------------------------------------------
def _reactor(path, reactions, ranks=None, reached=None, F_out=15.4, mode="Isothermic", DeltaQ=None, h_out=0.0,
             edits=(), outlets=("MAT-prod",), extra=()):
    """Propane reactor. ``reactions``: (id, expression, stoichiometry)."""
    z_in = {"Propane": 0.90, "Propylene": 0.05, "Hydrogen": 0.05}
    streams = [fixture.stream("MAT-feed", "FEED", 850.0, 2e5, 10.0, z_in, 1.0),
               fixture.stream("MAT-prod", "PRODUCT", 850.0, 2e5, F_out, z_in, 1.0, h=h_out), *extra]
    units = [fixture.unit("RX", "RX", "Reactor_Conversion", ["MAT-feed"], list(outlets), ReactionSetID="RS",
                          ReactorOperationMode=mode, OutletTemperature=850.0, DeltaQ=DeltaQ)]
    rx = [dict(id=i, name=i, type="Conversion", base="Propane", phase="Vapor", expression=e, dh_rxn=124300.0,
               stoich=st) for i, e, st in reactions]

    def set_ranks(root):
        for item in root.findall("ReactionSets/ReactionSet/Reactions/Reaction"):
            item.set("Rank", str((ranks or {}).get(item.get("ReactionID"), 0)))

    edits = [set_ranks, *edits]
    if reached:
        edits.append(add_list("RX", "ReactionConversions", [(repr(v), {"ID": k}) for k, v in reached.items()]))
    return write(path, streams, units, *edits, compounds=("Propane", "Propylene", "Hydrogen"),
                 reactions=rx, reaction_sets=[dict(id="RS", name="Set", reactions=[r[0] for r in reactions])])


PDH = {"Propane": -1.0, "Propylene": 1.0, "Hydrogen": 1.0}
PDH2 = {"Propane": -2.0, "Propylene": 2.0, "Hydrogen": 2.0}
BACK = {"Propane": 1.0, "Propylene": -1.0, "Hydrogen": -1.0}


@pytest.mark.parametrize("expr, frac", [("0.6", 0.006), ("1", 0.01), ("60", 0.6), ("100", 1.0)])
def test_conversion_expression_is_always_percent(tmp_path, expr, frac):
    conv = convert_file(_reactor(tmp_path / "r.dwxml", [("R1", expr, PDH)]))
    assert f"rt.fix_conversion(u, 'R1', 'Propane', {frac!r}, stoich_base=-1.0)" in conv.code


def test_conversion_outside_0_to_100_percent_is_refused(tmp_path):
    with pytest.raises(ConversionError, match="outside 0 to 100"):
        convert_file(_reactor(tmp_path / "r.dwxml", [("R1", "120", PDH)]))


def test_reached_conversion_replaces_an_unreachable_one(tmp_path):
    conv = convert_file(_reactor(tmp_path / "r.dwxml", [("R1", "96.4", PDH)], reached={"R1": 0.0065}))
    assert "rt.fix_conversion(u, 'R1', 'Propane', 0.0065, stoich_base=-1.0)" in conv.code
    assert any("'R1'" in n and "96.4 %" in n and "reached 0.65 %" in n for n in conv.notes)
    # rounding noise of DWSIM's search is not a lowered conversion
    conv = convert_file(_reactor(tmp_path / "s.dwxml", [("R1", "3", PDH)], reached={"R1": 0.0299999999999999}))
    assert "'Propane', 0.03, stoich" in conv.code and not any("reached" in n for n in conv.notes)


def test_temperature_dependent_conversion_uses_the_reached_value(tmp_path):
    rx = [("R1", "0.05 * T + 1", PDH)]
    with pytest.raises(ConversionError, match="non-constant conversion"):
        convert_file(_reactor(tmp_path / "r.dwxml", rx))
    conv = convert_file(_reactor(tmp_path / "s.dwxml", rx, reached={"R1": 0.435}))
    assert "'Propane', 0.435, stoich" in conv.code
    assert any("0.05 * T + 1" in n and "does not follow the temperature" in n for n in conv.notes)


@pytest.mark.solve
@need_ipopt
def test_ranked_reactions_run_one_after_another(tmp_path):
    # rank 1 takes 60 %, rank 2 takes 50 % of the propane that is left (2 per extent),
    # rank 3 converts everything that is left then
    path = _reactor(tmp_path / "r.dwxml", [("R1", "60", PDH), ("R2", "50", PDH2), ("R3", "100", PDH)],
                    ranks={"R1": 1, "R2": 2, "R3": 3}, F_out=19.0)
    v = validate(convert_file(path), keep_model=True)
    assert v.optimal and v.degrees_of_freedom == 0
    u = v.model.fs.u_RX
    ext = {k: pyo.value(u.rate_reaction_extent[0, k]) for k in ("R1", "R2", "R3")}
    assert ext == pytest.approx({"R1": 5.4, "R2": 0.9, "R3": 1.8}, rel=1e-6)
    assert pyo.value(u.outlet.flow_mol[0]) == pytest.approx(19.0, rel=1e-6)


@pytest.mark.solve
@need_ipopt
def test_equal_ranks_share_the_inlet_and_later_ranks_see_what_is_made(tmp_path):
    path = _reactor(tmp_path / "p.dwxml", [("R1", "60", PDH), ("R2", "20", PDH)], F_out=17.2)
    assert "earlier" not in convert_file(path).code
    # the base reactant that a lower rank makes counts as well
    back = _reactor(tmp_path / "b.dwxml", [("R1", "50", BACK), ("R2", "60", PDH)], ranks={"R1": 0, "R2": 1},
                    edits=[lambda root: root.find("Reactions/Reaction/BaseReactant").__setattr__("text", "Propylene")])
    v = validate(convert_file(back), keep_model=True)
    assert v.optimal
    ext = v.model.fs.u_RX.rate_reaction_extent
    assert pyo.value(ext[0, "R1"]) == pytest.approx(0.25, rel=1e-6)
    assert pyo.value(ext[0, "R2"]) == pytest.approx(0.6 * 9.25, rel=1e-6)


def test_saved_duty_of_a_ranked_reactor_is_checked_against_its_streams(tmp_path):
    rx = [("R1", "60", PDH), ("R2", "50", PDH)]
    # H_out - H_in = 100 kW; heats of reaction 124.3 kJ/mol * (5.4 + 1.8) mol/s
    out_mass = 17.2 * (0.9 * MW["Propane"] + 0.05 * MW["Propylene"] + 0.05 * MW["Hydrogen"])
    want = 100.0 + 124.3 * 7.2
    kw = dict(F_out=17.2, h_out=100.0 / out_mass)
    conv = convert_file(_reactor(tmp_path / "r.dwxml", rx, ranks={"R1": 1, "R2": 2}, DeltaQ=-8139.0, **kw))
    assert conv.units[0].duty["dwsim"] == pytest.approx(want * 1000.0, rel=1e-6)
    assert any("saved duty of -8139 kW" in n for n in conv.notes)
    # a consistent value stays, and so does the value of a reactor with a single rank
    conv = convert_file(_reactor(tmp_path / "s.dwxml", rx, ranks={"R1": 1, "R2": 2}, DeltaQ=want, **kw))
    assert conv.units[0].duty["dwsim"] == pytest.approx(want * 1000.0) and not any("saved duty" in n for n in conv.notes)
    conv = convert_file(_reactor(tmp_path / "t.dwxml", rx, DeltaQ=-8139.0, **kw))
    assert conv.units[0].duty["dwsim"] == -8139e3


def test_adiabatic_reactor_keeps_its_energy_stream(tmp_path):
    conv = convert_file(_reactor(tmp_path / "r.dwxml", [("R1", "10", PDH)], mode="Adiabatic",
                                 edits=[add_energy_stream("RX", 40.0)]))
    assert "u.heat_duty.fix(40000.0)" in conv.code and any("40 kW" in n for n in conv.notes)
    conv = convert_file(_reactor(tmp_path / "s.dwxml", [("R1", "10", PDH)], mode="Adiabatic",
                                 edits=[add_energy_stream("RX", 0.0)]))
    assert "u.heat_duty.fix(0.0)" in conv.code
    # DWSIM's loop over the rank groups adds the energy in every pass
    conv = convert_file(_reactor(tmp_path / "t.dwxml", [("R1", "10", PDH), ("R2", "10", PDH)], mode="Adiabatic",
                                 ranks={"R1": 0, "R2": 1}, edits=[add_energy_stream("RX", 40.0)]))
    assert "u.heat_duty.fix(40000.0)" in conv.code and any("each of the 2 rank groups" in n for n in conv.notes)


@pytest.mark.parametrize("phase, share", [("Vapor", 0.28), ("Liquid", 0.72), ("Mixture", 1.0)])
def test_conversion_refers_to_the_base_reactant_in_the_reaction_phase(tmp_path, phase, share):
    # 40 % vapour with 35 % propane in a feed with 50 %: 0.4 * 0.35 / 0.5 = 28 % of the propane is vapour
    z = {"Propane": 0.5, "Propylene": 0.3, "Hydrogen": 0.2}
    y = {"Propane": 0.35, "Propylene": 0.25, "Hydrogen": 0.4}
    x = {k: (z[k] - 0.4 * y[k]) / 0.6 for k in z}
    streams = [fixture.stream("F", "FEED", 280.0, 1e6, 10.0, z, 0.4, y=y, x=x),
               fixture.stream("P", "PRODUCT", 850.0, 1e6, 12.0, z, 1.0)]
    unit = fixture.unit("RX", "RX", "Reactor_Conversion", ["F"], ["P"], ReactionSetID="RS",
                        ReactorOperationMode="OutletTemperature", OutletTemperature=850.0)
    rx = [dict(id=i, name=i, type="Conversion", base="Propane", phase=phase, expression="60", dh_rxn=124300.0,
               stoich=PDH) for i in ("R1", "R2")]

    def second_rank(root):
        root.findall("ReactionSets/ReactionSet/Reactions/Reaction")[1].set("Rank", "1")

    path = write(tmp_path / "r.dwxml", streams, [unit], second_rank, compounds=tuple(z), reactions=rx,
                 reaction_sets=[dict(id="RS", name="Set", reactions=["R1", "R2"])])
    conv = convert_file(path)
    assert f"rt.fix_conversion(u, 'R1', 'Propane', {round(0.6 * share, 12)!r}, stoich_base=-1.0)" in conv.code
    # the state between the rank groups is not saved
    assert "rt.fix_conversion(u, 'R2', 'Propane', 0.6, stoich_base=-1.0, earlier={'R1': -1.0})" in conv.code
    assert any("'R1' runs only in" in n and f"holds {100 * share:.4g} %" in n for n in conv.notes) == (share < 1.0)
    assert any("'R2' runs only in" in n and "is not saved" in n for n in conv.notes) == (share < 1.0)


# ---------------------------------------------------------------------------
# DWF-B1: an empty reactor outlet saved with an infinite molar flow
# ---------------------------------------------------------------------------
@pytest.mark.solve
@need_ipopt
@pytest.mark.parametrize("sign", ["", "-"])
def test_empty_reactor_outlet_with_infinite_flow(tmp_path, sign):
    zero = {"Propane": 0.0, "Propylene": 0.0, "Hydrogen": 0.0}

    def infinite(root):
        for name, value in (("molarflow", sign + "Infinity"), ("massflow", sign + "1.3E-15")):
            set_phase_property("MAT-liq", "0", name, value)(root)

    liquid = fixture.stream("MAT-liq", "NOTHING", 850.0, 2e5, 0.0, zero, 0.0)
    path = _reactor(tmp_path / "r.dwxml", [("R1", "60", PDH)], outlets=("MAT-prod", "MAT-liq"), extra=(liquid,),
                    edits=[infinite])
    fs = read_flowsheet(path)
    s = fs.stream_by_tag("NOTHING")
    assert (s.flow_mol, s.flow_mass, s.temperature) == (0.0, 0.0, 850.0)
    assert s.z == pytest.approx({"Propane": 0.90, "Propylene": 0.05, "Hydrogen": 0.05})
    conv = convert(fs)
    assert any("'NOTHING'" in n and "treated as empty" in n for n in conv.notes)
    v = validate(conv, keep_model=True)
    assert v.optimal and pyo.value(v.model.fs.u_RX.outlet.flow_mol[0]) == pytest.approx(15.4, rel=1e-6)


def test_infinite_flow_with_mass_is_still_refused(tmp_path):
    path = write(tmp_path / "v.dwxml", [gas("A", "IN", 300.0, 2e6), gas("B", "OUT", 295.0, 1e6)],
                 [fixture.unit("X", "V", "Valve", ["A"], ["B"], CalcMode="OutletPressure", OutletPressure=1e6)],
                 set_phase_property("B", "0", "molarflow", "Infinity"))
    with pytest.raises(ConversionError, match="no calculated state"):
        convert_file(path)


# ---------------------------------------------------------------------------
# DWB-22, DWF-B4: a connected but empty second-liquid outlet
# ---------------------------------------------------------------------------
@pytest.mark.solve
@need_ipopt
def test_empty_second_liquid_outlet_feeds_another_unit(tmp_path):
    z_liq = {"Methane": 0.200741, "Propane": 0.799259}
    streams = [
        fixture.stream("F", "FEED", 230.0, 1.95e6, 10.0, fixture.Z, 0.544359),
        fixture.stream("V", "VAP", 230.0, 1.95e6, 5.44359, {"Methane": 0.934189, "Propane": 0.065811}, 1.0),
        fixture.stream("L", "LIQ", 230.0, 1.95e6, 4.55641, z_liq, 0.0),
        fixture.stream("W", "NOTHING", 230.0, 1.95e6, 0.0, z_liq, 0.0),
        fixture.stream("M", "MIXED", 230.0, 1.95e6, 4.55641, z_liq, 0.0),
    ]
    units = [fixture.unit("D", "DRUM", "Vessel", ["F"], ["V", "L", "W"], DeltaQ=0.0),
             fixture.unit("X", "MIX", "Mixer", ["L", "W"], ["M"], PressureCalculation="Minimum")]
    conv = convert_file(write(tmp_path / "v.dwxml", streams, units))
    assert [u.tag for u in conv.units] == ["DRUM", "MIX"] and not conv.cut_units
    assert any("'NOTHING'" in n and "without flow" in n for n in conv.notes)
    v = validate(conv, keep_model=True)
    assert v.optimal and v.degrees_of_freedom == 0
    assert pyo.value(v.model.fs.u_MIX.outlet.flow_mol[0]) == pytest.approx(4.5564, abs=1e-3)


@pytest.mark.solve
@need_ipopt
def test_empty_feed_of_a_two_phase_mixer(tmp_path):
    # with a flow of exactly 0 IPOPT stopped with "too few degrees of freedom"
    streams = [fixture.stream("A", "IN", 230.0, 1.95e6, 10.0, fixture.Z, 0.544359),
               fixture.stream("E", "EMPTY", 230.0, 1.95e6, 0.0, fixture.Z, 0.0),
               fixture.stream("M", "OUT", 230.0, 1.95e6, 10.0, fixture.Z, 0.544359)]
    unit = fixture.unit("X", "MIX", "Mixer", ["A", "E"], ["M"], PressureCalculation="Minimum")
    conv = convert_file(write(tmp_path / "m.dwxml", streams, [unit]))
    assert any("feed 'EMPTY' is empty" in n for n in conv.notes)
    v = validate(conv, keep_model=True)
    assert v.optimal and v.degrees_of_freedom == 0
    assert pyo.value(v.model.fs.u_MIX.inlet_2.flow_mol[0]) == rt.EMPTY_FEED_FLOW
    assert v.summary["max_abs_dT_K"] < 0.01 and v.summary["max_abs_dvf"] < 1e-3


def test_unmapped_outlet_with_flow_cuts_only_that_unit(tmp_path):
    # a conversion reactor without a second phase in the results, but flow on connector 2
    z = {"Propane": 0.90, "Propylene": 0.05, "Hydrogen": 0.05}
    path = _reactor(tmp_path / "r.dwxml", [("R1", "60", PDH)], outlets=("MAT-prod", None, "MAT-x"),
                    extra=(fixture.stream("MAT-x", "STRAY", 850.0, 2e5, 1.0, z, 1.0),
                           fixture.stream("MAT-y", "AFTER", 850.0, 1e5, 1.0, z, 1.0)),
                    edits=[])
    fs = read_flowsheet(path)
    valve = fixture.unit("VL", "VALVE", "Valve", ["MAT-x"], ["MAT-y"], CalcMode="OutletPressure", OutletPressure=1e5)
    from dwsim2idaes.ir import Unit
    fs.units["VL"] = Unit(id="VL", tag="VALVE", key="u_VALVE", kind="Valve",
                          params={k: str(v) for k, v in valve["params"].items()},
                          inlets={0: "MAT-x"}, outlets={0: "MAT-y"}, package_id=fixture.PACKAGE_ID)
    with pytest.raises(ConversionError, match="outlet connector 2 is not mapped"):
        convert(fs)
    conv = convert(fs, cut_unsupported=True)
    assert conv.cut_units == ["RX"] and [u.tag for u in conv.units] == ["VALVE"]
    # nothing of the reactor is left in the script
    assert "REACTIONS" not in conv.code and "StoichiometricReactor" not in conv.code


# ---------------------------------------------------------------------------
# DWB-12: splitter ratios
# ---------------------------------------------------------------------------
def _splitter(path, flows, ratios, as_list=True, **params):
    streams = [gas("IN", "IN", 300.0, 2e6, 10.0)]
    streams += [gas(f"O{i}", f"OUT{i}", 300.0, 2e6, f) for i, f in enumerate(flows)]
    edits = [add_list("S", "SplitRatios", [(repr(r), {}) for r in ratios])] if as_list else []
    unit = fixture.unit("S", "SPLIT", "Splitter", ["IN"], [f"O{i}" for i in range(len(flows))],
                        OperationMode="SplitRatios", Ratios=",".join(f"{r:g}" for r in ratios), **params)
    return write(path, streams, [unit], *edits)


@pytest.mark.parametrize("as_list", [True, False])
def test_split_ratios_are_the_specification(tmp_path, as_list):
    conv = convert_file(_splitter(tmp_path / "s.dwxml", [4.4, 5.6], [0.44, 0.56, 0.0], as_list))
    assert "u.split_fraction[0, 'outlet_1'].fix(0.44)\n" in conv.code
    assert "from the DWSIM result" not in conv.code and not any("splitter" in n for n in conv.notes)


def test_split_ratio_that_disagrees_with_the_saved_streams_is_reported(tmp_path):
    conv = convert_file(_splitter(tmp_path / "s.dwxml", [4.6, 5.4], [0.44, 0.56, 0.0]))
    assert "u.split_fraction[0, 'outlet_1'].fix(0.44)\n" in conv.code
    assert any("0.44" in n and "0.46" in n and "'SPLIT'" in n for n in conv.notes)


def test_three_way_split_and_missing_ratio(tmp_path):
    conv = convert_file(_splitter(tmp_path / "s.dwxml", [2.0, 3.0, 5.0], [0.2, 0.3, 0.9]))
    # the last outlet is the rest, its stored ratio is not used
    assert "'outlet_2'].fix(0.3)" in conv.code and "split_fraction[0, 'outlet_3']" not in conv.code
    conv = convert_file(_splitter(tmp_path / "t.dwxml", [2.0, 8.0], []))
    assert "fix(0.2)  # from the DWSIM result" in conv.code
    assert any("no usable specification" in n and "'SPLIT'" in n for n in conv.notes)


# ---------------------------------------------------------------------------
# DWB-11: units of component separator specifications
# ---------------------------------------------------------------------------
def _separator(path, *specs):
    streams = [gas("IN", "IN", 300.0, 2e6, 10.0), gas("A", "TOP", 300.0, 2e6, 6.0), gas("B", "BOT", 300.0, 2e6, 4.0)]
    unit = fixture.unit("C", "CSEP", "ComponentSeparator", ["IN"], ["A", "B"], SpecifiedStreamIndex="0",
                        SeparationSpecs=[dict(ID=c, CompID=c, SepSpec=k, SpecUnit=u, SpecValue=v)
                                         for c, k, u, v in specs])
    return write(path, streams, [unit])


def test_component_flow_specs_are_converted_to_si(tmp_path):
    code = convert_file(_separator(tmp_path / "a.dwxml", ("Methane", "MolarFlow", "kmol/h", "18"),
                                   ("Propane", "MassFlow", "kg/h", "3.6"))).code
    assert "rt.fix_component_molar_flow(u, 'outlet_1', 'Methane', 5.0)" in code
    assert "rt.fix_component_mass_flow(u, 'outlet_1', 'Propane', 0.001)" in code
    code = convert_file(_separator(tmp_path / "b.dwxml", ("Methane", "MolarFlow", "mol/s", "5"),
                                   ("Propane", "MassFlow", "lb/h", "0"))).code
    assert "'Methane', 5.0)" in code
    assert "u.split_fraction[0, 'outlet_1', 'Propane'].fix(1e-08)" in code        # like 0 %


def test_unknown_flow_unit_is_refused(tmp_path):
    path = _separator(tmp_path / "a.dwxml", ("Methane", "MolarFlow", "m3/d @ SC", "18"),
                      ("Propane", "MolarFlow", "furlong", "0"))
    with pytest.raises(ConversionError, match=r"unit 'm3/d @ SC'"):
        convert_file(path)


# ---------------------------------------------------------------------------
# DWB-15: pump power follows DWSIM's liquid density
# ---------------------------------------------------------------------------
LIQ = {"Methane": 0.02, "Propane": 0.98}


def _pump(path, density, package="PengRobinson", power_density=None):
    # converged with 480 kg/m3; any value near it serves the others
    t_out = {"PengRobinson": 251.816367, "SRK": 251.703519}.get(package, 251.7)
    dp, eff = 2.0e6, 0.75
    mass = 10.0 * sum(LIQ[n] * MW[n] for n in LIQ)
    kw = dp * mass / (power_density or density or 500.0) / eff / 1000.0
    edits = [set_phase_property("IN", "1", "density", density)] if density else []
    return write(path, [fixture.stream("IN", "IN", 250.0, 2e6, 10.0, LIQ, 0.0),
                        fixture.stream("OUT", "OUT", t_out, 4e6, 10.0, LIQ, 0.0)],
                 [fixture.unit("P", "PUMP", "Pump", ["IN"], ["OUT"], CalcMode="Delta_P", DeltaP=dp,
                               Eficiencia=100 * eff, DeltaQ=kw)], *edits, package=package, kij=KIJ)


@pytest.mark.solve
@need_ipopt
@pytest.mark.parametrize("package", ["PengRobinson", "SRK"])
def test_pump_power_uses_the_saved_liquid_density(tmp_path, package):
    conv = convert_file(_pump(tmp_path / "p.dwxml", 480.0, package))
    assert any("'PUMP'" in n and "480 kg/m3" in n and "calibrated" in n for n in conv.notes)
    v = validate(conv, keep_model=True)
    assert v.optimal and v.degrees_of_freedom == 0
    (row,) = v.duties
    assert row["rel"] == pytest.approx(0.0, abs=1e-5)
    # without the ratio the model has its own volume back
    pump = v.model.fs.u_PUMP
    pump.dwsim_volume_ratio.set_value(1.0)
    assert rt._ok(get_solver().solve(v.model))
    out = pump.control_volume.properties_out[0]
    assert pyo.value(pump.work_fluid[0]) == pytest.approx(pyo.value(2.0e6 * out.flow_vol), rel=1e-6)


@pytest.mark.solve
@need_ipopt
@pytest.mark.parametrize("package", ["PengRobinson", "SRK", "Raoult"])
def test_density_helper_matches_the_idaes_liquid_volume(tmp_path, package):
    fs = read_flowsheet(_pump(tmp_path / "p.dwxml", None, package))
    conv = convert(fs)
    assert "scale_pump_volume" not in conv.code
    assert any("no liquid density" in n for n in conv.notes)
    v = validate(conv, keep_model=True)
    out = v.model.fs.u_PUMP.control_volume.properties_out[0]
    x = {j: pyo.value(out.mole_frac_comp[j]) for j in ("Methane", "Propane")}
    spec = thermo_spec(fs, next(iter(fs.packages.values())), ["Methane", "Propane"])
    vol = liquid_molar_volume(spec, x, pyo.value(out.temperature), pyo.value(out.pressure))
    assert vol == pytest.approx(pyo.value(out.flow_vol / out.flow_mol), rel=1e-6)


def test_pump_keeps_a_volume_that_already_agrees(tmp_path):
    fs = read_flowsheet(_pump(tmp_path / "p.dwxml", None))
    spec = thermo_spec(fs, next(iter(fs.packages.values())), ["Methane", "Propane"])
    rho = sum(LIQ[n] * MW[n] for n in LIQ) / liquid_molar_volume(spec, LIQ, 251.816367, 4e6)
    conv = convert_file(_pump(tmp_path / "q.dwxml", rho * 1.005))
    assert "scale_pump_volume" not in conv.code and not any("density" in n for n in conv.notes)


def test_pump_power_that_contradicts_the_saved_density_is_reported(tmp_path):
    conv = convert_file(_pump(tmp_path / "p.dwxml", 480.0, power_density=600.0))
    assert any("saved power belongs to a density of 600 kg/m3" in n and "480 kg/m3" in n for n in conv.notes)
    assert "# DWSIM: 480 kg/m3" in conv.code
    conv = convert_file(_pump(tmp_path / "q.dwxml", 480.0))
    assert not any("saved power belongs" in n for n in conv.notes)


def test_pump_power_of_older_files_follows_the_density_of_the_whole_inlet(tmp_path):
    # a trace of vapour (here 0.005 %) makes the two saved densities differ; DWSIM 5 and 6 divided by the first
    path = _pump(tmp_path / "p.dwxml", 480.0, power_density=470.0)
    tree = ET.parse(path)
    set_phase_property("IN", "0", "density", 470.0)(tree.getroot())
    tree.write(path)
    conv = convert_file(path)
    assert "# DWSIM: 470 kg/m3" in conv.code
    assert not any("saved power belongs" in n for n in conv.notes)


# ---------------------------------------------------------------------------
# DWB-19: heat exchanger that runs backwards in the saved result
# ---------------------------------------------------------------------------
def test_exchanger_with_reversed_heat_flow_is_refused(tmp_path):
    path = write(tmp_path / "h.dwxml",
                 [gas("H", "HOT", 340.0, 2e6), gas("C", "COLD", 300.0, 2e6),
                  gas("HO", "HOT_OUT", 345.0, 2e6), gas("CO", "COLD_OUT", 295.0, 2e6), gas("V", "END", 290.0, 1e6)],
                 [fixture.unit("X", "HX", "HeatExchanger", ["H", "C"], ["HO", "CO"], CalculationMode="CalcTempColdOut",
                               HotSideOutletTemperature=345.0, Area=1.0, Q=-1.1, OverallCoefficient=-29.0),
                  fixture.unit("W", "VALVE", "Valve", ["HO"], ["V"], CalcMode="OutletPressure", OutletPressure=1e6)])
    with pytest.raises(ConversionError, match="from the cold to the hot side"):
        convert_file(path)
    conv = convert_file(path, cut_unsupported=True)
    assert conv.cut_units == ["HX"] and [u.tag for u in conv.units] == ["VALVE"]


# ---------------------------------------------------------------------------
# DWB-20: units that share a tag
# ---------------------------------------------------------------------------
def test_units_with_the_same_tag_keep_separate_results(tmp_path):
    streams = [gas("A", "S1", 300.0, 2e6), gas("B", "S2", 340.0, 2e6), gas("C", "S3", 380.0, 2e6)]
    units = [fixture.unit("H1", "HEAT", "Heater", ["A"], ["B"], CalcMode="HeatAdded", DeltaQ=8.0, Eficiencia=100),
             fixture.unit("H2", "HEAT", "Heater", ["B"], ["C"], CalcMode="HeatAdded", DeltaQ=9.0, Eficiencia=100)]
    conv = convert_file(write(tmp_path / "t.dwxml", streams, units))
    duties = load_module(conv.code).DUTIES
    assert {k: (d["unit"], d["dwsim"]) for k, d in duties.items()} == {
        "HEAT": ("u_HEAT", 8000.0), "HEAT'": ("u_HEAT_2", 9000.0)}
    assert any("more than one unit is called 'HEAT'" in n for n in conv.notes)


# ---------------------------------------------------------------------------
# DWB-10: Adjust and Spec blocks
# ---------------------------------------------------------------------------
def _controlled(path, block, **params):
    streams = [gas("A", "IN", 300.0, 2e6), gas("B", "MID", 360.0, 1.9e6), gas("C", "OUT", 355.0, 1e6)]
    units = [
        fixture.unit("HT", "HEATER", "Heater", ["A"], ["B"], CalcMode="OutletTemperature", OutletTemperature=360.0,
                     DeltaP=1e5, Eficiencia=80, DeltaQ=16.0),
        fixture.unit("VL", "VALVE", "Valve", ["B"], ["C"], CalcMode="OutletPressure", OutletPressure=1e6, DeltaP=9e5),
        fixture.unit("AD", "CTRL", block, [], [], **params),
    ]
    return convert_file(write(path, streams, units), translate_controllers=True)


@pytest.mark.solve
@need_ipopt
def test_adjust_uses_dwsim_property_codes_signs_and_units(tmp_path):
    # manipulate the heater's outlet temperature (PROP_HT_2) until DWSIM's duty (PROP_HT_3, kW
    # before the 80 % efficiency) is 20 kW
    conv = _controlled(tmp_path / "a.dwxml", "Adjust", AdjustValue="20",
                       ManipulatedObjectData={"ID": "HT", "Property": "PROP_HT_2"},
                       ControlledObjectData={"ID": "HT", "Property": "PROP_HT_3"})
    v = validate(conv, keep_model=True)
    assert v.optimal and v.degrees_of_freedom == 0
    assert pyo.value(v.model.fs.u_HEATER.heat_duty[0]) == pytest.approx(16000.0, rel=1e-6)

    # the valve's pressure drop (PROP_VA_1) by the pressure of the feed
    conv = _controlled(tmp_path / "b.dwxml", "Adjust", AdjustValue="700000",
                       ManipulatedObjectData={"ID": "A", "Property": "PROP_MS_1"},
                       ControlledObjectData={"ID": "VL", "Property": "PROP_VA_1"})
    v = validate(conv, keep_model=True)
    assert v.optimal and v.degrees_of_freedom == 0
    assert pyo.value(v.model.fs.u_HEATER.inlet.pressure[0]) == pytest.approx(1.8e6, rel=1e-6)


@pytest.mark.solve
@need_ipopt
def test_referenced_adjust_and_spec_scale_both_sides(tmp_path):
    # P(valve outlet) = heater pressure drop + 4e5 Pa; DWSIM's DeltaP is positive, IDAES' deltaP negative
    conv = _controlled(tmp_path / "r.dwxml", "Adjust", AdjustValue="400000", Referenced="true",
                       ManipulatedObjectData={"ID": "VL", "Property": "PROP_VA_2"},
                       ControlledObjectData={"ID": "VL", "Property": "PROP_VA_1"},
                       ReferencedObjectData={"ID": "HT", "Property": "PROP_HT_0"})
    v = validate(conv, keep_model=True)
    assert v.optimal and v.degrees_of_freedom == 0
    # drop over the valve = 1e5 + 4e5
    assert pyo.value(v.model.fs.u_VALVE.outlet.pressure[0]) == pytest.approx(1.4e6, rel=1e-6)

    # Spec: valve outlet pressure = 5 * heater pressure drop + 1e5
    conv = _controlled(tmp_path / "s.dwxml", "Spec", Expression="5*X+100000",
                       SourceObjectData={"ID": "HT", "Property": "PROP_HT_0"},
                       TargetObjectData={"ID": "VL", "Property": "PROP_VA_2"})
    v = validate(conv, keep_model=True)
    assert v.optimal and v.degrees_of_freedom == 0
    assert pyo.value(v.model.fs.u_VALVE.outlet.pressure[0]) == pytest.approx(6e5, rel=1e-6)


def test_controllers_that_would_not_leave_a_square_model_are_skipped(tmp_path):
    # MID is calculated by the heater's pressure drop, so its pressure is not a specification
    conv = _controlled(tmp_path / "a.dwxml", "Adjust", AdjustValue="10",
                       ManipulatedObjectData={"ID": "B", "Property": "PROP_MS_1"},
                       ControlledObjectData={"ID": "VL", "Property": "PROP_VA_1"})
    assert "apply_adjust" not in conv.code
    assert any("'CTRL' could not be translated" in n and "calculated by the converted model" in n for n in conv.notes)
    # the controlled variable is the valve's own specification
    conv = _controlled(tmp_path / "b.dwxml", "Adjust", AdjustValue="900000",
                       ManipulatedObjectData={"ID": "HT", "Property": "PROP_HT_2"},
                       ControlledObjectData={"ID": "VL", "Property": "PROP_VA_2"})
    assert "apply_adjust" not in conv.code and any("is itself specified" in n for n in conv.notes)
    conv = _controlled(tmp_path / "c.dwxml", "Spec", Expression="X",
                       SourceObjectData={"ID": "HT", "Property": "PROP_HT_0"},
                       TargetObjectData={"ID": "HT", "Property": "PROP_HT_3"})
    assert "apply_spec" not in conv.code and any("'CTRL' could not be translated" in n for n in conv.notes)


@pytest.mark.parametrize("units, expr, source, ok", [
    (dict(pressure="Pa", deltaP="Pa"), "5*X+100000", ("HT", "PROP_HT_0"), True),
    # DWSIM evaluates the expression with bar: 5 * 1 bar + 10 = 15 bar, not 510000 Pa
    (dict(pressure="bar", deltaP="bar"), "5*X+10", ("HT", "PROP_HT_0"), False),
    (dict(pressure="bar", deltaP="Pa"), "0.5*X", ("HT", "PROP_HT_0"), False),
    (dict(pressure="bar"), "0.5*X", ("A", "PROP_MS_1"), True),          # a ratio holds in any unit
    (dict(pressure="barg"), "0.5*X", ("A", "PROP_MS_1"), False),        # unless its zero is elsewhere
    (dict(pressure="barg"), "X", ("A", "PROP_MS_1"), True),
])
def test_spec_expression_is_written_in_the_units_of_the_file(tmp_path, units, expr, source, ok):
    path = tmp_path / "s.dwxml"
    _controlled(path, "Spec", Expression=expr, SourceObjectData={"ID": source[0], "Property": source[1]},
                TargetObjectData={"ID": "VL", "Property": "PROP_VA_2"})
    tree = ET.parse(path)
    system = ET.SubElement(ET.SubElement(tree.getroot(), "Settings"), "SelectedUnitSystem1")
    for k, v in units.items():
        ET.SubElement(system, k).text = v
    tree.write(path)
    conv = convert_file(str(path), translate_controllers=True)
    assert ("apply_spec" in conv.code) == ok
    assert any("units selected in the file" in n for n in conv.notes) != ok


def test_nonlinear_or_reordered_spec_expression_is_kept_not_a_crash(tmp_path):
    for k, expr in enumerate(("100-2*X", "1+2*X", "X*X")):
        conv = _controlled(tmp_path / f"{k}.dwxml", "Spec", Expression=expr,
                           SourceObjectData={"ID": "HT", "Property": "PROP_HT_0"},
                           TargetObjectData={"ID": "VL", "Property": "PROP_VA_2"})
        assert "apply_spec" not in conv.code and any("'CTRL' could not be translated" in n for n in conv.notes)


def test_efficiency_codes_are_not_pressures():
    assert _UNIT_PROP_MAP["PROP_CO_1"][0] == "efficiency_isentropic"
    assert _UNIT_PROP_MAP["PROP_CO_4"][0] == "outlet.pressure"
    assert "PROP_HT_1" not in _UNIT_PROP_MAP and "PROP_CL_1" not in _UNIT_PROP_MAP


def test_apply_adjust_refuses_a_free_variable():
    m = pyo.ConcreteModel()
    m.fs = pyo.Block()
    m.fs.time = pyo.Set(initialize=[0])
    m.fs.x, m.fs.y = pyo.Var(initialize=1.0), pyo.Var(initialize=1.0)
    with pytest.raises(ValueError, match="x is not fixed"):
        rt.apply_adjust(m, "x", "y", 2.0)
    with pytest.raises(ValueError, match="x is not fixed"):
        rt.apply_spec(m, "y", "x")
    m.fs.x.fix()
    rt.apply_adjust(m, "x", "y", 2.0)
    assert not m.fs.x.fixed and math.isclose(pyo.value(m.fs.dwsim_adjust_spec.upper), 2.0)

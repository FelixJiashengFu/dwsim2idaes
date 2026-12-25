"""Pure fluids that boil or condense, and DWSIM's SteamTables package (v0.4.0).

The stored stream values of these flowsheets are rough: they set the specifications and
the phase of each stream. What the solved models are compared with is an independent
evaluation (:class:`dwsim2idaes.purefluid.PureFluid`, plain floats, or for steam the
published IAPWS properties) and closed balances around each unit.
"""
import logging

import pyomo.environ as pyo
import pytest
from idaes.core.solvers import get_solver

import fixture
from dwsim2idaes import ConversionError, convert_file, read_flowsheet, validate
from dwsim2idaes import purefluid as pf
from dwsim2idaes.thermo import thermo_spec

need_ipopt = pytest.mark.skipif(
    not get_solver().available(exception_flag=False), reason="ipopt unavailable")
solve = [pytest.mark.solve, need_ipopt]

P_HIGH, P_LOW, F = 1.38e6, 1.664e5, 10.0
PROPANE = {"Propane": 1.0}


def fluid(path, name="Propane"):
    fs = read_flowsheet(path)
    (pkg,) = fs.packages.values()
    return pf.PureFluid(thermo_spec(fs, pkg, [name]), fs.compounds[name].key)


def refrigeration_loop(path, package="PengRobinson", vf=0.33):
    """Compressor, condenser to saturated liquid, valve, evaporator to saturated vapour."""
    s = fixture.stream
    streams = [
        s("MAT-1", "SUCTION", 242.8, P_LOW, F, PROPANE, 1.0),
        s("MAT-2", "HOT", 335.0, P_HIGH, F, PROPANE, 1.0),
        s("MAT-3", "LIQUID", 313.2, P_HIGH, F, PROPANE, 0.0),
        s("MAT-4", "WET", 242.8, P_LOW, F, PROPANE, vf),
    ]
    units = [
        fixture.unit("CP-1", "COMP", "Compressor", ["MAT-1"], ["MAT-2"], CalcMode="OutletPressure",
                     POut=P_HIGH, AdiabaticEfficiency=75, ProcessPath="Adiabatic"),
        fixture.unit("CL-1", "COND", "Cooler", ["MAT-2"], ["MAT-3"], CalcMode="OutletVaporFraction",
                     OutletVaporFraction=0.0, DeltaP=0.0, Eficiencia=100, DeltaQ=170.0),
        fixture.unit("VA-1", "VALVE", "Valve", ["MAT-3"], ["MAT-4"], CalcMode="OutletPressure",
                     OutletPressure=P_LOW),
        fixture.unit("HT-1", "EVAP", "Heater", ["MAT-4"], ["MAT-1"], CalcMode="OutletVaporFraction",
                     OutletVaporFraction=1.0, DeltaP=0.0, Eficiencia=100, DeltaQ=130.0),
    ]
    return fixture.write(path, streams, units, compounds=("Propane",), package=package)


def one_unit(path, kind, inlets, outlets, package="PengRobinson", compounds=("Propane",), **params):
    """A flowsheet of a single unit; streams are (tag, T, P, F, composition, vapour fraction)."""
    streams = [fixture.stream("MAT-" + t, t, T, P, n, z, vf) for t, T, P, n, z, vf in inlets + outlets]
    units = [fixture.unit("U-1", "UNIT", kind, ["MAT-" + s[0] for s in inlets],
                          ["MAT-" + s[0] for s in outlets], **params)]
    return fixture.write(path, streams, units, compounds=compounds, package=package)


# ---------------------------------------------------------------------------
# conversion
# ---------------------------------------------------------------------------
def test_tsat_follows_the_vapour_pressure_correlation(tmp_path):
    """DWSIM takes Tsat of a pure fluid from the correlation, also with a cubic EoS."""
    p = fluid(refrigeration_loop(tmp_path / "loop.dwxmz"))
    for P in (P_LOW, P_HIGH):
        assert p.psat(p.tsat(P)) == pytest.approx(P, rel=1e-9)
    # DWSIM saved 242.777 K for boiling propane at 1.664 bar with Peng-Robinson
    # (VARC_Cascade_direct); the equation of state itself would boil at 242.90 K
    assert p.tsat(1.664e5) == pytest.approx(242.777, abs=0.002)
    assert p.tsat(5e6) is None                     # above the critical pressure


def test_refrigeration_loop_converts_without_cutting(tmp_path):
    c = convert_file(refrigeration_loop(tmp_path / "loop.dwxmz"))
    assert [u.tag for u in c.units] == ["COMP", "COND", "VALVE", "EVAP"]
    # the compressor only sees vapour and keeps its package, the others get the pure fluid
    assert "u_COMP = PressureChanger(property_package=m.fs.props_vap," in c.code
    assert c.code.count("property_package=m.fs.props_pure_Propane") == 3
    ns = {}
    exec(c.code[c.code.index("PURE_STATES = {"):c.code.index("UNITS = ")], ns)
    phases = {k: v[0] for k, v in ns["PURE_STATES"].items()}
    assert phases == {
        "u_COND.control_volume.properties_in": "vapour",
        "u_COND.control_volume.properties_out": "two-phase",       # specified at vapour fraction 0
        "u_VALVE.control_volume.properties_in": "liquid",
        "u_VALVE.control_volume.properties_out": "two-phase",
        "u_EVAP.control_volume.properties_in": "two-phase",
        "u_EVAP.control_volume.properties_out": "two-phase",
    }
    note = next(n for n in c.notes if "PURE_STATES" in n)
    assert "COND, VALVE, EVAP" in note and "not a result" in note


def test_units_without_phase_change_are_left_alone(tmp_path):
    """Pure liquid through a valve, and a fluid above its critical pressure."""
    liquid = one_unit(tmp_path / "l.dwxmz", "Valve", [("A", 280.0, 2e6, 1.0, PROPANE, 0.0)],
                      [("B", 280.0, 1.5e6, 1.0, PROPANE, 0.0)], CalcMode="OutletPressure", OutletPressure=1.5e6)
    dense = one_unit(tmp_path / "d.dwxmz", "Cooler", [("A", 400.0, 6e6, 1.0, PROPANE, 1.0)],
                     [("B", 300.0, 6e6, 1.0, PROPANE, 0.0)], CalcMode="OutletTemperature",
                     OutletTemperature=300.0, DeltaP=0.0, Eficiencia=100)
    for path, block in ((liquid, "props_liq"), (dense, "props_vap")):
        code = convert_file(path).code
        assert "pure" not in code and block in code


@pytest.mark.parametrize("trace, pure", [(5e-12, True), (1e-6, False)])
def test_traces_below_the_composition_floor(tmp_path, trace, pure):
    """DWSIM's flash leaves 1e-12 of a heavy compound in steam; the model floors x at 1e-8 anyway."""
    z = {"Methane": trace, "Propane": 1.0 - trace}
    path = one_unit(tmp_path / "t.dwxmz", "Cooler", [("A", 300.0, P_LOW, 1.0, z, 1.0)],
                    [("B", 242.777, P_LOW, 1.0, z, 0.3)], compounds=("Methane", "Propane"),
                    CalcMode="HeatRemoved", DeltaQ=17.0, DeltaP=0.0, Eficiencia=100)
    c = convert_file(path)
    assert ("props_pure_Propane" in c.code) == pure
    assert any("5e-12 mol/mol of other compounds" in n for n in c.notes) == pure


def test_one_compound_package_is_only_for_units_that_ask_for_it(tmp_path):
    """A column asks for the package of each feed alone; wet steam must not lose the others there."""
    from dwsim2idaes.codegen import _Ctx
    fs = read_flowsheet(one_unit(tmp_path / "v.dwxmz", "Valve", [("A", 300.0, 1.2e6, 1.0, PROPANE, 0.0)],
                                 [("B", 242.777, P_LOW, 1.0, PROPANE, 0.4)], compounds=("Methane", "Propane")))
    ctx, wet = _Ctx(fs), fs.streams["MAT-B"]
    assert ctx.props([wet]) == "m.fs.props"
    assert ctx.props([wet], pure=True) == "m.fs.props_pure_Propane"


def test_temperature_of_a_boiling_outlet_is_no_specification(tmp_path):
    path = one_unit(tmp_path / "b.dwxmz", "Heater", [("A", 230.0, P_LOW, 1.0, PROPANE, 0.0)],
                    [("B", 242.777, P_LOW, 1.0, PROPANE, 0.4)], CalcMode="OutletTemperature",
                    OutletTemperature=242.777, DeltaP=0.0, Eficiencia=100)
    c = convert_file(path)
    assert "pf.fix_vapor_fraction(u.control_volume.properties_out, 0.4)" in c.code
    assert "outlet.temperature.fix" not in c.code
    assert any("vapour fraction of the DWSIM result (0.4) is fixed instead" in n for n in c.notes)


def test_two_phase_state_far_from_saturation_is_noted(tmp_path):
    path = one_unit(tmp_path / "b.dwxmz", "Valve", [("A", 300.0, 1.2e6, 1.0, PROPANE, 0.0)],
                    [("B", 250.0, P_LOW, 1.0, PROPANE, 0.4)], CalcMode="OutletPressure", OutletPressure=P_LOW)
    assert any("'B' is saved as two-phase at 250.00 K, but its saturation temperature is 242.78 K" in n
               for n in convert_file(path).notes)


def test_unsupported_kinds_still_say_why(tmp_path):
    path = one_unit(tmp_path / "cs.dwxmz", "ComponentSeparator", [("A", 242.8, P_LOW, 1.0, PROPANE, 0.5)],
                    [("B", 242.8, P_LOW, 0.5, PROPANE, 1.0), ("C", 242.8, P_LOW, 0.5, PROPANE, 0.0)])
    with pytest.raises(ConversionError, match="a pure fluid changes phase"):
        convert_file(path)


def test_recycle_block_saved_before_it_converged_is_noted(tmp_path):
    """The model closes the loop, so the jump across the block shows up as a deviation."""
    def ring(T_out):
        s = fixture.stream
        streams = [s("MAT-1", "A", 300.0, 1e6, F, PROPANE, 0.0), s("MAT-2", "B", 290.0, 1e6, F, PROPANE, 0.0),
                   s("MAT-3", "C", T_out, 1e6, F, PROPANE, 0.0)]
        units = [
            fixture.unit("CL-1", "COOL", "Cooler", ["MAT-1"], ["MAT-2"], CalcMode="OutletTemperature",
                         OutletTemperature=290.0, DeltaP=0.0, Eficiencia=100),
            fixture.unit("RC-1", "REC", "Recycle", ["MAT-2"], ["MAT-3"]),
            fixture.unit("HT-1", "HEAT", "Heater", ["MAT-3"], ["MAT-1"], CalcMode="OutletTemperature",
                         OutletTemperature=300.0, DeltaP=0.0, Eficiencia=100),
        ]
        c = convert_file(fixture.write(tmp_path / "r.dwxmz", streams, units, compounds=("Propane",)))
        return [n for n in c.notes if "recycle block 'REC' is not converged" in n]
    assert ring(290.0) == []
    (note,) = ring(279.0)
    assert "-11.00 K" in note


# ---------------------------------------------------------------------------
# pure fluids: solved
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("package", ["PengRobinson", "SRK", "Raoult"])
def test_refrigeration_loop_solves(tmp_path, package):
    path = refrigeration_loop(tmp_path / "loop.dwxmz", package)
    p = fluid(path)
    v = validate(convert_file(path), keep_model=True)
    assert v.optimal and v.degrees_of_freedom == 0 and not v.init_failed
    fs = v.model.fs
    T = {k: pyo.value(getattr(fs, u).outlet.temperature[0])
         for k, u in (("hot", "u_COMP"), ("liq", "u_COND"), ("wet", "u_VALVE"), ("vap", "u_EVAP"))}
    assert T["liq"] == pytest.approx(p.tsat(P_HIGH), abs=1e-5)
    assert [T["wet"], T["vap"]] == pytest.approx([p.tsat(P_LOW)] * 2, abs=1e-5)
    h_liq = p.enthalpy(T["liq"], P_HIGH, "Liq")
    h_low = {ph: p.enthalpy(T["wet"], P_LOW, ph) for ph in ("Liq", "Vap")}
    # duties and the vapour fraction behind the valve, from the independent enthalpies;
    # a Raoult liquid carries a (P - Pref)*V term in IDAES that PureFluid leaves out
    tol = 1e-5 if package != "Raoult" else 2e-2
    assert pyo.value(fs.u_COND.heat_duty[0]) == pytest.approx(
        F * (h_liq - p.enthalpy(T["hot"], P_HIGH, "Vap")), rel=tol)
    assert pyo.value(fs.u_EVAP.heat_duty[0]) == pytest.approx(F * (h_low["Vap"] - h_liq), rel=tol)
    wet = fs.u_VALVE.control_volume.properties_out[0].phase_frac["Vap"]
    assert pyo.value(wet) == pytest.approx((h_liq - h_low["Liq"]) / (h_low["Vap"] - h_low["Liq"]), rel=tol)
    # closed loop: the energy balance over all units vanishes
    assert pyo.value(fs.u_COND.heat_duty[0] + fs.u_EVAP.heat_duty[0] + fs.u_COMP.work_mechanical[0]) \
        == pytest.approx(0.0, abs=1.0)
    assert pf.check_regimes(v.model) == []


def test_flash_and_feed_of_a_boiling_fluid(tmp_path):
    """Two two-phase feeds: Tsat(P) and the vapour fraction define them."""
    path = one_unit(
        tmp_path / "v.dwxmz", "Vessel",
        [("A", 242.8, P_LOW, 1.0, PROPANE, 0.25), ("B", 272.8, 4.742e5, 3.0, PROPANE, 0.10)],
        [("V", 242.8, P_LOW, 0.9, PROPANE, 1.0), ("L", 242.8, P_LOW, 3.1, PROPANE, 0.0)])
    p = fluid(path)
    v = validate(convert_file(path), keep_model=True)
    assert v.optimal and v.degrees_of_freedom == 0 and not v.init_failed

    def h(P, vf):
        T = p.tsat(P)
        return vf * p.enthalpy(T, P, "Vap") + (1 - vf) * p.enthalpy(T, P, "Liq")
    vf = ((h(P_LOW, 0.25) + 3.0 * h(4.742e5, 0.10)) / 4.0 - h(P_LOW, 0.0)) / (h(P_LOW, 1.0) - h(P_LOW, 0.0))
    unit = v.model.fs.u_UNIT
    assert pyo.value(unit.vap_outlet.flow_mol[0]) == pytest.approx(4.0 * vf, rel=1e-5)
    assert pyo.value(unit.liq_outlet.flow_mol[0]) == pytest.approx(4.0 * (1 - vf), rel=1e-5)
    assert pyo.value(unit.vap_outlet.temperature[0]) == pytest.approx(p.tsat(P_LOW), abs=1e-5)


def test_splitter_keeps_the_quality(tmp_path):
    path = one_unit(tmp_path / "s.dwxmz", "Splitter", [("A", 242.8, P_LOW, 2.0, PROPANE, 0.3)],
                    [("B", 242.8, P_LOW, 0.5, PROPANE, 0.3), ("C", 242.8, P_LOW, 1.5, PROPANE, 0.3)],
                    OperationMode="SplitRatios", Ratios=[0.25, 0.75], SplitRatios=[0.25, 0.75])
    v = validate(convert_file(path), keep_model=True)
    assert v.optimal and v.degrees_of_freedom == 0
    for name, flow in (("outlet_1", 0.5), ("outlet_2", 1.5)):
        sb = getattr(v.model.fs.u_UNIT, name + "_state")[0]
        assert pyo.value(sb.flow_mol) == pytest.approx(flow, rel=1e-7)
        assert pyo.value(sb.phase_frac["Vap"]) == pytest.approx(0.3, rel=1e-7)


def test_exchanger_boils_propane_against_a_gas_mixture(tmp_path):
    """One side is a pure fluid, the other a mixture; the propane flow is a full (F, T, P, x) stream."""
    gas = {"Methane": 0.95, "Propane": 0.05}
    path = one_unit(
        tmp_path / "hx.dwxmz", "HeatExchanger",
        [("GAS", 290.0, 2e6, 10.0, gas, 1.0), ("C3", 253.4, 2.5e5, 1.0, PROPANE, 0.2)],
        [("COOL", 262.0, 2e6, 10.0, gas, 1.0), ("WET", 253.4, 2.5e5, 1.0, PROPANE, 0.8)],
        compounds=("Methane", "Propane"), CalculationMode="CalcTempColdOut", HotSideOutletTemperature=262.0,
        Area=20.0, FlowDir="CounterCurrent")
    c = convert_file(path)
    assert "cold_side={\"property_package\": m.fs.props_pure_Propane" in c.code
    assert "hot_side={\"property_package\": m.fs.props_vap" in c.code
    v = validate(c, keep_model=True)
    assert v.optimal and v.degrees_of_freedom == 0 and not v.init_failed
    p, u = fluid(path), v.model.fs.u_UNIT
    q = pyo.value(u.hot_side.heat[0])
    T = p.tsat(2.5e5)
    latent = p.enthalpy(T, 2.5e5, "Vap") - p.enthalpy(T, 2.5e5, "Liq")
    assert q < -5e3
    assert pyo.value(u.cold_side.properties_out[0].phase_frac["Vap"]) == pytest.approx(0.2 - q / latent, rel=1e-6)
    x = {j: pyo.value(u.cold_side_outlet.mole_frac_comp[0, j]) for j in ("Methane", "Propane")}
    assert x == pytest.approx({"Methane": 0.0, "Propane": 1.0}, abs=1e-7)


def test_expander_into_the_two_phase_region(tmp_path):
    """The isentropic state of a wet expansion has its own phase regime."""
    P1, P2, T1, eff = 2e6, 1e4, 650.0, 0.8
    path = one_unit(tmp_path / "e.dwxmz", "Expander", [("A", T1, P1, 5.0, {"Water": 1.0}, 1.0)],
                    [("B", 319.0, P2, 5.0, {"Water": 1.0}, 0.9)], package="Raoult", compounds=("Water",),
                    CalcMode="OutletPressure", POut=P2, AdiabaticEfficiency=100 * eff, ProcessPath="Adiabatic")
    p = fluid(path, "Water")
    v = validate(convert_file(path), keep_model=True)
    assert v.optimal and v.degrees_of_freedom == 0 and not v.init_failed
    phase, T, vf = p.state(P2, p.entropy(T1, P1, "Vap"), "entropy")
    assert phase == pf.TWO_PHASE
    u = v.model.fs.u_UNIT
    iso = u.properties_isentropic[0]
    assert pyo.value(iso.phase_frac["Vap"]) == pytest.approx(vf, abs=1e-6)
    h_iso = vf * p.enthalpy(T, P2, "Vap") + (1 - vf) * p.enthalpy(T, P2, "Liq")
    assert pyo.value(u.work_mechanical[0]) == pytest.approx(
        5.0 * eff * (h_iso - p.enthalpy(T1, P1, "Vap")), rel=1e-4)


def test_wet_pure_stream_enters_a_mixture(tmp_path):
    """Behind the valve the propane is two-phase; the mixer must receive its enthalpy."""
    s = fixture.stream
    P0, P1 = 1.5e6, 5e5
    streams = [
        s("MAT-l", "LIQ", 300.0, P0, 1.0, PROPANE, 0.0), s("MAT-w", "WET", 274.6, P1, 1.0, PROPANE, 0.17),
        s("MAT-g", "GAS", 330.0, P1, 9.0, {"Methane": 1.0}, 1.0),
        s("MAT-m", "MIX", 292.0, P1, 10.0, {"Methane": 0.9, "Propane": 0.1}, 1.0),
    ]
    units = [
        fixture.unit("VA-1", "VALVE", "Valve", ["MAT-l"], ["MAT-w"], CalcMode="OutletPressure", OutletPressure=P1),
        fixture.unit("MX-1", "MIXER", "Mixer", ["MAT-w", "MAT-g"], ["MAT-m"], PressureCalculation="Minimum"),
    ]
    path = fixture.write(tmp_path / "m.dwxmz", streams, units)
    c = convert_file(path)
    assert "pf.link_phase_split(m.fs.s_WET)" in c.code
    v = validate(c, keep_model=True)
    assert v.optimal and v.degrees_of_freedom == 0
    p, u = fluid(path), v.model.fs.u_MIXER
    # what arrives in the mixer has the enthalpy of the liquid in front of the valve
    assert pyo.value(u.inlet_1_state[0].enth_mol) == pytest.approx(p.enthalpy(300.0, P0, "Liq"), rel=1e-6)
    assert pyo.value(u.inlet_1.temperature[0]) == pytest.approx(p.tsat(P1), abs=1e-5)
    h_mix = 0.1 * p.enthalpy(300.0, P0, "Liq") + 0.9 * pyo.value(u.inlet_2_state[0].enth_mol)
    assert pyo.value(u.mixed_state[0].enth_mol) == pytest.approx(h_mix, rel=1e-6)


def test_closed_loop_without_a_pressure_level(tmp_path):
    """Boiler and condenser in a ring with pressure drops of zero: the level comes from DWSIM."""
    s = fixture.stream
    streams = [s("MAT-1", "VAP", 300.0, P_LOW, F, PROPANE, 1.0), s("MAT-2", "LIQ", 235.0, P_LOW, F, PROPANE, 0.0)]
    units = [
        fixture.unit("CL-1", "COND", "Cooler", ["MAT-1"], ["MAT-2"], CalcMode="OutletTemperature",
                     OutletTemperature=235.0, DeltaP=0.0, Eficiencia=100),
        fixture.unit("HT-1", "BOIL", "Heater", ["MAT-2"], ["MAT-1"], CalcMode="OutletTemperature",
                     OutletTemperature=300.0, DeltaP=0.0, Eficiencia=100),
    ]
    path = fixture.write(tmp_path / "ring.dwxmz", streams, units, compounds=("Propane",))
    c = convert_file(path)
    assert f"mole_frac={{'Propane': 1.0}}, pressure={P_LOW})" in c.code
    assert any("sets a pressure" in n for n in c.notes)
    v = validate(c, keep_model=True)
    assert v.optimal and v.degrees_of_freedom == 0
    p = fluid(path)
    duty = F * (p.enthalpy(300.0, P_LOW, "Vap") - p.enthalpy(235.0, P_LOW, "Liq"))
    assert pyo.value(v.model.fs.u_BOIL.heat_duty[0]) == pytest.approx(duty, rel=1e-6)
    assert pyo.value(v.model.fs.u_COND.heat_duty[0]) == pytest.approx(-duty, rel=1e-6)


def test_loop_closed_through_a_heat_exchanger(tmp_path):
    """The gas feed on the hot side does not supply the propane that circulates on the cold side."""
    s, gas = fixture.stream, {"Methane": 0.95, "Propane": 0.05}
    streams = [
        s("MAT-g", "GAS", 290.0, 2e6, 10.0, gas, 1.0), s("MAT-h", "COOL", 262.0, 2e6, 10.0, gas, 1.0),
        s("MAT-1", "BOILING", 253.4, 2.5e5, 1.0, PROPANE, 0.8), s("MAT-2", "WET", 253.4, 2.5e5, 1.0, PROPANE, 0.2),
    ]
    units = [
        fixture.unit("HX-1", "HX", "HeatExchanger", ["MAT-g", "MAT-2"], ["MAT-h", "MAT-1"],
                     CalculationMode="CalcTempColdOut", HotSideOutletTemperature=262.0, Area=20.0,
                     FlowDir="CounterCurrent"),
        fixture.unit("CL-1", "COND", "Cooler", ["MAT-1"], ["MAT-2"], CalcMode="OutletVaporFraction",
                     OutletVaporFraction=0.2, DeltaP=0.0, Eficiencia=100),
    ]
    c = convert_file(fixture.write(tmp_path / "ring.dwxmz", streams, units))
    assert sum("form a closed loop without a feed" in n for n in c.notes) == 1
    v = validate(c, keep_model=True)
    assert v.optimal and v.degrees_of_freedom == 0
    fs = v.model.fs
    assert pyo.value(fs.u_COND.inlet.flow_mol[0]) == pytest.approx(1.0, rel=1e-8)
    # steady ring: the condenser takes out what the gas gives off
    assert pyo.value(fs.u_COND.heat_duty[0]) == pytest.approx(pyo.value(fs.u_HX.hot_side.heat[0]), rel=1e-6)


def test_a_state_that_leaves_its_regime_is_reported(tmp_path, caplog):
    """Less heat than it takes to evaporate the feed: a vapour outlet below its saturation temperature."""
    path = one_unit(tmp_path / "b.dwxmz", "Heater", [("A", 230.0, P_LOW, 1.0, PROPANE, 0.0)],
                    [("B", 250.0, P_LOW, 1.0, PROPANE, 1.0)], CalcMode="HeatAdded", DeltaQ=22.0, DeltaP=0.0,
                    Eficiencia=100)
    from dwsim2idaes import runtime as rt
    from dwsim2idaes.api import load_module
    mod = load_module(convert_file(path).code)
    m = mod.build_model()
    mod.set_specifications(m)
    mod.initialize(m)
    assert rt._ok(rt.solve(m)) and pf.check_regimes(m) == []
    p = fluid(path)
    cold_vapour = p.enthalpy(p.tsat(P_LOW) - 10.0, P_LOW, "Vap")
    m.fs.u_UNIT.heat_duty.fix(cold_vapour - p.enthalpy(230.0, P_LOW, "Liq"))
    with caplog.at_level(logging.WARNING, logger="dwsim2idaes"):
        rt.solve(m)
    (left,) = pf.check_regimes(m)
    assert left["phase"] == "vapour"
    assert left["saturation_temperature"] - left["temperature"] == pytest.approx(10.0, abs=1e-3)
    assert "this solution is not valid" in caplog.text


@pytest.mark.parametrize("package", ["Raoult", "PengRobinson"])
def test_dry_turbine_with_a_wet_isentropic_point(tmp_path, package):
    """Both streams are vapour, but the isentropic outlet is not: a vapour-only package takes the
    enthalpy of a subcooled vapour there and misses 8 to 9 % of the power."""
    P1, P2, T1, eff = 2e6, 1e4, 650.0, 0.5
    path = one_unit(tmp_path / "e.dwxmz", "Expander", [("A", T1, P1, 5.0, {"Water": 1.0}, 1.0)],
                    [("B", 400.0, P2, 5.0, {"Water": 1.0}, 1.0)], package=package, compounds=("Water",),
                    CalcMode="OutletPressure", POut=P2, AdiabaticEfficiency=100 * eff, ProcessPath="Adiabatic")
    c = convert_file(path)
    assert "'u_UNIT.properties_isentropic': ('two-phase'" in c.code
    p = fluid(path, "Water")
    v = validate(c, keep_model=True)
    assert v.optimal and v.degrees_of_freedom == 0 and not v.init_failed
    phase, T, vf = p.state(P2, p.entropy(T1, P1, "Vap"), "entropy")
    assert phase == pf.TWO_PHASE and 0.85 < vf < 0.87
    h_iso = vf * p.enthalpy(T, P2, "Vap") + (1 - vf) * p.enthalpy(T, P2, "Liq")
    work = 5.0 * eff * (h_iso - p.enthalpy(T1, P1, "Vap"))
    assert pyo.value(v.model.fs.u_UNIT.work_mechanical[0]) == pytest.approx(work, rel=1e-4)
    assert pf.check_regimes(v.model) == []


def test_every_variable_of_a_mixer_has_a_starting_value(tmp_path, monkeypatch):
    """IDAES leaves the running minimum of the inlet pressures without one; IPOPT then starts at 0 Pa."""
    from dwsim2idaes import runtime as rt
    from dwsim2idaes.api import load_module
    path = one_unit(tmp_path / "t.dwxmz", "Tank",
                    [("A", 312.0, 1.4e6, 1.0, PROPANE, 0.0), ("B", 247.5, 2e5, 3.0, PROPANE, 0.5)],
                    [("C", 247.5, 2e5, 4.0, PROPANE, 0.48)])
    mod = load_module(convert_file(path).code)
    m = mod.build_model()
    mod.set_specifications(m)
    empty = []
    monkeypatch.setattr(rt, "_quiet_solve", lambda block, options=None: empty.extend(
        v.name for v in block.component_data_objects(pyo.Var) if v.value is None) or True)
    assert mod.initialize(m) == [] and empty == []


def test_saturated_outlet_saved_with_a_trace_of_liquid(tmp_path):
    """DWSIM stores 0.9995 for a specified vapour fraction of 1: the next unit must receive the 1."""
    s = fixture.stream
    streams = [s("MAT-1", "A", 238.0, P_LOW, 1.0, PROPANE, 0.0), s("MAT-2", "B", 242.777, P_LOW, 1.0, PROPANE, 0.9995),
               s("MAT-3", "C", 260.0, P_LOW, 1.0, PROPANE, 1.0)]
    units = [
        fixture.unit("HT-1", "BOIL", "Heater", ["MAT-1"], ["MAT-2"], CalcMode="OutletVaporFraction",
                     OutletVaporFraction=1.0, DeltaP=0.0, Eficiencia=100),
        fixture.unit("HT-2", "SUPER", "Heater", ["MAT-2"], ["MAT-3"], CalcMode="OutletTemperature",
                     OutletTemperature=260.0, DeltaP=0.0, Eficiencia=100),
    ]
    path = fixture.write(tmp_path / "s.dwxmz", streams, units, compounds=("Propane",))
    c = convert_file(path)
    assert not any("the unit upstream does not provide it" in n for n in c.notes)
    v = validate(c, keep_model=True)
    assert v.optimal and v.degrees_of_freedom == 0
    p, fs = fluid(path), v.model.fs
    duty = p.enthalpy(260.0, P_LOW, "Vap") - p.enthalpy(238.0, P_LOW, "Liq")
    assert pyo.value(fs.u_BOIL.heat_duty[0] + fs.u_SUPER.heat_duty[0]) == pytest.approx(duty, rel=1e-6)


@pytest.mark.parametrize("before, after", [(0.3, 0.0), (0.0, 0.3)])
def test_recycle_block_with_different_phases_on_its_sides(tmp_path, before, after):
    """Same temperature and flow, but half the latent heat is missing: the loop has to stay closed."""
    s = fixture.stream
    streams = [s("MAT-1", "A", 242.777, P_LOW, F, PROPANE, 0.6), s("MAT-2", "B", 242.777, P_LOW, F, PROPANE, before),
               s("MAT-3", "C", 242.777, P_LOW, F, PROPANE, after)]
    units = [
        fixture.unit("CL-1", "COND", "Cooler", ["MAT-1"], ["MAT-2"], CalcMode="OutletVaporFraction",
                     OutletVaporFraction=before, DeltaP=0.0, Eficiencia=100),
        fixture.unit("RC-1", "REC", "Recycle", ["MAT-2"], ["MAT-3"]),
        fixture.unit("HT-1", "EVAP", "Heater", ["MAT-3"], ["MAT-1"], CalcMode="OutletVaporFraction",
                     OutletVaporFraction=0.6, DeltaP=0.0, Eficiencia=100),
    ]
    c = convert_file(fixture.write(tmp_path / "r.dwxmz", streams, units, compounds=("Propane",)))
    assert any("recycle block 'REC' is not converged" in n and f"{after - before:+.3f} vapour fraction" in n
               for n in c.notes)
    v = validate(c, keep_model=True)
    assert v.optimal and v.degrees_of_freedom == 0
    fs = v.model.fs
    assert pyo.value(fs.u_COND.heat_duty[0]) < -1e4
    assert pyo.value(fs.u_EVAP.heat_duty[0]) == pytest.approx(-pyo.value(fs.u_COND.heat_duty[0]), rel=1e-6)


def _boiler_and_valve(tmp_path):
    """Heater to 40 % vapour, then a valve; returns (conversion, fluid, enthalpy of the feed)."""
    s = fixture.stream
    streams = [s("MAT-1", "A", 262.0, 5e5, 1.0, PROPANE, 0.0), s("MAT-2", "B", 274.6, 5e5, 1.0, PROPANE, 0.4),
               s("MAT-3", "C", 242.777, P_LOW, 1.0, PROPANE, 0.5)]
    units = [
        fixture.unit("HT-1", "BOIL", "Heater", ["MAT-1"], ["MAT-2"], CalcMode="HeatAdded", DeltaQ=8.0, DeltaP=0.0,
                     Eficiencia=100),
        fixture.unit("VA-1", "VALVE", "Valve", ["MAT-2"], ["MAT-3"], CalcMode="OutletPressure", OutletPressure=P_LOW),
    ]
    path = fixture.write(tmp_path / "bv.dwxmz", streams, units, compounds=("Propane",))
    p = fluid(path)
    return convert_file(path), p, p.enthalpy(262.0, 5e5, "Liq")


def test_phases_can_be_edited_in_the_generated_script(tmp_path):
    """What the table and the warning tell the user to do, also for a stream between two units."""
    from dwsim2idaes import runtime as rt
    from dwsim2idaes.api import load_module
    c, p, h = _boiler_and_valve(tmp_path)
    assert c.code.count(": ('two-phase'") == 3
    mod = load_module(c.code.replace(": ('two-phase'", ": ('vapour'"))
    m = mod.build_model()
    mod.set_specifications(m)
    m.fs.u_BOIL.heat_duty.fix(25e3)
    rt.check_dof(m)
    mod.initialize(m)
    assert rt._ok(rt.solve(m)) and pf.check_regimes(m) == []
    assert pyo.value(m.fs.u_VALVE.outlet.temperature[0]) == pytest.approx(p.state(P_LOW, h + 25e3)[1], abs=1e-4)


def test_analyses_do_not_accept_a_point_outside_its_phase(tmp_path):
    """IPOPT converges, but to a vapour that does not exist: no result for the sweep table."""
    from dwsim2idaes import grid_sweep, optimize_flowsheet
    path = one_unit(tmp_path / "b.dwxmz", "Heater", [("A", 230.0, P_LOW, 1.0, PROPANE, 0.0)],
                    [("B", 260.0, P_LOW, 1.0, PROPANE, 1.0)], CalcMode="HeatAdded", DeltaQ=22.8, DeltaP=0.0,
                    Eficiencia=100)
    m = validate(convert_file(path), keep_model=True).model
    grid = grid_sweep(m, {"q": ("u_UNIT.heat_duty", [23e3, 18e3, 22e3])}, {"T": "u_UNIT.outlet.temperature"})
    assert [r["optimal"] for r in grid.rows] == [True, False, True]
    assert "was built for a vapour pure fluid" in grid.rows[1]["status"]
    assert grid.rows[1]["outputs"]["T"] != grid.rows[1]["outputs"]["T"]          # NaN
    r = optimize_flowsheet(m, lambda m: m.fs.u_UNIT.heat_duty[0],
                           {"q": ("u_UNIT.heat_duty", 18e3, 23e3)})
    assert not r.optimal and "pure fluid" in r.status


def test_a_stream_that_is_no_longer_pure_is_reported(tmp_path, caplog):
    """The package of the unit has one compound; other compounds that arrive would vanish."""
    from dwsim2idaes import runtime as rt
    s = fixture.stream
    streams = [s("MAT-1", "A", 230.0, P_LOW, 1.0, PROPANE, 0.0), s("MAT-2", "B", 242.777, P_LOW, 1.0, PROPANE, 0.4),
               s("MAT-3", "G", 300.0, P_LOW, 1.0, {"Methane": 1.0}, 1.0),
               s("MAT-4", "H", 310.0, P_LOW, 1.0, {"Methane": 1.0}, 1.0)]
    units = [
        fixture.unit("HT-1", "BOIL", "Heater", ["MAT-1"], ["MAT-2"], CalcMode="HeatAdded", DeltaQ=9.0, DeltaP=0.0,
                     Eficiencia=100),
        fixture.unit("HT-2", "GAS", "Heater", ["MAT-3"], ["MAT-4"], CalcMode="OutletTemperature",
                     OutletTemperature=310.0, DeltaP=0.0, Eficiencia=100),
    ]
    m = validate(convert_file(fixture.write(tmp_path / "p.dwxmz", streams, units)), keep_model=True).model
    assert pf.invalid_states(m) == []
    x = m.fs.u_BOIL.inlet.mole_frac_comp
    x[0, "Methane"].fix(0.3)
    x[0, "Propane"].fix(0.7)
    with caplog.at_level(logging.WARNING, logger="dwsim2idaes"):
        rt.solve(m)
    assert "receives a mole fraction of only 0.7" in caplog.text


# ---------------------------------------------------------------------------
# SteamTables
# ---------------------------------------------------------------------------
WATER = {"Water": 1.0}
MW = 18.015268e-3              # kg/mol
# saturated and superheated steam from the published steam tables, kJ/kg and kJ/kg/K
HF_10KPA, HG_10KPA, SF_10KPA, SG_10KPA, TSAT_10KPA = 191.81, 2583.9, 0.6492, 8.1488, 318.96
H_20BAR_350C, S_20BAR_350C = 3137.7, 6.9583


def rankine_cycle(path):
    s = fixture.stream
    streams = [
        s("MAT-1", "CONDENSATE", TSAT_10KPA, 1e4, 100.0, WATER, 0.0),
        s("MAT-2", "FEEDWATER", 319.1, 2e6, 100.0, WATER, 0.0),
        s("MAT-3", "STEAM", 623.15, 2e6, 100.0, WATER, 1.0),
        s("MAT-4", "EXHAUST", TSAT_10KPA, 1e4, 100.0, WATER, 0.92),
    ]
    units = [
        fixture.unit("PU-1", "PUMP", "Pump", ["MAT-1"], ["MAT-2"], CalcMode="OutletPressure", Pout=2e6,
                     Eficiencia=80),
        fixture.unit("HT-1", "BOILER", "Heater", ["MAT-2"], ["MAT-3"], CalcMode="OutletTemperature",
                     OutletTemperature=623.15, DeltaP=0.0, Eficiencia=100, DeltaQ=5303.0),
        fixture.unit("EX-1", "TURBINE", "Expander", ["MAT-3"], ["MAT-4"], CalcMode="OutletPressure", POut=1e4,
                     AdiabaticEfficiency=80, ProcessPath="Adiabatic", DeltaQ=1345.0),
        fixture.unit("CL-1", "CONDENSER", "Cooler", ["MAT-4"], ["MAT-1"], CalcMode="OutletVaporFraction",
                     OutletVaporFraction=0.0, DeltaP=0.0, Eficiencia=100, DeltaQ=3962.0),
    ]
    return fixture.write(path, streams, units, compounds=("Water",), package="SteamTables")


def test_steam_tables_convert_without_phase_assumptions(tmp_path):
    c = convert_file(rankine_cycle(tmp_path / "r.dwxmz"))
    assert c.thermo["model"] == "IAPWS95" and len(c.units) == 4 and not c.cut_units
    assert "m.fs.props_steam = st.steam_properties()" in c.code
    assert "GenericParameterBlock(**" not in c.code and "PURE_STATES" not in c.code
    assert "st.fix_temperature(u.control_volume.properties_out, 623.15, phase='vapour')" in c.code
    assert "st.close_loop(" in c.code


def test_steam_tables_need_water(tmp_path):
    path = one_unit(tmp_path / "p.dwxmz", "Valve", [("A", 280.0, 2e6, 1.0, PROPANE, 0.0)],
                    [("B", 280.0, 1.5e6, 1.0, PROPANE, 0.0)], package="SteamTables")
    with pytest.raises(ConversionError, match="describes water"):
        convert_file(path)


def test_unit_without_a_property_package_next_to_steam(tmp_path):
    """A unit whose package id is missing in the file gets the one the first unit uses, here SteamTables."""
    s = fixture.stream
    streams = [
        s("MAT-a", "A", 300.0, 1e6, 1.0, WATER, 0.0, pkg="PP-steam"),
        s("MAT-b", "B", 350.0, 1e6, 1.0, WATER, 0.0, pkg="PP-steam"),
        s("MAT-c", "C", 238.0, P_LOW, 1.0, PROPANE, 0.0, pkg="gone"),
        s("MAT-d", "D", 242.777, P_LOW, 1.0, PROPANE, 0.4, pkg="gone"),
    ]
    units = [
        fixture.unit("HT-1", "HEAT", "Heater", ["MAT-a"], ["MAT-b"], pkg="PP-steam", CalcMode="OutletTemperature",
                     OutletTemperature=350.0, DeltaP=0.0, Eficiencia=100),
        fixture.unit("HT-2", "BOIL", "Heater", ["MAT-c"], ["MAT-d"], pkg="gone", CalcMode="HeatAdded", DeltaQ=8.0,
                     DeltaP=0.0, Eficiencia=100),
    ]
    path = fixture.write(tmp_path / "n.dwxmz", streams, units, compounds=("Propane", "Water"),
                         extra_packages=[dict(id="PP-steam", kind="SteamTables")])
    with pytest.raises(ConversionError, match="'SteamTables' describes pure water, but the streams 'C', 'D'"):
        convert_file(path)
    assert convert_file(path, cut_unsupported=True).cut_units == ["BOIL"]


def test_rankine_cycle_agrees_with_the_steam_tables(tmp_path):
    v = validate(convert_file(rankine_cycle(tmp_path / "r.dwxmz")), keep_model=True)
    assert v.optimal and v.degrees_of_freedom == 0 and not v.init_failed
    fs, m = v.model.fs, 100.0 * MW                                   # kg/s
    x_iso = (S_20BAR_350C - SF_10KPA) / (SG_10KPA - SF_10KPA)
    h_iso = HF_10KPA + x_iso * (HG_10KPA - HF_10KPA)
    work = 0.8 * (h_iso - H_20BAR_350C) * m * 1e3
    assert pyo.value(fs.u_TURBINE.work_mechanical[0]) == pytest.approx(work, rel=2e-4)
    exhaust = next(r for r in v.streams if r["stream"] == "EXHAUST")
    x_out = (H_20BAR_350C + work / m / 1e3 - HF_10KPA) / (HG_10KPA - HF_10KPA)
    assert exhaust["vf_idaes"] == pytest.approx(x_out, abs=2e-4)
    assert exhaust["T_idaes"] == pytest.approx(TSAT_10KPA, abs=0.01)
    assert pyo.value(fs.u_CONDENSER.heat_duty[0]) == pytest.approx(
        -m * 1e3 * x_out * (HG_10KPA - HF_10KPA), rel=2e-4)
    pump = 2e6 * (1 - 0.005) * 1.0103e-3 / 0.8 * m                    # v dP / efficiency, W
    assert pyo.value(fs.u_PUMP.work_mechanical[0]) == pytest.approx(pump, rel=3e-3)
    assert all(r["dx_max"] == 0.0 for r in v.streams)


def test_wet_steam_through_splitter_valve_and_mixer(tmp_path):
    """Temperature says nothing about wet steam; enthalpy has to pass every connection."""
    s = fixture.stream
    streams = [
        s("MAT-a", "A", 453.04, 1e6, 10.0, WATER, 0.6), s("MAT-b", "B", 453.04, 1e6, 4.0, WATER, 0.6),
        s("MAT-c", "C", 453.04, 1e6, 6.0, WATER, 0.6), s("MAT-d", "D", 372.76, 1e5, 4.0, WATER, 0.7),
        s("MAT-e", "E", 372.76, 1e5, 10.0, WATER, 0.7),
    ]
    units = [
        fixture.unit("SP-1", "SPLIT", "Splitter", ["MAT-a"], ["MAT-b", "MAT-c"], OperationMode="SplitRatios",
                     Ratios=[0.4, 0.6], SplitRatios=[0.4, 0.6]),
        fixture.unit("VA-1", "VALVE", "Valve", ["MAT-b"], ["MAT-d"], CalcMode="OutletPressure", OutletPressure=1e5),
        fixture.unit("MX-1", "MIX", "Mixer", ["MAT-d", "MAT-c"], ["MAT-e"], PressureCalculation="Minimum"),
    ]
    path = fixture.write(tmp_path / "w.dwxmz", streams, units, compounds=("Water",), package="SteamTables")
    v = validate(convert_file(path), keep_model=True)
    assert v.optimal and v.degrees_of_freedom == 0
    rows = {r["stream"]: r for r in v.streams}
    # steam tables: hf, hfg at 10 bar 762.68, 2014.6; at 1 bar 417.50, 2257.5 kJ/kg
    vf = (762.68 + 0.6 * 2014.6 - 417.50) / 2257.5
    assert rows["D"]["vf_idaes"] == pytest.approx(vf, abs=2e-4)
    assert rows["E"]["vf_idaes"] == pytest.approx(vf, abs=2e-4)
    assert rows["B"]["vf_idaes"] == pytest.approx(0.6, abs=1e-6)
    assert rows["E"]["T_idaes"] == pytest.approx(372.76, abs=0.01)


def steam_heats_propane(path):
    """Heat exchanger with steam tables on one side and Peng-Robinson on the other."""
    s = fixture.stream
    streams = [
        s("MAT-s", "LPS", 423.15, 4e5, 2.0, WATER, 1.0, pkg="PP-steam"),
        s("MAT-w", "WET", 416.76, 4e5, 2.0, WATER, 0.7, pkg="PP-steam"),
        s("MAT-c", "C3IN", 280.0, 2e6, 5.0, PROPANE, 0.0), s("MAT-h", "C3OUT", 320.0, 2e6, 5.0, PROPANE, 0.0),
    ]
    units = [fixture.unit("HX-1", "HX", "HeatExchanger", ["MAT-s", "MAT-c"], ["MAT-w", "MAT-h"],
                          CalculationMode="CalcTempHotOut", ColdSideOutletTemperature=320.0, Area=5.0,
                          FlowDir="CounterCurrent")]
    return fixture.write(path, streams, units, compounds=("Propane", "Water"),
                         extra_packages=[dict(id="PP-steam", kind="SteamTables")])


def test_steam_on_one_side_of_an_exchanger(tmp_path):
    path = steam_heats_propane(tmp_path / "hx.dwxmz")
    v = validate(convert_file(path), keep_model=True)
    assert v.optimal and v.degrees_of_freedom == 0 and not v.init_failed
    fs = read_flowsheet(path)
    c3 = pf.PureFluid(thermo_spec(fs, fs.packages["PP-test"], ["Propane"]), "Propane")
    q = 5.0 * (c3.enthalpy(320.0, 2e6, "Liq") - c3.enthalpy(280.0, 2e6, "Liq"))
    wet = next(r for r in v.streams if r["stream"] == "WET")
    # steam tables: 4 bar, 150 C: 2752.8 kJ/kg; saturated 604.65 + x * 2133.4 kJ/kg
    x = (2752.8 - q / (2.0 * MW) / 1e3 - 604.65) / 2133.4
    assert wet["vf_idaes"] == pytest.approx(x, abs=1e-3)
    assert pyo.value(v.model.fs.u_HX.heat_duty[0]) == pytest.approx(q, rel=1e-6)


def test_water_passes_to_another_property_package(tmp_path):
    """As in DWSIM, temperature and pressure cross the boundary, not enthalpy."""
    s = fixture.stream
    streams = [
        s("MAT-a", "A", 300.0, 5e5, 3.0, WATER, 0.0, pkg="PP-steam"),
        s("MAT-b", "B", 350.0, 5e5, 3.0, WATER, 0.0, pkg="PP-steam"),
        s("MAT-c", "C", 330.0, 5e5, 3.0, WATER, 0.0),
    ]
    units = [
        fixture.unit("HT-1", "HEAT", "Heater", ["MAT-a"], ["MAT-b"], pkg="PP-steam", CalcMode="OutletTemperature",
                     OutletTemperature=350.0, DeltaP=0.0, Eficiencia=100),
        fixture.unit("CL-1", "COOL", "Cooler", ["MAT-b"], ["MAT-c"], CalcMode="OutletTemperature",
                     OutletTemperature=330.0, DeltaP=0.0, Eficiencia=100),
    ]
    path = fixture.write(tmp_path / "x.dwxmz", streams, units, compounds=("Propane", "Water"), package="Raoult",
                         extra_packages=[dict(id="PP-steam", kind="SteamTables")])
    c = convert_file(path)
    assert any("'B' passes from one property package to another" in n for n in c.notes)
    v = validate(c, keep_model=True)
    assert v.optimal and v.degrees_of_freedom == 0
    assert pyo.value(v.model.fs.u_COOL.inlet.temperature[0]) == pytest.approx(350.0, abs=1e-4)
    # steam tables: 322.2 and 113.0 kJ/kg at 5 bar
    assert pyo.value(v.model.fs.u_HEAT.heat_duty[0]) == pytest.approx(3.0 * MW * (322.2 - 113.0) * 1e3, rel=2e-3)


for _name in ("test_refrigeration_loop_solves", "test_flash_and_feed_of_a_boiling_fluid",
              "test_splitter_keeps_the_quality", "test_exchanger_boils_propane_against_a_gas_mixture",
              "test_expander_into_the_two_phase_region", "test_wet_pure_stream_enters_a_mixture",
              "test_a_state_that_leaves_its_regime_is_reported", "test_closed_loop_without_a_pressure_level",
              "test_loop_closed_through_a_heat_exchanger",
              "test_dry_turbine_with_a_wet_isentropic_point", "test_every_variable_of_a_mixer_has_a_starting_value",
              "test_saturated_outlet_saved_with_a_trace_of_liquid",
              "test_recycle_block_with_different_phases_on_its_sides",
              "test_phases_can_be_edited_in_the_generated_script",
              "test_analyses_do_not_accept_a_point_outside_its_phase",
              "test_a_stream_that_is_no_longer_pure_is_reported",
              "test_rankine_cycle_agrees_with_the_steam_tables",
              "test_wet_steam_through_splitter_valve_and_mixer", "test_steam_on_one_side_of_an_exchanger",
              "test_water_passes_to_another_property_package"):
    for _mark in solve:
        globals()[_name] = _mark(globals()[_name])

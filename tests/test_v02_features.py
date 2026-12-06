"""Comprehensive tests for dwsim2idaes 0.2.0 features.

Covers:
  - SRK upstream ASL Hessian crash fix + CubicComplementarityVLE
  - PengRobinson1978 (PR78) heavy-acentric branch
  - NRTL, UNIQUAC, and Wilson activity-coefficient property packages
  - Multi-property-package flowsheets
  - Analytic dpsat_dT, ChEDL Thermo / CoolProp Cp, and Pitzer Hvap fallback
  - ComponentSeparator, OrificePlate, Tank, Pipe, Reactor_Conversion
  - Adjust and Spec controller translation (--translate-controllers)
  - Equation-oriented parametric_sweep, sensitivity_analysis, optimize_flowsheet
  - Topology export (Mermaid, DOT, HTML report) and new CLI subcommands
"""
from __future__ import annotations

import json
import math

import pyomo.environ as pyo
import pytest

import fixture
from dwsim2idaes import (
    SUPPORTED_PACKAGES,
    SUPPORTED_UNITS,
    __version__,
    convert,
    convert_file,
    load_module,
    optimize_flowsheet,
    parametric_sweep,
    read_flowsheet,
    sensitivity_analysis,
    to_dot,
    to_html_report,
    to_mermaid,
    validate,
)
from dwsim2idaes import correlations as corr, thermo as th
from dwsim2idaes.cli import main


def _has_ipopt() -> bool:
    from idaes.core.solvers import get_solver
    return bool(get_solver().available(exception_flag=False))


need_ipopt = pytest.mark.skipif(not _has_ipopt(), reason="ipopt is not available")


# ---------------------------------------------------------------------------
# 1. Version, metadata, correlations & analytic derivatives
# ---------------------------------------------------------------------------
def test_version_and_registries():
    assert __version__ == "0.2.0"
    for pkg in ("PengRobinson", "PengRobinson1978", "SRK", "Raoult", "NRTL", "UNIQUAC", "Wilson"):
        assert pkg in SUPPORTED_PACKAGES
    for u in ("ComponentSeparator", "OrificePlate", "Tank", "Pipe", "Reactor_Conversion"):
        assert u in SUPPORTED_UNITS


def test_analytic_dpsat_dT_matches_high_order_fd():
    cases = [
        ("eq101", {"form": "eq", "eq": 101, "c": [39.98844, -1337.308, -3.580049, 3.20698e-5, 2.0], "scale": 1.0}, 140.0, 190.56, 4.599e6, 0.011),
        ("eq10", {"form": "eq", "eq": 10, "c": [23.2, 3816.44, -46.13, 0.0, 0.0], "scale": 1.0}, 350.0, 647.1, 22.064e6, 0.344),
        ("eq115", {"form": "eq", "eq": 115, "c": [40.0, -3500.0, -4.0, 1e-6, 1e3], "scale": 1.0}, 300.0, 500.0, 4e6, 0.2),
        ("eq119", {"form": "eq", "eq": 119, "c": [-3000.0, 35.0, 1e-3, -1e-6, -3.0], "scale": 1.0}, 300.0, 500.0, 4e6, 0.2),
        ("eq208", {"form": "eq", "eq": 208, "c": [8.07, 1730.63, -39.724, 0.0, 0.0], "scale": 133.322}, 350.0, 647.1, 22.064e6, 0.344),
        ("lee_kesler", {"form": "lee_kesler"}, 140.0, 190.56, 4.599e6, 0.011),
    ]
    h = 1e-5
    for name, spec, T, tc, pc, w in cases:
        analytic = corr.dpsat_dT_value(spec, T, tc, pc, w)
        fd = (corr.psat_value(spec, T + h, tc, pc, w) - corr.psat_value(spec, T - h, tc, pc, w)) / (2 * h)
        assert analytic == pytest.approx(fd, rel=1e-7), f"mismatch on {name}"


def test_chedl_coolprop_cp_and_pitzer_hvap():
    # ChEDL Thermo / CoolProp store kJ/(kg*K): multiplying by mw gives J/(mol*K)
    spec = corr.cp_ig_spec("ChEDL Thermo", "2", [1.5, 0.002, 0.0, 0.0, 0.0], mw=44.0)
    assert corr.cp_ig_value(spec, 300.0) == pytest.approx((1.5 + 0.002 * 300.0) * 44.0)
    spec_cp = corr.cp_ig_spec("CoolProp", "1", [2.1, 0.0, 0.0, 0.0, 0.0], mw=18.015)
    assert corr.cp_ig_value(spec_cp, 350.0) == pytest.approx(2.1 * 18.015)
    # Pitzer Hvap fallback for methane at NBP (111.66 K -> textbook ~8.17 kJ/mol)
    hv_spec = corr.hvap_spec("User", "", [0, 0, 0, 0, 0], allow_pitzer=True, omega=0.011)
    assert hv_spec["form"] == "pitzer"
    assert corr.hvap_value(hv_spec, 111.66, 190.56) == pytest.approx(8170.0, rel=0.05)


# ---------------------------------------------------------------------------
# 2. SRK crash fix + PR78 + NRTL / UNIQUAC / Wilson (real IPOPT solves!)
# ---------------------------------------------------------------------------
@pytest.mark.solve
@need_ipopt
@pytest.mark.parametrize("pkg", ["SRK", "PengRobinson1978"])
def test_srk_and_pr78_flash_solve_crash_free(tmp_path, pkg):
    path = fixture.write(
        tmp_path / f"{pkg}.dwxmz",
        [
            fixture.stream("MAT-feed", "FEED", 300.0, 2.0e6, 10.0, {"Methane": 0.6, "Propane": 0.4}, 1.0),
            fixture.stream("MAT-s2", "S2", 230.0, 1.95e6, 10.0, {"Methane": 0.6, "Propane": 0.4}, 0.55),
            fixture.stream("MAT-vap", "VAP", 230.0, 1.95e6, 5.5, {"Methane": 0.93, "Propane": 0.07}, 1.0),
            fixture.stream("MAT-liq", "LIQ", 230.0, 1.95e6, 4.5, {"Methane": 0.20, "Propane": 0.80}, 0.0),
        ],
        [
            fixture.unit("COOL-1", "COOLER", "Cooler", ["MAT-feed"], ["MAT-s2"],
                         CalcMode="OutletTemperature", OutletTemperature=230.0, DeltaP=50000, Eficiencia=100),
            fixture.unit("FLASH-1", "FLASH", "Vessel", ["MAT-s2"], ["MAT-vap", "MAT-liq"]),
        ],
        kij={("Methane", "Propane"): 0.0119},
        package=pkg,
    )
    conv = convert_file(path)
    v = validate(conv, keep_model=True)
    assert v.optimal and v.degrees_of_freedom == 0 and not v.init_failed
    vap_f = pyo.value(v.model.fs.u_FLASH.vap_outlet.flow_mol[0])
    liq_f = pyo.value(v.model.fs.u_FLASH.liq_outlet.flow_mol[0])
    assert vap_f + liq_f == pytest.approx(10.0, rel=1e-7)
    assert 0.4 < vap_f / 10.0 < 0.7


@pytest.mark.solve
@need_ipopt
@pytest.mark.parametrize("pkg,flash_T", [("NRTL", 355.5), ("UNIQUAC", 358.0), ("Wilson", 355.5)])
def test_activity_coefficient_packages_solve(tmp_path, pkg, flash_T):
    path = fixture.ethanol_water_flash(tmp_path / f"{pkg}.dwxmz", package=pkg, flash_T=flash_T)
    conv = convert_file(path)
    assert conv.thermo["model"] == pkg
    v = validate(conv, keep_model=True)
    assert v.optimal and v.degrees_of_freedom == 0
    m = v.model
    vf = pyo.value(m.fs.u_FLASH.vap_outlet.flow_mol[0]) / 10.0
    y_etoh = pyo.value(m.fs.u_FLASH.vap_outlet.mole_frac_comp[0, "Ethanol"])
    x_etoh = pyo.value(m.fs.u_FLASH.liq_outlet.mole_frac_comp[0, "Ethanol"])
    assert 0.05 < vf < 0.95
    assert y_etoh > x_etoh  # ethanol is more volatile than water at x=0.35


@pytest.mark.solve
@need_ipopt
def test_multi_property_package_heat_exchanger(tmp_path):
    # Hot side: PengRobinson gas; Cold side: NRTL ethanol-water liquid
    z_gas = {"Methane": 0.95, "Propane": 0.05, "Ethanol": 0.0, "Water": 0.0}
    z_liq = {"Methane": 0.0, "Propane": 0.0, "Ethanol": 0.35, "Water": 0.65}
    streams = [
        fixture.stream("MAT-h1", "HOT_IN", 420.0, 2.0e6, 12.0, z_gas, 1.0, pkg="PP-PR"),
        fixture.stream("MAT-h2", "HOT_OUT", 370.0, 1.98e6, 12.0, z_gas, 1.0, pkg="PP-PR"),
        fixture.stream("MAT-c1", "COLD_IN", 300.0, 2.0e5, 8.0, z_liq, 0.0, pkg="PP-NRTL"),
        fixture.stream("MAT-c2", "COLD_OUT", 340.0, 1.95e5, 8.0, z_liq, 0.0, pkg="PP-NRTL"),
    ]
    units = [
        fixture.unit(
            "HX-1", "HX", "HeatExchanger",
            ["MAT-h1", "MAT-c1"], ["MAT-h2", "MAT-c2"],
            pkg="PP-PR",
            CalculationMode="CalcTempHotOut",
            ColdSideOutletTemperature=340.0,
            Area=5.0,
            HotSidePressureDrop=20000.0,
            ColdSidePressureDrop=5000.0,
            FlowDir="CounterCurrent",
        ),
    ]
    path = fixture.write(
        tmp_path / "multi.dwxmz",
        streams, units,
        compounds=("Methane", "Propane", "Ethanol", "Water"),
        package="PengRobinson",
        kij={("Methane", "Propane"): 0.0119},
        extra_packages=[
            {"id": "PP-PR", "kind": "PengRobinson", "tag": "PR_Gas",
             "kij": {("Methane", "Propane"): 0.0119}},
            {"id": "PP-NRTL", "kind": "NRTL", "tag": "NRTL_Liq",
             "nrtl": {("Ethanol", "Water"): dict(A12=-109.63, A21=1332.31, B12=0.0, B21=0.0, C12=0.0, C21=0.0, alpha12=0.3031)}},
        ],
    )
    conv = convert_file(path)
    assert len(conv.thermo_packages) == 2
    assert "THERMO_PACKAGES" in conv.code
    v = validate(conv, keep_model=True)
    assert v.optimal and v.degrees_of_freedom == 0
    hx = v.model.fs.u_HX
    assert pyo.value(hx.cold_side_outlet.temperature[0]) == pytest.approx(340.0)
    assert pyo.value(hx.hot_side.heat[0] + hx.cold_side.heat[0]) == pytest.approx(0.0, abs=1e-2)


# ---------------------------------------------------------------------------
# 3. New Unit Operations: ComponentSeparator, OrificePlate, Tank, Pipe, Reactor_Conversion
# ---------------------------------------------------------------------------
@pytest.mark.solve
@need_ipopt
def test_component_separator_orifice_tank_pipe(tmp_path):
    zg = {"Methane": 0.70, "Propane": 0.30}
    streams = [
        fixture.stream("MAT-1", "S1", 320.0, 2.5e6, 10.0, zg, 1.0),
        fixture.stream("MAT-2", "S2", 315.0, 2.0e6, 10.0, zg, 1.0),
        fixture.stream("MAT-3", "S3", 310.0, 1.9e6, 10.0, zg, 1.0),
        fixture.stream("MAT-4", "S4", 310.0, 1.85e6, 10.0, zg, 1.0),
        fixture.stream("MAT-5", "TOP", 310.0, 1.85e6, 6.6, {"Methane": 6.3 / 6.6, "Propane": 0.3 / 6.6}, 1.0),
        fixture.stream("MAT-6", "BOT", 310.0, 1.85e6, 3.4, {"Methane": 0.7 / 3.4, "Propane": 2.7 / 3.4}, 1.0),
    ]
    units = [
        fixture.unit("ORIF-1", "ORIF", "OrificePlate", ["MAT-1"], ["MAT-2"], OverallPressureDrop=5e5),
        fixture.unit("PIPE-1", "PIPE", "Pipe", ["MAT-2"], ["MAT-3"], CalculateHeatBalance="true", DeltaQ=-1.5),
        fixture.unit("TANK-1", "TANK", "Tank", ["MAT-3"], ["MAT-4"], DeltaP=5e4, DeltaQ=0.0),
        fixture.unit(
            "CSEP-1", "CSEP", "ComponentSeparator", ["MAT-4"], ["MAT-5", "MAT-6"],
            SpecifiedStreamIndex="0",
            SeparationSpecs=[
                {"ID": "1", "CompID": "Methane", "SepSpec": "PercentInletMolarFlow", "SpecUnit": "%", "SpecValue": "90"},
                {"ID": "2", "CompID": "Propane", "SepSpec": "PercentInletMolarFlow", "SpecUnit": "%", "SpecValue": "10"},
            ],
        ),
    ]
    path = fixture.write(tmp_path / "new_units.dwxmz", streams, units, kij={("Methane", "Propane"): 0.0119})
    conv = convert_file(path)
    assert len(conv.units) == 4
    v = validate(conv, keep_model=True)
    assert v.optimal and v.degrees_of_freedom == 0
    m = v.model
    assert pyo.value(m.fs.u_ORIF.outlet.pressure[0]) == pytest.approx(2.0e6)
    assert pyo.value(m.fs.u_PIPE.outlet.pressure[0]) == pytest.approx(1.9e6)
    assert pyo.value(m.fs.u_TANK.outlet.pressure[0]) == pytest.approx(1.85e6)
    # Verify exact component recovery in ComponentSeparator: 90% of 7 mol/s CH4 = 6.3, 10% of 3 mol/s C3H8 = 0.3
    top = m.fs.u_CSEP.outlet_1
    assert pyo.value(top.flow_mol[0] * top.mole_frac_comp[0, "Methane"]) == pytest.approx(6.3, rel=1e-6)
    assert pyo.value(top.flow_mol[0] * top.mole_frac_comp[0, "Propane"]) == pytest.approx(0.3, rel=1e-6)


@pytest.mark.solve
@need_ipopt
def test_conversion_reactor_pdh_solves(tmp_path):
    path = fixture.conversion_reactor_flowsheet(tmp_path / "pdh.dwxmz", mode="Isothermic", conv_pct=60.0)
    conv = convert_file(path)
    assert "StoichiometricReactor" in conv.code and "GenericReactionParameterBlock" in conv.code
    v = validate(conv, keep_model=True)
    assert v.optimal and v.degrees_of_freedom == 0
    m = v.model
    out = m.fs.u_PDH_REACTOR.outlet
    assert pyo.value(out.flow_mol[0]) == pytest.approx(15.4, rel=1e-6)
    assert pyo.value(out.flow_mol[0] * out.mole_frac_comp[0, "Propane"]) == pytest.approx(3.6, rel=1e-6)
    assert pyo.value(out.flow_mol[0] * out.mole_frac_comp[0, "Propylene"]) == pytest.approx(5.9, rel=1e-6)
    assert pyo.value(out.temperature[0]) == pytest.approx(850.0, rel=1e-6)
    # Endothermic reaction (+124.3 kJ/mol * 5.4 mol/s = +671.22 kW) requires positive heat input
    assert pyo.value(m.fs.u_PDH_REACTOR.heat_duty[0]) > 6.0e5


# ---------------------------------------------------------------------------
# 4. Adjust controller translation (--translate-controllers)
# ---------------------------------------------------------------------------
@pytest.mark.solve
@need_ipopt
def test_adjust_controller_translation(tmp_path):
    zg = {"Methane": 0.95, "Propane": 0.05}
    streams = [
        fixture.stream("MAT-1", "IN", 300.0, 2.0e6, 5.0, zg, 1.0),
        fixture.stream("MAT-2", "MID", 360.0, 2.0e6, 5.0, zg, 1.0),
        fixture.stream("MAT-3", "OUT", 355.0, 1.0e6, 5.0, zg, 1.0),
    ]
    units = [
        fixture.unit("HT-1", "HEATER", "Heater", ["MAT-1"], ["MAT-2"],
                     CalcMode="OutletTemperature", OutletTemperature=360.0, DeltaP=0.0, Eficiencia=100),
        fixture.unit("VL-1", "VALVE", "Valve", ["MAT-2"], ["MAT-3"],
                     CalcMode="OutletPressure", OutletPressure=1.0e6),
        # Adjust heater outlet temperature so valve outlet stream temperature hits 370 K!
        fixture.unit(
            "ADJ-1", "ADJ_T", "Adjust", [], [],
            AdjustValue="370.0",
            ManipulatedObjectData={"ID": "HT-1", "Property": "OutletTemperature"},
            ControlledObjectData={"ID": "MAT-3", "Property": "Temperature"},
        ),
    ]
    path = fixture.write(tmp_path / "adj.dwxmz", streams, units, kij={("Methane", "Propane"): 0.0119})
    conv = convert_file(path, translate_controllers=True)
    assert "rt.apply_adjust(" in conv.code
    v = validate(conv, keep_model=True)
    assert v.optimal and v.degrees_of_freedom == 0
    # Valve outlet must now satisfy the Adjust setpoint T = 370 K (Joule-Thomson requires heater T > 370 K)
    assert pyo.value(v.model.fs.u_VALVE.outlet.temperature[0]) == pytest.approx(370.0, abs=1e-4)
    assert pyo.value(v.model.fs.u_HEATER.outlet.temperature[0]) > 370.0


# ---------------------------------------------------------------------------
# 5. EO Analysis: Parametric Sweep, Sensitivity Jacobian, IPOPT Optimization
# ---------------------------------------------------------------------------
@pytest.mark.solve
@need_ipopt
def test_eo_sweep_sensitivity_and_optimization(tmp_path):
    conv = convert_file(fixture.cooler_flash(tmp_path / "cf.dwxmz"))
    v = validate(conv, keep_model=True)
    assert v.optimal
    m = v.model

    # 1. Parametric sweep over cooler outlet temperature
    sweep = parametric_sweep(
        m,
        "u_COOLER.outlet.temperature",
        [215.0, 225.0, 235.0, 245.0],
        outputs={
            "Q_kW": lambda mod: mod.fs.u_COOLER.heat_duty[0] / 1000.0,
            "y_CH4": "u_FLASH.vap_outlet.mole_frac_comp[0, 'Methane']",
            "F_liq": "u_FLASH.liq_outlet.flow_mol",
        },
    )
    assert sweep.n_optimal == 4
    # Cooler temperature restored cleanly
    assert pyo.value(m.fs.u_COOLER.outlet.temperature[0]) == pytest.approx(230.0)
    # Higher temperature -> less cooling duty (less negative) and less liquid recovered
    f_liqs = [r["outputs"]["F_liq"] for r in sweep.rows]
    assert f_liqs[0] > f_liqs[-1]
    assert "u_COOLER" in sweep.format()

    # 2. Sensitivity Jacobian & elasticity
    sens = sensitivity_analysis(
        m,
        inputs={"T_cool": "u_COOLER.outlet.temperature"},
        outputs={
            "F_liq": "u_FLASH.liq_outlet.flow_mol",
            "y_CH4": "u_FLASH.vap_outlet.mole_frac_comp[0, 'Methane']",
        },
    )
    assert sens.jacobian["F_liq"]["T_cool"] < 0.0   # warming reduces liquid yield
    assert sens.jacobian["y_CH4"]["T_cool"] < 0.0   # warming reduces methane purity in vapour
    assert "Jacobian" in sens.format()

    # 3. Simultaneous EO optimization: minimize |cooling duty| (= maximize heat_duty since Q < 0)
    #    subject to vapour methane purity >= 0.945
    opt = optimize_flowsheet(
        m,
        objective=lambda mod: -mod.fs.u_COOLER.heat_duty[0] / 1000.0,
        decision_vars={"T_cool": ("u_COOLER.outlet.temperature", 200.0, 260.0)},
        constraints={
            "ch4_purity": lambda mod: mod.fs.u_FLASH.vap_outlet.mole_frac_comp[0, "Methane"] >= 0.945,
        },
        sense="minimize",
    )
    assert opt.optimal and opt.degrees_of_freedom == 1
    assert pyo.value(m.fs.u_FLASH.vap_outlet.mole_frac_comp[0, "Methane"]) == pytest.approx(0.945, abs=1e-4)
    assert opt.optimal_decisions["T_cool"] < 230.0  # tighter purity requires colder flash
    assert "EO optimization" in opt.format()


# ---------------------------------------------------------------------------
# 6. Topology export (Mermaid / DOT / HTML) & new CLI subcommands
# ---------------------------------------------------------------------------
def test_graph_html_and_new_cli_commands(tmp_path, capsys):
    p1 = fixture.cooler_flash(tmp_path / "cf1.dwxmz", outlet_T=230.0)
    p2 = fixture.cooler_flash(tmp_path / "cf2.dwxmz", outlet_T=240.0)
    fs = read_flowsheet(p1)
    conv = convert(fs)

    mmd = to_mermaid(fs, conversion=conv)
    assert mmd.startswith("flowchart LR") and "u_COOLER" in mmd and "u_FLASH" in mmd

    dot = to_dot(fs, conversion=conv)
    assert dot.startswith('digraph "cf1"') and "u_COOLER" in dot

    html_doc = to_html_report(fs, conversion=conv)
    assert "<!DOCTYPE html>" in html_doc and "COOLER" in html_doc

    assert main(["graph", p1, "--format", "mermaid"]) == 0
    assert "flowchart LR" in capsys.readouterr().out

    ir_out = tmp_path / "ir.json"
    assert main(["ir", p1, "-o", str(ir_out)]) == 0
    ir_data = json.loads(ir_out.read_text())
    assert "Methane" in ir_data["compounds"]

    assert main(["diff", p1, p2]) == 0
    diff_out = capsys.readouterr().out
    assert "+10.000" in diff_out


@pytest.mark.solve
@need_ipopt
def test_spec_controller_and_adiabatic_reactor_and_validate_html(tmp_path):
    # 1. Spec linear controller: set heater 2 outlet T = 1.0 * heater 1 outlet T + 20 K
    zg = {"Methane": 0.95, "Propane": 0.05}
    streams = [
        fixture.stream("MAT-1", "S1", 300.0, 2.0e6, 5.0, zg, 1.0),
        fixture.stream("MAT-2", "S2", 340.0, 2.0e6, 5.0, zg, 1.0),
        fixture.stream("MAT-3", "S3", 360.0, 2.0e6, 5.0, zg, 1.0),
    ]
    units = [
        fixture.unit("HT-1", "H1", "Heater", ["MAT-1"], ["MAT-2"],
                     CalcMode="OutletTemperature", OutletTemperature=340.0, DeltaP=0.0, Eficiencia=100),
        fixture.unit("HT-2", "H2", "Heater", ["MAT-2"], ["MAT-3"],
                     CalcMode="OutletTemperature", OutletTemperature=350.0, DeltaP=0.0, Eficiencia=100),
        fixture.unit(
            "SP-1", "SPEC_T", "Spec", [], [],
            Expression="X + 20",
            SourceObjectData={"ID": "HT-1", "Property": "OutletTemperature"},
            TargetObjectData={"ID": "HT-2", "Property": "OutletTemperature"},
        ),
    ]
    p_spec = fixture.write(tmp_path / "spec.dwxmz", streams, units, kij={("Methane", "Propane"): 0.0119})
    c_spec = convert_file(p_spec, translate_controllers=True)
    assert "rt.apply_spec(" in c_spec.code
    v_spec = validate(c_spec, keep_model=True)
    assert v_spec.optimal and v_spec.degrees_of_freedom == 0
    assert pyo.value(v_spec.model.fs.u_H2.outlet.temperature[0]) == pytest.approx(360.0, abs=1e-4)

    # 2. Adiabatic endothermic conversion reactor: outlet temperature must drop below 850 K!
    p_ad = fixture.conversion_reactor_flowsheet(tmp_path / "pdh_ad.dwxmz", mode="Adiabatic", conv_pct=15.0)
    v_ad = validate(convert_file(p_ad), keep_model=True)
    assert v_ad.optimal and v_ad.degrees_of_freedom == 0
    assert pyo.value(v_ad.model.fs.u_PDH_REACTOR.outlet.temperature[0]) < 850.0

    # 3. PR78 heavy-compound acentric branch (omega > 0.491 vs <= 0.491)
    class _Dummy:
        def __init__(self, w):
            self.omega = w
    assert th.func_fw_PR78(_Dummy(0.152)) == pytest.approx(0.37464 + 1.54226 * 0.152 - 0.26992 * 0.152**2)
    assert th.func_fw_PR78(_Dummy(0.643558)) == pytest.approx(
        0.379642 + 1.48503 * 0.643558 - 0.164423 * 0.643558**2 + 0.016666 * 0.643558**3
    )

    # 4. CLI validate --html
    html_out = tmp_path / "report.html"
    cf_path = fixture.cooler_flash(tmp_path / "cf_html.dwxmz")
    assert main(["validate", cf_path, "--html", str(html_out)]) == 0
    txt = html_out.read_text(encoding="utf-8")
    assert "Stream Comparison" in txt and "optimal" in txt


"""Regression tests for the v0.4.0 property-package fixes.

The K-values, activity coefficients and enthalpies called "DWSIM" below are single
numbers read from DWSIM result files; the flowsheets themselves are synthetic.
"""
import math

import pyomo.environ as pyo
import pytest
from idaes.core import FlowsheetBlock
from idaes.core.solvers import get_solver
from idaes.models.properties.modular_properties import GenericParameterBlock

import fixture
from dwsim2idaes import correlations as corr
from dwsim2idaes.reader import read_flowsheet
from dwsim2idaes.thermo import build_property_config, thermo_spec

R = 8.314462618

need_ipopt = pytest.mark.skipif(
    not get_solver().available(exception_flag=False), reason="ipopt unavailable"
)

# Tc, Pc and acentric factor as ChemSep gives them; the other constants are placeholders
_CRITICAL = {
    "Carbon dioxide": ("124-38-9", 44.0095, 304.21, 7383000.0, 0.223621),
    "Ammonia": ("7664-41-7", 17.03052, 405.4, 11353000.0, 0.256),
    "Water*": ("7732-18-5", 18.01528, 647.14, 22064000.0, 0.344),
}


def _compound(cas, mw, tc, pc, omega, **over):
    base = dict(fixture.COMPOUNDS["Hydrogen"], CAS_Number=cas, Molar_Weight=repr(mw),
                Critical_Temperature=repr(tc), Critical_Pressure=repr(pc), Acentric_Factor=repr(omega),
                VaporPressureEquation="0")
    base.update({k: str(v) for k, v in over.items()})
    return base


@pytest.fixture
def compounds(monkeypatch):
    """Register extra compounds in the synthetic compound table for one test."""
    def add(**records):
        monkeypatch.setattr(fixture, "COMPOUNDS", dict(fixture.COMPOUNDS, **records))
    return add


def _flash_file(path, z, T=300.0, P=1e6, vf=0.5, y=None, x=None, h=0.0, **kw):
    """FEED -> FLASH -> VAP / LIQ with the given stored state."""
    y, x = y or z, x or z
    streams = [
        fixture.stream("MAT-in", "FEED", T, P, 10.0, z, vf, y=y, x=x, h=h),
        fixture.stream("MAT-vap", "VAP", T, P, 10.0 * vf, y, 1.0),
        fixture.stream("MAT-liq", "LIQ", T, P, 10.0 * (1 - vf), x, 0.0),
    ]
    units = [fixture.unit("FL-1", "FLASH", "Vessel", ["MAT-in"], ["MAT-vap", "MAT-liq"])]
    return fixture.write(path, streams, units, compounds=tuple(z), **kw)


def _spec(path, edit=None):
    fs = read_flowsheet(path)
    (pkg,) = fs.packages.values()
    if edit:
        edit(fs, pkg)
    return thermo_spec(fs, pkg, list(fs.compounds)), fs


def _state(spec, T, P, z):
    m = pyo.ConcreteModel()
    m.fs = FlowsheetBlock(dynamic=False)
    m.fs.props = GenericParameterBlock(**build_property_config(spec))
    m.fs.s = m.fs.props.build_state_block([0], defined_state=True)
    b = m.fs.s[0]
    b.flow_mol.fix(1.0)
    b.temperature.fix(T)
    b.pressure.fix(P)
    for j, v in z.items():
        b.mole_frac_comp[j].fix(v)
    return m, b


def _set_phases(b, x, y):
    for j in x:
        b.mole_frac_phase_comp["Liq", j].set_value(x[j])
        b.mole_frac_phase_comp["Vap", j].set_value(y[j])


# ---------------------------------------------------------------------------
# kij stored with two values
# ---------------------------------------------------------------------------
KIJ = {("Carbon dioxide", "Water*"): 0.0063, ("Water*", "Carbon dioxide"): -0.12155,
       ("Water*", "Ammonia"): -0.2533}


def _kij_file(path, compounds, kij=KIJ):
    compounds(**{n: _compound(*v) for n, v in _CRITICAL.items()})
    return _flash_file(path, {"Carbon dioxide": 0.0858414, "Water*": 0.5452246, "Ammonia": 0.3689340}, kij=kij)


def test_kij_with_two_values_keeps_dwsim_direction(tmp_path, compounds):
    spec, _ = _spec(_kij_file(tmp_path / "k.dwxmz", compounds))
    kappa = build_property_config(spec)["parameter_data"]["PR_kappa"]
    # row i of kappa enters ln(phi_i): DWSIM takes the record "Water|CO2" for CO2
    assert kappa["Carbon_dioxide", "Water"] == -0.12155
    assert kappa["Water", "Carbon_dioxide"] == 0.0063
    # a pair stored once applies in both directions
    assert kappa["Ammonia", "Water"] == kappa["Water", "Ammonia"] == -0.2533
    assert any("two values" in n for n in spec["notes"])


def test_explicit_zero_kij_is_not_replaced_by_the_reverse_record(tmp_path, compounds):
    kij = {("Carbon dioxide", "Water*"): 0.0, ("Water*", "Carbon dioxide"): 0.12, ("Ammonia", "Water*"): 0.0}
    spec, _ = _spec(_kij_file(tmp_path / "k.dwxmz", compounds, kij))
    kappa = build_property_config(spec)["parameter_data"]["PR_kappa"]
    assert kappa["Water", "Carbon_dioxide"] == 0.0
    assert kappa["Carbon_dioxide", "Water"] == 0.12
    assert "Ammonia|Water" not in spec["kij"]           # a lone zero carries no information


@pytest.mark.solve
@need_ipopt
def test_k_values_of_a_co2_water_ammonia_flash(tmp_path, compounds):
    """K-values DWSIM computed for this state (Peng-Robinson); v0.3.1 gave 691 for CO2."""
    spec, _ = _spec(_kij_file(tmp_path / "k.dwxmz", compounds))
    x = {"Carbon_dioxide": 0.00253366837, "Water": 0.63799574, "Ammonia": 0.35947059}
    y = {"Carbon_dioxide": 0.57208731, "Water": 0.00374311, "Ammonia": 0.42416958}
    _, b = _state(spec, 303.15, 5e5, {j: 0.5 * (x[j] + y[j]) for j in x})
    _set_phases(b, x, y)
    for j in x:
        k = pyo.value(b.fug_coeff_phase_comp["Liq", j] / b.fug_coeff_phase_comp["Vap", j])
        assert k == pytest.approx(y[j] / x[j], rel=2e-5)


# ---------------------------------------------------------------------------
# Poynting factor of the activity-coefficient packages
# ---------------------------------------------------------------------------
def _ln_f_ratio(spec, on, T, P, x):
    """ln of the liquid fugacities with and without the package option."""
    out = {}
    for flag in on:
        _, b = _state(dict(spec, poynting=flag), T, P, x)
        _set_phases(b, x, x)
        out[flag] = {j: math.log(pyo.value(b.fug_phase_comp["Liq", j])) for j in x}
    return {j: out[True][j] - out[False][j] for j in x}


@pytest.mark.parametrize("package", ["NRTL", "UNIQUAC", "Wilson"])
@pytest.mark.parametrize("P", [20e5, 2e4])                 # above and below the vapour pressures
def test_poynting_factor_uses_the_absolute_pressure_difference(tmp_path, package, P):
    spec, _ = _spec(fixture.ethanol_water_flash(tmp_path / "f.dwxmz", package=package))
    assert spec["poynting"] is True                        # DWSIM's default
    T, x = 350.0, {"Ethanol": 0.3, "Water": 0.7}
    ratio = _ln_f_ratio(spec, (True, False), T, P, x)
    for j in x:
        c = spec["components"][j]
        psat = pyo.value(corr.psat_value(c["psat"], T, c["tc"], c["pc"], c["omega"]))
        v = 1.0 / pyo.value(corr.dens_liq_value(c["dens_liq"], T, c["tc"], c["pc"]))
        assert ratio[j] == pytest.approx(v * abs(P - psat) / (R * T), rel=1e-4)
        assert ratio[j] > 0.0


def test_log_and_plain_fugacity_agree(tmp_path):
    spec, _ = _spec(fixture.ethanol_water_flash(tmp_path / "f.dwxmz"))
    x = {"Ethanol": 0.3, "Water": 0.7}
    _, b = _state(spec, 350.0, 20e5, x)
    _set_phases(b, x, x)
    from dwsim2idaes.thermo import DwsimNRTL
    for j in x:
        b.log_mole_frac_phase_comp["Liq", j].set_value(math.log(x[j]))
    for j in x:
        assert pyo.value(DwsimNRTL.log_fug_phase_comp(b, "Liq", j)) == pytest.approx(
            math.log(pyo.value(b.fug_phase_comp["Liq", j])), abs=1e-12)


@pytest.mark.parametrize("option, value, expected", [
    ("LiquidFugacity_UsePoyntingCorrectionFactor", "false", False),
    ("LiquidFugacity_UsePoyntingCorrectionFactor", "true", True),
    ("PP_POYNTING", "0", False),                           # DWSIM before 5.8
    ("PP_POYNTING", "1", True),
])
def test_poynting_switch_is_read_from_the_file(tmp_path, option, value, expected):
    path = str(fixture.ethanol_water_flash(tmp_path / "f.dwxml"))
    _edit_package(path, {option: value})
    spec, _ = _spec(path)
    assert spec["poynting"] is expected


def _edit_package(path, options):
    """Write package settings the way DWSIM does: PP_* in <Parameters>, others as elements."""
    import xml.etree.ElementTree as ET
    tree = ET.parse(path)
    pp = tree.getroot().find("PropertyPackages/PropertyPackage")
    for k, v in options.items():
        if k.startswith("PP_"):
            holder = pp.find("Parameters")
            holder = ET.SubElement(pp, "Parameters") if holder is None else holder
            ET.SubElement(holder, "Parameter", ID=k, Value=v)
        else:
            ET.SubElement(pp, k).text = v
    tree.write(path)


def test_raoult_package_has_no_poynting_factor(tmp_path):
    spec, _ = _spec(_flash_file(tmp_path / "r.dwxmz", {"Ethanol": 0.35, "Water": 0.65}, package="Raoult"))
    assert "poynting" not in spec


def test_spec_of_an_older_script_keeps_its_model(tmp_path):
    """Scripts generated before v0.4.0 carry a spec without the new keys."""
    spec, _ = _spec(fixture.ethanol_water_flash(tmp_path / "f.dwxmz"))
    old = {k: v for k, v in spec.items() if k != "poynting"}
    T, x = 350.0, {"Ethanol": 0.3, "Water": 0.7}
    _, b = _state(old, T, 20e5, x)
    _set_phases(b, x, x)
    c = spec["components"]["Water"]
    psat = pyo.value(corr.psat_value(c["psat"], T, c["tc"], c["pc"], c["omega"]))
    gamma = pyo.value(b.act_coeff_phase_comp["Liq", "Water"])
    assert pyo.value(b.fug_phase_comp["Liq", "Water"]) == pytest.approx(0.7 * gamma * psat, rel=1e-10)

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
from dwsim2idaes import lee_kesler
from dwsim2idaes import runtime as rt
from dwsim2idaes import thermo as th
from dwsim2idaes.ir import PropertyPackage
from dwsim2idaes.reader import read_flowsheet
from dwsim2idaes.thermo import build_property_config, enthalpy_mode, thermo_spec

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
    old = {k: v for k, v in spec.items() if k not in ("poynting", "excess_enthalpy", "liquid_pv")}
    T, x = 350.0, {"Ethanol": 0.3, "Water": 0.7}
    _, b = _state(old, T, 20e5, x)
    _set_phases(b, x, x)
    c = spec["components"]["Water"]
    psat = pyo.value(corr.psat_value(c["psat"], T, c["tc"], c["pc"], c["omega"]))
    gamma = pyo.value(b.act_coeff_phase_comp["Liq", "Water"])
    assert pyo.value(b.fug_phase_comp["Liq", "Water"]) == pytest.approx(0.7 * gamma * psat, rel=1e-10)
    # v0.3.1 always added the excess enthalpy, in the Gibbs-Helmholtz form, and (P - 1 atm)*V
    want = sum(x[j] * pyo.value(corr.enth_ig_value(c["cp_ig"], T, 298.15) - corr.hvap_value(c["hvap"], T, c["tc"])
                                + (20e5 - 101325.0) / corr.dens_liq_value(c["dens_liq"], T, c["tc"], c["pc"]))
               for j, c in spec["components"].items())
    want += pyo.value(th.nrtl_excess_gh(list(x), spec["nrtl"], x, T)[1])
    assert _liquid_enthalpy(old, T, x, 20e5) == pytest.approx(want, abs=1e-6)


# ---------------------------------------------------------------------------
# excess enthalpy only when the file asks for it
# ---------------------------------------------------------------------------
def _liquid_enthalpy(spec, T, x, P=101325.0):
    _, b = _state(spec, T, P, x)
    _set_phases(b, x, x)
    return pyo.value(b.enth_mol_phase["Liq"])


@pytest.mark.parametrize("options, mode, excess", [
    ({}, "", False),
    ({"PP_ENTH_CP_CALC_METHOD": "1"}, "Ideal", False),                 # every NRTL/UNIQUAC sample before 5.8
    ({"PP_ENTH_CP_CALC_METHOD": "2"}, "Excess", True),
    ({"EnthalpyEntropyCpCvCalculationMode": "Ideal"}, "Ideal", False),
    ({"EnthalpyEntropyCpCvCalculationMode": "Excess"}, "Excess", True),
    ({"EnthalpyEntropyCpCvCalculationMode": "LeeKesler"}, "LeeKesler", False),
    ({"EnthalpyEntropyCpCvCalculationMode": "LeeKesler", "PP_ENTH_CP_CALC_METHOD": "1"}, "LeeKesler", False),
])
def test_excess_enthalpy_follows_the_file(tmp_path, options, mode, excess):
    path = str(fixture.ethanol_water_flash(tmp_path / "f.dwxml"))
    _edit_package(path, options)
    spec, fs = _spec(path)
    (pkg,) = fs.packages.values()
    assert enthalpy_mode(pkg) == mode and spec["excess_enthalpy"] is excess
    assert spec.get("lee_kesler", False) == (mode == "LeeKesler") == any("Lee-Kesler" in n for n in spec["notes"])
    x = {"Ethanol": 0.3, "Water": 0.7}
    other = {k: v for k, v in spec.items() if k != "lee_kesler"}
    with_, without = (_liquid_enthalpy(dict(other, excess_enthalpy=e), 340.0, x) for e in (True, False))
    assert abs(with_ - without) > 50.0
    if mode != "LeeKesler":
        assert _liquid_enthalpy(spec, 340.0, x) == (with_ if excess else without)


@pytest.mark.parametrize("version, sign", [
    ("7.5.6.0", -1.0), ("8.6.1.0", -1.0), ("8.6.5.0", 1.0), ("8.8.0.0", 1.0), ("", 1.0)])
def test_older_versions_subtract_the_excess_enthalpy(tmp_path, version, sign):
    """"Excess" was the default of the activity packages from 6.7 to 8.6.1; DWSIM 8.6.5 corrected the sign."""
    def edit(fs, pkg):
        fs.dwsim_version = version
        pkg.options["EnthalpyEntropyCpCvCalculationMode"] = "Excess"

    spec, _ = _spec(fixture.ethanol_water_flash(tmp_path / "f.dwxmz"), edit)
    T, d, x = 340.0, 1e-3, {"Ethanol": 0.3, "Water": 0.7}
    gamma = lambda T, j: math.exp(th.nrtl_ln_gamma(list(x), spec["nrtl"], x, T)[j])
    hE = -R * T**2 * sum(x[j] * (gamma(T + d, j) - gamma(T - d, j)) / (2 * d) for j in x)
    assert abs(hE) > 50.0
    dh = _liquid_enthalpy(spec, T, x) - _liquid_enthalpy(dict(spec, excess_enthalpy=False), T, x)
    assert dh == pytest.approx(sign * hE, rel=1e-6)
    assert any("subtracts it" in n for n in spec["notes"]) is (sign < 0)


@pytest.mark.parametrize("version, mode", [
    ("5.8.7344.26098", "Ideal"), ("5.8.7356.18801", "LeeKesler"), ("8.6.8.0", "LeeKesler"), ("", "LeeKesler")])
def test_file_with_both_enthalpy_settings(version, mode):
    """The stored enthalpies of Pervaporation (build 7344) and cs2 (build 7356) decide which one counts."""
    pkg = PropertyPackage(id="p", kind="NRTL", options={
        "EnthalpyEntropyCpCvCalculationMode": "LeeKesler", "PP_ENTH_CP_CALC_METHOD": "1"})
    assert enthalpy_mode(pkg, version) == mode


@pytest.mark.parametrize("package, version, pv", [
    ("Raoult", "5.1.6624.1", 0.0), ("Raoult", "5.5.6886.1", 0.0), ("Raoult", "5.6.6975.1", 1.0),
    ("NRTL", "5.0.6442.1", 0.0), ("NRTL", "5.2.6731.1", 0.0), ("NRTL", "5.2.6820.1", 1.0), ("NRTL", "8.8.0.0", 1.0)])
def test_pressure_volume_term_of_the_liquid_enthalpy(tmp_path, package, version, pv):
    """H_liq = H_ig - Hvap, plus P*V in newer versions.

    At 1 atm the old form cannot be told from (P - 1 atm)*V; the samples hold 45 liquid streams
    of these builds between 2.6 and 60 bar, all with H_ig - Hvap to 0.1 J/mol.
    """
    T, P, x = 330.0, 60e5, {"Ethanol": 0.35, "Water": 0.65}
    path = str(tmp_path / "f.dwxml")
    tree = fixture.build_xml([fixture.stream("MAT-in", "FEED", T, P, 10.0, x, 0.0)], [], compounds=tuple(x),
                             package=package,
                             nrtl={("Ethanol", "Water"): dict(A12=-109.63, A21=1332.31, alpha12=0.3031)})
    tree.getroot().find("GeneralInfo/BuildVersion").text = version
    tree.write(path)
    spec, _ = _spec(path)
    want = 0.0
    for j, c in spec["components"].items():
        ig = corr.enth_ig_value(c["cp_ig"], T, 298.15)
        want += x[j] * pyo.value(ig - corr.hvap_value(c["hvap"], T, c["tc"])
                                 + pv * P / corr.dens_liq_value(c["dens_liq"], T, c["tc"], c["pc"]))
    assert _liquid_enthalpy(spec, T, x, P) == pytest.approx(want, abs=1e-6)


@pytest.mark.parametrize("package", ["PengRobinson", "SRK", "Raoult"])
def test_no_lee_kesler_note_where_dwsim_does_not_use_it(tmp_path, package):
    """DWSIM's cubic enthalpies are plain EoS departures (median 0.03-2.5 J/mol over 242 streams)."""
    path = str(_flash_file(tmp_path / "f.dwxml", {"Ethanol": 0.35, "Water": 0.65}, package=package))
    _edit_package(path, {"EnthalpyEntropyCpCvCalculationMode": "LeeKesler"})
    spec, _ = _spec(path)
    assert not any("Lee-Kesler" in n for n in spec["notes"])


@pytest.mark.parametrize("mode, told", [("EOS", False), ("ExpData", True)])
def test_liquid_heat_capacity_enthalpies_of_a_cubic_package_are_reported(tmp_path, mode, told):
    path = str(_flash_file(tmp_path / "f.dwxml", {"Ethanol": 0.35, "Water": 0.65}))
    _edit_package(path, {"LiquidEnthalpyEntropyCpCvCalculationMode_EOS": mode})
    spec, _ = _spec(path)
    assert any("liquid heat capacities" in n for n in spec["notes"]) is told


_BINARY = {"a|b": dict(A12=300.0, A21=-120.0, B12=0.5, B21=-0.3, C12=1e-3, C21=0.0, alpha12=0.3),
           "c|b": dict(A12=900.0, A21=70.0, B12=0.0, B21=0.0, C12=0.0, C21=0.0, alpha12=0.47),
           "b|c": dict(A12=100.0, A21=650.0, B12=0.0, B21=0.0, C12=0.0, C21=0.0, alpha12=0.45)}
_RQ = {"a": 1.0, "b": 2.0, "c": 3.0}, {"a": 1.2, "b": 1.9, "c": 2.6}


@pytest.mark.parametrize("ln_gamma, dln_gamma", [
    (lambda T, x: th.nrtl_ln_gamma("abc", _BINARY, x, T), lambda T, x: th.nrtl_dln_gamma_dT("abc", _BINARY, x, T)),
    (lambda T, x: th.uniquac_ln_gamma("abc", _BINARY, *_RQ, x, T),
     lambda T, x: th.uniquac_dln_gamma_dT("abc", _BINARY, *_RQ, x, T)),
    (lambda T, x: th.wilson_ln_gamma("abc", _BINARY, _RQ[0], x, T),
     lambda T, x: th.wilson_dln_gamma_dT("abc", _BINARY, _RQ[0], x, T)),
])
def test_temperature_derivative_of_ln_gamma(ln_gamma, dln_gamma):
    x, T, d = {"a": 0.2, "b": 0.3, "c": 0.5}, 333.0, 1e-3
    lo, hi, exact = ln_gamma(T - d, x), ln_gamma(T + d, x), dln_gamma(T, x)
    for j in x:
        assert exact[j] == pytest.approx((hi[j] - lo[j]) / (2 * d), rel=1e-7)


# ---------------------------------------------------------------------------
# NRTL / UNIQUAC pairs stored in both directions with different values
# ---------------------------------------------------------------------------
def test_conflicting_nrtl_records_reproduce_dwsim(tmp_path, compounds):
    """Acetone / methanol at 326.6 K: enthalpy DWSIM stored for the LP azeotrope.

    Both records differ in DWSIM's database.  The excess enthalpy depends on which
    values each row uses, and on DWSIM's weighting with gamma.
    """
    compounds(Acetone=_compound("67-64-1", 58.07914, 508.1, 4700000.0, 0.307),
              Methanol=_compound("67-56-1", 32.04186, 512.64, 8097000.0, 0.565))
    x = {"Acetone": 0.7762, "Methanol": 0.2238}
    nrtl = {("Acetone", "Methanol"): dict(A12=184.2662, A21=226.558, alpha12=0.3009),
            ("Methanol", "Acetone"): dict(A12=296.2432, A21=118.0803, alpha12=0.3003)}
    path = str(_flash_file(tmp_path / "f.dwxml", x, package="NRTL", nrtl=nrtl))
    _edit_package(path, {"EnthalpyEntropyCpCvCalculationMode": "Excess"})
    spec, _ = _spec(path)
    assert any("stored twice" in n for n in spec["notes"])

    # DWSIM's formula, written out for a binary: row i uses its own record only
    def ln_gamma(T, rec, x1, x2):
        t12, t21 = (rec[k] / (1.98721 * T) for k in ("A12", "A21"))
        other = nrtl["Methanol", "Acetone"] if rec is nrtl["Acetone", "Methanol"] else nrtl["Acetone", "Methanol"]
        u12, u21 = (other[k] / (1.98721 * T) for k in ("A12", "A21"))       # as row 2 sees them
        g12, g21 = (math.exp(-rec["alpha12"] * t) for t in (t12, t21))
        h12, h21 = (math.exp(-other["alpha12"] * t) for t in (u12, u21))
        s1, s2 = x1 + x2 * g21, x2 + x1 * h21
        c1, c2 = x2 * g21 * t21, x1 * h21 * u21
        return c1 / s1 + x1 / s1 * (0.0 - c1 / s1) + x2 * g12 / s2 * (t12 - c2 / s2)

    a, m = nrtl["Acetone", "Methanol"], nrtl["Methanol", "Acetone"]
    want = {"Acetone": lambda T: ln_gamma(T, a, x["Acetone"], x["Methanol"]),
            "Methanol": lambda T: ln_gamma(T, m, x["Methanol"], x["Acetone"])}
    T, d = 326.6, 1e-3
    got = th.nrtl_ln_gamma(list(x), spec["nrtl"], x, T)
    for j in x:
        assert got[j] == pytest.approx(want[j](T), rel=1e-12)
    hE = -R * T**2 * sum(x[j] * (math.exp(want[j](T + d)) - math.exp(want[j](T - d))) / (2 * d) for j in x)
    dh = [_liquid_enthalpy(dict(spec, excess_enthalpy=e), T, x) for e in (True, False)]
    assert dh[0] - dh[1] == pytest.approx(hE, rel=1e-6)


def test_mirrored_records_are_not_reported_as_conflicting(tmp_path):
    z = {"Ethanol": 0.35, "Water": 0.65}
    nrtl = {("Ethanol", "Water"): dict(A12=-109.63, A21=1332.31, alpha12=0.3031),
            ("Water", "Ethanol"): dict(A12=1332.31, A21=-109.63, alpha12=0.3031)}
    spec, _ = _spec(_flash_file(tmp_path / "f.dwxmz", z, package="NRTL", nrtl=nrtl))
    assert not any("stored twice" in n for n in spec["notes"])


# ---------------------------------------------------------------------------
# heat of vaporisation and liquid density of the User / ChEDL databases
# ---------------------------------------------------------------------------
def test_user_compound_uses_the_stored_heat_of_vaporisation(tmp_path, compounds):
    """Allyl chloride: HVap_A is 334.35 kJ/kg at the normal boiling point."""
    compounds(**{"Allyl Chloride": _compound(
        "107-05-1", 76.523, 477.75856, 4760000.0, 0.21, OriginalDB="User", VaporizationEnthalpyEquation="",
        Normal_Boiling_Point=302.35, HVap_A=334.350287616179)})
    spec, _ = _spec(_flash_file(tmp_path / "f.dwxmz", {"Allyl Chloride": 0.5, "Water": 0.5}, package="Raoult"))
    c = spec["components"]["Allyl_Chloride"]
    hv = {T: pyo.value(corr.hvap_value(c["hvap"], T, c["tc"])) for T in (302.35, 298.15, 477.0, 600.0)}
    assert hv[302.35] == pytest.approx(334.350287616179 * 76.523, rel=1e-6)
    assert hv[298.15] == pytest.approx(25814.0, rel=1e-4)            # DWSIM's formula; Pitzer gives 25501
    assert 0.0 <= hv[600.0] < hv[477.0] < 0.25 * hv[302.35]
    assert not any("Pitzer" in n for n in spec["notes"])


def test_pitzer_is_kept_and_reported_without_a_stored_value(tmp_path, compounds):
    compounds(X=_compound("1-1-1", 100.0, 500.0, 4e6, 0.2, OriginalDB="User", VaporizationEnthalpyEquation="",
                          Normal_Boiling_Point=350.0, HVap_A=0))
    spec, _ = _spec(_flash_file(tmp_path / "f.dwxmz", {"X": 0.5, "Water": 0.5}, package="Raoult"))
    assert spec["components"]["X"]["hvap"]["form"] == "pitzer"
    assert any("Pitzer" in n for n in spec["notes"])


def test_chedl_correlations_are_per_kilogram():
    """(E)-2-butene as DWSIM stores it for the ChEDL Thermo database: kg/m3 and kJ/kg."""
    mw, tc, pc = 56.10632, 428.6, 4.1e6
    d = corr.dens_liq_spec("ChEDL Thermo", "105", [308.634013748333, 0.583905222177791, 342.41645607169,
                                                   0.714615357931526, 0.0], tc, pc, 0.21, 0.2735, mw=mw)
    rho = pyo.value(corr.dens_liq_value(d, 274.03, tc, pc))
    assert rho * mw / 1000.0 == pytest.approx(626.0, rel=0.05)       # kg/m3 at the boiling point
    h = corr.hvap_spec("ChEDL Thermo", "5", [654.212783017248, -1.14879110987162, 0.000835124092619204,
                                             3.79071974857846e-06, -1.32889840049275e-08], mw=mw, nbp=274.03, tc=tc)
    assert pyo.value(corr.hvap_value(h, 274.03, tc)) == pytest.approx(22.7e3, rel=0.05)   # J/mol


# ---------------------------------------------------------------------------
# Henry's law above the critical temperature (Raoult and activity packages)
# ---------------------------------------------------------------------------
def _henry_pa(hcp, c, T):
    return 996.0 * 1000.0 / 18.0 / (hcp * math.exp(c * (1.0 / T - 1.0 / 298.15)))


def _with_gas(path, gas, T, x_gas, y_gas, *, P=1e6, package="Raoult", version=None, extra=()):
    """Water with a dissolved gas at a stored two-phase state, plus liquid streams at other temperatures."""
    z = {gas: 0.5 * (x_gas + y_gas), "Water": 1.0 - 0.5 * (x_gas + y_gas)}
    kw = dict(compounds=(gas, "Water"), package=package)
    if package == "NRTL":
        kw["nrtl"] = {(gas, "Water"): dict(A12=500.0, A21=300.0, alpha12=0.3)}
    streams = [fixture.stream("MAT-in", "FEED", T, P, 10.0, z, 0.5, x={gas: x_gas, "Water": 1 - x_gas},
                              y={gas: y_gas, "Water": 1 - y_gas})]
    streams += [fixture.stream(f"MAT-{i}", f"S{i}", t, P, 1.0, z, 0.0) for i, t in enumerate(extra)]
    tree = fixture.build_xml(streams, [], **kw)
    if version:
        tree.getroot().find("GeneralInfo/BuildVersion").text = version
    tree.write(path)
    return path


def _entry(spec, key):
    return spec["components"][key].get("henry")


@pytest.mark.parametrize("package", ["Raoult", "NRTL"])
def test_supercritical_gas_dissolves_by_henrys_law(tmp_path, package):
    """Hydrogen at 341.3 K: DWSIM stored y*P/x = 8.882e9 Pa; the vapour pressure equation gives 1e24 Pa."""
    T = 341.3
    H = _henry_pa(7.8e-6, 530.0, T)
    assert H == pytest.approx(8.882e9, rel=1e-3)
    P, y = 1e6, 0.94
    path = _with_gas(tmp_path / "h.dwxml", "Hydrogen", T, y * P / H, y, P=P, package=package)
    spec, _ = _spec(path)
    e = _entry(spec, "Hydrogen")
    assert (e["hcp"], e["c"], e["switch"]) == (7.8e-6, 530.0, None)
    assert _entry(spec, "Water") is None
    assert any("Henry's law" in n and "Hydrogen" in n and "reproduces" in n for n in spec["notes"])
    x = {"Hydrogen": 1e-4, "Water": 1.0 - 1e-4}
    _, b = _state(spec, T, P, x)
    _set_phases(b, x, x)
    # neither activity coefficient nor Poynting factor: DWSIM uses H alone
    assert pyo.value(b.fug_phase_comp["Liq", "Hydrogen"]) == pytest.approx(1e-4 * H, rel=1e-6)


def test_cubic_packages_do_not_use_henrys_law(tmp_path):
    spec, _ = _spec(_with_gas(tmp_path / "h.dwxml", "Hydrogen", 341.3, 1e-4, 0.94, package="PengRobinson"))
    assert _entry(spec, "Hydrogen") is None


@pytest.mark.parametrize("cas, version, stored, expected", [
    ("124-38-9", "8.8.0.0", None, (3.3e-4, 2400.0)),                 # tabulated
    ("124-38-9", "8.4.5.0", None, (3.3e-4, 2400.0)),                 # the first version with the long list
    ("124-38-9", "", None, (3.3e-4, 2400.0)),
    ("124-38-9", "8.3.5.0", None, (6.4e-6, 1600.0)),                 # older versions: nitrogen's constants
    ("124-38-9", "8.8.0.0", (6.4e-6, 1600.0), (6.4e-6, 1600.0)),     # the stored equilibrium decides
    ("7782-44-7", "5.2.6681.1", None, (1.2e-5, 1700.0)),
    ("7782-44-7", "8.6.0.0", None, (1.3e-5, 1500.0)),
    ("74-84-0", "5.2.6681.1", None, (1.9e-5, 2400.0)),               # ethane was in the short list,
    ("7783-06-4", "5.2.6681.1", None, (6.4e-6, 1600.0)),             # hydrogen sulfide was not
    ("75-07-0", "8.8.0.0", None, (0.13, 5900.0)),                    # acetaldehyde
    ("1-23-4", "8.3.5.0", None, (6.4e-6, 1600.0)),                   # in no list
])
def test_choice_of_henry_constants(tmp_path, compounds, cas, version, stored, expected):
    T, P, y = 330.0, 1e6, 0.9
    compounds(Gas=_compound(cas, 40.0, 304.21, 7383000.0, 0.22))
    x = y * P / _henry_pa(*stored, T) if stored else 1e-12           # too small a value to be evidence
    spec, _ = _spec(_with_gas(tmp_path / "g.dwxml", "Gas", T, x, y, version=version))
    e = _entry(spec, "Gas")
    assert (e["hcp"], e["c"]) == expected


def _extrapolated(spec, key, T):
    c = spec["components"][key]
    return math.exp(pyo.value(corr.ln_psat_value(c["psat"], T, c["tc"], c["pc"], c["omega"])))


def test_file_whose_dwsim_extrapolated_the_vapour_pressure(tmp_path):
    """DWSIM 7.4 (sample with an electrolysis cell): y*P/x of oxygen is the vapour pressure equation, 100 times
    below Henry's constant.  Methane, with too little in the liquid to tell, follows."""
    T, P = 303.0, 101325.0
    probe, _ = _spec(_with_gas(tmp_path / "p.dwxml", "Methane", T, 1e-12, 0.9, version="7.4.0.0"))
    psat = _extrapolated(probe, "Methane", T)
    z = {"Methane": 0.4, "Hydrogen": 0.1, "Water": 0.5}
    y = {"Methane": 0.6, "Hydrogen": 0.37, "Water": 0.03}
    x = {"Methane": y["Methane"] * P / psat, "Hydrogen": 1e-16}
    x["Water"] = 1.0 - sum(x.values())
    path = tmp_path / "e.dwxml"
    tree = fixture.build_xml([fixture.stream("MAT-in", "FEED", T, P, 10.0, z, 0.5, x=x, y=y)], [],
                             compounds=tuple(z), package="NRTL",
                             nrtl={("Methane", "Water"): dict(A12=500.0, A21=300.0, alpha12=0.3)})
    tree.getroot().find("GeneralInfo/BuildVersion").text = "7.4.0.0"
    tree.write(path)
    spec, _ = _spec(path)
    for gas in ("Methane", "Hydrogen"):
        assert _entry(spec, gas) == {"psat": True, "switch": None}
        assert any(gas in n and "extrapolated" in n and "did the same" in n for n in spec["notes"])
    # DWSIM multiplies it neither by the activity coefficient nor by the Poynting factor
    comp = {"Methane": 1e-4, "Hydrogen": 1e-4, "Water": 1.0 - 2e-4}
    _, b = _state(spec, T, P, comp)
    _set_phases(b, comp, comp)
    assert pyo.value(b.fug_phase_comp["Liq", "Methane"]) == pytest.approx(1e-4 * psat, rel=1e-9)


@pytest.mark.parametrize("version, switch, psat", [
    ("8.3.5.0", None, False), ("8.4.5.0", None, True), ("8.8.0.0", "true", True), ("9.0.4.0", None, True),
    ("52.0.11.0", None, True)])
def test_when_an_unlisted_compound_keeps_its_vapour_pressure(tmp_path, compounds, version, switch, psat):
    _check_vapour_pressure(tmp_path, compounds, "1-23-4", version, switch, psat)


@pytest.mark.parametrize("switch, psat", [(None, False), ("true", False), ("false", True)])
def test_henrys_constants_can_be_switched_off(tmp_path, compounds, switch, psat):
    _check_vapour_pressure(tmp_path, compounds, "124-38-9", "8.8.0.0", switch, psat)


def _check_vapour_pressure(tmp_path, compounds, cas, version, switch, psat):
    compounds(Gas=_compound(cas, 40.0, 304.21, 7383000.0, 0.22))
    path = _with_gas(tmp_path / "g.dwxml", "Gas", 330.0, 1e-12, 0.9, version=version)
    if switch:
        _edit_package(path, {"UseHenryConstants": switch})
    spec, _ = _spec(path)
    assert bool(_entry(spec, "Gas").get("psat")) is psat
    assert any("extrapolated" in n and "instead" not in n for n in spec["notes"]) is psat


def test_compound_that_crosses_its_critical_temperature(tmp_path, compounds):
    """Dimethyl ether is liquid at 320 K and dissolved gas at 400.9 K (DWSIM: y*P/x = 3.421e10 Pa)."""
    psat = dict(VaporPressureEquation=101, Vapor_Pressure_Constant_A=44.704, Vapor_Pressure_Constant_B=-3525.6,
                Vapor_Pressure_Constant_C=-3.4444, Vapor_Pressure_Constant_D=5.4574e-17,
                Vapor_Pressure_Constant_E=6)
    tc = 400.1
    compounds(DME=_compound("115-10-6", 46.07, tc, 5.37e6, 0.2, **psat))
    out = {}
    for package, mode in (("Raoult", "tc"), ("NRTL", "blend")):
        spec, _ = _spec(_with_gas(tmp_path / f"{mode}.dwxml", "DME", 430.0, 1e-5, 0.6, version="7.5.0.0",
                                  package=package, extra=(320.0,)))
        c = spec["components"]["DME"]
        assert c["henry"]["switch"] == mode
        assert any("in part of the flowsheet" in n for n in spec["notes"])
        out[mode] = lambda T, c=c: math.exp(pyo.value(
            corr.ln_liquid_reference_value(c["psat"], c["henry"], T, c["tc"], c["pc"], c["omega"])))
        ps = lambda T, c=c: pyo.value(corr.psat_value(c["psat"], T, c["tc"], c["pc"], c["omega"]))
        for T in (200.0, 320.0, 0.97 * tc):
            assert out[mode](T) == pytest.approx(ps(T), rel=1e-5)
        for T in (1.03 * tc, 500.0, 900.0):
            assert out[mode](T) == pytest.approx(_henry_pa(6.4e-6, 1600.0, T), rel=0.01)
    # Raoult's law changes over at Tc in every version of DWSIM
    assert out["tc"](0.99 * tc) == pytest.approx(ps(0.99 * tc), rel=1e-4)
    assert out["tc"](1.01 * tc) == pytest.approx(_henry_pa(6.4e-6, 1600.0, 1.01 * tc), rel=1e-3)
    # the activity packages interpolate linearly in between
    lo, hi = ps(0.98 * tc), _henry_pa(6.4e-6, 1600.0, 1.02 * tc)
    for tr in (0.985, 0.99, 1.0, 1.01):
        assert out["blend"](tr * tc) == pytest.approx(lo + (tr - 0.98) / 0.04 * (hi - lo), rel=0.02)
    for f in out.values():                                            # monotonic, no overflow
        v = [f(T) for T in range(60, 1500, 2)]
        assert all(a < b for a, b in zip(v, v[1:]))


def test_carbon_dioxide_at_room_temperature_in_raoults_law(tmp_path, compounds):
    """298.15 K is 0.98008 Tc of CO2.  Raoult's law has no transition there: DWSIM uses the vapour pressure."""
    compounds(**{"Carbon dioxide": _compound(*_CRITICAL["Carbon dioxide"])})
    path = _with_gas(tmp_path / "c.dwxml", "Carbon dioxide", 330.0, 1e-5, 0.9, extra=(298.15,))
    spec, _ = _spec(path)
    c = spec["components"]["Carbon_dioxide"]
    assert c["henry"]["hcp"] == 3.3e-4
    for T in (298.15, 302.0):
        f = pyo.value(corr.ln_liquid_reference_value(c["psat"], c["henry"], T, c["tc"], c["pc"], c["omega"]))
        assert f == pytest.approx(math.log(_extrapolated(spec, "Carbon_dioxide", T)), abs=5e-3)


def test_one_rule_for_all_compounds_of_a_file(tmp_path, compounds):
    """A compound without constants keeps its vapour pressure; that says nothing about hydrogen, which has some."""
    T, P = 330.0, 1e6
    compounds(Gas=_compound("1-23-4", 40.0, 304.21, 7383000.0, 0.22))
    probe, _ = _spec(_with_gas(tmp_path / "p.dwxml", "Gas", T, 1e-12, 0.9))
    y = {"Gas": 0.6, "Hydrogen": 0.37, "Water": 0.03}
    x = {"Gas": 0.6 * P / _extrapolated(probe, "Gas", T), "Hydrogen": 1e-16}
    x["Water"] = 1.0 - sum(x.values())
    path = tmp_path / "e.dwxml"
    fixture.build_xml([fixture.stream("MAT-in", "FEED", T, P, 10.0, {"Gas": 0.4, "Hydrogen": 0.1, "Water": 0.5}, 0.5,
                                      x=x, y=y)], [], compounds=tuple(y), package="Raoult").write(path)
    spec, _ = _spec(path)
    assert _entry(spec, "Gas") == {"psat": True, "switch": None}
    assert _entry(spec, "Hydrogen")["hcp"] == 7.8e-6


@pytest.mark.parametrize("eq, A, B", [("2", 1e6, -4e3), ("12", 1.0, 5.0)])     # negative; infinite
def test_vapour_pressure_equation_that_fails_above_tc_does_not_stop_the_conversion(tmp_path, eq, A, B):
    def edit(fs, pkg):
        c = fs.compounds["Hydrogen"].psat
        c.eq, c.A, c.B, c.C, c.D, c.E = eq, A, B, 0.0, 0.0, 0.0
    spec, _ = _spec(_with_gas(tmp_path / "h.dwxml", "Hydrogen", 341.3, 1e-4, 0.94), edit)
    assert _entry(spec, "Hydrogen")["hcp"] == 7.8e-6


@pytest.mark.parametrize("name", ["Hydrogen", "Water"])
def test_compound_without_critical_temperature_is_named(tmp_path, name):
    with pytest.raises(th.ThermoError, match=f"'{name}' has no critical properties"):
        _spec(_with_gas(tmp_path / "h.dwxml", "Hydrogen", 341.3, 1e-4, 0.94),
              lambda fs, pkg: setattr(fs.compounds[name], "tc", 0.0))


def test_subcritical_henry_constants_of_dwsim_8_4_0_are_reported(tmp_path):
    for version, told in (("8.4.0.0", True), ("8.4.3.0", True), ("8.4.5.0", False), ("8.3.5.0", False)):
        spec, _ = _spec(_flash_file(tmp_path / "f.dwxmz", {"Ethanol": 0.5, "Water": 0.5}, package="Raoult"),
                        lambda fs, pkg: (setattr(fs, "dwsim_version", version),
                                         setattr(fs.compounds["Ethanol"], "cas", "74-98-6")))
        assert any("below its critical temperature too" in n for n in spec["notes"]) is told


def test_reference_slope_matches_the_value_for_bubble_point_estimates(tmp_path):
    spec, _ = _spec(_with_gas(tmp_path / "h.dwxml", "Hydrogen", 341.3, 1e-4, 0.94))
    _, b = _state(spec, 341.3, 1e6, {"Hydrogen": 0.5, "Water": 0.5})
    c = b.params.get_component("Hydrogen")
    f = lambda T, **k: pyo.value(th.DwsimPure.pressure_sat_comp.return_expression(b, c, T * pyo.units.K, **k))
    assert f(300.0, dT=True) == pytest.approx((f(300.1) - f(299.9)) / 0.2, rel=1e-5)


def test_bubble_point_of_a_gas_stays_inside_the_temperature_bounds(tmp_path):
    """Henry's constant alone puts it near 40 K for hydrogen, below the bounds of the state variables."""
    path = _with_gas(tmp_path / "h.dwxml", "Hydrogen", 341.3, 1e-4, 0.94, extra=(300.0,))
    spec, _ = _spec(path)
    e, t_lo = _entry(spec, "Hydrogen"), spec["bounds"]["temperature"][0]
    ln_h = lambda T: pyo.value(corr.ln_henry_value(e, T))
    assert ln_h(t_lo) < math.log(1e4)                                 # below any pressure of the file
    assert math.exp(-ln_h(32.0)) ** 2 < 1e200                         # no underflow at IDAES' starting point
    for T in (270.0, 300.0, 400.0):                                   # untouched where streams are
        assert ln_h(T) == pytest.approx(math.log(_henry_pa(7.8e-6, 530.0, T)), abs=1e-6)


def test_gas_keeps_its_henry_constant_in_streams_without_it(tmp_path):
    """Every stream of the model carries a trace of every compound of the package.

    A colder stream in which DWSIM has none of the gas must not see the bent curve:
    the trace would vanish from its vapour (y < 1e-20, below the bounds of IDAES).
    """
    path = tmp_path / "h.dwxml"
    cold = fixture.stream("MAT-cold", "COLD", 334.0, 19323.0, 1.0, {"Hydrogen": 0.0, "Water": 1.0}, 1.0)
    feed = fixture.stream("MAT-in", "FEED", 480.0, 2e6, 10.0, {"Hydrogen": 0.5, "Water": 0.5}, 0.5,
                          x={"Hydrogen": 1e-4, "Water": 1 - 1e-4}, y={"Hydrogen": 0.94, "Water": 0.06})
    tree = fixture.build_xml([feed, cold], [], compounds=("Hydrogen", "Water"), package="Raoult")
    tree.write(path)
    spec, _ = _spec(path)
    e = _entry(spec, "Hydrogen")
    for T in (300.0, 334.0, 480.0):
        assert pyo.value(corr.ln_henry_value(e, T)) == pytest.approx(math.log(_henry_pa(7.8e-6, 530.0, T)), abs=1e-6)


def test_state_block_initialisation_is_repeated_with_warm_start_options(monkeypatch):
    calls = []

    class Block:
        def initialize(self, outlvl, optarg=None):
            calls.append(optarg)
            if optarg is None:
                raise RuntimeError("stopped above the tolerance")

    monkeypatch.setattr(rt, "_snapshot", lambda b: "start")
    monkeypatch.setattr(rt, "_restore", lambda s: calls.append(s))
    rt._init_state_block(Block(), 0)
    assert calls == [None, "start", rt.WARM_START]


def test_bubble_and_dew_point_estimates_do_not_start_at_hydrogens_critical_point(tmp_path):
    """IDAES starts at 32 K and gives up after 30 Newton steps, at 37 K."""
    spec, _ = _spec(_with_gas(tmp_path / "h.dwxml", "Hydrogen", 341.3, 1e-4, 0.94, extra=(300.0,)))
    P, z = 1e6, {"Hydrogen": 0.4, "Water": 0.6}
    _, b = _state(spec, 341.3, P, z)
    comps = list(z)
    args = (pyo.units.K, comps, [], "Liq")
    dew = th.generic_property.estimate_Tdew(b, *args)
    f = lambda key, T: math.exp(pyo.value(th._ln_liquid_ref(spec["components"][key], T)))
    assert sum(z[j] * P / f(j, dew) for j in z) == pytest.approx(1.0, rel=1e-4)
    bubble = th.generic_property.estimate_Tbub(b, *args)
    assert sum(z[j] * f(j, bubble) for j in z) == pytest.approx(P, rel=1e-3)
    assert spec["bounds"]["temperature"][0] < bubble < 300.0 < dew
    # the function of IDAES still serves other packages
    assert th._IDAES_ESTIMATES["estimate_Tdew"](b, *args) < 50.0


@pytest.mark.solve
@need_ipopt
def test_flash_with_a_dissolved_gas_solves(tmp_path):
    T, P, y = 341.3, 1e6, 0.97
    H = _henry_pa(7.8e-6, 530.0, T)
    spec, _ = _spec(_with_gas(tmp_path / "h.dwxml", "Hydrogen", T, y * P / H, y, P=P, extra=(300.0,)))
    m, b = _state(spec, T, P, {"Hydrogen": 0.4, "Water": 0.6})
    m.fs.s.initialize()
    rt.set_vle_smoothing(m)
    b.temperature.fix(T)
    assert pyo.check_optimal_termination(get_solver().solve(m))
    k = pyo.value(b.mole_frac_phase_comp["Vap", "Hydrogen"] / b.mole_frac_phase_comp["Liq", "Hydrogen"])
    assert k == pytest.approx(H / P, rel=1e-4)
    assert t_bub_ok(b)


@pytest.mark.solve
@need_ipopt
@pytest.mark.parametrize("package", ["Raoult", "NRTL"])
def test_flash_far_from_the_critical_temperature_of_a_crossing_compound(tmp_path, compounds, package):
    """The dew point lies at 1.33 Tc of CO2.  The AMPL library cannot differentiate tanh(x) beyond x = 710,
    which the smooth switch reached there: "can't evaluate tanh'"."""
    compounds(**{"Carbon dioxide": _compound(*_CRITICAL["Carbon dioxide"])})
    path = _with_gas(tmp_path / "c.dwxml", "Carbon dioxide", 330.0, 1e-3, 0.98, package=package, extra=(290.0,))
    spec, _ = _spec(path)
    assert _entry(spec, "Carbon_dioxide")["switch"] == {"Raoult": "tc", "NRTL": "blend"}[package]
    T, P = 330.0, 1e6
    m, b = _state(spec, T, P, {"Carbon_dioxide": 0.4, "Water": 0.6})
    m.fs.s.initialize()
    rt.set_vle_smoothing(m)
    b.temperature.fix(T)
    assert pyo.check_optimal_termination(get_solver().solve(m))
    k = pyo.value(b.mole_frac_phase_comp["Vap", "Carbon_dioxide"] / b.mole_frac_phase_comp["Liq", "Carbon_dioxide"])
    assert k == pytest.approx(_henry_pa(3.3e-4, 2400.0, T) / P, rel=2e-3)
    assert pyo.value(b.temperature_dew["Vap", "Liq"]) > 1.3 * 304.21


def t_bub_ok(b):
    v = b.temperature_bubble["Vap", "Liq"]
    return v.lb < pyo.value(v) < pyo.value(b.temperature)


# ---------------------------------------------------------------------------
# Lee-Kesler enthalpies of activity-coefficient packages
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("phase, tr, pr, z0, z1, h0, h1", [
    # tables of the 1975 paper: Z(0), Z(1), -(H-H_ig)/(R*Tc) of the simple fluid and its deviation
    ("Liq", 0.30, 0.01, 0.0029, -0.0008, 6.045, 11.098),
    ("Liq", 0.50, 0.01, 0.0021, -0.0009, 5.465, 8.868),
    ("Vap", 0.70, 0.01, 0.9904, -0.0093, 0.020, 0.034),
    ("Vap", 1.20, 1.00, 0.7858, 0.0719, 0.857, 0.349),
])
def test_lee_kesler_tables(phase, tr, pr, z0, z1, h0, h1):
    out = []
    for f in lee_kesler.FLUIDS.values():
        t, pt = lee_kesler.limited_state(f, phase, tr, pr / tr)
        y = lee_kesler.density(f, phase, t, pt)
        out.append((pt / y, -lee_kesler.reduced_departures(f, t, pt, y)[0]))
    (za, ha), (zb, hb) = out
    assert za == pytest.approx(z0, abs=1e-4) and (zb - za) / 0.3978 == pytest.approx(z1, abs=2e-4)
    assert ha == pytest.approx(h0, abs=2e-3) and (hb - ha) / 0.3978 == pytest.approx(h1, abs=5e-3)


_MEOH_DMC = {"DMC": (557.0, 4.8e6, 0.336), "Methanol": (512.64, 8.097e6, 0.565)}


@pytest.mark.parametrize("phase, T, P", [("Liq", 320.0, 1e5), ("Liq", 460.0, 3e6), ("Vap", 420.0, 1e5),
                                         ("Vap", 470.0, 1.5e6), ("Vap", 700.0, 5e6)])
def test_lee_kesler_enthalpy_and_entropy_are_consistent(phase, T, P):
    """(dH/dT)_P = T*(dS/dT)_P and (dH/dP)_T = T*(dS/dP)_T + V, for the departures from the ideal gas."""
    x = {"DMC": 0.4, "Methanol": 0.6}
    f = lambda T, P: lee_kesler.departures(phase, T, P, x, _MEOH_DMC)
    dT, dP = 0.01, P * 1e-4
    hT, sT = ((b - a) / (2 * dT) for a, b in zip(f(T - dT, P), f(T + dT, P)))
    assert hT == pytest.approx(T * sT, rel=1e-5)
    # the residual volume follows from the entropy: V - RT/P = (dH/dP) - T*(dS/dP)
    hP, sP = ((b - a) / (2 * dP) for a, b in zip(f(T, P - dP), f(T, P + dP)))
    v_res = hP - T * sP
    Z = 1.0 + v_res * P / (lee_kesler.R_DWSIM * T)
    assert (0.0 < Z < 0.2) if phase == "Liq" else (0.6 < Z < 1.0)
    assert lee_kesler.root_error(phase, T, P, x, _MEOH_DMC) < 1e-5


def test_lee_kesler_state_without_a_root_is_reported():
    x = {"DMC": 0.4, "Methanol": 0.6}
    assert lee_kesler.root_error("Vap", 320.0, 3e6, x, _MEOH_DMC) > 1e-2        # no vapour far above saturation
    assert lee_kesler.root_error("Liq", 530.0, 1e5, x, _MEOH_DMC) > 1e-2        # no liquid far below it
    for phase, T, P in (("Vap", 320.0, 3e6), ("Liq", 530.0, 1e5), ("Liq", 900.0, 1e5), ("Vap", 200.0, 5e7)):
        h, s = lee_kesler.departures(phase, T, P, x, _MEOH_DMC)                 # yet both phases have a value
        assert -2e5 < h < 0.0 and math.isfinite(s)


def _lk_file(tmp_path, streams):
    path = str(tmp_path / "lk.dwxml")
    nrtl = {("Ethanol", "Water"): dict(A12=-109.63, A21=1332.31, alpha12=0.3031)}
    fixture.build_xml(streams, [], compounds=("Ethanol", "Water"), package="NRTL", nrtl=nrtl).write(path)
    _edit_package(path, {"EnthalpyEntropyCpCvCalculationMode": "LeeKesler"})
    return path


def test_lee_kesler_enthalpy_in_the_state_block(tmp_path):
    z = {"Ethanol": 0.35, "Water": 0.65}
    spec, fs = _spec(_lk_file(tmp_path, [fixture.stream("MAT-in", "FEED", 355.0, 101325.0, 10.0, z, 0.0)]))
    assert spec["lee_kesler"] is True
    crit = {k: (c["tc"], c["pc"], c["omega"]) for k, c in spec["components"].items()}
    _, b = _state(spec, 340.0, 101325.0, z)
    x, y = {"Ethanol": 0.3, "Water": 0.7}, {"Ethanol": 0.6, "Water": 0.4}
    _set_phases(b, x, y)

    def expected(phase, comp, T, P):
        h, s = lee_kesler.departures(phase, T, P, comp, crit)
        for j, c in spec["components"].items():
            h += comp[j] * pyo.value(corr.enth_ig_value(c["cp_ig"], T, 298.15))
            s -= R * comp[j] * math.log(comp[j] * P / 101325.0)
        return h, s

    ig = {j: pyo.value(th.DwsimPure.entr_mol_ig_comp.return_expression(b, b.params.get_component(j), b.temperature))
          for j in x}
    for phase, comp in (("Liq", x), ("Vap", y)):
        h, s = expected(phase, comp, 340.0, 101325.0)
        assert pyo.value(b.enth_mol_phase[phase]) == pytest.approx(h, abs=1e-3)
        assert pyo.value(b.entr_mol_phase[phase]) == pytest.approx(s + sum(comp[j] * ig[j] for j in comp), abs=1e-6)
        # the densities satisfy their equations at the start already
        lk = b.component(f"lee_kesler_{phase}")
        for c in lk.component_data_objects(pyo.Constraint, descend_into=True):
            assert abs(pyo.value(c.body) - pyo.value(c.upper)) < 1e-8
    # a state written into the block needs a refresh, or a solve
    b.temperature.set_value(350.0)
    th.refresh_lee_kesler(b.parent_block())
    assert pyo.value(b.enth_mol_phase["Liq"]) == pytest.approx(expected("Liq", x, 350.0, 101325.0)[0], abs=1e-3)


def test_lee_kesler_note_for_a_stream_without_a_root(tmp_path):
    z = {"Ethanol": 0.35, "Water": 0.65}
    good = fixture.stream("MAT-1", "GOOD", 355.0, 101325.0, 1.0, z, 0.0)
    # DWSIM calls this one a liquid although it is 200 K above the bubble point
    bad = fixture.stream("MAT-2", "BAD", 600.0, 101325.0, 1.0, z, 0.0)
    spec, _ = _spec(_lk_file(tmp_path, [good, bad]))
    (note,) = [n for n in spec["notes"] if "no root" in n]
    assert "BAD" in note and "GOOD" not in note


@pytest.mark.solve
@need_ipopt
def test_lee_kesler_flash_solves(tmp_path):
    z = {"Ethanol": 0.35, "Water": 0.65}
    spec, _ = _spec(_lk_file(tmp_path, [fixture.stream("MAT-in", "FEED", 355.0, 101325.0, 10.0, z, 0.3)]))
    m, b = _state(spec, 355.0, 101325.0, z)
    b.enth_mol, b.entr_mol                                  # build the enthalpy before solving
    for T in (355.0, 320.0, 420.0):                          # two phases, liquid only, vapour only
        b.temperature.fix(T)
        m.fs.s.initialize()
        b.temperature.fix(T)
        rt.set_vle_smoothing(m)
        assert pyo.check_optimal_termination(get_solver().solve(m))
        crit = {k: (c["tc"], c["pc"], c["omega"]) for k, c in spec["components"].items()}
        for phase in ("Liq", "Vap"):
            x = {j: pyo.value(b.mole_frac_phase_comp[phase, j]) for j in z}
            h = lee_kesler.departures(phase, T, 101325.0, x, crit)[0] + sum(
                x[j] * pyo.value(corr.enth_ig_value(c["cp_ig"], T, 298.15)) for j, c in spec["components"].items())
            assert pyo.value(b.enth_mol_phase[phase]) == pytest.approx(h, abs=0.05)


# Modules that write a state into a block and read its enthalpy without solving have to call
# refresh_lee_kesler() in between.  They are developed on other branches, so each check is
# skipped until its module is there.
_LK_STATES = [(355.0, 101325.0), (300.0, 2e5), (330.0, 101325.0)]


def _lk_enthalpy(spec, phase, T, P, x):
    crit = {k: (c["tc"], c["pc"], c["omega"]) for k, c in spec["components"].items()}
    return lee_kesler.departures(phase, T, P, x, crit)[0] + sum(
        x[j] * pyo.value(corr.enth_ig_value(c["cp_ig"], T, 298.15)) for j, c in spec["components"].items())


def test_audit_refreshes_the_densities(tmp_path):
    audit = pytest.importorskip("dwsim2idaes.audit")
    x = {"Ethanol": 0.35, "Water": 0.65}
    mw = sum(x[j] * float(fixture.COMPOUNDS[j]["Molar_Weight"]) for j in x)
    probe, _ = _spec(_lk_file(tmp_path, [fixture.stream("MAT-0", "S0", 355.0, 101325.0, 1.0, x, 0.0)]))
    path = _lk_file(tmp_path, [
        fixture.stream(f"MAT-{i}", f"S{i}", T, P, 1.0, x, 0.0, h=_lk_enthalpy(probe, "Liq", T, P, x) / mw)
        for i, (T, P) in enumerate(_LK_STATES)])
    rows = [s["checks"]["enthalpy"]["deviation"] for s in audit.audit_file(path).streams]
    assert len(rows) == 3 and max(map(abs, rows)) < 1.0


def test_column_profile_refreshes_the_densities(tmp_path):
    column = pytest.importorskip("dwsim2idaes.column")
    x = {"Ethanol": 0.35, "Water": 0.65}
    spec, _ = _spec(_lk_file(tmp_path, [fixture.stream("MAT-0", "S0", 355.0, 101325.0, 1.0, x, 0.0)]))
    T, P = zip(*_LK_STATES)
    out = column.evaluate_profile(*(build_property_config(spec, phases=p) for p in ("Liq", "Vap")),
                                  list(x), T, P, [list(x.values())] * 3, [list(x.values())] * 3)
    for j in range(3):
        assert out["h_liquid"][j] == pytest.approx(_lk_enthalpy(spec, "Liq", T[j], P[j], x), abs=0.5)
        assert out["h_vapor"][j] == pytest.approx(_lk_enthalpy(spec, "Vap", T[j], P[j], x), abs=0.5)


def test_shortcut_column_refreshes_the_densities(tmp_path):
    shortcut = pytest.importorskip("dwsim2idaes.shortcut")
    x = {"Ethanol": 0.35, "Water": 0.65}
    spec, _ = _spec(_lk_file(tmp_path, [fixture.stream("MAT-0", "S0", 355.0, 101325.0, 1.0, x, 0.0)]))
    m = pyo.ConcreteModel()
    m.fs = FlowsheetBlock(dynamic=False)
    m.fs.p = GenericParameterBlock(**build_property_config(spec, phases="Liq"))
    m.fs.s = m.fs.p.build_state_block([0], defined_state=True)
    for T, P in _LK_STATES:
        shortcut._load_state(m.fs.s[0], "Liq", 1.0, T, P, x)
        assert pyo.value(m.fs.s[0].enth_mol) == pytest.approx(_lk_enthalpy(spec, "Liq", T, P, x), abs=0.5)

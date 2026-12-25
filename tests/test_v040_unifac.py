"""UNIFAC and modified UNIFAC (Dortmund): group ids, parameters, activity coefficients, solve."""
import math
import os
import re

import pyomo.environ as pyo
import pytest
from idaes.core import FlowsheetBlock
from idaes.core.solvers import get_solver
from idaes.models.properties.modular_properties import GenericParameterBlock

import fixture
import dwsim2idaes
from dwsim2idaes import ConversionError, convert, convert_file, read_flowsheet, validate
from dwsim2idaes import correlations as corr
from dwsim2idaes import unifac as uf
from dwsim2idaes.reader import load_xml
from dwsim2idaes.thermo import SUPPORTED_PACKAGES, build_property_config, thermo_spec

need_ipopt = pytest.mark.skipif(
    not get_solver().available(exception_flag=False), reason="ipopt unavailable"
)

# as DWSIM stores them: OH is 15 and H2O is 17 in UNIFACGroups, 14 and 16 in MODFACGroups
ETHANOL = {"UNIFACGroups": {1: 1, 2: 1, 15: 1}, "MODFACGroups": {1: 1, 2: 1, 14: 1}}
WATER = {"UNIFACGroups": {17: 1}, "MODFACGroups": {16: 1}}
NO_GROUPS = {"UNIFACGroups": {}, "MODFACGroups": {}}


def _store_groups(path, groups):
    """Add DWSIM's group lists to the compounds of a fixture file."""
    root = load_xml(str(path))
    for c in root.findall("Compounds/Compound"):
        for tag, counts in groups.get(c.findtext("Name"), {}).items():
            e = fixture._sub(c, tag)
            for gid, n in counts.items():
                fixture._sub(e, "Item", GroupID=gid, Value=n)
    out = os.path.splitext(str(path))[0] + "_groups.dwxml"
    fixture.ET.ElementTree(root).write(out, encoding="utf-8", xml_declaration=True)
    return out


def _flash(tmp_path, package="UNIFAC", ethanol=ETHANOL, water=WATER):
    path = fixture.ethanol_water_flash(tmp_path / "ew.dwxmz", package=package, flash_T=355.5)
    return _store_groups(path, {"Ethanol": ethanol, "Water": water})


def _two_compounds(tmp_path, names, groups, package="UNIFAC", T=300.0, P=1.2e6):
    z = dict(zip(names, (0.5, 0.5)))
    path = fixture.write(
        tmp_path / "two.dwxmz",
        [fixture.stream("S1", "IN", T, P, 10.0, z, 0.5), fixture.stream("S2", "OUT", T, P - 1e5, 10.0, z, 0.6)],
        [fixture.unit("V1", "VALVE", "Valve", ["S1"], ["S2"], CalcMode="OutletPressure", OutletPressure=P - 1e5)],
        compounds=names, package=package)
    return _store_groups(path, groups)


def _gammas(model, groups, x, T):
    """Activity coefficients for groups given by *stored* id."""
    u, _ = uf.unifac_spec(model, groups, {k: k for k in groups})
    return {k: math.exp(v) for k, v in uf.unifac_ln_gamma(list(groups), u, x, T).items()}


# ---------------------------------------------------------------------------
# group ids and tables
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("stored,name", [
    (1, "CH3"), (8, "CH=C"), (9, "C=C"), (10, "ACH"), (15, "OH"), (16, "CH3OH"), (17, "H2O"), (19, "CH3CO"),
    (22, "CH3COO"), (41, "CH3CN"), (51, "CHCL3"), (68, "DMSO"), (69, "ACRY"), (70, "CL-(C=C)"), (71, "ACF"),
    (108, "C4H2S"), (109, "(CH2)2SU"), (110, "CH2CHSU"),
])
def test_unifac_ids_are_translated(stored, name):
    assert uf.subgroup_table("UNIFAC")[uf.published_subgroup("UNIFAC", stored)].name == name


def test_id_translation_is_one_to_one_and_rejects_unpublished_groups():
    ids = [uf.published_subgroup("UNIFAC", i) for i in range(1, 111)]
    assert None not in ids and len(set(ids)) == 110
    # DWSIM's own oxides, anhydride, aromatic nitrile and bromide; 118 and 119 are sulfolane in the published table
    assert all(uf.published_subgroup("UNIFAC", i) is None for i in range(111, 125))
    # the Dortmund list is stored with the published ids
    assert all(uf.published_subgroup("MODFAC", i) == i for i in (1, 9, 14, 16, 70, 81, 82, 119))


@pytest.mark.parametrize("model", ["UNIFAC", "MODFAC"])
def test_interactions_are_listed_in_both_directions(model):
    # the note on missing parameters looks at one direction only, so a one-sided entry would go unreported
    pairs = uf.interaction_table(model)
    assert len(pairs) > 1200 and all((n, m) in pairs for m, n in pairs)
    # a subgroup whose main group has no pair at all could only ever be non-interacting
    assert {g.main for g in uf.subgroup_table(model).values()} <= {m for m, _ in pairs}


def test_stored_group_counts_reach_the_model(tmp_path):
    fs = read_flowsheet(_flash(tmp_path))
    assert fs.compounds["Water"].unifac_groups == {17: 1} and fs.compounds["Water"].modfac_groups == {16: 1}
    u = thermo_spec(fs, fs.packages[fixture.PACKAGE_ID])["unifac"]
    assert u["groups"] == {"Ethanol": {"CH3": 1, "CH2": 1, "OH": 1}, "Water": {"H2O": 1}}
    # the r and q that DWSIM stores for UNIQUAC are sums of the same groups
    for key, r, q in (("Ethanol", 2.5755, 2.588), ("Water", 0.92, 1.4)):
        assert u["r"][key] == pytest.approx(r, abs=1e-9)
        assert sum(u["q"][key].values()) == pytest.approx(q, abs=1e-9)


def test_tables_and_licence_are_packaged():
    here = os.path.dirname(dwsim2idaes.__file__)
    data = sorted(f for f in os.listdir(os.path.join(here, "data")) if not f.startswith("."))
    assert data == ["LICENSE-thermo.txt", "modfac_interactions.tsv", "modfac_subgroups.tsv",
                    "unifac_interactions.tsv", "unifac_subgroups.tsv"]
    with open(os.path.join(here, "data", "LICENSE-thermo.txt"), encoding="utf-8") as fh:
        text = fh.read()
    assert "Caleb Bell" in text and "Permission is hereby granted, free of charge" in text
    pyproject = os.path.join(os.path.dirname(os.path.dirname(here)), "pyproject.toml")
    if os.path.isfile(pyproject):                       # a source checkout
        with open(pyproject, encoding="utf-8") as fh:
            patterns = re.search(r"\[tool\.setuptools\.package-data\]\ndwsim2idaes = (\[.*?\])", fh.read(), re.S)
        assert '"data/*.tsv"' in patterns.group(1) and '"data/LICENSE-*.txt"' in patterns.group(1)


# ---------------------------------------------------------------------------
# activity coefficients and excess enthalpy
# ---------------------------------------------------------------------------
def test_textbook_acetone_pentane():
    # Fredenslund et al.; Poling et al., 5th ed., example 8-12: 4.99 and 1.005
    g = _gammas("UNIFAC", {"acetone": {1: 1, 19: 1}, "pentane": {1: 2, 2: 3}},
                {"acetone": 0.047, "pentane": 0.953}, 307.0)
    assert g["acetone"] == pytest.approx(4.99, abs=0.005) and g["pentane"] == pytest.approx(1.005, abs=5e-4)


def test_values_of_an_independent_implementation():
    # documented in thermo (DDBST example P05.22a): hexane / 2-butanone at 333.15 K
    groups = {"hexane": {1: 2, 2: 4}, "butanone": {1: 1, 2: 1, 19: 1}}
    x = {"hexane": 0.5, "butanone": 0.5}
    assert list(_gammas("UNIFAC", groups, x, 333.15).values()) == pytest.approx(
        [1.427602583562, 1.364654501010], rel=1e-11)
    u, notes = uf.unifac_spec("UNIFAC", groups, {k: k for k in groups})
    assert not notes
    gE, hE = uf.unifac_excess_gh(list(groups), u, x, 333.15)
    assert gE == pytest.approx(923.641197, abs=1e-6)
    assert hE == pytest.approx(923.641197 - 333.15 * 0.206721488, abs=1e-5)
    # Dortmund: benzene / cyclohexane / acetone / ethanol, mole fractions as documented (sum 0.9)
    g = _gammas("MODFAC", {"b": {9: 6}, "c": {78: 6}, "a": {1: 1, 18: 1}, "e": {1: 1, 2: 1, 14: 1}},
                {"b": 0.2, "c": 0.3, "a": 0.2, "e": 0.2}, 373.15)
    assert list(g.values()) == pytest.approx([1.1864311137, 1.44028013391, 1.20447983349, 1.972070609029], rel=1e-10)


def test_gammas_stored_by_dwsim():
    """gamma = y*P / (x * Psat * Poynting) of two flashes computed by DWSIM's UNIFAC package."""
    mnt = {10: 4, 12: 1, 58: 1}
    # nitration mixture at 343 K; the two acids have no groups, and the other gammas only fit
    # with the mole fractions as they are: renormalised ones would give 1.453, 1.006 and 43.8
    g = _gammas("UNIFAC", {"toluene": {10: 5, 12: 1}, "o": mnt, "p": mnt, "m": mnt, "water": {17: 1}, "acid": {}},
                {"toluene": 0.000247668428804425, "o": 0.300953434173678, "p": 0.208941268129355,
                 "m": 0.0184965604210398, "water": 0.0231974146075974, "acid": 0.448163654239526}, 343.0)
    assert g["toluene"] == pytest.approx(1.32688, rel=2e-5) and g["o"] == pytest.approx(0.78649, rel=2e-5)
    assert g["water"] == pytest.approx(67.5801, rel=2e-5) and g["acid"] == 1.0
    # ethanolamines at 373.15 K: needs DWSIM's OH/CNH2 parameters; the published ones give 0.7389
    g = _gammas("UNIFAC", {"nh3": {}, "eo": {2: 1, 26: 1}, "water": {17: 1}, "mea": {2: 1, 15: 1, 30: 1},
                           "tea": {2: 5, 15: 3, 36: 1}, "dea": {2: 3, 15: 2, 33: 1}},
                {"nh3": 0.0829137525961386, "eo": 5.87719146364785e-08, "water": 0.706068327156195,
                 "mea": 0.208366320941662, "tea": 1.60579212921181e-05, "dea": 0.00263548261279688}, 373.15)
    assert g["mea"] == pytest.approx(0.70920, rel=2e-5) and g["water"] == pytest.approx(1.02537, rel=2e-5)
    assert g["dea"] == pytest.approx(0.49830, rel=2e-4)


@pytest.mark.parametrize("model,groups", [
    ("UNIFAC", {"ethanol": {1: 1, 2: 1, 15: 1}, "water": {17: 1}, "benzene": {10: 6}}),
    ("UNIFAC", {"mea": {2: 1, 15: 1, 30: 1}, "water": {17: 1}, "ammonia": {}}),
    ("MODFAC", {"ethanol": {1: 1, 2: 1, 14: 1}, "water": {16: 1}, "ethyl acetate": {1: 2, 22: 1}}),
    ("MODFAC", {"butanol": {1: 1, 2: 3, 14: 1}, "acetone": {1: 1, 18: 1}, "ammonia": {}}),
])
def test_excess_enthalpy_matches_finite_difference(model, groups):
    comps = list(groups)
    u, _ = uf.unifac_spec(model, groups, {k: k for k in groups})
    x = dict(zip(comps, (0.25, 0.45, 0.30)))
    for T in (290.0, 355.0, 430.0):
        lo, mid, hi = (uf.unifac_ln_gamma(comps, u, x, T + d) for d in (-0.005, 0.0, 0.005))
        slope = {k: (hi[k] - lo[k]) / 0.01 for k in comps}
        assert uf.unifac_dln_gamma_dT(comps, u, x, T) == pytest.approx(slope, abs=1e-9)
        gE, hE = uf.unifac_excess_gh(comps, u, x, T)
        assert gE == pytest.approx(corr.R_GAS * T * sum(x[k] * mid[k] for k in comps), rel=1e-10)
        assert hE == pytest.approx(-corr.R_GAS * T**2 * sum(x[k] * slope[k] for k in comps), rel=1e-5)
        assert abs(hE) > 10.0


def test_gibbs_duhem_holds():
    # d(g^E/RT)/dx_1 = ln(gamma_1) - ln(gamma_2) ties the sum over main groups to one function
    groups = {"ethanol": {1: 1, 2: 1, 14: 1}, "water": {16: 1}}
    u, _ = uf.unifac_spec("MODFAC", groups, {k: k for k in groups})
    comps, T, x1, h = list(groups), 350.0, 0.3, 1e-5

    def g(z):
        return uf.unifac_excess_gh(comps, u, {"ethanol": z, "water": 1 - z}, T)[0] / (corr.R_GAS * T)
    lng = uf.unifac_ln_gamma(comps, u, {"ethanol": x1, "water": 1 - x1}, T)
    assert (g(x1 + h) - g(x1 - h)) / (2 * h) == pytest.approx(lng["ethanol"] - lng["water"], rel=1e-7)


# ---------------------------------------------------------------------------
# nothing goes missing silently
# ---------------------------------------------------------------------------
def test_unknown_group_stops_the_conversion(tmp_path):
    path = _flash(tmp_path, ethanol={"UNIFACGroups": {1: 1, 117: 1}})
    with pytest.raises(ConversionError, match=r"'Ethanol' contains DWSIM's UNIFAC subgroup 117"):
        convert_file(path)


@pytest.mark.parametrize("entry", [{"x": 1}, {17: "x"}, {17: "0.5"}, {17: "1.5"}, {"17,9": 1}, {17: "Infinity"}])
def test_unreadable_group_stops_the_conversion(tmp_path, entry):
    # cut to integers, 0.5 would drop the group, 1.5 count it once and 17,9 stand for another group
    with pytest.raises(ConversionError, match="'Water' has an unreadable entry in its UNIFAC group list"):
        convert_file(_flash(tmp_path, water={"UNIFACGroups": entry}))


def test_missing_group_list_stops_the_conversion(tmp_path):
    with pytest.raises(ConversionError, match="'Water' has no UNIFAC group list in the file"):
        convert_file(_flash(tmp_path, water={}))


def test_parameter_notes():
    def notes(model, *groups):
        return " ".join(uf.unifac_spec(model, dict(zip("abc", groups)), dict(zip("abc", "abc")))[1])
    # 1,4-dioxane with triethylamine: no published CH2O/(C)3N parameters in the Dortmund table
    text = notes("MODFAC", {2: 2, 25: 2}, {1: 3, 2: 2, 35: 1})
    assert "no interaction parameters for the main groups CH2O/(C)3N" in text
    assert "fitted" in notes("UNIFAC", {15: 1, 2: 1, 30: 1}) and "83.02 K instead of 8.642 K" in notes(
        "UNIFAC", {15: 1, 2: 1, 30: 1})
    assert "H2O/ACNH2 differ from the published table" in notes("UNIFAC", {17: 1}, {10: 5, 37: 1})
    assert notes("UNIFAC", {17: 1}, {1: 1, 2: 1, 15: 1}) == ""


@pytest.mark.parametrize("model,a,b,label", [
    # heptane, benzene and water with NMP; water with diethylene glycol; methanol amide; HFC
    ("UNIFAC", {1: 2, 2: 5}, {85: 1}, "CH2/NMP"), ("UNIFAC", {10: 6}, {85: 1}, "ACH/NMP"),
    ("UNIFAC", {17: 1}, {85: 1}, "H2O/NMP"), ("UNIFAC", {17: 1}, {2: 2, 15: 1, 100: 1}, "H2O/OCCOH"),
    ("UNIFAC", {15: 1, 2: 1, 1: 1}, {1: 1, 95: 1}, "OH/CON(AM)"), ("UNIFAC", {10: 6}, {71: 6}, "ACH/ACF"),
    ("MODFAC", {1: 2, 16: 1}, {110: 1}, None), ("MODFAC", {5: 1, 1: 1}, {110: 1, 78: 2}, "C=C/SULFONE"),
])
def test_every_pair_that_differs_from_dwsim_is_announced(model, a, b, label):
    """heptane at 5 % in NMP: gamma is 7.7 with the published parameters and 1.2 with those DWSIM ends up with."""
    notes = [n for n in uf.unifac_spec(model, {"a": a, "b": b}, {"a": "a", "b": "b"})[1] if "differ from the" in n]
    assert (label is None and not notes) or (len(notes) == 1 and label in notes[0])


def test_differing_pairs_are_pairs_of_the_table():
    for model, pairs in uf._DIFFERS_IN_DWSIM.items():
        mains = {g.main for g in uf.subgroup_table(model).values()}
        assert all(m < n and {m, n} <= mains for m, n in pairs)
        assert not pairs & {tuple(sorted(k)) for k in uf._FITTED_TO_DWSIM[model]}


def test_differing_surface_area_is_announced():
    notes = uf.unifac_spec("UNIFAC", {"dcm": {48: 1}, "ethanol": {1: 1, 2: 1, 15: 1}}, {"dcm": "dcm", "ethanol": "e"})[1]
    assert len(notes) == 1 and "surface area 1.998 for the subgroup CH2CL2" in notes[0]


def test_supported_and_still_unsupported_packages(tmp_path):
    assert SUPPORTED_PACKAGES["UNIFAC"] == "UNIFAC" and SUPPORTED_PACKAGES["MODFAC"] == "MODFAC"
    for kind in ("NISTMFAC", "UNIFACLL"):
        with pytest.raises(ConversionError, match=kind):
            convert_file(_flash(tmp_path, package=kind))


# ---------------------------------------------------------------------------
# inside IDAES
# ---------------------------------------------------------------------------
def _liquid_state(path, T, P, z):
    """A state block of the converted package with all values set, not solved."""
    fs = read_flowsheet(path)
    spec = thermo_spec(fs, fs.packages[fixture.PACKAGE_ID])
    m = pyo.ConcreteModel()
    m.fs = FlowsheetBlock(dynamic=False)
    m.fs.props = GenericParameterBlock(**build_property_config(spec))
    m.fs.state = m.fs.props.build_state_block([1], defined_state=True)
    b = m.fs.state[1]
    b.flow_mol.value, b.temperature.value, b.pressure.value = 1.0, T, P
    for (p, j), v in b.mole_frac_phase_comp.items():
        v.value = z[j]
    for j, v in z.items():
        b.mole_frac_comp[j].value = v
    return spec, b


def _fugacity_over_x(b, j):
    eos = b.params.Liq.config.equation_of_state
    return pyo.value(eos.fug_phase_comp(b, "Liq", j) / b.mole_frac_phase_comp["Liq", j])


@pytest.mark.parametrize("package", ["UNIFAC", "MODFAC"])
def test_compound_without_groups_gets_wilson_k_value(tmp_path, package):
    path = _two_compounds(tmp_path, ("Propane", "Ethanol"), {"Propane": NO_GROUPS, "Ethanol": ETHANOL}, package)
    note = [n for n in convert_file(path).notes if "Wilson" in n]
    assert len(note) == 1 and "no groups for Propane" in note[0]
    # 5 bar away from the vapour pressure a Poynting factor would show (0.7 %)
    T, P, z = 300.0, 1.5e6, {"Propane": 0.4, "Ethanol": 0.6}
    spec, b = _liquid_state(path, T, P, z)
    assert spec["unifac"]["wilson_k"] == ["Propane"]
    c = spec["components"]["Propane"]
    wilson = c["pc"] * math.exp(5.373 * (1 + c["omega"]) * (1 - c["tc"] / T))
    assert _fugacity_over_x(b, "Propane") == pytest.approx(wilson, rel=1e-9)
    # ethanol keeps gamma * Psat, within the Poynting factor at 15 bar (3.5 %)
    c = spec["components"]["Ethanol"]
    lng = uf.unifac_ln_gamma(["Propane", "Ethanol"], spec["unifac"], z, T)["Ethanol"]
    ps = corr.psat_value(c["psat"], T, c["tc"], c["pc"], c["omega"])
    assert 1.0 - 1e-9 <= _fugacity_over_x(b, "Ethanol") / (math.exp(lng) * ps) < 1.04


def test_supercritical_compound_without_groups_gets_no_gamma(tmp_path):
    path = _two_compounds(tmp_path, ("Hydrogen", "Ethanol"), {"Hydrogen": NO_GROUPS, "Ethanol": ETHANOL})
    c = convert_file(path)
    assert c.thermo["unifac"]["wilson_k"] == []
    assert any("no groups for Hydrogen" in n and "critical temperature" in n for n in c.notes)


def test_compound_that_crosses_its_critical_temperature_is_announced(tmp_path):
    path = _two_compounds(tmp_path, ("Propane", "Ethanol"), {"Propane": NO_GROUPS, "Ethanol": ETHANOL})
    fs = read_flowsheet(path)
    s1, s2 = fs.streams.values()

    def spec_and_notes(T1, T2):
        s1.temperature, s2.temperature = T1, T2                # propane: Tc = 369.83 K
        spec = thermo_spec(fs, fs.packages[fixture.PACKAGE_ID])
        return spec["unifac"]["wilson_k"], [n for n in spec["notes"] if "Propane also occurs below" in n]
    assert spec_and_notes(300.0, 340.0) == (["Propane"], [])
    assert spec_and_notes(400.0, 420.0) == ([], [])
    wilson, notes = spec_and_notes(300.0, 400.0)
    assert wilson == [] and len(notes) == 1 and "Wilson's K-value" in notes[0]


def test_package_options_are_those_of_the_other_activity_models(tmp_path):
    def options(package):
        fs = read_flowsheet(_flash(tmp_path, package))
        cfg = build_property_config(thermo_spec(fs, fs.packages[fixture.PACKAGE_ID]))
        return cfg["parameter_data"].get("dwsim_options") or {}
    assert options("UNIFAC") == options("MODFAC") == options("NRTL")


def test_generated_script_carries_its_parameters(tmp_path):
    code = convert(read_flowsheet(_flash(tmp_path))).code
    assert "'5|7': [353.5, 0.0, 0.0]" in code.replace('"', "'")


@pytest.mark.solve
@need_ipopt
@pytest.mark.parametrize("package", ["UNIFAC", "MODFAC"])
def test_flash_reaches_equilibrium(tmp_path, package):
    v = validate(convert_file(_flash(tmp_path, package)), keep_model=True)
    assert v.optimal and v.degrees_of_freedom == 0 and not v.init_failed
    u = v.model.fs.u_FLASH
    T, P = pyo.value(u.vap_outlet.temperature[0]), pyo.value(u.vap_outlet.pressure[0])
    x = {j: pyo.value(u.liq_outlet.mole_frac_comp[0, j]) for j in ("Ethanol", "Water")}
    y = {j: pyo.value(u.vap_outlet.mole_frac_comp[0, j]) for j in ("Ethanol", "Water")}
    assert 0.2 < pyo.value(u.vap_outlet.flow_mol[0]) / 10.0 < 0.9
    spec = convert_file(_flash(tmp_path, package)).thermo
    lng = uf.unifac_ln_gamma(list(x), spec["unifac"], x, T)
    for j, c in spec["components"].items():
        K = math.exp(lng[j]) * corr.psat_value(c["psat"], T, c["tc"], c["pc"], c["omega"]) / P
        assert y[j] / x[j] == pytest.approx(K, rel=1.5e-3)          # a Poynting factor is within that at 1 atm

"""Columns: the ChemSep parser, the stage model and the conversion of both kinds of column."""
import json
import math

import pyomo.environ as pyo
import pytest

import column_fixture as cf
import fixture
from dwsim2idaes import ConversionError, chemsep, convert, convert_file, load_module, read_flowsheet, validate
from dwsim2idaes import runtime as rt
from dwsim2idaes.codegen import analyze
from dwsim2idaes.graph import to_dot, to_mermaid


@pytest.fixture()
def need_ipopt():
    from idaes.core.solvers import get_solver
    if not get_solver().available(exception_flag=False):
        pytest.skip("ipopt is not available")


def _cut_reason(path):
    """The note of a column that was cut, after checking that the rest of the flowsheet is converted."""
    with pytest.raises(ConversionError):
        convert_file(path)
    c = convert_file(path, cut_unsupported=True)
    assert c.cut_units == ["COLUMN"] and not c.columns
    assert {u.tag for u in c.units} == {"PREHEAT", "COOLER"}
    (note,) = [n for n in c.notes if "was cut out" in n]
    return note


# ---------------------------------------------------------------------------
# ChemSep's text
# ---------------------------------------------------------------------------
def test_chemsep_text_is_parsed():
    p = cf.profile("chemsep")
    c = chemsep.parse(cf.chemsep_text(p))
    assert c.names == list(cf.NAMES) and c.cas == ["64-17-5", "7732-18-5"]
    assert (c.condenser, c.reboiler, c.n_stages) == ("total", "partial", cf.N)
    assert (c.k_model, c.activity, c.enthalpy) == ("dechema", "nrtl", "ideal")
    # the first Type/Value lines count, not those of the initial guess; kmol/s -> mol/s
    assert c.condenser_spec == ("ratio", cf.REFLUX, None)
    assert c.reboiler_spec[:2] == ("product_flow", pytest.approx(cf.BOTTOMS))
    # pairs marked * in the input are taken from the table of applied parameters
    assert c.bip["nrtl"] == {(0, 1): pytest.approx(list(cf.NRTL_J_MOL), rel=1e-6)}
    assert c.converged and chemsep.unsupported_reason(c) is None
    # both blocks of a composition table (stages 1-5 and 6-8), components in rows
    for j in range(cf.N):
        assert c.x[j] == pytest.approx(p["x"][j], abs=1e-8)
        assert c.k_values[j] == pytest.approx([b / a for a, b in zip(p["x"][j], p["y"][j])], rel=1e-8)
    assert c.vapor[1:] == pytest.approx(p["vapor"][1:]) and c.vapor[0] == pytest.approx(p["distillate"])
    assert c.h_vapor == pytest.approx(p["h_vapor"]) and c.reboiler_duty == pytest.approx(p["reboiler_duty"])
    (f,) = c.feeds
    assert (f.stage, f.split, f.flow, f.vapor_fraction) == (cf.FEED_STAGE, "split", pytest.approx(cf.FLOW), 0.0)
    assert c.top.phase == "Liq" and c.bottom.flow == pytest.approx(cf.BOTTOMS)


@pytest.mark.parametrize("unit", ["cal/mol", "K"])
def test_chemsep_interaction_parameters_are_converted_to_joule(unit):
    c = chemsep.parse(cf.chemsep_text(cf.profile("chemsep"), unit=unit))
    assert c.bip["nrtl"][0, 1] == pytest.approx(list(cf.NRTL_J_MOL), rel=1e-6)


def test_last_section_of_the_chemsep_text_counts():
    p = cf.profile("chemsep")
    text = cf.chemsep_text(p) + "[Condenser]\n7 Type\n0.68 Value Qcondenser\n1 1st comp.\n"
    assert chemsep.parse(text).condenser_spec == ("mole_fraction", 0.68, 0)


def test_other_cape_open_units_are_not_columns():
    assert chemsep.extract(None) is None
    assert chemsep.extract("not base64 !") is None
    assert chemsep.extract("AAECAwQFBgc=") is None


@pytest.mark.parametrize("text", ["", "[ChemSep]\n", "[ChemSep]\n[Cape-Open]\n3 components\nWater\n7732-18-5\n18 Mw\n"])
def test_damaged_chemsep_text_is_an_error_not_a_crash(text):
    with pytest.raises(chemsep.ChemSepError):
        chemsep.parse(text)


# ---------------------------------------------------------------------------
# activity models that only columns use
# ---------------------------------------------------------------------------
GROUPS = {   # ethanol (1 CH3, 1 CH2, 1 OH) and water; Hansen et al. 1991 parameters
    "R": [0.9011, 0.6744, 1.0, 0.92], "Q": [0.848, 0.540, 1.2, 1.4], "main": [0, 0, 1, 2],
    "nu": [[1.0, 1.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
    "a": [[0.0, 986.5, 1318.0], [156.4, 0.0, 353.5], [300.0, -229.1, 0.0]],
    "b": [[0.0] * 3] * 3, "c": [[0.0] * 3] * 3}
NRTL = {"A|B": dict(A12=-120.0, A21=1300.0, B12=0.0, B21=0.0, C12=0.0, C21=0.0, alpha12=0.3)}
MODELS = {
    "nrtl": {"activity": "nrtl", "nrtl": NRTL},
    "wilson": {"activity": "wilson", "wilson": {"A|B": {"A12": 300.0, "A21": 950.0}}, "volume": {"A": 5.9e-5, "B": 1.8e-5}},
    "uniquac": {"activity": "uniquac", "uniquac": {"A|B": -400.0, "B|A": 1200.0}, "r": {"A": 2.1055, "B": 0.92},
                "q": {"A": 1.972, "B": 1.4}, "q_prime": {"A": 0.92, "B": 1.0}},
    "unifac": {"activity": "unifac", "groups": GROUPS, "order": ["A", "B"]},
    "modified_unifac": {"activity": "modified_unifac", "order": ["A", "B"], "groups": dict(
        GROUPS, b=[[0.0, -4.0, 1.0], [-1.0, 0.0, 0.5], [0.8, 0.2, 0.0]],
        c=[[0.0, 1e-3, 0.0], [2e-3, 0.0, -1e-3], [0.0, 1e-3, 0.0]])},
}


@pytest.mark.parametrize("model", sorted(MODELS))
def test_activity_models_are_thermodynamically_consistent(model):
    """ln gamma_i is the partial molar g^E/RT, and h^E = -R T^2 d(g^E/RT)/dT."""
    from dwsim2idaes.column import liquid_model
    par, T = MODELS[model], 345.0

    def total(nA, nB, T=T):
        n = nA + nB
        x = {"A": nA / n, "B": nB / n}
        g = liquid_model(par, ["A", "B"], x, T)
        return n * sum(x[i] * pyo.value(g[i]) for i in x)

    for x in (0.05, 0.4, 0.9):
        g = liquid_model(par, ["A", "B"], {"A": x, "B": 1 - x}, T)
        d = 1e-5
        assert pyo.value(g["A"]) == pytest.approx((total(x + d, 1 - x) - total(x - d, 1 - x)) / (2 * d), abs=1e-7)
        assert pyo.value(g["B"]) == pytest.approx((total(x, 1 - x + d) - total(x, 1 - x - d)) / (2 * d), abs=1e-7)
        dT = 0.01
        slope = (total(x, 1 - x, T + dT) - total(x, 1 - x, T - dT)) / (2 * dT)
        h = pyo.value(liquid_model(par, ["A", "B"], {"A": x, "B": 1 - x}, T, enthalpy=True))
        assert h == pytest.approx(-8.314462618 * T**2 * slope, rel=1e-5, abs=1e-4)


def test_unifac_reproduces_a_published_value():
    """Acetone(1)/n-pentane(2), x1 = 0.047, 307 K: gamma = 4.99, 1.005 (Reid, Prausnitz, Poling, example 8-12)."""
    from dwsim2idaes.column import unifac_groups
    table = {"R": [0.9011, 0.6744, 1.6724], "Q": [0.848, 0.540, 1.488], "main": [0, 0, 1],
             "nu": [[1.0, 0.0, 1.0], [2.0, 3.0, 0.0]],
             "a": [[0.0, 476.40], [26.76, 0.0]], "b": [[0.0] * 2] * 2, "c": [[0.0] * 2] * 2}
    g = unifac_groups(["ac", "c5"], table, {"ac": 0.047, "c5": 0.953}, 307.0)
    assert math.exp(pyo.value(g["ac"])) == pytest.approx(4.99, abs=0.02)
    assert math.exp(pyo.value(g["c5"])) == pytest.approx(1.005, abs=0.001)


# ---------------------------------------------------------------------------
# conversion
# ---------------------------------------------------------------------------
def test_native_column_is_converted_from_its_specifications(tmp_path):
    c = convert_file(cf.native(tmp_path / "n.dwxmz"))
    assert not c.cut_units
    (col,) = c.columns.values()
    assert (col["source"], col["condenser"], col["reboiler"], len(col["pressure"])) == ("DWSIM", "total", "partial", 8)
    assert [(s["section"], s["type"], s["value"]) for s in col["specs"]] == [
        ("condenser", "ratio", cf.REFLUX), ("reboiler", "product_flow", pytest.approx(cf.BOTTOMS))]     # kmol/h -> mol/s
    assert "k_correction" not in col                     # DWSIM's own package, so nothing is calibrated
    assert col["feeds"]["feed_1"]["stage"] == cf.FEED_STAGE
    assert "u.reflux_ratio.fix(2.0)" in c.code and "u.bottoms_flow.fix(6.5)" in c.code
    assert any("is solved from its specifications" in n for n in c.notes)


def test_chemsep_column_uses_its_own_model_and_says_so(tmp_path):
    c = convert_file(cf.chemsep(tmp_path / "c.dwxmz"))
    (col,) = c.columns.values()
    assert col["source"] == "ChemSep" and col["thermo"]["column_liquid"]["activity"] == "nrtl"
    # the stored K-values differ from the model by the offsets of the fixture; regression finds them again
    Tm = col["k_correction_temperature"]
    for name, (a, b) in cf.K_OFFSET.items():
        got_a, got_b = col["k_correction"][name]
        assert got_b == pytest.approx(b, rel=1e-3)
        assert got_a == pytest.approx(a + b * (1 / Tm - 1 / 360.0), abs=1e-5)
    (note,) = [n for n in c.notes if "calibrated" in n]
    assert "COLUMN" in note and "stored stage profile" in note


@pytest.mark.parametrize("make, kw, reason", [
    (cf.chemsep, dict(operation="1 Operation Flash"), "single flash stage"),
    (cf.chemsep, dict(kind="8 Operation kind Simple Extractor"), "liquid-liquid extraction"),
    (cf.chemsep, dict(reactions=2), "2 reaction(s)"),
    (cf.chemsep, dict(k_model="5 K model Chao-Seader"), "chao_seader"),
    (cf.chemsep, dict(k_model="42 K model Something"), "K-value model '42'"),
    (cf.chemsep, dict(results=False), "no converged stage profile"),
    (cf.chemsep, dict(text="[ChemSep]\nnothing else\n"), "cannot be used"),
    (cf.chemsep, dict(feed="somewhere"), "unknown feed option"),
    (cf.native, dict(cls="AbsorptionColumn", OperationMode="Extractor"), "liquid-liquid extraction"),
    (cf.native, dict(results=False), "no converged stage profile"),
    (cf.native, dict(specs={"R": ("Component_Recovery", 95.0, "%", "Water")}), "'Component_Recovery' is not supported"),
    (cf.native, dict(specs={"R": ("Product_Molar_Flow_Rate", 1.0, "bbl/d", "")}), "unknown unit 'bbl/d'"),
    (cf.native, dict(OverrideCalculationRoutine="true"), "custom script"),
])
def test_unsupported_column_is_cut_and_the_note_says_why(tmp_path, make, kw, reason):
    assert reason in _cut_reason(make(tmp_path / "u.dwxmz", **kw))


def test_profile_that_does_not_fit_the_model_is_cut(tmp_path):
    def swap(p):                                         # the volatilities change sides from stage to stage
        for j in range(0, cf.N, 2):
            p["x"][j], p["y"][j] = p["y"][j], p["x"][j]
    assert "does not reproduce its stored K-values" in _cut_reason(cf.native(tmp_path / "x.dwxmz", profile_edit=swap))


def test_one_stage_that_does_not_fit_the_model_is_enough(tmp_path):
    """The median over the stages does not see it, and an offset per stage would replace the model there."""
    def spoil(p):
        p["y"][3] = [0.95, 0.05]
    assert "does not reproduce its stored K-values on every stage" in _cut_reason(
        cf.native(tmp_path / "o.dwxmz", profile_edit=spoil))


def test_other_cape_open_unit_is_cut(tmp_path):
    p = cf.profile("chemsep")
    streams, units = cf._flowsheet_parts(p, fixture.unit("CO-1", "COLUMN", "CapeOpenUO", ["MAT-s1"],
                                                         ["MAT-dist", "MAT-bot"], PersistedData="AAECAwQ="))
    path = fixture.write(tmp_path / "o.dwxmz", streams, units, compounds=cf.NAMES, package="Raoult")
    assert "only ChemSep columns" in _cut_reason(path)


def test_columns_can_be_switched_off(tmp_path):
    fs = read_flowsheet(cf.native(tmp_path / "n.dwxmz"))
    c = convert(fs, cut_unsupported=True, columns=False)
    assert c.cut_units == ["COLUMN"] and any("switched off" in n for n in c.notes)
    with pytest.raises(ConversionError):
        convert(fs, columns=False)


def test_a_column_does_not_take_the_flowsheet_with_it(tmp_path):
    """The column's bottoms, which only the column touches, use a package that cannot be translated."""
    from dwsim2idaes.ir import PropertyPackage
    fs = read_flowsheet(cf.native(tmp_path / "n.dwxmz"))
    fs.packages["odd"] = PropertyPackage(id="odd", kind="NoSuchModel", tag="odd")
    next(s for s in fs.streams.values() if s.tag == "BOT").package_id = "odd"
    with pytest.raises(ConversionError):
        convert(fs)
    c = convert(fs, cut_unsupported=True)
    assert c.cut_units == ["COLUMN"] and {u.tag for u in c.units} == {"PREHEAT", "COOLER"}
    assert any("NoSuchModel" in n for n in c.notes)

    fs = read_flowsheet(cf.native(tmp_path / "n.dwxmz"))    # the same for the package of the column itself
    fs.packages["odd"] = PropertyPackage(id="odd", kind="NoSuchModel", tag="odd")
    next(u for u in fs.units.values() if u.tag == "COLUMN").package_id = "odd"
    assert analyze(fs)["unsupported_units"] == ["DistillationColumn"]
    assert convert(fs, cut_unsupported=True).cut_units == ["COLUMN"]


def test_redundant_product_flows_are_replaced_by_the_stored_reflux_ratio(tmp_path):
    D = cf.FLOW - cf.BOTTOMS
    c = convert_file(cf.native(tmp_path / "r.dwxmz", specs={"C": ("Product_Molar_Flow_Rate", D, "mol/s", "")}))
    (col,) = c.columns.values()
    assert [(s["type"], s["value"]) for s in col["specs"]] == [
        ("ratio", pytest.approx(cf.REFLUX, rel=1e-6)), ("product_flow", pytest.approx(cf.BOTTOMS))]
    assert any("both product flows are specified" in n for n in c.notes)


def test_specification_changed_after_the_last_run(tmp_path):
    """The streams of the flowsheet belong to the stored profile, so the model does as well."""
    c = convert_file(cf.native(tmp_path / "s.dwxmz", specs={"C": ("Stream_Ratio", 3.0, "", "")}))
    (note,) = [n for n in c.notes if "changed after the last run" in n]
    assert "specified as 3," in note and "fix reflux_ratio at 3 " in note
    (col,) = c.columns.values()
    assert col["specs"][0]["value"] == pytest.approx(cf.REFLUX, rel=1e-6)


def test_duty_specification_is_compared_with_the_enthalpy_balance_of_the_profile(tmp_path):
    q = -cf.profile("native")["condenser_duty"] / 1e3                      # kW removed, as DWSIM specifies it
    c = convert_file(cf.native(tmp_path / "q.dwxmz", specs={"C": ("Heat_Duty", -q, "kW", "")}))
    assert not any("changed after" in n for n in c.notes)
    (spec, _) = next(iter(c.columns.values()))["specs"]
    assert (spec["type"], spec["value"]) == ("duty", pytest.approx(-1e3 * q))
    c = convert_file(cf.native(tmp_path / "r.dwxmz", specs={"C": ("Heat_Duty", -0.7 * q, "kW", "")}))
    assert any("condenser duty is specified" in n and "changed after the last run" in n for n in c.notes)
    (spec, _) = next(iter(c.columns.values()))["specs"]
    assert spec["value"] == pytest.approx(-1e3 * q, rel=1e-3)


@pytest.mark.parametrize("sid, key", [("C", "condenser_duty"), ("R", "reboiler_duty")])
def test_duty_specification_with_the_other_sign_is_the_same_specification(tmp_path, sid, key):
    """DWSIM counts heat removed as positive in some versions and as negative in others."""
    q = cf.profile("native")[key]
    ratio = {} if sid == "C" else {"C": ("Stream_Ratio", cf.REFLUX, "", "")}
    for sign in (1.0, -1.0):
        c = convert_file(cf.native(tmp_path / "s.dwxmz", specs={**ratio, sid: ("Heat_Duty", sign * q / 1e3, "kW", "")}))
        assert not any("changed after" in n for n in c.notes)
        assert f"u.{key}.fix({q!r}"[:24] in c.code


def test_vapour_equation_of_state_that_is_left_out_is_noted(tmp_path):
    text = cf.chemsep_text(cf.profile("chemsep"), k_model="3 K model Gamma-Phi")
    for eos, noted in (("2 Equation of State Virial", True), ("1 Equation of State Ideal gas law", False)):
        c = convert_file(cf.chemsep(tmp_path / "v.dwxmz", text=text.replace("*  Cubic EOS *", f"{eos}\n*  Cubic EOS *")))
        assert c.columns and any("virial equation of state for the vapour" in n for n in c.notes) == noted


def test_subcooled_condenser_is_cut(tmp_path):
    """The stage equations put the condenser at the bubble point."""
    text = cf.chemsep_text(cf.profile("chemsep"))
    for value, cut in (("5.0", True), ("*", False)):
        path = cf.chemsep(tmp_path / "s.dwxmz", text=text.replace(" Value Qcondenser\n", f" Value Qcondenser\n{value} Subcooling\n"))
        assert bool(convert_file(path, cut_unsupported=True).cut_units) == cut
        if cut:
            assert "5 K away from saturation" in _cut_reason(path)


def test_negligible_compound_is_left_out_of_the_stages(tmp_path):
    fs = read_flowsheet(cf.native(tmp_path / "n.dwxmz"))
    odd = "Methane"
    import copy
    with_gas = read_flowsheet(fixture.cooler_flash(tmp_path / "m.dwxmz"))
    fs.compounds[odd] = copy.deepcopy(with_gas.compounds[odd])
    for s in fs.streams.values():
        s.z[odd] = 1e-10
    col = next(u for u in fs.units.values() if u.tag == "COLUMN").params["Column"]["results"]
    col["compounds"] += "," + odd
    for rows, v in ((col["xf"], 1e-13), (col["yf"], 1e-10), (col["Kf"], 1e3)):
        for row in rows:
            row.append(v)
    c = convert(fs)
    (data,) = c.columns.values()
    assert data["components"] == list(cf.NAMES) and "Methane" in c.thermo["components"]
    assert any("Methane" in n and "left out of the stage equations" in n for n in c.notes)
    # above that it stays, and its K-values are calibrated without touching the others
    for s in fs.streams.values():
        s.z[odd] = 1e-6
    for row in col["yf"]:
        row[2] = 1e-6
    for row in col["xf"]:
        row[2] = 1e-9
    col["xf"][0][2] = 1e-6 * cf.FLOW / (cf.FLOW - cf.BOTTOMS)
    c = convert(fs)
    (data,) = c.columns.values()
    assert data["components"] == [*cf.NAMES, odd]
    assert data["k_correction"][odd] != [0.0, 0.0] and data["k_correction"]["Water"] == [0.0, 0.0]
    assert any("K-values of Methane alone calibrated" in n for n in c.notes)
    # DWSIM lost it on the way to the distillate: it passes the stages by
    col["xf"][0][2] = 1e-8
    c = convert(fs)
    (data,) = c.columns.values()
    assert data["components"] == list(cf.NAMES) and data["left_out"] == {odd: "distillate"}
    assert any("does not balance" in n for n in c.notes)


def test_gas_volume_flow_at_standard_conditions(tmp_path):
    # 3000 m3/d at DWSIM's standard conditions are saved as 1.46569110266873 mol/s
    from dwsim2idaes.column_convert import _native_spec
    spec = _native_spec({"type": "Product_Molar_Flow_Rate", "value": 3000.0, "unit": "m3/d @ SC", "component": ""},
                        "reboiler", list(cf.NAMES), None)
    assert spec["value"] == pytest.approx(1.46569110266873, rel=1e-9)


@pytest.mark.parametrize("makeup, is_open", [(0.0, False), (0.4, True)])
def test_recycle_with_unsteady_results_stays_open(tmp_path, makeup, is_open):
    c = convert_file(cf.recycle(tmp_path / "r.dwxmz", makeup=makeup))
    assert not c.cut_units and set(c.open_recycles) == ({"REC"} if is_open else set())
    assert c.streams["BACK"]["is_feed"] == is_open
    assert any("recycle 'REC' is left open" in n and "Water" in n for n in c.notes) == is_open


def test_product_away_from_its_stage_temperature(tmp_path):
    """Colder liquid keeps its distance; hotter liquid would boil and leaves at the stage temperature."""
    for shift, kept in ((-3.0, True), (3.0, False)):
        c = convert_file(cf.native(tmp_path / f"t{shift}.dwxmz", bottoms_shift=shift))
        (col,) = c.columns.values()
        assert col["products"]["bottoms"].get("temperature_offset") == (pytest.approx(shift) if kept else None)
        assert any(f"{shift:+.2f} K away" in n and ("is kept" in n) == kept for n in c.notes)


def test_profile_that_is_no_steady_state_is_cut(tmp_path):
    def leak(p):
        p["liquid"][3] *= 1.1
    assert "not a steady state" in _cut_reason(cf.native(tmp_path / "l.dwxmz", profile_edit=leak))


def test_profile_of_another_state_is_cut(tmp_path):
    def rescale(p):                                       # the streams keep the old flows
        for key in ("vapor", "liquid"):
            p[key] = [1.2 * v for v in p[key]]
        p["distillate"] *= 1.2
    text = cf.chemsep_text(_edited("chemsep", rescale))
    assert "older state" in _cut_reason(cf.chemsep(tmp_path / "o.dwxmz", text=text))


def _edited(kind, edit):
    p = cf.profile(kind)
    edit(p)
    return p


def test_cli_inspect_names_convertible_columns(tmp_path, capsys):
    from dwsim2idaes.cli import main
    assert main(["inspect", cf.native(tmp_path / "n.dwxmz")]) == 0
    out = capsys.readouterr().out
    assert [ln.split()[-1] for ln in out.splitlines() if "DistillationColumn" in ln][0] == "converted"
    main(["inspect", cf.chemsep(tmp_path / "c.dwxmz", reactions=1)])
    out = capsys.readouterr().out
    assert "unsupported" in [ln for ln in out.splitlines() if "CapeOpenUO" in ln][0]
    assert "reactive columns are not supported" in out


def test_graph_shows_a_column_and_a_cut_column(tmp_path):
    fs = read_flowsheet(cf.chemsep(tmp_path / "c.dwxmz"))
    text = to_mermaid(fs, convert(fs))
    assert "COLUMN" in text and ":::column" in text and "(cut)" not in text
    fs = read_flowsheet(cf.chemsep(tmp_path / "d.dwxmz", reactions=1))
    assert "(cut)" in to_mermaid(fs) and "(cut)" in to_mermaid(fs, convert(fs, cut_unsupported=True))
    assert "COLUMN" in to_dot(fs)


# ---------------------------------------------------------------------------
# solution
# ---------------------------------------------------------------------------
@pytest.mark.solve
@pytest.mark.parametrize("make", [cf.native, cf.chemsep])
def test_solved_column_reproduces_the_stored_profile(tmp_path, need_ipopt, make):
    c = convert_file(make(tmp_path / "p.dwxmz"))
    v = validate(c, keep_model=True)
    assert v.optimal and v.degrees_of_freedom == 0 and not v.init_failed
    (row,) = v.columns
    assert not row["held"] and row["k_calibrated"] == (make is cf.chemsep)
    assert row["max_abs_dx"] < 1e-5 and row["max_abs_dT_K"] < 1e-2 and row["max_rel_dV"] < 1e-4
    assert v.summary["max_abs_dT_K"] < 1e-2 and v.summary["max_rel_dF"] < 1e-5
    duty = {d["unit"]: d for d in v.duties}
    # DWSIM stores the heat removed in the condenser as positive, ChemSep as negative: both are compared
    for end in ("condenser", "reboiler"):
        assert abs(duty[f"COLUMN ({end})"]["rel"]) < 1e-4
    col = v.model.fs.u_COLUMN
    assert pyo.value(col.condenser_duty[0]) < 0 < pyo.value(col.reboiler_duty[0])
    assert "max |dx|" in v.report() and "COLUMN" in v.report()
    json.dumps(v.columns)


@pytest.mark.solve
def test_column_answers_to_feed_and_specification(tmp_path, need_ipopt):
    """The column is a model and not a stored result: more reflux gives purer ethanol at a higher duty."""
    mod = load_module(convert_file(cf.native(tmp_path / "p.dwxmz")).code)
    m, res = mod.build_and_solve()
    assert rt._ok(res) and rt.dof(m) == 0
    col = m.fs.u_COLUMN
    before = pyo.value(col.x[1, "Ethanol"]), pyo.value(col.reboiler_duty[0])
    col.reflux_ratio.fix(3.0)
    assert rt._ok(rt.solve(m))
    assert pyo.value(col.x[1, "Ethanol"]) > before[0] + 0.01
    assert pyo.value(col.reboiler_duty[0]) > 1.2 * before[1]
    feed = m.fs.u_PREHEAT.inlet
    feed.flow_mol.fix(11.0)
    assert rt._ok(rt.solve(m))
    top = pyo.value(col.distillate.flow_mol[0])
    assert top == pytest.approx(11.0 - cf.BOTTOMS, rel=1e-6)          # the bottoms flow is specified
    for i in cf.NAMES:
        balance = sum(pyo.value(p.flow_mol[0] * p.mole_frac_comp[0, i]) for p in (col.distillate, col.bottoms))
        assert balance == pytest.approx(11.0 * cf.Z[i], rel=1e-6)


@pytest.mark.solve
def test_specification_can_be_swapped(tmp_path, need_ipopt):
    m, _ = load_module(convert_file(cf.native(tmp_path / "p.dwxmz")).code).build_and_solve()
    col = m.fs.u_COLUMN
    ratio = pyo.value(col.boilup_ratio)
    col.reflux_ratio.unfix()
    col.boilup_ratio.fix(1.1 * ratio)
    assert rt.dof(m) == 0 and rt._ok(rt.solve(m))
    assert pyo.value(col.reflux_ratio) > cf.REFLUX


@pytest.mark.solve
def test_sweep_sensitivity_and_optimisation_reach_the_column(tmp_path, need_ipopt):
    from dwsim2idaes import grid_sweep, optimize_flowsheet, parametric_sweep, sensitivity_analysis
    m, _ = load_module(convert_file(cf.chemsep(tmp_path / "p.dwxmz")).code).build_and_solve()
    col = m.fs.u_COLUMN
    grid = grid_sweep(m, {"R": ("u_COLUMN.reflux_ratio", [1.5, 2.0, 2.5]), "B": ("u_COLUMN.bottoms_flow", [6.4, 6.6])},
                      {"x": "u_COLUMN.x[1,Ethanol]", "Q": "u_COLUMN.reboiler_duty[0]"})
    assert grid.n_optimal == 6
    x = {(r["inputs"]["R"], r["inputs"]["B"]): r["outputs"]["x"] for r in grid.rows}
    assert x[1.5, 6.6] < x[2.0, 6.6] < x[2.5, 6.6] and x[2.0, 6.4] < x[2.0, 6.6]
    assert pyo.value(col.reflux_ratio) == cf.REFLUX                       # restored
    sweep = parametric_sweep(m, "u_PREHEAT.outlet.temperature[0]", [340.0, 345.0], {"Q": "u_COLUMN.reboiler_duty[0]"})
    assert sweep.n_optimal == 2 and sweep.rows[0]["outputs"]["Q"] > sweep.rows[1]["outputs"]["Q"]    # colder feed
    sens = sensitivity_analysis(m, {"R": "u_COLUMN.reflux_ratio"}, {"Q": "u_COLUMN.reboiler_duty[0]"})
    assert "Q" in sens.format() and "R" in sens.format()
    # least reboiler duty for a purity
    best = optimize_flowsheet(m, objective=lambda m: col.reboiler_duty[0] * 1e-5,
                              decision_vars={"R": ("u_COLUMN.reflux_ratio", 1.0, 5.0)},
                              constraints={"purity": lambda m: col.x[1, "Ethanol"] >= 0.775})
    assert best.optimal and pyo.value(col.x[1, "Ethanol"]) == pytest.approx(0.775, abs=1e-4)
    assert pyo.value(col.reflux_ratio) > cf.REFLUX


@pytest.mark.solve
def test_offsets_make_the_stored_profile_the_base_case(tmp_path, need_ipopt):
    """K-values with a wiggle that two constants per compound cannot follow."""
    def wiggle(p):
        for j in range(cf.N):
            x, y = p["x"][j], p["y"][j]
            k = [y[i] / x[i] * (1.0 + 0.004 * (-1) ** (i + j)) for i in (0, 1)]
            p["x"][j] = [v / sum(a / b for a, b in zip(y, k)) for v in (a / b for a, b in zip(y, k))]
    c = convert_file(cf.native(tmp_path / "w.dwxmz", profile_edit=wiggle))
    (col,) = c.columns.values()
    assert "k_offset" in col
    (note,) = [n for n in c.notes if "anchored" in n]
    assert "no test of the model" in note and "anchor.set_value(0)" in note
    mod = load_module(c.code)
    m, res = mod.build_and_solve()
    unit = m.fs.u_COLUMN
    near = unit.profile_deviation()["max_abs_dx"]
    assert rt._ok(res) and mod.profile_deviations(m, mod.COLUMNS)[0]["anchored"]
    unit.anchor.set_value(0.0)
    assert rt._ok(rt.solve(m))
    assert unit.profile_deviation()["max_abs_dx"] > near
    assert not mod.profile_deviations(m, mod.COLUMNS)[0]["anchored"]


@pytest.mark.solve
def test_murphree_efficiency_lowers_the_separation(need_ipopt):
    ideal, real = cf.solve_profile("native"), cf.solve_profile("native", efficiency=0.6)
    assert real["x"][0][0] < ideal["x"][0][0] - 0.005
    j = 3                                                 # y_j = E K x_j + (1 - E) y_j+1
    y_star = [v / sum(real["y_star"][j]) for v in real["y_star"][j]]
    assert real["y"][j][0] < y_star[0]


@pytest.mark.solve
def test_solved_model_counts_as_solved(need_ipopt):
    """IPOPT may stop with 'infeasible' although every equation of a square model holds."""
    from pyomo.opt import SolverResults

    from dwsim2idaes.column import _solved
    m = pyo.ConcreteModel()
    m.x = pyo.Var(initialize=2.0)
    m.c = pyo.Constraint(expr=m.x**2 == 4.0 + 1e-7)
    said = SolverResults()
    said.solver.termination_condition = pyo.TerminationCondition.infeasible
    assert _solved(m, said) and rt._ok(said) and "infeasible" in said.solver.message
    m.x.set_value(2.1)
    said.solver.termination_condition = pyo.TerminationCondition.infeasible
    assert not _solved(m, said) and not _solved(m, None)


@pytest.mark.solve
def test_column_that_does_not_solve_is_held_at_the_stored_products(tmp_path, need_ipopt):
    c = convert_file(cf.native(tmp_path / "p.dwxmz"))
    c.code = c.code.replace("u.bottoms_flow.fix(6.5", "u.bottoms_flow.fix(11.0")
    v = validate(c, keep_model=True)                       # more bottoms than feed: no solution
    assert v.optimal and v.degrees_of_freedom == 0
    (row,) = v.columns
    assert row["held"] and "not solved" in v.report()
    held = [r for r in v.streams if r.get("held")]
    assert {r["stream"] for r in held} == {"DIST", "BOT"} and all(r["is_feed"] for r in held)
    p = cf.profile("native")
    assert pyo.value(v.model.fs.u_COOLER.inlet.flow_mol[0]) == pytest.approx(p["distillate"], rel=1e-6)
    # no report may leave that out: the notes still say that the column is solved
    from dwsim2idaes.analysis import parametric_sweep
    from dwsim2idaes.batch import case_record, write_csv
    from dwsim2idaes.column import solve_with_columns
    assert "Columns not solved" in v.to_html(c)
    write_csv([case_record("p.dwxmz", c, v, {})], tmp_path / "p.csv")
    head, line = (tmp_path / "p.csv").read_text(encoding="utf-8-sig").splitlines()[:2]
    assert dict(zip(head.split(","), line.split(",")))["columns_held"] == "1"
    assert solve_with_columns(v.model, c.columns).dwsim2idaes_held_columns == ["COLUMN"]
    # a sweep of its specification would give the same numbers at every point; one of its product is possible
    outputs = {"T": "u_COOLER.outlet.temperature"}
    with pytest.raises(ValueError, match="held at its DWSIM products"):
        parametric_sweep(v.model, "u_COLUMN.reflux_ratio", [1.0, 2.0], outputs)
    assert parametric_sweep(v.model, "u_COLUMN.distillate.flow_mol", [3.0, 4.0], outputs).n_optimal == 2


@pytest.mark.solve
def test_mesh_column_without_dwsim(need_ipopt):
    """The unit model on its own, from a straight-line start; also writes the profiles of the fixture."""
    for kind in ("native", "chemsep"):
        new, stored = cf.solve_profile(kind), cf.profile(kind)
        assert new["temperature"] == pytest.approx(stored["temperature"], abs=1e-4)
        assert new["reboiler_duty"] == pytest.approx(stored["reboiler_duty"], rel=1e-5)


@pytest.mark.solve
def test_held_two_phase_product_keeps_its_split(tmp_path, need_ipopt):
    """A product that DWSIM flashed into two phases is held by its vapour fraction, not by T."""
    path = cf.chemsep(tmp_path / "h.dwxmz", distillate_vapor=0.4)
    c = convert_file(path)
    (col,) = c.columns.values()
    assert col["reference"]["distillate"]["vapor_fraction"] == 0.4
    mod = load_module(c.code)
    m = mod.build_model()
    mod.set_specifications(m)
    mod.initialize(m)
    from dwsim2idaes.column import hold_columns
    assert hold_columns(m, mod.COLUMNS) == ["COLUMN"]
    assert rt.dof(m) == 0 and rt._ok(rt.solve(m))
    state = m.fs.u_COLUMN.distillate_state[0]
    assert pyo.value(state.phase_frac["Vap"]) == pytest.approx(0.4, abs=1e-6)
    for d in rt.unit_duties(m, mod.DUTIES):
        assert math.isnan(d["idaes_W"]) == d["unit"].startswith("COLUMN")


@pytest.mark.solve
def test_product_leaves_inside_its_phase(tmp_path, need_ipopt):
    """The cooler behind the column flashes at T and P: it has to see liquid, not a boundary."""
    from dwsim2idaes.column import PHASE_MARGIN_K
    v = validate(convert_file(cf.native(tmp_path / "b.dwxmz"), phases="vle"), keep_model=True)
    assert v.optimal
    inlet = v.model.fs.u_COOLER.control_volume.properties_in[0]
    assert set(inlet.phase_list) == {"Liq", "Vap"} and pyo.value(inlet.phase_frac["Vap"]) < 1e-3
    col = v.model.fs.u_COLUMN
    assert pyo.value(col.distillate.temperature[0]) == pytest.approx(
        pyo.value(col.temperature[1]) - PHASE_MARGIN_K, abs=1e-9)

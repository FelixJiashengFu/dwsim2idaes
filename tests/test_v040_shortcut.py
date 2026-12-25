"""ShortcutColumn: Fenske, Underwood, Gilliland and the two duties.

The saved products of the synthetic flowsheet are rough guesses, not a solution: the solved
unit is tested against closed-form results, IDAES' own bubble and dew points, and the
balances. Comparisons with real DWSIM results need the
DWSIM sample files and live in the validation reports.
"""
import math

import pyomo.environ as pyo
import pytest
from idaes.core.solvers import get_solver

import fixture
from dwsim2idaes import ConversionError, convert, convert_file, load_module, read_flowsheet, validate
from dwsim2idaes import runtime as rt
from dwsim2idaes import shortcut as sc

need_ipopt = pytest.mark.skipif(
    not get_solver().available(exception_flag=False), reason="ipopt unavailable"
)

# critical constants and ideal-gas Cp polynomials from the literature; Peng-Robinson
# needs nothing else
_HEAVY = {
    "N-butane": dict(CAS_Number="106-97-8", Formula="C4H10", Molar_Weight="58.1222",
                     Critical_Temperature="425.12", Critical_Pressure="3796000", Acentric_Factor="0.200164",
                     Ideal_Gas_Heat_Capacity_Const_A="9487.0", Ideal_Gas_Heat_Capacity_Const_B="331.3",
                     Ideal_Gas_Heat_Capacity_Const_C="-0.1108", Ideal_Gas_Heat_Capacity_Const_D="-2.822e-6"),
    "N-pentane": dict(CAS_Number="109-66-0", Formula="C5H12", Molar_Weight="72.14878",
                      Critical_Temperature="469.7", Critical_Pressure="3370000", Acentric_Factor="0.251506",
                      Ideal_Gas_Heat_Capacity_Const_A="-3626.0", Ideal_Gas_Heat_Capacity_Const_B="487.3",
                      Ideal_Gas_Heat_Capacity_Const_C="-0.2580", Ideal_Gas_Heat_Capacity_Const_D="5.305e-5"),
}
COMPS = ("Methane", "Propane", "N-butane", "N-pentane")
Z = {"Methane": 0.01, "Propane": 0.34, "N-butane": 0.35, "N-pentane": 0.30}


@pytest.fixture(autouse=True)
def _compounds(monkeypatch):
    base = dict(fixture.COMPOUNDS["Propylene"], Ideal_Gas_Heat_Capacity_Const_E="0")
    extra = {n: dict(base, **d) for n, d in _HEAVY.items()}
    monkeypatch.setattr(fixture, "COMPOUNDS", dict(fixture.COMPOUNDS, **extra))


def column(path, condenser="TotalCond", heavy="N-pentane", feed_T=300.0, feed_vf=0.0, dist=None, bott=None,
           spec="Temperature_and_Pressure", rmin=None, **params):
    """FEED -> COLUMN -> DIST / BOTT with the light key propane."""
    dist = dict({"F": 70.0, "T": 320.0, "z": {"Methane": 0.0143, "Propane": 0.4814, "N-butane": 0.4943,
                                             "N-pentane": 0.01}}, **(dist or {}))
    bott = dict({"F": 30.0, "T": 390.0, "z": {"Methane": 1e-9, "Propane": 0.01, "N-butane": 0.0135,
                                             "N-pentane": 0.9765}}, **(bott or {}))
    vapour = condenser == "PartialCond"
    streams = [
        fixture.stream("MAT-f", "FEED", feed_T, 1.2e6, 100.0, Z, feed_vf),
        fixture.stream("MAT-d", "DIST", dist["T"], 1.0e6, dist["F"], dist["z"], 1.0 if vapour else 0.0, spec=spec),
        fixture.stream("MAT-b", "BOTT", bott["T"], 1.05e6, bott["F"], bott["z"], bott.get("vf", 0.0)),
    ]
    p = dict(condtype=condenser, m_lightkey="Propane", m_heavykey=heavy, m_lightkeymolarfrac=0.01,
             m_heavykeymolarfrac=0.01, m_refluxratio=1.5, m_condenserpressure=1.0e6, m_boilerpressure=1.05e6,
             m_Nmin=3.8, m_N=8.0, m_Qc=2000.0, m_Qb=3000.0)
    if rmin is not None:
        p["m_Rmin"] = rmin
    p.update(params)
    units = [fixture.unit("SC-1", "COL", "ShortcutColumn", ["MAT-f"], ["MAT-d", "MAT-b"], **p)]
    return fixture.write(path, streams, units, compounds=COMPS)


def solved(path):
    v = validate(convert_file(path), keep_model=True)
    assert v.optimal and v.degrees_of_freedom == 0 and not v.init_failed
    return v, v.model.fs.u_COL


# ---------------------------------------------------------------------------
# the method on plain numbers
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("alpha", [1.3, 2.5, 40.0])
def test_binary_split_and_minimum_reflux_have_closed_forms(alpha):
    z, xd, xb = {"L": 0.4, "H": 0.6}, 0.98, 0.03
    ln_a = {"L": math.log(alpha), "H": 0.0}
    s = sc.fenske_split(z, ln_a, "L", "H", xb, 1.0 - xd)
    assert s["D"] == pytest.approx((0.4 - xb) / (xd - xb), rel=1e-10)
    assert s["nmin"] == pytest.approx(math.log(xd / (1 - xd) * (1 - xb) / xb) / math.log(alpha), rel=1e-10)
    assert s["xd"] == pytest.approx({"L": xd, "H": 1 - xd}, rel=1e-9)
    # saturated liquid: pinch at the feed composition; saturated vapour: at the feed vapour
    liquid = sc.underwood(z, ln_a, s["xd"], "L", "H", 1.0)["rmin"]
    assert liquid == pytest.approx((xd / 0.4 - alpha * (1 - xd) / 0.6) / (alpha - 1), rel=1e-9)
    vapour = sc.underwood(z, ln_a, s["xd"], "L", "H", 0.0)["rmin"]
    assert vapour == pytest.approx((alpha * xd / 0.4 - (1 - xd) / 0.6) / (alpha - 1) - 1, rel=1e-9)


def test_every_component_lies_on_the_fenske_line():
    z = {"A": 0.05, "L": 0.35, "M": 0.2, "H": 0.3, "Z": 0.1}
    ln_a = {"A": 6.0, "L": 1.2, "M": 0.5, "H": 0.0, "Z": -9.0}
    s = sc.fenske_split(z, ln_a, "L", "H", 1e-6, 1e-3)
    assert sum(s["xd"].values()) == pytest.approx(1.0) and sum(s["xb"].values()) == pytest.approx(1.0)
    assert s["xb"]["L"] == pytest.approx(1e-6) and s["xd"]["H"] == pytest.approx(1e-3)
    for j in z:
        assert s["D"] * s["xd"][j] + (1 - s["D"]) * s["xb"][j] == pytest.approx(z[j], rel=1e-9)
        ratio = math.log(s["D"] * s["xd"][j] / ((1 - s["D"]) * s["xb"][j]))
        assert ratio == pytest.approx(s["a"] + s["nmin"] * ln_a[j], rel=1e-9)


def test_underwood_with_a_component_between_the_keys():
    """Both roots must give the same minimum reflux once the middle component is distributed."""
    z = {"A": 0.1, "L": 0.3, "M": 0.3, "H": 0.3}
    ln_a = {"A": math.log(6.0), "L": math.log(2.4), "M": math.log(1.6), "H": 0.0}
    xd = {"A": 0.18, "L": 0.53, "M": 0.27, "H": 0.02}
    r = sc.underwood(z, ln_a, xd, "L", "H", 0.7, ["M"])
    assert 1.0 < r["theta"][0] < 1.6 < r["theta"][1] < 2.4
    a = {j: math.exp(v) for j, v in ln_a.items()}
    x = dict(xd, M=r["x_distributed"]["M"])
    for theta in r["theta"]:
        assert sum(a[j] * z[j] / (a[j] - theta) for j in z) == pytest.approx(0.3, abs=1e-9)
        assert sum(a[j] * x[j] / (a[j] - theta) for j in z) == pytest.approx(r["rmin"] + 1.0, rel=1e-9)


def test_impossible_keys_are_refused():
    with pytest.raises(ValueError, match="not more volatile"):
        sc.fenske_split({"L": 0.5, "H": 0.5}, {"L": -0.1, "H": 0.0}, "L", "H", 0.01, 0.01)
    with pytest.raises(ValueError, match="no distillate rate"):
        # the balance closes, but only with the light key enriched at the bottom
        sc.fenske_split({"L": 0.9, "H": 0.1}, {"L": 1.0, "H": 0.0}, "L", "H", 0.95, 0.2)
    with pytest.raises(ValueError, match="no distillate rate"):
        # both products hold less light key than the feed
        sc.fenske_split({"L": 0.9, "H": 0.1}, {"L": 1.0, "H": 0.0}, "L", "H", 0.01, 0.2)


# butane from pentane with much lighter gas: 15 % of the light key may stay in the bottoms
LOOSE_Z = {"Methane": 0.58, "Propane": 0.16, "N-butane": 0.11, "N-pentane": 0.15}
LOOSE = dict(feed_T=365.0, feed_vf=1.0, m_lightkey="N-butane", m_lightkeymolarfrac=0.15, m_heavykeymolarfrac=0.0125)


def loose_splits(ln_a):
    keys = ("N-butane", "N-pentane", 0.15, 0.0125)
    return [sc.fenske_split(LOOSE_Z, ln_a, *keys, near=d) for d in (0.0, 1.0)], sc.fenske_split(LOOSE_Z, ln_a, *keys)


def test_loose_keys_have_two_solutions():
    low, high = loose_splits({"Methane": 3.48, "Propane": 1.59, "N-butane": 0.78, "N-pentane": 0.0})[0]
    assert high["D"] - low["D"] > 0.2 and high["nmin"] > low["nmin"]
    for s in (low, high):
        assert s["xb"]["N-butane"] == pytest.approx(0.15) and s["xd"]["N-pentane"] == pytest.approx(0.0125)
        assert sum(s["xd"].values()) == pytest.approx(1.0) and sum(s["xb"].values()) == pytest.approx(1.0)
    # without a start value: the sharper separation, not the smaller distillate flow
    assert loose_splits({"Methane": 3.48, "Propane": 1.59, "N-butane": 0.78, "N-pentane": 0.0})[1] == high


# ---------------------------------------------------------------------------
# conversion
# ---------------------------------------------------------------------------
def test_conversion_maps_specifications_and_duties(tmp_path):
    conv = convert_file(column(tmp_path / "c.dwxmz"))
    code = conv.code
    assert "light_key='Propane', heavy_key='N_pentane'" in code
    assert "distributed_components=['N_butane']" in code            # between the keys
    assert "u.heavy_key_in_distillate.fix(0.01)" in code and "u.reflux_ratio.fix(1.5)" in code
    assert "u.distillate.pressure.fix(1000000.0)" in code and "u.bottoms.pressure.fix(1050000.0)" in code
    duties = load_module(code).DUTIES
    # DWSIM stores both duties as positive kW; IDAES counts heat into the fluid in W
    assert duties["COL (condenser)"] == {"unit": "u_COL", "var": "condenser_duty", "dwsim": 2.0e6, "sign": -1.0}
    assert duties["COL (reboiler)"]["dwsim"] == 3.0e6


def test_stale_products_and_wrong_minimum_reflux_are_reported(tmp_path):
    conv = convert_file(column(tmp_path / "c.dwxmz", spec="Pressure_and_Enthalpy", rmin=-0.9))
    assert any("from a stored enthalpy" in n and "DIST" in n for n in conv.notes)
    assert any("minimum reflux ratio of -0.9" in n for n in conv.notes)
    flashed = convert_file(column(tmp_path / "c1.dwxmz", bott={"vf": 0.25}))
    assert any("BOTT (0.25 instead of 0)" in n and "DIST" not in n for n in flashed.notes)
    clean = convert_file(column(tmp_path / "c2.dwxmz"))
    assert not any("shortcut column" in n for n in clean.notes)
    partial, = (n for n in convert_file(column(tmp_path / "c3.dwxmz", condenser="PartialCond")).notes
                if "shortcut column" in n)
    assert "not in equilibrium with the distillate" in partial


def test_minimum_reflux_check_counts_a_component_missing_from_one_product(tmp_path, monkeypatch):
    """A saved bottoms with exactly no methane is no reason to call DWSIM's minimum reflux wrong."""
    z = {"Methane": 0.3, "Propane": 0.24, "N-butane": 0.25, "N-pentane": 0.21}
    monkeypatch.setitem(globals(), "Z", z)
    ln_a = {"Methane": 5.0, "Propane": 2.0, "N-butane": 1.0, "N-pentane": 0.0}
    s = sc.fenske_split(z, ln_a, "Propane", "N-pentane", 0.01, 0.01)
    rmin = sc.underwood(z, ln_a, s["xd"], "Propane", "N-pentane", 1.0, ["N-butane"])["rmin"]

    def notes(name, saved, **kw):
        conv = convert_file(column(
            tmp_path / name, dist={"F": 100 * s["D"], "z": s["xd"]},
            bott={"F": 100 * (1 - s["D"]), "z": dict(s["xb"], Methane=0.0)}, rmin=saved, m_Nmin=s["nmin"], **kw))
        return [n for n in conv.notes if "minimum reflux ratio" in n]
    assert notes("a.dwxmz", rmin) == []
    assert "minimum reflux ratio of -0.9," in notes("b.dwxmz", -0.9)[0]


def test_reflux_below_the_minimum_is_reported(tmp_path):
    low, = (n for n in convert_file(column(tmp_path / "c.dwxmz", m_refluxratio=0.001)).notes if "minimum reflux" in n)
    assert "reflux ratio of 0.001 is below the minimum reflux ratio" in low


def test_unusable_columns_are_refused_or_cut(tmp_path):
    fs = read_flowsheet(column(tmp_path / "c.dwxmz", m_heavykey="Water"))
    with pytest.raises(ConversionError, match="heavy key 'Water' is not in the feed"):
        convert(fs)
    fs = read_flowsheet(column(tmp_path / "d.dwxmz", bott={"F": 1e-4}, dist={"F": 99.9999}))
    with pytest.raises(ConversionError, match="do not describe a separation"):
        convert(fs)


def test_phase_option_does_not_change_the_unit(tmp_path):
    fs = read_flowsheet(column(tmp_path / "c.dwxmz"))
    conv = convert(fs, phases="vle")
    assert "property_package=m.fs.props_liq" in conv.code
    assert any("whatever the phase option says" in n for n in conv.notes)


def test_tiny_key_specification_is_raised_with_a_note(tmp_path):
    conv = convert_file(column(tmp_path / "c.dwxmz", m_lightkeymolarfrac=1e-50))
    assert "u.light_key_in_bottoms.fix(1e-10)" in conv.code
    assert any("raised to that value" in n for n in conv.notes)


# ---------------------------------------------------------------------------
# the solved unit
# ---------------------------------------------------------------------------
def _enthalpy_flow(b, name):
    s = getattr(b, name + "_state")[0]
    return pyo.value(s.flow_mol * s.enth_mol)


@pytest.mark.solve
@need_ipopt
@pytest.mark.parametrize("condenser, feed", [
    ("TotalCond", "liquid"), ("PartialCond", "two-phase"), ("TotalCond", "vapour")])
def test_column_balances_and_saturation(tmp_path, condenser, feed):
    T, vf = {"liquid": (300.0, 0.0), "two-phase": (358.0, 0.4), "vapour": (400.0, 1.0)}[feed]
    _, b = solved(column(tmp_path / "c.dwxmz", condenser=condenser, feed_T=T, feed_vf=vf))
    f, d, w = b.feed_state[0], b.distillate_state[0], b.bottoms_state[0]
    v = pyo.value
    assert v(d.mole_frac_comp["N_pentane"]) == pytest.approx(0.01, rel=1e-6)
    assert v(w.mole_frac_comp["Propane"]) == pytest.approx(0.01, rel=1e-6)
    for j in f.component_list:
        assert v(d.flow_mol * d.mole_frac_comp[j] + w.flow_mol * w.mole_frac_comp[j]) == \
            pytest.approx(v(f.flow_mol * f.mole_frac_comp[j]), rel=1e-6)
    qc, qr = v(b.condenser_duty[0]), v(b.reboiler_duty[0])
    assert qc < 0.0 < qr
    assert _enthalpy_flow(b, "feed") + qc + qr == \
        pytest.approx(_enthalpy_flow(b, "distillate") + _enthalpy_flow(b, "bottoms"), rel=1e-6)

    # IDAES' own bubble and dew points at the product compositions
    m = pyo.ConcreteModel()
    from idaes.core import FlowsheetBlock
    from idaes.models.properties.modular_properties import GenericParameterBlock
    from dwsim2idaes.thermo import build_property_config
    m.fs = FlowsheetBlock(dynamic=False)
    m.fs.props = GenericParameterBlock(**build_property_config(convert_file(column(tmp_path / "x.dwxmz")).thermo))
    m.fs.s = m.fs.props.build_state_block([0, 1], defined_state=True)
    for i, sb in enumerate((d, w)):
        s = m.fs.s[i]
        s.flow_mol.fix(1.0)
        s.pressure.fix(v(sb.pressure))
        s.temperature.fix(v(sb.temperature))
        for j in s.component_list:
            s.mole_frac_comp[j].fix(max(v(sb.mole_frac_comp[j]), 1e-12))
        s.temperature_bubble, s.temperature_dew
    m.fs.s.initialize()
    top = m.fs.s[0].temperature_bubble if condenser == "TotalCond" else m.fs.s[0].temperature_dew
    assert v(d.temperature) == pytest.approx(v(top["Vap", "Liq"]), abs=1e-3)
    assert v(w.temperature) == pytest.approx(v(m.fs.s[1].temperature_bubble["Vap", "Liq"]), abs=1e-3)


@pytest.mark.solve
@need_ipopt
def test_column_answers_to_reflux_and_feed(tmp_path, capsys):
    v, b = solved(column(tmp_path / "c.dwxmz"))
    m = v.model
    b.report()                                     # IDAES' report needs a stream table of the three ports
    text = capsys.readouterr().out
    assert "Condenser duty" in text and "Distillate" in text and "Bottoms" in text
    assert [d["unit"] for d in v.duties] == ["COL (condenser)", "COL (reboiler)"]

    def state():
        return {k: pyo.value(x) for k, x in dict(
            D=b.distillate.flow_mol[0], qc=b.condenser_duty[0], nmin=b.minimum_stages[0],
            rmin=b.minimum_reflux_ratio[0], n=b.number_of_stages[0], bu=b.split_fraction[0, "distillate", "N_butane"],
        ).items()}
    s0 = state()
    assert s0["nmin"] < s0["n"] < 60 and 0.0 < s0["rmin"] < 1.5
    # the plain-number method on the solved volatilities gives the same column
    comps = list(b.feed_state[0].component_list)
    ln_a = {j: pyo.value(b.log_relative_volatility[0, j]) for j in comps}
    z = {j: pyo.value(b.feed_state[0].mole_frac_comp[j]) for j in comps}
    own = sc.fenske_split(z, ln_a, "Propane", "N_pentane", 0.01, 0.01)
    assert own["D"] * 100.0 == pytest.approx(s0["D"], rel=1e-6)
    rmin = sc.underwood(z, ln_a, own["xd"], "Propane", "N_pentane", 1.0, ["N_butane"])["rmin"]
    assert rmin == pytest.approx(s0["rmin"], rel=1e-6)
    assert sc.gilliland_stages(own["nmin"], rmin, 1.5) == pytest.approx(s0["n"], rel=1e-6)

    # at total reflux every stage multiplies the ratio of the keys by their volatility; from the
    # bottoms upwards, the feed composition is reached at the feed stage
    xb = {j: pyo.value(b.bottoms_state[0].mole_frac_comp[j]) for j in comps}
    below = pyo.value(b.feed_stage[0]) * s0["nmin"] / s0["n"]
    assert xb["Propane"] / xb["N_pentane"] * math.exp(ln_a["Propane"]) ** below == \
        pytest.approx(z["Propane"] / z["N_pentane"], rel=1e-6)
    assert "Feed stage from the bottom" in text

    # more reflux: same products, condenser duty proportional to R + 1, fewer stages
    b.reflux_ratio.fix(3.0)
    assert rt._ok(rt.solve(m))
    s1 = state()
    assert s1["D"] == pytest.approx(s0["D"], rel=1e-7)
    assert s1["qc"] == pytest.approx(s0["qc"] * 4.0 / 2.5, rel=1e-6)
    assert s1["n"] < s0["n"]

    # a feed at higher temperature has other volatilities, so the split of butane moves;
    # split fractions copied from the DWSIM result would not
    b.reflux_ratio.fix(1.5)
    b.inlet.temperature.fix(330.0)
    assert rt._ok(rt.solve(m))
    assert abs(state()["bu"] - s0["bu"]) > 1e-4


@pytest.mark.solve
@need_ipopt
def test_reflux_ratio_can_be_found_from_a_stage_count(tmp_path):
    """The stage count is part of the equations: fix N and solve for R."""
    v, b = solved(column(tmp_path / "c.dwxmz"))
    target = pyo.value(b.number_of_stages[0]) - 0.5
    b.reflux_ratio.unfix()
    b.stages = pyo.Constraint(expr=b.number_of_stages[0] == target)
    assert rt._ok(rt.solve(v.model))
    assert pyo.value(b.reflux_ratio[0]) > 1.5
    assert pyo.value(b.number_of_stages[0]) == pytest.approx(target, rel=1e-6)


@pytest.mark.solve
@need_ipopt
def test_no_stage_count_below_the_minimum_reflux(tmp_path, capsys):
    _, b = solved(column(tmp_path / "c.dwxmz", m_refluxratio=0.005))
    assert pyo.value(b.minimum_reflux_ratio[0]) > 0.005
    assert pyo.value(b.number_of_stages[0]) == math.inf         # and not a complex number
    b.report()
    assert "j :" not in capsys.readouterr().out


@pytest.mark.solve
@need_ipopt
def test_column_keeps_the_saved_one_of_two_solutions(tmp_path, monkeypatch):
    monkeypatch.setitem(globals(), "Z", LOOSE_Z)
    _, b = solved(column(tmp_path / "c.dwxmz", **LOOSE))
    ln_a = {n: pyo.value(b.log_relative_volatility[0, n.replace("-", "_")]) for n in LOOSE_Z}
    for i, s in enumerate(loose_splits(ln_a)[0]):
        f = 100.0 * s["D"]
        v, b = solved(column(tmp_path / f"{i}.dwxmz", dist={"F": f, "T": 300.0, "z": s["xd"]},
                             bott={"F": 100.0 - f, "T": 360.0, "z": s["xb"]}, **LOOSE))
        assert pyo.value(b.distillate.flow_mol[0]) == pytest.approx(f, rel=1e-5)
        assert v.summary["max_rel_dF"] < 1e-5

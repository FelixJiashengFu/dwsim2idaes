"""Equilibrium and Gibbs reactors: reaction equilibrium against independent calculations.

The compound data are literature values; the checks integrate the heat capacities
numerically and use closed-form conversions or the total Gibbs energy, none of which
share code with the converted model.
"""
import math

import pyomo.environ as pyo
import pytest
from idaes.core.solvers import get_solver
from scipy.integrate import quad

import fixture
from dwsim2idaes import ConversionError, convert_file, load_module, read_flowsheet, validate
from dwsim2idaes import reactors_eq as rx
from dwsim2idaes import runtime as rt

need_ipopt = pytest.mark.skipif(
    not get_solver().available(exception_flag=False), reason="ipopt unavailable"
)

R, T0, P0 = 8.314462618, 298.15, 101325.0
# ideal-gas enthalpy and Gibbs energy of formation at 298.15 K, J/mol
FORMATION = {
    "Methane": (-74520.0, -50450.0), "Water": (-241814.0, -228590.0), "Hydrogen": (0.0, 0.0),
    "Carbon monoxide": (-110530.0, -137150.0), "Carbon dioxide": (-393510.0, -394370.0),
    "Propane": (-104680.0, -24290.0), "Propylene": (20230.0, 62640.0),
}
_GASES = {
    "Carbon monoxide": dict(CAS_Number="630-08-0", Formula="CO", Molar_Weight="28.0101",
                            Critical_Temperature="132.85", Critical_Pressure="3494000", Acentric_Factor="0.045",
                            Ideal_Gas_Heat_Capacity_Const_A="30870", Ideal_Gas_Heat_Capacity_Const_B="-12.85",
                            Ideal_Gas_Heat_Capacity_Const_C="0.02789", Ideal_Gas_Heat_Capacity_Const_D="-1.272e-5"),
    # DWSIM writes this formula as OCO
    "Carbon dioxide": dict(CAS_Number="124-38-9", Formula="OCO", Molar_Weight="44.0095",
                           Critical_Temperature="304.21", Critical_Pressure="7383000", Acentric_Factor="0.223621",
                           Ideal_Gas_Heat_Capacity_Const_A="19800", Ideal_Gas_Heat_Capacity_Const_B="73.44",
                           Ideal_Gas_Heat_Capacity_Const_C="-0.05602", Ideal_Gas_Heat_Capacity_Const_D="1.715e-5"),
}


@pytest.fixture(autouse=True)
def _compounds(monkeypatch):
    base = fixture.COMPOUNDS["Propylene"]
    comps = dict(fixture.COMPOUNDS, **{n: dict(base, **d) for n, d in _GASES.items()})
    for n, (hf, gf) in FORMATION.items():
        mw = float(comps[n]["Molar_Weight"])       # DWSIM stores kJ/kg
        comps[n] = dict(comps[n], IG_Enthalpy_of_Formation_25C=hf / mw, IG_Gibbs_Energy_of_Formation_25C=gf / mw)
    monkeypatch.setattr(fixture, "COMPOUNDS", comps)


# ---------------------------------------------------------------------------
# independent thermodynamics
# ---------------------------------------------------------------------------
def cp(name, T):
    c = fixture.COMPOUNDS[name]
    a, b, d, e, f = (float(c["Ideal_Gas_Heat_Capacity_Const_" + k]) for k in "ABCDE")
    if c["IdealgasCpEquation"] == "16":
        return (a + math.exp(b / T + d + e * T + f * T**2)) / 1000.0
    return (a + b * T + d * T**2 + e * T**3) / 1000.0


def gibbs(name, T):
    """Ideal-gas chemical potential at 1 atm relative to the elements at 298.15 K, J/mol."""
    hf, gf = FORMATION[name]
    h = hf + quad(lambda x: cp(name, x), T0, T, epsabs=1e-9, epsrel=1e-11)[0]
    s = (hf - gf) / T0 + quad(lambda x: cp(name, x) / x, T0, T, epsabs=1e-12, epsrel=1e-11)[0]
    return h - T * s


def ln_k(stoich, T):
    return -sum(nu * gibbs(n, T) for n, nu in stoich.items()) / (R * T)


# ---------------------------------------------------------------------------
# synthetic flowsheets
# ---------------------------------------------------------------------------
PDH = {"Propane": -1.0, "Propylene": 1.0, "Hydrogen": 1.0}
REFORMING = {"Methane": -1.0, "Water": -1.0, "Carbon monoxide": 1.0, "Hydrogen": 3.0}
SHIFT = {"Carbon monoxide": -1.0, "Water": -1.0, "Carbon dioxide": 1.0, "Hydrogen": 1.0}


def reaction(rid, base, stoich, k_type="Gibbs", basis="Fugacity", k_value=0.0, heat=None, **kw):
    if heat is None:
        heat = sum(nu * FORMATION[n][0] for n, nu in stoich.items()) / abs(stoich[base])
    return dict(dict(id=rid, name=rid, type="Equilibrium", base=base, stoich=stoich, dh_rxn=heat, expression="",
                     k=dict(KExprType=k_type, ReactionBasis=basis, ConstantKeqValue=k_value)), **kw)


def write(path, feeds, product, T, P, kind="Reactor_Equilibrium", reactions=(), package="Raoult", liquid=0.0,
          P_out=None, **params):
    """Feeds (name -> mol/s, one stream each) -> REACTOR -> PRODUCT (+ an empty or given liquid outlet)."""
    names = tuple(dict.fromkeys(n for f in (*feeds, product) for n in f))

    def frac(f):
        return {n: f.get(n, 0.0) / sum(f.values()) for n in names}
    streams = [fixture.stream(f"MAT-f{i}", f"FEED{i}", T, P, sum(f.values()), frac(f), 1.0)
               for i, f in enumerate(feeds)]
    streams += [fixture.stream("MAT-v", "PRODUCT", T, P_out or P, sum(product.values()), frac(product), 1.0),
                fixture.stream("MAT-l", "LIQUID", T, P_out or P, liquid, frac(product), 0.0)]
    params = dict(dict(ReactionSetID="RS", ReactorOperationMode="Isothermic", OutletTemperature=T), **params)
    units = [fixture.unit("RX", "REACTOR", kind, [f"MAT-f{i}" for i in range(len(feeds))], ["MAT-v", "MAT-l"],
                          **params)]
    tree = fixture.build_xml(streams, units, compounds=names, package=package, reactions=list(reactions),
                             reaction_sets=[dict(id="RS", reactions=[r["id"] for r in reactions])])
    for r in reactions:
        e = next(x for x in tree.getroot().iter("Reaction") if x.findtext("ID") == r["id"])
        for tag, value in r["k"].items():
            fixture._sub(e, tag, value)
    tree.write(str(path), encoding="utf-8", xml_declaration=True)
    return str(path)


def dehydrogenation(path, T=850.0, P=1.2e5, x=None, r=None, **kw):
    """10 mol/s propane; the saved outlet has the conversion ``x`` (default: at equilibrium)."""
    r = r or reaction("PDH", "Propane", PDH)
    if x is None:
        k = math.exp(ln_k(PDH, T))
        x = math.sqrt(k / (k + P / P0))
    kw.setdefault("DeltaQ", r["dh_rxn"] * 10.0 * x / 1000.0)      # the streams are saved without enthalpy
    return write(path, [{"Propane": 10.0}], {"Propane": 10.0 * (1 - x), "Propylene": 10.0 * x, "Hydrogen": 10.0 * x},
                 T, P, reactions=[r], **kw)


STEAM = dict(feeds=[{"Methane": 2.0}, {"Water": 3.0}], T=1000.0, P=P0,
             product={"Methane": 0.17, "Water": 0.85, "Carbon monoxide": 1.51, "Carbon dioxide": 0.32,
                      "Hydrogen": 5.81})


def solved(path):
    v = validate(convert_file(path), keep_model=True)
    assert v.optimal and v.degrees_of_freedom == 0 and not v.init_failed
    return v, v.model.fs.u_REACTOR


def outlet(u):
    return {j: pyo.value(u.outlet.flow_mol[0] * u.outlet.mole_frac_comp[0, j])
            for j in u.control_volume.properties_out[0].component_list}


# ---------------------------------------------------------------------------
# plain numbers
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("formula, atoms", [
    ("CH3CH2CH3", {"C": 3, "H": 8}), ("OCO", {"C": 1, "O": 2}), ("HOH", {"H": 2, "O": 1}),
    ("(CH3)2CO", {"C": 3, "H": 6, "O": 1}), ("C6H5CH=CH2", {"C": 8, "H": 8}), ("NaOH", {"Na": 1, "O": 1, "H": 1})])
def test_element_counts(formula, atoms):
    assert rx.element_counts(formula) == pytest.approx(atoms)


@pytest.mark.parametrize("formula", ["", "ch4", "C3H8)", "(CH3", "2?H"])
def test_unreadable_formulas_are_refused(formula):
    with pytest.raises(ValueError, match="cannot be read"):
        rx.element_counts(formula)


def test_independent_reactions_balance_every_element():
    elements = {n: rx.element_counts(f) for n, f in dict(
        CH4="CH4", H2O="HOH", CO="CO", CO2="OCO", H2="H2", N2="N2").items()}
    reactions = rx.independent_reactions(elements, ["H2", "CO", "H2O", "CO2", "CH4", "N2"])
    assert [next(c for c in reversed(r)) for r in reactions] == ["CO2", "CH4"]     # the scarce ones are formed
    for r in reactions:
        for e in "CHON":
            assert sum(nu * elements[c].get(e, 0.0) for c, nu in r.items()) == pytest.approx(0.0, abs=1e-9)
        assert "N2" not in r


def test_equilibrium_constant_follows_the_heat_capacities(tmp_path):
    fs = read_flowsheet(dehydrogenation(tmp_path / "r.dwxml"))
    comps = {n: fs.compounds[n] for n in PDH}
    formation = {n: (c.ig_hf, c.ig_gf) for n, c in comps.items()}
    assert formation == {n: pytest.approx(FORMATION[n]) for n in PDH}
    specs = {n: rx.corr.cp_ig_spec(c.db, c.cp_ig.eq, c.cp_ig.coeffs, mw=c.mw) for n, c in comps.items()}
    for T in (298.15, 600.0, 850.0, 1100.0):
        assert float(rx.ln_k_gibbs(PDH, formation, specs, T)) == pytest.approx(ln_k(PDH, T), abs=2e-4)


# ---------------------------------------------------------------------------
# conversion
# ---------------------------------------------------------------------------
def test_consistent_reactor_converts_without_a_note(tmp_path):
    conv = convert_file(dehydrogenation(tmp_path / "r.dwxml"))
    assert not any("reactor" in n for n in conv.notes)
    mod = load_module(conv.code)
    spec = mod.REACTIONS["u_REACTOR_rxn_pkg"]
    assert spec["reactions"]["PDH"]["stoichiometry"] == {"Propane": -1.0, "Propylene": 1.0, "Hydrogen": 1.0}
    assert spec["reactions"]["PDH"]["equilibrium"] == {"k": "gibbs", "basis": "fugacity"}
    assert spec["reactions"]["PDH"]["dh_rxn_ref"] == pytest.approx(124910.0)
    assert "fix_equilibrium(u, REACTIONS['u_REACTOR_rxn_pkg'], extents={'PDH': " in conv.code
    assert mod.DUTIES["REACTOR"]["var"] == "heat_duty"


@pytest.mark.parametrize("change, message", [
    (dict(r=dict(phase="Liquid")), "runs in the liquid"),
    (dict(r=dict(phase="Solid")), "runs in the solid"),
    (dict(r=dict(k_type="Expression", expression="-7.35+(2.64/T)")), r"as 'Expression' \(-7.35"),
    (dict(r=dict(basis="PartialPress")), "uses the basis 'PartialPress'"),
    (dict(r=dict(k_type="Constant", k_value=0.0)), "equilibrium constant of 0"),
    (dict(r=dict(type="Conversion")), "no active equilibrium reaction"),
    (dict(liquid=5.0), "not a single vapour stream"),
    (dict(ReactorOperationMode="NonIsothermalNonAdiabatic"), "is not supported"),
])
def test_unproven_cases_are_refused(tmp_path, change, message):
    change = dict(change)
    r = change.pop("r", {})
    with pytest.raises(ConversionError, match=message):
        convert_file(dehydrogenation(tmp_path / "r.dwxml", r=reaction("PDH", "Propane", PDH, **r), **change))


def test_missing_formation_data_and_dependent_reactions_are_refused(tmp_path):
    double = [reaction("A", "Propane", PDH), reaction("B", "Propane", {n: 2 * v for n, v in PDH.items()})]
    with pytest.raises(ConversionError, match="not independent"):
        convert_file(write(tmp_path / "d.dwxml", [{"Propane": 10.0}], {"Propane": 7.0, "Propylene": 3.0, "Hydrogen": 3.0},
                           850.0, 1.2e5, reactions=double))
    # one database has the enthalpy, but not the Gibbs energy of some compounds (saved as 0)
    for tag in ("IG_Gibbs_Energy_of_Formation_25C", "IG_Enthalpy_of_Formation_25C"):
        fixture.COMPOUNDS["Propylene"][tag] = "0"
        with pytest.raises(ConversionError, match="formation for Propylene$"):     # hydrogen's zeros are right
            convert_file(dehydrogenation(tmp_path / "r.dwxml"))


def test_shorthand_formula_is_not_an_element_balance(tmp_path):
    """User compounds carry names such as OOO (triolein) in the formula field, which reads as ozone."""
    fixture.COMPOUNDS["Propane"]["Formula"] = "OOO"
    p = write(tmp_path / "g.dwxml", [{"Propane": 1.0, "Water": 1.0, "Hydrogen": 1.0}],
              {"Propane": 1.0, "Water": 1.0, "Hydrogen": 1.0}, 850.0, 1.2e5, kind="Reactor_Gibbs",
              ComponentIDs=["Propane", "Water", "Hydrogen"])
    with pytest.raises(ConversionError, match="OOO of Propane.* contradict the molar masses"):
        convert_file(p)


def test_refused_reactor_leaves_no_trace(tmp_path):
    """With --cut-unsupported the rest of the flowsheet is converted; it must not hold a dead reaction package."""
    from dwsim2idaes.codegen import _Ctx
    fs = read_flowsheet(dehydrogenation(tmp_path / "r.dwxml", x=0.6, ReactorOperationMode="NonIsothermalNonAdiabatic"))
    ctx = _Ctx(fs)
    with pytest.raises(ConversionError, match="is not supported"):
        rx.equilibrium_reactor(ctx, fs.units["RX"])
    assert not (ctx.reactions or ctx.notes or ctx.imports or ctx.phase_sets)


def test_used_up_compounds_are_not_compared_with_the_equilibrium(tmp_path):
    """DWSIM saves 0 for a compound of which 1e-20 is left; that agrees with any small amount."""
    def notes(name, saved, k):
        r = reaction("PDH", "Propane", PDH, k_type="Constant", k_value=k)
        # a trace of the products in the feed, else the compounds are not part of the model
        p = write(tmp_path / name, [{"Propane": 10.0, "Propylene": 1e-9, "Hydrogen": 1e-9}], saved, 850.0, 1.2e5,
                  reactions=[r])
        return [n for n in convert_file(p).notes if "not at the equilibrium" in n]
    gone, untouched = {"Propane": 0.0, "Propylene": 10.0, "Hydrogen": 10.0}, {"Propane": 10.0}
    assert notes("a.dwxml", gone, 1e20) == [] == notes("b.dwxml", untouched, 1e-25)
    assert "reaction quotient above 2" in notes("c.dwxml", gone, 1.0)[0]
    assert "reaction quotient below -4" in notes("d.dwxml", untouched, 1.0)[0]


def test_unreadable_approach_is_no_approach(tmp_path):
    r = reaction("PDH", "Propane", PDH)
    r["k"]["Approach"] = "NaN"
    conv = convert_file(dehydrogenation(tmp_path / "r.dwxml", r=r))
    assert "approach" not in conv.code


def test_inconsistent_dwsim_results_are_reported(tmp_path):
    def notes(name, **kw):
        return [n for n in convert_file(dehydrogenation(tmp_path / name, **kw)).notes if "reactor 'REACTOR'" in n]
    x = math.sqrt(1 / (1 + 1.2e5 / P0 / math.exp(ln_k(PDH, 850.0))))
    off, = notes("a.dwxml", x=0.6)
    assert "not at the equilibrium of reaction 'PDH'" in off
    duty, = notes("b.dwxml", DeltaQ=200.0, x=x)
    assert "saved a duty of 200 kW" in duty and "leaves out" not in duty
    pressure, = notes("c.dwxml", P_out=1.2001e5, DeltaP=5000.0)
    assert "fixed at the DWSIM result" in pressure
    heat = notes("d.dwxml", r=reaction("PDH", "Propane", PDH, heat=100000.0))
    assert len(heat) == 1 and "the duty uses the former" in heat[0]
    # a product that no reaction of the set forms
    p = write(tmp_path / "e.dwxml", [{"Propane": 10.0}], {"Propane": 6.0, "Propylene": 4.0, "Hydrogen": 3.0},
              850.0, 1.2e5, reactions=[reaction("PDH", "Propane", PDH)])
    assert any("cannot be reached from the saved inlet" in n for n in convert_file(p).notes)


def test_saved_duty_without_the_heat_of_reaction_is_completed(tmp_path):
    """Old DWSIM versions saved zero extents and only the change of the stream enthalpies."""
    conv = convert_file(dehydrogenation(tmp_path / "r.dwxml", x=0.3, DeltaQ=0.5))
    assert any("leaves out the heat of reaction" in n for n in conv.notes)
    # the streams of the fixture carry no enthalpy: 3 mol/s of propane remain as the heat of reaction
    assert load_module(conv.code).DUTIES["REACTOR"]["dwsim"] == pytest.approx(3.0 * 124910.0)


# ---------------------------------------------------------------------------
# the solved unit
# ---------------------------------------------------------------------------
@pytest.mark.solve
@need_ipopt
@pytest.mark.parametrize("basis", ["Fugacity", "MolarFrac"])
def test_conversion_matches_the_closed_form(tmp_path, basis):
    """C3H8 = C3H6 + H2 from pure propane: x = sqrt(K / (K + P / P0)), without P for mole fractions."""
    def x_eq(T, P):
        k = math.exp(ln_k(PDH, T))
        return math.sqrt(k / (k + (P / P0 if basis == "Fugacity" else 1.0)))
    v, u = solved(dehydrogenation(tmp_path / "r.dwxml", r=reaction("PDH", "Propane", PDH, basis=basis), x=0.35))
    assert pyo.value(u.rate_reaction_extent[0, "PDH"]) == pytest.approx(10.0 * x_eq(850.0, 1.2e5), rel=2e-4)
    # duty of an isothermal reactor: heat of reaction at 850 K
    dh = sum(nu * (FORMATION[n][0] + quad(lambda t, n=n: cp(n, t), T0, 850.0)[0]) for n, nu in PDH.items())
    assert pyo.value(u.heat_duty[0]) == pytest.approx(dh * 10.0 * x_eq(850.0, 1.2e5), rel=1e-3)
    # the equilibrium moves with pressure and temperature
    u.inlet.pressure.fix(3.0e5)
    u.inlet.temperature.fix(900.0)
    assert rt._ok(rt.solve(v.model))
    assert pyo.value(u.rate_reaction_extent[0, "PDH"]) == pytest.approx(10.0 * x_eq(900.0, 3.0e5), rel=2e-4)


@pytest.mark.solve
@need_ipopt
def test_stored_constant_and_adiabatic_operation(tmp_path):
    r = reaction("PDH", "Propane", PDH, k_type="Constant", k_value=0.15)
    _, u = solved(dehydrogenation(tmp_path / "r.dwxml", r=r, x=0.3))
    assert pyo.value(u.rate_reaction_extent[0, "PDH"]) == pytest.approx(10 * math.sqrt(0.15 / (0.15 + 1.2e5 / P0)), rel=1e-6)
    _, u = solved(dehydrogenation(tmp_path / "a.dwxml", x=0.15, ReactorOperationMode="Adiabatic"))
    T = pyo.value(u.outlet.temperature[0])
    x = pyo.value(u.rate_reaction_extent[0, "PDH"]) / 10.0
    assert T < 800.0                               # endothermic
    k = math.exp(ln_k(PDH, T))
    assert x == pytest.approx(math.sqrt(k / (k + 1.2e5 / P0)), rel=5e-4)

    def h(n, t):
        return FORMATION[n][0] + quad(lambda y: cp(n, y), T0, t)[0]
    assert (1 - x) * h("Propane", T) + x * (h("Propylene", T) + h("Hydrogen", T)) == \
        pytest.approx(h("Propane", 850.0), rel=1e-3)


@pytest.mark.solve
@need_ipopt
def test_gibbs_and_equilibrium_reactor_agree_at_the_minimum(tmp_path):
    ids = ["Hydrogen", "Methane", "Carbon monoxide", "Carbon dioxide", "Water"]
    _, a = solved(write(tmp_path / "g.dwxml", kind="Reactor_Gibbs", ComponentIDs=ids, **STEAM))
    rxns = [reaction("SMR", "Methane", REFORMING), reaction("WGS", "Water", SHIFT)]
    _, b = solved(write(tmp_path / "e.dwxml", reactions=rxns, **STEAM))
    na, nb = outlet(a), outlet(b)
    assert na == pytest.approx(nb, rel=1e-6)
    n = {c: na[c.replace(" ", "_")] for c in ids}
    assert n["Methane"] + n["Carbon monoxide"] + n["Carbon dioxide"] == pytest.approx(2.0, rel=1e-7)
    assert 4 * n["Methane"] + 2 * n["Water"] + 2 * n["Hydrogen"] == pytest.approx(14.0, rel=1e-7)

    # total Gibbs energy of the outlet (/RT): no allowed change lowers it
    mu0 = {c: gibbs(c, 1000.0) / (R * 1000.0) for c in ids}

    def total(m):
        s = sum(m.values())
        return sum(v * (mu0[c] + math.log(v / s)) for c, v in m.items())
    for nu in (REFORMING, SHIFT):
        up, down = ({c: v + d * nu.get(c, 0.0) for c, v in n.items()} for d in (1e-3, -1e-3))
        assert total(up) > total(n) < total(down)
        assert (total(up) - total(down)) / 2e-3 == pytest.approx(0.0, abs=2e-3)


@pytest.mark.solve
@need_ipopt
def test_fugacity_coefficients_enter_with_a_cubic_equation_of_state(tmp_path):
    """At 40 bar the Peng-Robinson outlet satisfies the mass action with its own fugacities."""
    _, u = solved(dehydrogenation(tmp_path / "r.dwxml", P=4.0e6, x=0.05, package="PengRobinson"))
    sb = u.control_volume.properties_out[0]
    phi = {n: pyo.value(sb.fug_coeff_phase_comp["Vap", n]) for n in PDH}
    y = {n: pyo.value(sb.mole_frac_comp[n]) for n in PDH}
    ideal = sum(nu * math.log(y[n] * 4.0e6 / P0) for n, nu in PDH.items())
    assert abs(sum(nu * math.log(phi[n]) for n, nu in PDH.items())) > 0.01
    assert ideal + sum(nu * math.log(phi[n]) for n, nu in PDH.items()) == pytest.approx(ln_k(PDH, 850.0), abs=5e-4)

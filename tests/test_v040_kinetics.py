"""v0.4.0: plug-flow and stirred-tank reactors with the rate laws saved in the file.

The "saved DWSIM results" of the synthetic files are closed-form solutions of the reactor
equations or hand-written volume steps, never values of the code under test.
"""
import math

import numpy as np
import pytest

import fixture as F
from dwsim2idaes import codegen, kinetics as K, runtime as rt
from dwsim2idaes.api import load_module, validate
from dwsim2idaes.codegen import ConversionError, convert
from dwsim2idaes.reader import read_flowsheet

R = 8.314462618
# an isomer of ethanol: the same data under another name, so every property is known exactly
ISO = "Isomer"
F.COMPOUNDS.setdefault(ISO, dict(F.COMPOUNDS["Ethanol"], CAS_Number="0-00-0"))
# ideal-gas enthalpies of formation, kJ/mol
HF = {"Ethanol": -234.95, ISO: -184.10, "Propylene": 20.0, "Propane": -104.68, "Hydrogen": 0.0, "Water": -241.8,
      "Methane": -74.5}


def reactor_file(path, kind="Reactor_PFR", stoich=None, base="Ethanol", feed=None, out=None, T=500.0, T_out=None,
                 P=1e5, P_out=None, vapor=1.0, vf_out=None, orders=None, package="Raoult", law=None, rtype="Kinetic",
                 phase="Vapor", reactions=None, sink=False, density=None, **unit):
    """FEED -> REACTOR -> PRODUCT; ``feed`` and ``out`` are molar flows (mol/s) by compound.

    ``law`` holds further XML fields of the reaction, ``orders`` {compound: (direct, reverse)},
    ``density`` (kg/m3) goes into the liquid phase of the product; ``sink`` adds a cooler behind.
    """
    stoich, feed = stoich or {"Ethanol": -1.0, ISO: 1.0}, feed or {"Ethanol": 4.0, ISO: 0.0}
    names = list(feed)
    T_out, P_out, vf_out = T if T_out is None else T_out, P_out or P, vapor if vf_out is None else vf_out

    def stream(sid, tag, n, t, p, vf):
        total = sum(n.values())
        return F.stream(sid, tag, t, p, total, {k: v / total for k, v in n.items()}, vf)
    streams = [stream("MAT-f", "FEED", feed, T, P, vapor), stream("MAT-p", "PRODUCT", out, T_out, P_out, vf_out)]
    params = {"ReactionSetID": "RS", "Volume": 2.0, "Length": 4.0, "dV": 0.01, "ReactorOperationMode": "Isothermic"}
    params.update(unit)
    units = [F.unit("RX", "RX-1", kind, ["MAT-f"], ["MAT-p"], **params)]
    if sink:
        streams.append(stream("MAT-c", "COLD", out, T_out - 20.0, P_out, vf_out))
        units.append(F.unit("CL", "CL-1", "Cooler", ["MAT-p"], ["MAT-c"], CalcMode="OutletTemperature",
                            OutletTemperature=T_out - 20.0, DeltaP=0, Eficiencia=100))
    rxns = reactions or [dict(id="R1", name="main", base=base, stoich=stoich, type=rtype, phase=phase,
                              orders=orders, law=law)]
    tree = F.build_xml(streams, units, compounds=names, package=package,
                       reactions=[{k: v for k, v in r.items() if k not in ("orders", "law")} for r in rxns],
                       reaction_sets=[{"id": "RS", "reactions": [r["id"] for r in rxns]}])
    root = tree.getroot()
    for c in root.findall("Compounds/Compound"):
        n = c.findtext("Name")
        F._sub(c, "IG_Enthalpy_of_Formation_25C", HF[n] * 1000.0 / float(F.COMPOUNDS[n]["Molar_Weight"]))
    for r, el in zip(rxns, root.findall("Reactions/Reaction")):
        fields = {"ReactionBasis": "MolarConc", "VelUnit": "mol/[m3.s]", "ConcUnit": "mol/m3", "Tmin": 0, "Tmax": 2000,
                  "A_Forward": 0, "E_Forward": 0, "A_Reverse": 0, "E_Reverse": 0}
        fields.update(r.get("law") or {})
        for k, v in fields.items():
            F._sub(el, k, v)
        for c in el.findall("Compounds/Compound"):
            d, rev = (r.get("orders") or {}).get(c.get("Name"), (0, 0))
            c.set("DirectOrder", str(d))
            c.set("ReverseOrder", str(rev))
    if density:
        for o in root.findall("SimulationObjects/SimulationObject"):
            if o.findtext("Name") == "MAT-p":
                F._sub(o.findall("Phases/Phase")[1].find("Properties"), "density", density)
    tree.write(str(path), encoding="utf-8", xml_declaration=True)
    return str(path)


FIRST_ORDER = {"Ethanol": (1, 0)}


def first_order(path, k=0.05, **kw):
    """Isothermal A -> B, ideal gas: X = 1 - exp(-k V / Q), and DWSIM's steps give the same."""
    n, T, P, V = 4.0, kw.get("T", 500.0), kw.get("P", 1e5), kw.get("Volume", 2.0)
    x = 1.0 - math.exp(-k * V / (n * R * T / P))
    law = dict({"A_Forward": k}, **(kw.pop("law", {})))
    return reactor_file(path, out={"Ethanol": n * (1 - x), ISO: n * x}, orders=FIRST_ORDER, law=law, **kw), x


def case_of(path):
    fs = read_flowsheet(path)
    return K._case(fs, fs.unit_by_tag("RX-1"))[0]


def make_case(laws, volume, n0, n1, T=500.0, P=1e5, **kw):
    """A ReactorCase of an ideal gas from hand-written laws."""
    names = list(n0)
    fs = read_flowsheet(kw.pop("path"))
    from dwsim2idaes.thermo import thermo_spec
    spec = thermo_spec(fs, next(iter(fs.packages.values())), names)
    key = {n: fs.compounds[n].key for n in names}

    def state(n, t, p):
        total = sum(n.values())
        return {"flow_mol": total, "x": {key[k]: v / total for k, v in n.items()}, "temperature": t, "pressure": p}
    return K.ReactorCase(K.Fluid(spec, "Vap"), laws, [1.0] * len(laws), volume, kw.pop("mode", "Isothermic"),
                         state(n0, T, P), state(n1, kw.pop("T1", T), kw.pop("P1", P)),
                         {key[k]: HF[k] * 1000.0 for k in names}, **kw)


# ---------------------------------------------------------------------------
# rate expressions
# ---------------------------------------------------------------------------
def test_expression_of_a_langmuir_hinshelwood_law():
    text = "1.02E+3*Exp(-2000/8.314/T)/P1^2.5*(R1*R2^2 - P1^4*P2/(exp(34.2-31266/T)))"
    v = {"t": 900.0, "r1": 1.2, "r2": 3.1, "p1": 0.4, "p2": 0.05}
    want = (1.02e3 * math.exp(-2000 / 8.314 / 900.0) / 0.4**2.5
            * (1.2 * 3.1**2 - 0.4**4 * 0.05 / math.exp(34.2 - 31266 / 900.0)))
    assert K.evaluate(K.parse_expression(text, list(v)), v) == pytest.approx(want, rel=1e-14)
    more = K.parse_expression("sqrt(R1)+pow(R2, 0.5)-log10(P1)*log(T)+(-(R1^2))", list(v))
    assert K.evaluate(more, v) == pytest.approx(math.sqrt(1.2) + 3.1**0.5 - math.log10(0.4) * math.log(900.0) - 1.44)


@pytest.mark.parametrize("text", [
    "__import__('os').system('true')", "R1.__class__", "(lambda: 1)()", "[R1 for R1 in (1,)]", "R1 if T else 1", "'a'",
    "eval(R1)", "exp(R1, base=2)", "R9", "R1 & 1", "R1 < 2", "", "1 +", "T; T", "(" * 300 + "T" + ")" * 300,
    "+".join(["T"] * 3000),
])
def test_anything_but_arithmetic_is_refused(text):
    with pytest.raises(K.KineticsError):
        K.parse_expression(text, ["T", "R1"])


@pytest.mark.parametrize("text", ["R1^(1/2)", "R1^2^3", "-R1^2", "2*-R1^2", "R1^-R2^2"])
def test_expressions_whose_meaning_depends_on_the_evaluator_are_refused(text):
    with pytest.raises(K.KineticsError):
        K.parse_expression(text, ["T", "R1", "R2"])
    # the same with the ambiguity removed
    clear = {"R1^(1/2)": "R1^(1.0/2)", "R1^2^3": "(R1^2)^3", "-R1^2": "-(R1^2)", "2*-R1^2": "2*(-(R1^2))",
             "R1^-R2^2": "R1^(-(R2^2))"}[text]
    K.parse_expression(clear, ["T", "R1", "R2"])


# ---------------------------------------------------------------------------
# rate laws
# ---------------------------------------------------------------------------
def test_units_basis_and_base_reactant(tmp_path):
    """r = k c_A^2 c_B in kmol/(m3 h) with c in kmol/m3, per mole of a base with coefficient -2."""
    path = reactor_file(tmp_path / "a.dwxml", stoich={"Ethanol": -2.0, "Water": -1.0, ISO: 2.0}, base="Ethanol",
                        feed={"Ethanol": 4.0, "Water": 3.0, ISO: 0.0}, out={"Ethanol": 3.0, "Water": 2.5, ISO: 1.0},
                        orders={"Ethanol": (2, 0), "Water": (1, 0), ISO: (0, 1)},
                        law={"VelUnit": "kmol/[m3.h]", "ConcUnit": "kmol/m3", "A_Forward": 7e3, "E_Forward": 20000.0,
                             "E_Forward_Unit": "kJ/kmol", "A_Reverse": 3.0, "E_Reverse": 0})
    law = case_of(path).laws[0]
    a, b, c, T = 25.0, 40.0, 5.0, 480.0                                   # mol/m3
    r = 7e3 * math.exp(-20000.0 / (8.314 * T)) * 0.025**2 * 0.040 - 3.0 * 0.005       # kmol/m3/h of ethanol
    assert law({"Ethanol": a, "Water": b, "Isomer": c}, T) == pytest.approx(r * 1000 / 3600 / 2.0, rel=1e-12)
    assert law.law["dh_rxn_ref"] == pytest.approx(1000 * (2 * HF[ISO] - 2 * HF["Ethanol"] - HF["Water"]), rel=1e-9)


def test_symbols_of_a_catalytic_law_count_in_file_order(tmp_path):
    """R1, P1, N1 are the first reactant, product and inert compound of the reaction's list."""
    path = reactor_file(tmp_path / "a.dwxml", rtype="Heterogeneous_Catalytic", base="Water",
                        stoich={ISO: 1.0, "Water": -1.0, "Methane": 0.0, "Ethanol": -1.0},
                        feed={"Ethanol": 4.0, "Water": 3.0, ISO: 0.5, "Methane": 1.0},
                        out={"Ethanol": 3.0, "Water": 2.0, ISO: 1.5, "Methane": 1.0},
                        law={"ReactionBasis": "PartialPress", "ConcUnit": "bar", "VelUnit": "kmol/[kg.h]",
                             "RateEquationNumerator": "2.0*R1 + 30.0*R2 + 500.0*P1", "RateEquationDenominator": "1+N1"},
                        CatalystLoading=1000.0, CatalystVoidFraction=0.4)
    case = case_of(path)
    p = {"Ethanol": 1e5, "Water": 2e5, "Isomer": 3e5, "Methane": 4e5}     # Pa
    assert case.laws[0](p, 500.0) == pytest.approx((2.0 * 2 + 30.0 * 1 + 500.0 * 3) / (1 + 4) / 3.6, rel=1e-12)
    assert case.scale == [1000.0]                                         # kg catalyst per m3 of reactor


def test_a_packed_bed_leaves_the_voids_to_a_homogeneous_reaction(tmp_path):
    path, x = first_order(tmp_path / "a.dwxml", CatalystLoading=1000.0, CatalystVoidFraction=0.4)
    assert case_of(path).scale == [0.4]


def test_without_a_rate_unit_rate_and_concentrations_are_si(tmp_path):
    """DWSIM_flowsheet.dwxmz and DNT_Modified.dwxmz: r = 0.0005 c1 c2 in mol/(m3 s) with c in mol/m3 although
    the file names kmol/m3; the saved outlets of five stirred tanks agree with that and nothing else."""
    law = {"VelUnit": "", "ConcUnit": "kmol/m3"}
    path, x = first_order(tmp_path / "a.dwxml", law=law)
    fs = read_flowsheet(path)
    assert K.blocker(fs, fs.unit_by_tag("RX-1")) is None
    c = convert(fs)
    assert any("states no unit for a reaction rate" in n for n in c.notes)
    # 99.9 % conversion still fixes the rate, because the saved outlet is reproduced so much better
    path, x = first_order(tmp_path / "c.dwxml", k=0.05 * 6.9 / -math.log(1.0 - x), law=law)
    fs = read_flowsheet(path)
    assert 1.0 - x < 1.1e-3 and K.check(fs, fs.unit_by_tag("RX-1"))["rate_accuracy"] < K.RATE_ACCURACY
    # complete conversion would hide a wrong guess: refused
    path, x = first_order(tmp_path / "b.dwxml", k=5.0, law=law)
    fs = read_flowsheet(path)
    assert "states no unit" in K.blocker(fs, fs.unit_by_tag("RX-1"))


@pytest.mark.parametrize("change, reason", [
    (dict(law={"ReactionBasis": "Activity"}), "written in terms of 'Activity'"),
    (dict(law={"VelUnit": "lbmol/[ft3.h]"}), "rate unit 'lbmol/[ft3.h]'"),
    (dict(law={"ConcUnit": "lbmol/ft3"}), "unit 'lbmol/ft3' for MolarConc"),
    (dict(law={"ReactionKinetics": "PythonScript"}), "Python script"),
    (dict(law={"ReactionKinFwdType": "UserDefined", "ReactionKinFwdExpression": "2*T"}),
     "rate constant as an expression"),
    (dict(law={"E_Forward_Unit": "BTU/lbmol"}), "activation energy unit"),
    (dict(law={"Tmin": 550}), "only valid from 550"),
    (dict(phase="Liquid"), "runs in the liquid phase"),
    (dict(vapor=0.5), "not a single phase"),
    (dict(ReactorOperationMode="NonIsothermalNonAdiabatic"), "operating mode"),
    (dict(Volume=0.0), "no volume"),
    (dict(T_out=510.0), "not at the inlet temperature"),
    (dict(kind="Reactor_CSTR", ReactorOperationMode="Adiabatic"), "operating mode 'Adiabatic'"),
    (dict(package="LKP"), "property package 'LKP' is not supported"),
])
def test_out_of_scope_reactors_are_refused_with_the_reason(tmp_path, change, reason):
    change = dict(change)
    law = dict({"A_Forward": 0.05}, **change.pop("law", {}))
    change.setdefault("Volume", 2.0)
    path = reactor_file(tmp_path / "a.dwxml", out={"Ethanol": 2.0, ISO: 2.0}, orders=FIRST_ORDER, law=law, **change)
    fs = read_flowsheet(path)
    assert reason in K.blocker(fs, fs.unit_by_tag("RX-1"))


# ---------------------------------------------------------------------------
# plug-flow equations and their discretisation
# ---------------------------------------------------------------------------
def growing_case(tmp_path, X_saved=0.5):
    """A -> 2 B, first order, isothermal ideal gas."""
    law = {"ReactionBasis": "MolarConc", "A_Forward": 0.05}
    path = reactor_file(tmp_path / "g.dwxml", stoich={"Ethanol": -1.0, ISO: 2.0}, orders=FIRST_ORDER, law=law,
                        out={"Ethanol": 4.0 * (1 - X_saved), ISO: 8.0 * X_saved})
    return case_of(path)


def test_exact_solution_with_a_change_in_moles(tmp_path):
    """k V / Q0 = -(1 + e) ln(1 - X) - e X with the expansion e = 1."""
    case = growing_case(tmp_path)
    r = K.solve_pfr(case)
    X = 1.0 - r["outlet"][0] / 4.0
    assert -2.0 * math.log(1.0 - X) - X == pytest.approx(0.05 * 2.0 / (4.0 * R * 500.0 / 1e5), rel=1e-6)
    assert r["grid_change"] < K.MESH_TOL and r["grid_error"] < K.MESH_TOL
    assert len(r["mesh"]) - 1 <= 10


def test_steps_of_dwsim_are_repeated(tmp_path):
    """Volumetric flow frozen in each of 100 (or 101) steps, written out by hand."""
    case = growing_case(tmp_path)
    for extra in (False, True):
        a, b = 4.0, 0.0
        for _ in range(100 + extra):
            reacted = a * (1.0 - math.exp(-0.05 * 0.02 / ((a + b) * R * 500.0 / 1e5)))
            a, b = a - reacted, b + 2.0 * reacted
        got = K.replay_pfr(case, 0.01, extra_step=extra)["outlet"]
        assert got[0] == pytest.approx(a, rel=1e-6)
    exact = K.solve_pfr(case)["outlet"]
    assert 1e-4 < abs(exact[0] - a) / a < 1e-2               # the step error the check allows for


def test_reactions_of_a_higher_rank_act_later(tmp_path):
    """A -> B (rank 0), then B -> A' within the same step (rank 1), by hand."""
    path, _ = first_order(tmp_path / "a.dwxml")
    law = case_of(path).laws[0].law
    back = dict(law, base="Isomer", stoichiometry={"Isomer": -1.0, "Ethanol": 1.0}, amounts=["Isomer"],
                forward={"A": 0.2, "E": 0.0, "orders": {"Isomer": 1.0}})
    case = make_case([law, back], 2.0, {"Ethanol": 4.0, ISO: 0.0}, {"Ethanol": 3.0, ISO: 1.0}, path=path, ranks=[0, 1])
    q = 4.0 * R * 500.0 / 1e5
    a, b = 4.0, 0.0
    for _ in range(10):
        r = a * (1.0 - math.exp(-0.05 * 0.2 / q))
        a, b = a - r, b + r
        r = b * (1.0 - math.exp(-0.2 * 0.2 / q))
        a, b = a + r, b - r
    assert K.replay_pfr(case, 0.1)["outlet"] == pytest.approx([a, b], rel=1e-5)


def test_collocation_converges_with_the_order_of_radau(tmp_path):
    case = growing_case(tmp_path)
    end = K.solve_pfr(case)["outlet"][0]
    errors = [abs(K.collocate(case, list(np.linspace(0, 1, n + 1)))[0] - end) for n in (1, 2, 4)]
    assert errors[0] / errors[1] > 12.0 and errors[1] / errors[2] > 12.0
    assert K.refine_mesh([0.0, 0.5, 1.0]) == [0.0, 0.25, 0.5, 0.75, 1.0]


def test_mesh_is_graded_where_the_reaction_is_fast(tmp_path):
    """k V / Q = 6000: everything happens in the first thousandth of the reactor."""
    path, x = first_order(tmp_path / "a.dwxml", k=5000 * 0.05)
    r = K.solve_pfr(case_of(path))
    sizes = np.diff(r["mesh"])
    assert sizes[0] < 1e-3 and sizes.max() > 0.1 and len(sizes) < 25
    assert r["outlet"][0] < 1e-6
    # no collocation point below zero, which the bounds of the model would forbid
    f = K._PlugFlow(case_of(path))
    reference, y = f.solve(), f.start
    for a, b in zip(r["mesh"][:-1], r["mesh"][1:]):
        points = K._element(f, a, b - a, y, reference)
        assert min((f.n0 / f.total + p[:-1] @ f.case.nu).min() for p in points) >= -K.NEGATIVE_TOL
        y = points[-1]


def test_pressure_falls_with_the_volumetric_flow(tmp_path):
    """Isothermal ideal gas without a change in moles: dP/dw ~ 1/P, so P^2 is linear."""
    path, _ = first_order(tmp_path / "a.dwxml", P_out=6e4)
    r = K.solve_pfr(case_of(path))
    w, p = np.array(r["mesh"]), r["pressures"]
    assert p**2 == pytest.approx(1e10 - (1e10 - 3.6e9) * w, rel=1e-6)
    r = K.solve_pfr(case_of(path), linear_pressure=True)
    assert r["pressures"] == pytest.approx(1e5 - 4e4 * np.array(r["mesh"]), rel=1e-9)


# ---------------------------------------------------------------------------
# the check against the saved result
# ---------------------------------------------------------------------------
def test_a_reactor_the_law_does_not_reproduce_stays_cut(tmp_path):
    path, x = first_order(tmp_path / "ok.dwxml", sink=True)
    c = convert(read_flowsheet(path))
    assert [u.idaes for u in c.units] == ["PFR (collocation, saved kinetics)", "Heater"]
    assert any("recalculating it from the saved inlet" in n for n in c.notes)
    # the same file with the rate stated in kmol instead of mol: X = 1 against the saved value
    path, x = first_order(tmp_path / "bad.dwxml", sink=True, law={"VelUnit": "kmol/[m3.s]"})
    fs = read_flowsheet(path)
    with pytest.raises(ConversionError) as err:
        convert(fs)
    assert f"conversion of Ethanol 1 calculated against {x:.4g} saved" in str(err.value)
    c = convert(fs, cut_unsupported=True)
    assert c.cut_units == ["RX-1"] and [u.tag for u in c.units] == ["CL-1"]
    assert any("RX-1' was cut out (the saved rate law does not reproduce" in n for n in c.notes)


def test_a_refused_reactor_does_not_touch_the_rest(tmp_path):
    """Its inlet compounds, streams and package must not reach the model of the other units."""
    path = reactor_file(tmp_path / "a.dwxml", feed={"Ethanol": 4.0, ISO: 0.0, "Water": 1e-3},
                        out={"Ethanol": 0.0, ISO: 4.0, "Water": 0.0}, orders=FIRST_ORDER, law={"A_Forward": 1e-9},
                        sink=True)
    fs = read_flowsheet(path)
    c = convert(fs, cut_unsupported=True)
    assert "RX-1" in c.cut_units and set(c.streams) == {"PRODUCT", "COLD"}
    assert list(c.thermo["components"]) == ["Isomer"]


def test_a_saturated_check_is_mentioned(tmp_path):
    path, x = first_order(tmp_path / "a.dwxml", k=5.0)
    c = convert(read_flowsheet(path))
    assert any("does not confirm the rate constant" in n for n in c.notes)
    path, x = first_order(tmp_path / "b.dwxml")
    assert not any("confirm" in n for n in convert(read_flowsheet(path)).notes)


def test_a_saved_duty_that_contradicts_the_saved_streams_is_not_a_reference(tmp_path):
    """ASGP_CoW2k18_160020109_modified.dwxmz saves -809 kW for its ammonia reactor, while its own streams
    and the enthalpies of formation give -3408 kW (and the converted model -3407 kW)."""
    path, x = first_order(tmp_path / "a.dwxml")
    heat = 4.0 * x * (HF[ISO] - HF["Ethanol"])                       # kW; the fixture saves h = 0 for both streams
    for dq, noted in ((1.005 * heat, False), (0.3 * heat, True)):
        path, _ = first_order(tmp_path / "b.dwxml", DeltaQ=dq)
        c = convert(read_flowsheet(path))
        assert any("saved a duty of" in n for n in c.notes) is noted
        assert c.units[0].duty["dwsim"] == pytest.approx(1000.0 * (heat if noted else dq), rel=1e-6)


def test_generated_script_carries_law_mesh_and_specifications(tmp_path):
    path, x = first_order(tmp_path / "a.dwxml", DeltaQ=4.0 * 50.85)
    c = convert(read_flowsheet(path))
    mod = load_module(c.code)
    spec = mod.KINETICS["u_RX_1"]
    assert spec["mesh"][0] == 0.0 and spec["mesh"][-1] == 1.0
    assert spec["reactions"]["main"]["forward"] == {"orders": {"Ethanol": 1.0}, "A": 0.05, "E": 0.0}
    assert "u.volume.fix(2.0)" in c.code and "u.length.fix(4.0)" in c.code
    assert c.units[0].duty["unit"] == "u_RX_1" and c.units[0].duty["var"] == "total_heat_duty"
    assert "Reactor_PFR" in codegen.SUPPORTED_UNITS and "Reactor_CSTR" in codegen.SUPPORTED_UNITS


def catalytic(numerator, denominator="1.0"):
    return dict(rtype="Heterogeneous_Catalytic", CatalystLoading=1000.0, CatalystVoidFraction=0.4,
                CatalystAmount=2000.0, law={"ReactionBasis": "PartialPress", "ConcUnit": "bar", "VelUnit": "mol/[kg.s]",
                                            "RateEquationNumerator": numerator, "RateEquationDenominator": denominator})


@pytest.mark.parametrize("kind", ["Reactor_PFR", "Reactor_CSTR"])
@pytest.mark.parametrize("change", [
    catalytic("exp(34200-31266/T)*R1"), catalytic("R1*(1.0/(T-T))"), catalytic("log(R1-100.0)"),
    catalytic("exp((R1-2.0)^0.5)"), dict(orders=FIRST_ORDER, law={"A_Forward": 0.05, "E_Forward": -1e9}),
])
def test_a_rate_without_a_value_leaves_only_the_reactor_out(tmp_path, kind, change):
    """These raised OverflowError, ZeroDivisionError, ... out of convert(), which v0.3.1 converted with a cut."""
    path = reactor_file(tmp_path / "a.dwxml", kind=kind, out={"Ethanol": 2.0, ISO: 2.0}, sink=True, **change)
    c = convert(read_flowsheet(path), cut_unsupported=True)
    assert c.cut_units == ["RX-1"] and any("is not a finite number at 500.00 K" in n for n in c.notes)


def test_an_infinite_or_missing_rate_does_not_reach_the_integrator(tmp_path):
    """LSODA never returns from an infinite derivative, least_squares raises ValueError."""
    path, _ = first_order(tmp_path / "a.dwxml")
    rate = case_of(path).laws[0]
    for bad in (math.inf, math.nan):
        rate.law["forward"]["A"] = bad
        with pytest.raises(K.KineticsError, match="not a finite number"):
            rate({"Ethanol": 24.0, "Isomer": 0.0}, 500.0)


def test_absurdly_fast_rates_end_the_integration(tmp_path):
    path = reactor_file(tmp_path / "a.dwxml", out={"Ethanol": 0.0, ISO: 4.0}, orders=FIRST_ORDER,
                        law={"A_Forward": 1e150})
    fs = read_flowsheet(path)
    assert "too fast to be integrated" in K.blocker(fs, fs.unit_by_tag("RX-1"))


def test_a_composition_that_is_not_a_number_is_refused(tmp_path):
    path, _ = first_order(tmp_path / "a.dwxml")
    fs = read_flowsheet(path)
    next(s for s in fs.streams.values() if s.tag == "PRODUCT").z["Ethanol"] = math.nan
    assert "composition" in K.blocker(fs, fs.unit_by_tag("RX-1"))


def parallel_file(path, k_side, k_side_saved, **law):
    """A -> B with k = 0.05 1/s and A -> C with ``k_side``; the saved outlet belongs to ``k_side_saved``."""
    k = 0.05 + k_side_saved
    x = 4.0 * (1.0 - math.exp(-k * 2.0 / (4.0 * R * 500.0 / 1e5)))
    common = dict(base="Ethanol", type="Kinetic", phase="Vapor", orders=FIRST_ORDER)
    return reactor_file(path, feed={"Ethanol": 4.0, ISO: 0.0, "Propane": 0.0},
                        out={"Ethanol": 4.0 - x, ISO: x * 0.05 / k, "Propane": x * k_side_saved / k}, reactions=[
        dict(common, id="R1", name="main", stoich={"Ethanol": -1.0, ISO: 1.0}, law={"A_Forward": 0.05}),
        dict(common, id="R2", name="side", stoich={"Ethanol": -1.0, "Propane": 1.0}, law=dict(law, A_Forward=k_side))])


def test_the_main_reaction_does_not_hide_a_wrong_by_product(tmp_path):
    """Three times the saved by-product is only 0.8 % of the largest change, below CHECK_TOL."""
    def blocked(name, *a, **kw):
        fs = read_flowsheet(parallel_file(tmp_path / name, *a, **kw))
        return K.blocker(fs, fs.unit_by_tag("RX-1"))
    assert blocked("ok.dwxml", 2e-4, 2e-4) is None
    assert "change of Propane 0.02156 mol/s calculated against 0.007223 saved" in blocked("a.dwxml", 6e-4, 2e-4)
    assert "change of Propane" in blocked("b.dwxml", 1e-9, 2e-4)
    # a by-product too small for that: the unit of its rate must not be guessed ...
    assert "states no unit" in blocked("c.dwxml", 3e-5, 2e-5, VelUnit="")
    # ... and with a stated unit a note tells how little the saved outlet says about it
    c = convert(read_flowsheet(parallel_file(tmp_path / "d.dwxml", 3e-5, 2e-5)))
    assert any("rates of single reactions poorly" in n and "'side' (only to about 33%)" in n and "'main'" not in n
               for n in c.notes)
    c = convert(read_flowsheet(tmp_path / "ok.dwxml"))
    assert not any("poorly" in n for n in c.notes)


def test_an_extra_volume_step_must_not_hide_a_wrong_rate_constant(tmp_path):
    """With dV = 1 one step more is a second reactor: half the rate constant gave the saved outlet."""
    n, x = 4.0, 1.0 - math.exp(-0.05 * 2.0 / (4.0 * R * 500.0 / 1e5))
    path = reactor_file(tmp_path / "a.dwxml", orders=FIRST_ORDER, law={"A_Forward": 0.025}, dV=1.0,
                        out={"Ethanol": n * (1 - x), ISO: n * x})
    fs = read_flowsheet(path)
    assert "does not reproduce the saved outlet" in K.blocker(fs, fs.unit_by_tag("RX-1"))


@pytest.mark.parametrize("order, reason", [(0.5, "no practical mesh"), (0.9, "Ethanol reacts away completely")])
def test_a_reactor_the_model_could_not_represent_is_refused_before_the_conversion(tmp_path, order, reason):
    """Its feed must not leave a compound in the model of the other units (order 0.5), and an order below
    one has no derivative at zero, where IPOPT gave up (order 0.9)."""
    path = reactor_file(tmp_path / "a.dwxml", orders={"Ethanol": (order, 0)}, law={"A_Forward": 5.0},
                        out={"Ethanol": 0.0, ISO: 4.0}, sink=True)
    fs = read_flowsheet(path)
    assert reason in K.blocker(fs, fs.unit_by_tag("RX-1"))
    c = convert(fs, cut_unsupported=True)
    assert c.cut_units == ["RX-1"] and list(c.thermo["components"]) == ["Isomer"]


def test_compounds_no_stream_contains_and_a_headspace_are_refused(tmp_path):
    other = dict(id="R2", name="other", base="Methane", type="Kinetic", phase="Vapor", orders={"Methane": (1, 0)},
                 stoich={"Methane": -1.0, "Hydrogen": 2.0}, law={"A_Forward": 0.1})
    main = dict(id="R1", name="main", base="Ethanol", type="Kinetic", phase="Vapor", orders=FIRST_ORDER,
                stoich={"Ethanol": -1.0, ISO: 1.0}, law={"A_Forward": 0.05})
    x = 4.0 * (1.0 - math.exp(-0.05 * 2.0 / (4.0 * R * 500.0 / 1e5)))
    none = {"Methane": 0.0, "Hydrogen": 0.0}
    fs = read_flowsheet(reactor_file(tmp_path / "a.dwxml", feed={"Ethanol": 4.0, ISO: 0.0, **none},
                                     out={"Ethanol": 4.0 - x, ISO: x, **none}, reactions=[main, other]))
    assert "needs Methane, Hydrogen" in K.blocker(fs, fs.unit_by_tag("RX-1"))
    fs = read_flowsheet(reactor_file(tmp_path / "b.dwxml", kind="Reactor_CSTR", vapor=0.0, phase="Liquid", T=320.0,
                                     out={"Ethanol": 2.0, ISO: 2.0}, orders=FIRST_ORDER, law={"A_Forward": 0.05},
                                     Headspace=0.5))
    assert "headspace" in K.blocker(fs, fs.unit_by_tag("RX-1"))


# ---------------------------------------------------------------------------
# solved models
# ---------------------------------------------------------------------------
def out_flow(v, comp):
    s = v.model.fs.u_RX_1.outlet
    return s.flow_mol[0].value * s.mole_frac_comp[0, comp].value


@pytest.mark.solve
def test_isothermal_pfr_gives_the_exact_conversion_and_duty(tmp_path):
    path, x = first_order(tmp_path / "a.dwxml")
    c = convert(read_flowsheet(path), phases="vle")           # the reactor holds a gas all the same
    assert "KineticPFR(property_package=m.fs.props_vap" in c.code
    v = validate(c, keep_model=True)
    assert v.optimal and v.degrees_of_freedom == 0 and not v.init_failed
    assert 1.0 - out_flow(v, "Ethanol") / 4.0 == pytest.approx(x, abs=2e-6)
    # both isomers have the same heat capacity, so the duty is the heat of reaction
    duty = rt._val(v.model.fs.u_RX_1.total_heat_duty[0])
    assert duty == pytest.approx(4.0 * x * 1000.0 * (HF[ISO] - HF["Ethanol"]), rel=1e-5)


@pytest.mark.solve
def test_halving_the_elements_of_the_idaes_model_changes_nothing(tmp_path):
    """Grid convergence of the solved model itself, with a change in moles, temperature and pressure."""
    X = 0.55
    path = reactor_file(tmp_path / "g.dwxml", stoich={"Ethanol": -1.0, ISO: 2.0}, orders=FIRST_ORDER, T_out=540.0,
                        P_out=8e4, ReactorOperationMode="OutletTemperature", OutletTemperature=540.0,
                        law={"A_Forward": 8e3, "E_Forward": 50000.0},
                        out={"Ethanol": 4.0 * (1 - X), ISO: 8.0 * X})
    case = case_of(path)
    exact = K.solve_pfr(case)["outlet"]
    path = reactor_file(tmp_path / "h.dwxml", stoich={"Ethanol": -1.0, ISO: 2.0}, orders=FIRST_ORDER, T_out=540.0,
                        P_out=8e4, ReactorOperationMode="OutletTemperature", OutletTemperature=540.0,
                        law={"A_Forward": 8e3, "E_Forward": 50000.0}, out={"Ethanol": exact[0], ISO: exact[1]})
    c = convert(read_flowsheet(path))
    mod, flows = load_module(c.code), []
    for parts in (1, 2):
        spec = mod.KINETICS["u_RX_1"]
        n = len(spec["mesh"]) - 1
        code = c.code.replace(f"finite_elements={n}", f"finite_elements={parts * n}")
        m = load_module(code)
        m.KINETICS["u_RX_1"]["mesh"] = K.refine_mesh(spec["mesh"], parts)
        model, results = m.build_and_solve()
        assert rt._ok(results)
        s = model.fs.u_RX_1.outlet
        flows.append(s.flow_mol[0].value * s.mole_frac_comp[0, "Ethanol"].value)
        assert s.temperature[0].value == pytest.approx(540.0) and s.pressure[0].value == pytest.approx(8e4, rel=1e-6)
    assert abs(flows[1] - flows[0]) < K.MESH_TOL * 8.0
    assert flows[1] == pytest.approx(exact[0], rel=2e-5)


@pytest.mark.solve
def test_adiabatic_catalytic_pfr(tmp_path):
    """Propylene hydrogenation with Peng-Robinson: the outlet closes the enthalpy balance."""
    feed = {"Propylene": 1.0, "Hydrogen": 4.0, "Propane": 0.5, "Methane": 30.0}
    kw = dict(stoich={"Propylene": -1.0, "Hydrogen": -1.0, "Propane": 1.0}, base="Propylene", feed=feed, T=420.0, P=1e6,
              package="PengRobinson", rtype="Heterogeneous_Catalytic", ReactorOperationMode="Adiabatic", Volume=0.5,
              CatalystLoading=800.0, CatalystVoidFraction=0.4,
              law={"ReactionBasis": "PartialPress", "ConcUnit": "bar", "VelUnit": "mol/[kg.s]",
                   "RateEquationNumerator": "1500.0*exp(-45000/8.314/T)*R1*R2",
                   "RateEquationDenominator": "(1+0.3*R1)^2"})
    X, Tout = 0.5, 470.0

    def file(name, X, Tout):
        return reactor_file(tmp_path / name, T_out=Tout, P_out=9.5e5, out={
            "Propylene": 1.0 - X, "Hydrogen": 4.0 - X, "Propane": 0.5 + X, "Methane": 30.0}, **kw)
    # a "DWSIM result": its own steps, from the same inlet
    r = K.replay_pfr(case_of(file("a.dwxml", X, Tout)), 0.01)
    X, Tout = 1.0 - r["outlet"][0], r["temperature"]
    assert 0.2 < X < 0.95 and Tout > 440.0
    c = convert(read_flowsheet(file("b.dwxml", X, Tout)))
    v = validate(c, keep_model=True)
    assert v.optimal and not v.init_failed
    cv = v.model.fs.u_RX_1.control_volume
    first, last = cv.properties[0, 0], cv.properties[0, 1]
    xi = 1.0 - out_flow(v, "Propylene")
    released = -xi * 1000.0 * (HF["Propane"] - HF["Propylene"])
    gained = rt._val(last.flow_mol * last.enth_mol_phase["Vap"] - first.flow_mol * first.enth_mol_phase["Vap"])
    assert gained == pytest.approx(released, rel=1e-6)
    assert xi == pytest.approx(X, abs=0.01) and last.temperature.value == pytest.approx(Tout, abs=1.0)
    exact = K.solve_pfr(K._case(c.flowsheet, c.flowsheet.unit_by_tag("RX-1"))[0])
    assert last.temperature.value == pytest.approx(exact["temperatures"][-1], abs=2e-2)


@pytest.mark.solve
def test_liquid_cstr_uses_the_saved_density(tmp_path):
    """Second order in a liquid of 700 kg/m3: V k c^2 = extent at the outlet concentration."""
    n, V, rho, mw = 4.0, 0.5, 700.0, 46.06844e-3
    q = n * mw / rho
    X = 0.4
    c_out = n * (1 - X) / q / 1000.0                                      # kmol/m3
    k = n * X / V / 1000.0 / c_out**2                                     # m3/kmol/s
    path = reactor_file(tmp_path / "a.dwxml", kind="Reactor_CSTR", vapor=0.0, T=320.0, phase="Liquid", Volume=V,
                        orders={"Ethanol": (2, 0)}, out={"Ethanol": n * (1 - X), ISO: n * X}, density=rho,
                        law={"VelUnit": "kmol/[m3.s]", "ConcUnit": "kmol/m3", "A_Forward": k})
    c = convert(read_flowsheet(path))
    assert any("scaled by" in s and "density DWSIM saved" in s for s in c.notes)
    v = validate(c, keep_model=True)
    assert v.optimal and v.degrees_of_freedom == 0 and not v.init_failed
    assert 1.0 - out_flow(v, "Ethanol") / n == pytest.approx(X, abs=1e-6)


@pytest.mark.solve
def test_complete_conversion_solves(tmp_path):
    """xylenerigorous.dwxmz: the saved flow of toluene behind the reactor is 2e-22 mol/s."""
    path, x = first_order(tmp_path / "a.dwxml", k=2.0)
    v = validate(convert(read_flowsheet(path)), keep_model=True)
    assert v.optimal and not v.init_failed
    assert out_flow(v, "Ethanol") < 1e-6 and out_flow(v, "Isomer") == pytest.approx(4.0, rel=1e-6)


@pytest.mark.solve
def test_converted_pfr_answers_to_changed_conditions(tmp_path):
    """The rate law is live: twice the volume must give the exact conversion of twice the volume."""
    path, x = first_order(tmp_path / "a.dwxml")
    v = validate(convert(read_flowsheet(path)), keep_model=True)
    v.model.fs.u_RX_1.volume.fix(4.0)
    assert rt._ok(rt.solve(v.model))
    assert 1.0 - out_flow(v, "Ethanol") / 4.0 == pytest.approx(1.0 - (1.0 - x) ** 2, abs=2e-5)


@pytest.mark.solve
def test_vapour_cstr_gives_the_exact_conversion(tmp_path):
    """A -> 2 B: n X = V k c with c = P/(R T) (1 - X)/(1 + X), a quadratic in X."""
    n, V, k, c0 = 4.0, 2.0, 0.05, 1e5 / (R * 500.0)
    a = V * k * c0 / n                                                    # X (1 + X) = a (1 - X)
    X = (-(1.0 + a) + math.sqrt((1.0 + a) ** 2 + 4.0 * a)) / 2.0
    path = reactor_file(tmp_path / "a.dwxml", kind="Reactor_CSTR", stoich={"Ethanol": -1.0, ISO: 2.0},
                        orders=FIRST_ORDER, law={"A_Forward": k}, out={"Ethanol": n * (1 - X), ISO: 2 * n * X})
    v = validate(convert(read_flowsheet(path)), keep_model=True)
    assert v.optimal and v.degrees_of_freedom == 0 and not v.init_failed
    assert 1.0 - out_flow(v, "Ethanol") / n == pytest.approx(X, abs=1e-7)


@pytest.mark.solve
def test_adiabatic_pfr_against_an_independent_integration(tmp_path):
    """Endothermic isomerisation of an ideal gas: dX/dV and dT/dV = -dH/cp dX/dV, integrated here."""
    from scipy.integrate import solve_ivp
    from dwsim2idaes import correlations as corr
    path, _ = first_order(tmp_path / "a.dwxml")
    gas = case_of(path).fluid.comps[0]["cp_ig"]
    n, V, T0, A, E, dH = 4.0, 2.0, 500.0, 2e4, 5e4, 1000.0 * (HF[ISO] - HF["Ethanol"])

    def slope(_, y):
        X, T = y
        cp = (corr.enth_ig_value(gas, T + 0.01, 298.15) - corr.enth_ig_value(gas, T - 0.01, 298.15)) / 0.02
        dX = A * math.exp(-E / (8.314 * T)) * (1.0 - X) * 1e5 / (R * T) / n
        return [dX, -dH / cp * dX]
    X, T = solve_ivp(slope, (0.0, V), [0.0, T0], rtol=1e-9, atol=1e-9).y[:, -1]
    assert T < 400.0
    path = reactor_file(tmp_path / "b.dwxml", orders=FIRST_ORDER, law={"A_Forward": A, "E_Forward": E}, T_out=T,
                        ReactorOperationMode="Adiabatic", out={"Ethanol": n * (1 - X), ISO: n * X})
    v = validate(convert(read_flowsheet(path)), keep_model=True)
    assert v.optimal and not v.init_failed
    assert 1.0 - out_flow(v, "Ethanol") / n == pytest.approx(X, abs=1e-5)
    assert v.model.fs.u_RX_1.outlet.temperature[0].value == pytest.approx(T, abs=5e-3)

"""Initialisation: models that had no solution or no usable starting point before v0.4.0."""
import logging
import math
import os
import shutil
from types import SimpleNamespace

import numpy as np
import pyomo.environ as pyo
import pytest
from pyomo.core.expr.visitor import identify_variables

import fixture
from dwsim2idaes import correlations as corr
from dwsim2idaes import runtime as rt
from dwsim2idaes.api import convert_file, load_module
from dwsim2idaes.audit import _Package
from dwsim2idaes.equilibrium import NotConverged, fugacity_model, saturation, seed_from_flash
from dwsim2idaes.reader import read_flowsheet
from dwsim2idaes.thermo import thermo_spec

logging.getLogger("idaes").setLevel(logging.ERROR)
need_ipopt = pytest.mark.skipif(
    not (shutil.which("ipopt") or os.path.exists(os.path.expanduser("~/.idaes/bin/ipopt"))),
    reason="IPOPT not installed")


def _model(path, **kw):
    mod = load_module(convert_file(path, **kw).code)
    m = mod.build_model()
    mod.set_specifications(m)
    return mod, m


# ---------------------------------------------------------------------------
# bounds of the saturation temperatures
# ---------------------------------------------------------------------------
def gas_and_solvent(path):
    """Ethanol vapour with hydrogen (Raoult's law), cooled until most ethanol condenses."""
    z = {"Hydrogen": 0.3, "Ethanol": 0.7}
    streams = [fixture.stream("MAT-in", "IN", 360.0, 1.0e5, 10.0, z, 1.0),
               fixture.stream("MAT-out", "OUT", 320.0, 1.0e5, 10.0, z, 0.36)]
    units = [fixture.unit("COOL-1", "COOLER", "Cooler", ["MAT-in"], ["MAT-out"], CalcMode="OutletTemperature",
                          OutletTemperature=320.0, DeltaP=0.0, Eficiencia=100)]
    return fixture.write(path, streams, units, compounds=("Hydrogen", "Ethanol"), package="Raoult")


@pytest.mark.solve
@need_ipopt
def test_bubble_point_below_every_stream_temperature(tmp_path):
    """The bubble point of a gas mixture may lie far below the temperature bounds."""
    path = gas_and_solvent(tmp_path / "g.dwxml")
    mod, m = _model(path)
    outlet = m.fs.u_COOLER.control_volume.properties_out[0]
    t_bub, = outlet.temperature_bubble.values()
    lowest = outlet.temperature.lb
    assert t_bub.lb == lowest > 100.0               # what IDAES declares
    assert not mod.initialize(m)
    assert outlet.temperature.lb == lowest          # the state itself keeps its bounds
    results = rt.solve(m)
    assert rt._ok(results) and not results.dwsim2idaes_equilibrium["false_equilibrium"]
    assert pyo.value(t_bub) < lowest
    # nearly all hydrogen stays in the vapour: P_ethanol = x * Psat(320 K)
    y = outlet.mole_frac_phase_comp["Vap", "Hydrogen"]
    assert pyo.value(outlet.phase_frac["Vap"] * y) == pytest.approx(0.3, rel=1e-3)


# ---------------------------------------------------------------------------
# units solved without their IDAES routine
# ---------------------------------------------------------------------------
def mixer_and_drum(path):
    """Two feeds into one drum: converted into a mixer and a flash with a connection of its own."""
    z1, z2 = {"Methane": 0.7, "Propane": 0.3}, {"Methane": 0.5, "Propane": 0.5}
    streams = [
        fixture.stream("MAT-a", "A", 235.0, 2.0e6, 6.0, z1, 1.0),
        fixture.stream("MAT-b", "B", 225.0, 1.95e6, 4.0, z2, 0.4),
        fixture.stream("MAT-vap", "VAP", 230.0, 1.95e6, 5.7, {"Methane": 0.93, "Propane": 0.07}, 1.0),
        fixture.stream("MAT-liq", "LIQ", 230.0, 1.95e6, 4.3, {"Methane": 0.2, "Propane": 0.8}, 0.0),
    ]
    units = [fixture.unit("FLASH-1", "DRUM", "Vessel", ["MAT-a", "MAT-b"], ["MAT-vap", "MAT-liq"])]
    return fixture.write(path, streams, units, kij={("Methane", "Propane"): 0.0119})


def test_unit_variables_are_computed_from_the_equations_of_the_unit():
    m = pyo.ConcreteModel()
    m.x, m.y, m.z, m.free = pyo.Var(initialize=2.0), pyo.Var(initialize=99.0), pyo.Var(), pyo.Var(initialize=7.0)
    m.x.fix()
    m.last = pyo.Constraint(expr=m.z == 3.0 * m.y)       # only solvable after the next one
    m.first = pyo.Constraint(expr=m.y == m.x + 1.0)
    m.no_root = pyo.Constraint(expr=m.free * m.x == pyo.exp(m.free))
    rt._seed_unit_variables(m)
    # a placeholder is replaced, an empty variable is filled, what has no answer stays
    assert (m.x.value, m.y.value, m.z.value, m.free.value) == pytest.approx((2.0, 3.0, 9.0, 7.0))


@pytest.mark.solve
@need_ipopt
def test_seeded_unit_starts_with_consistent_equations(tmp_path):
    """Pressure drop, pressure ratio and duties follow from the DWSIM states of a unit."""
    mod, m = _model(fixture.gas_network(tmp_path / "n.dwxml"))
    rt.set_initial_guess(m, mod.STREAMS)
    for name in ("u_VALVE", "u_HX"):
        unit = rt.get(m, name)
        rt._seed_unit_from_flash(unit)
    assert pyo.value(m.fs.u_VALVE.deltaP[0]) == pytest.approx(-2.0e6)
    assert pyo.value(m.fs.u_VALVE.ratioP[0]) == pytest.approx(1.0 / 3.0)
    assert pyo.value(m.fs.u_HX.delta_temperature_in[0]) == pytest.approx(370.0 - 320.0)
    assert abs(pyo.value(m.fs.u_HX.hot_side.enthalpy_balances[0].body)) < 1.0


def test_failed_unit_is_left_at_values_that_can_be_evaluated(tmp_path, monkeypatch):
    """One unit without a solution must not make the equations of the whole flowsheet undefined."""
    mod, m = _model(gas_and_solvent(tmp_path / "g.dwxml"))
    for name in ("_unit_init_by_idaes", "_unit_init_from_flash", "_unit_init_by_states"):
        monkeypatch.setattr(rt, name, lambda unit, outlvl=None: False)
    assert mod.initialize(m) == ["u_COOLER"]
    for con in m.component_data_objects(pyo.Constraint, active=True, descend_into=True):
        assert math.isfinite(pyo.value(con.body)), con.name


@pytest.mark.solve
@need_ipopt
def test_mixer_is_solved_without_its_idaes_routine(tmp_path, monkeypatch):
    """The running minimum pressure of a mixer is set by the routine that did not run."""
    z1, z2, z = {"Methane": 0.7, "Propane": 0.3}, {"Methane": 0.5, "Propane": 0.5}, {"Methane": 0.62, "Propane": 0.38}
    streams = [fixture.stream("MAT-a", "A", 235.0, 2.0e6, 6.0, z1, 1.0),
               fixture.stream("MAT-b", "B", 225.0, 1.95e6, 4.0, z2, 0.4),
               fixture.stream("MAT-c", "C", 231.0, 1.95e6, 10.0, z, 0.57)]
    units = [fixture.unit("MIX-1", "MIX", "Mixer", ["MAT-a", "MAT-b"], ["MAT-c"], PressureCalculation="Minimum")]
    mod, m = _model(fixture.write(tmp_path / "m.dwxml", streams, units, kij={("Methane", "Propane"): 0.0119}))
    monkeypatch.setattr(rt, "_unit_init_by_idaes", lambda unit, outlvl: False)
    real, empty = rt._square_unit_solve, []

    def solver(unit):
        empty.extend(v.name for c in unit.component_data_objects(pyo.Constraint, active=True)
                     for v in identify_variables(c.body, include_fixed=False) if v.value is None)
        return real(unit)

    monkeypatch.setattr(rt, "_square_unit_solve", solver)
    assert mod.initialize(m) == []
    assert not empty
    assert pyo.value(m.fs.u_MIX.minimum_pressure[0, 2]) == pytest.approx(1.95e6, rel=1e-4)
    assert pyo.value(m.fs.u_MIX.outlet.pressure[0]) == pytest.approx(1.95e6, rel=1e-4)


@pytest.mark.solve
@need_ipopt
def test_connection_inside_a_converted_unit_is_seeded(tmp_path, monkeypatch):
    """DWSIM has no stream between the mixer and the drum, so its state comes from the mixer."""
    mod, m = _model(mixer_and_drum(tmp_path / "d.dwxml"))
    seen, real = {}, rt._initialize_unit

    def record(unit, outlvl):
        seen[unit.local_name] = (pyo.value(unit.inlet.temperature[0]), pyo.value(unit.inlet.flow_mol[0])) \
            if unit.local_name == "u_DRUM" else None
        return real(unit, outlvl)

    monkeypatch.setattr(rt, "_initialize_unit", record)
    mod.initialize(m)
    out = m.fs.u_DRUM_mix.outlet
    assert seen["u_DRUM"] == pytest.approx((pyo.value(out.temperature[0]), 10.0), rel=1e-6)
    assert rt._ok(rt.solve(m))


# ---------------------------------------------------------------------------
# property functions
# ---------------------------------------------------------------------------
@pytest.mark.solve
@need_ipopt
@pytest.mark.parametrize("switch", ["tc", "blend"])
@pytest.mark.parametrize("t_r", [0.2, 1.9])
def test_henry_switch_far_from_the_critical_temperature(switch, t_r):
    """The solver library computes tanh' from cosh, which overflows for arguments above 710."""
    psat = {"form": "eq", "eq": 101, "c": [41.66588, -3605.004, -2.983562, 6.665773e-07, 2.0], "scale": 1.0}
    henry = {"hcp": 6.4e-06, "c": 1600.0, "switch": switch}
    tc, pc, omega = 419.5, 4.02e6, 0.187

    def ln_f(T):
        return corr.ln_liquid_reference_value(psat, henry, T, tc, pc, omega)

    m = pyo.ConcreteModel()
    m.T, m.y = pyo.Var(initialize=t_r * tc * 1.001), pyo.Var(initialize=10.0)
    m.fix_t = pyo.Constraint(expr=m.T == t_r * tc)
    m.eq = pyo.Constraint(expr=m.y == ln_f(m.T))
    assert rt._quiet_solve(m)
    expected = corr.ln_henry_value(henry, t_r * tc) if t_r > 1 else corr.ln_psat_value(psat, t_r * tc, tc, pc, omega)
    assert pyo.value(m.y) == pytest.approx(pyo.value(expected), abs=1e-3)


@pytest.mark.parametrize("start", [250.0, 450.0])
def test_saturation_point_at_a_jump(start):
    """DWSIM changes to Henry's law at Tc, where the bubble-point function jumps over zero."""
    def ln_phi(T, phase, x):
        ln_k = np.array([-3.0 + 5.0 * (1.0 + math.tanh((T - 400.0) / 1e-3)), -12.0])
        return ln_k + 3000.0 * (1.0 / 400.0 - 1.0 / T) if phase == "Liq" else np.zeros(2)

    model = SimpleNamespace(max_iter=100, ln_phi=ln_phi, comps=["a", "b"], ln_k_guess=lambda T, z: ln_phi(T, "Liq", z))
    T, y = saturation(model, start, np.array([0.05, 0.95]), "bubble")
    assert T == pytest.approx(400.0, abs=0.1) and y[0] > 0.99
    with pytest.raises(NotConverged):
        saturation(SimpleNamespace(max_iter=100, comps=["a"], ln_phi=lambda T, p, x: np.zeros(1) - 5.0 * (p == "Liq"),
                                   ln_k_guess=lambda T, z: np.zeros(1) - 5.0), 300.0, np.ones(1), "bubble")


@pytest.fixture(scope="module")
def package(tmp_path_factory):
    fs = read_flowsheet(fixture.cooler_flash(tmp_path_factory.mktemp("pr") / "cf.dwxmz"))
    spec = thermo_spec(fs, next(iter(fs.packages.values())), list(fs.compounds))
    spec.pop("notes")
    return _Package(spec, list(fs.compounds), fs)


def _at(package, T, P):
    sb = package.sb
    sb.temperature.set_value(T, skip_validation=True)
    sb.pressure.set_value(P, skip_validation=True)
    sb.flow_mol.set_value(10.0)
    for n, z in fixture.Z.items():
        sb.mole_frac_comp[package.key[n]].set_value(z)
    return sb


def _vle_residual(sb):
    names = ("equilibrium_constraint", "cubic_root_complementarity_Vap_Liq", "cubic_slack_complementarity_Vap_Liq",
             "temperature_slack_complementarity_Vap_Liq", "phase_fraction_constraint")
    return max(abs(pyo.value(c.body) - pyo.value(c.upper)) for n in names if sb.component(n) is not None
               for c in sb.component(n).values() if c.active)


@pytest.mark.parametrize("T, P, vf", [(200.0, 5.0e6, 0.0), (420.0, 1.0e6, 1.0)])
def test_fluid_with_one_root_is_seeded_as_the_phase_the_model_accepts(package, T, P, vf):
    """A liquid under high pressure has one compressibility root, like a gas."""
    sb = _at(package, T, P)
    model = fugacity_model(sb)
    z = np.array([pyo.value(sb.mole_frac_comp[j]) for j in model.comps])
    assert np.allclose(model.ln_phi(T, "Liq", z), model.ln_phi(T, "Vap", z))
    assert seed_from_flash(sb)
    assert pyo.value(sb.phase_frac["Vap"]) == vf
    assert _vle_residual(sb) < 1e-3             # the smoothing of the complementarity form


def test_mixture_without_a_bubble_point_is_seeded_with_equal_phases(package):
    """IDAES can add the equations of a bubble point nobody asked for; there may be none."""
    sb = _at(package, 300.0, 1.5e7)
    t_bub, = sb.temperature_bubble.values()             # builds the variable and its equations
    model = fugacity_model(sb)
    z = np.array([pyo.value(sb.mole_frac_comp[j]) for j in model.comps])
    with pytest.raises(NotConverged):
        saturation(model, 300.0, z, "bubble")
    assert seed_from_flash(sb)
    assert t_bub.value is not None and t_bub.value >= 300.0
    for name in ("eq_temperature_bubble", "eq_mole_frac_tbub", "log_mole_frac_tbub_eqn"):
        for c in sb.component(name).values():
            assert abs(pyo.value(c.body) - pyo.value(c.upper)) < 1e-6, c.name


@pytest.mark.solve
@need_ipopt
def test_feed_state_is_solved_without_the_idaes_routine(tmp_path):
    mod, m = _model(fixture.cooler_flash(tmp_path / "cf.dwxmz"))
    rt.set_initial_guess(m, mod.STREAMS)
    states = m.fs.u_FLASH.control_volume.properties_in

    def fail(**kwargs):
        raise RuntimeError("no")

    states.initialize = fail
    flags = rt.hold_state(states)
    assert states[0].temperature.fixed
    assert pyo.value(states[0].phase_frac["Vap"]) == pytest.approx(0.544359, abs=1e-4)
    states.release_state(flags)
    assert not states[0].temperature.fixed


# ---------------------------------------------------------------------------
# reactions limited by a reactant that runs out
# ---------------------------------------------------------------------------
def hydrogenation(path, reached=0.25, excess=1.0):
    """C3H6 + H2 -> C3H8 at 60 % of the propylene, but the hydrogen lasts for 25 % only.

    ``excess`` scales the propylene of the saved feed, as an open recycle would.
    """
    n = {"Propane": 1.0, "Propylene": 8.0 * excess, "Hydrogen": 2.0}
    F = sum(n.values())
    out = {"Propane": 3.0, "Propylene": 6.0, "Hydrogen": 0.0}
    streams = [fixture.stream("MAT-feed", "FEED", 500.0, 2.0e5, F, {k: v / F for k, v in n.items()}, 1.0),
               fixture.stream("MAT-prod", "PRODUCT", 500.0, 2.0e5, 9.0, {k: v / 9.0 for k, v in out.items()}, 1.0)]
    units = [fixture.unit("RX-1", "RX", "Reactor_Conversion", ["MAT-feed"], ["MAT-prod"], ReactionSetID="RS",
                          ReactorOperationMode="Isothermic", OutletTemperature=500.0)]
    reaction = dict(id="R1", name="R1", type="Conversion", base="Propylene", phase="Vapor", expression="60",
                    dh_rxn=-124300.0, stoich={"Propylene": -1.0, "Hydrogen": -1.0, "Propane": 1.0})
    tree = fixture.build_xml(streams, units, compounds=("Propane", "Propylene", "Hydrogen"), reactions=[reaction],
                             reaction_sets=[dict(id="RS", name="Set", reactions=["R1"])])
    for obj in tree.getroot().iter("SimulationObject"):
        if obj.findtext("Name") == "RX-1":
            conversions = fixture._sub(obj, "ReactionConversions")
            fixture._sub(conversions, "Item", repr(reached), ID="R1")
    tree.write(path, encoding="utf-8", xml_declaration=True)
    return path


@pytest.mark.solve
@need_ipopt
@pytest.mark.parametrize("excess", [1.0, 1.00005])
def test_limited_reaction_is_specified_by_the_reactant_that_runs_out(tmp_path, excess):
    c = convert_file(hydrogenation(tmp_path / "h.dwxml", excess=excess))
    assert "'Hydrogen', 0.999999, stoich_base=-1" in c.code
    assert any("Hydrogen runs out" in n and "1e-06 of it is left over" in n for n in c.notes)
    mod = load_module(c.code)
    m = mod.build_model()
    mod.set_specifications(m)
    mod.initialize(m)
    assert rt._ok(rt.solve(m))
    out = m.fs.u_RX.outlet
    left = pyo.value(out.flow_mol[0] * out.mole_frac_comp[0, "Hydrogen"])
    assert left == pytest.approx(2.0e-6, rel=0.02)


def test_reaction_that_is_not_limited_keeps_its_base_reactant(tmp_path):
    c = convert_file(hydrogenation(tmp_path / "h.dwxml", reached=0.2))
    assert "'Propylene', 0.2, stoich_base=-1" in c.code and not any("runs out;" in n for n in c.notes)


# ---------------------------------------------------------------------------
# the sequence of attempts for the whole flowsheet
# ---------------------------------------------------------------------------
class Solver:
    """IPOPT that gives up on the attempts named in ``fail`` and records all of them."""

    def __init__(self, monkeypatch, fail):
        self.calls, self.real = [], rt.get_solver

        def get_solver(solver=None, options=None):
            real = self.real(options=options)

            def solve(model, **kwargs):
                eps = max((pyo.value(p) for p in rt._smoothing_params(model)
                           if p.local_name.startswith("eps_t")), default=None)
                self.calls.append((dict(options), eps))
                if len(self.calls) in fail:
                    raise RuntimeError("stopped")
                return real.solve(model, **kwargs)
            return SimpleNamespace(solve=solve)

        monkeypatch.setattr(rt, "get_solver", get_solver)


@pytest.fixture()
def drum(tmp_path):
    mod, m = _model(fixture.cooler_flash(tmp_path / "cf.dwxmz"))
    mod.initialize(m)
    return m


@pytest.mark.solve
@need_ipopt
@pytest.mark.parametrize("fail, attempts, smoothing", [
    ((), ["warm 1e-3"], 1e-4),
    ((1,), ["warm 1e-4"], None),                    # narrower than 1e-4 of 10 mol/s: nothing to refine
    ((1, 2), ["warm 1e-4", "inside 1e-3"], 1e-4),
    ((1, 2, 3), ["warm 1e-4", "inside 1e-3", "cold 1e-3"], 1e-4),
])
def test_attempts_for_a_large_flow(drum, monkeypatch, fail, attempts, smoothing):
    solver = Solver(monkeypatch, fail)
    results = rt._solve_ladder(drum, False, None, None, 1e-4)
    assert rt._ok(results) and results.dwsim2idaes_smoothing == smoothing
    kinds = {1e-8: "warm", 1e-6: "inside", None: "cold"}
    seen = [f"{kinds[o.get('bound_push')]} {eps:.0e}".replace("e-0", "e-") for o, eps in solver.calls]
    assert seen == (["warm 1e-3"] + attempts if fail else attempts)
    assert pyo.value(drum.fs.u_FLASH.control_volume.properties_out[0].phase_frac["Vap"]) == pytest.approx(0.5444, abs=1e-3)


@pytest.mark.solve
@need_ipopt
def test_wider_default_smoothing_is_refined(drum, monkeypatch):
    """With 1e-6 times the flow the smoothing of IDAES is the wider one: a stepping stone only."""
    solver = Solver(monkeypatch, (1,))
    results = rt._solve_ladder(drum, False, None, None, 1e-6)
    assert rt._ok(results) and results.dwsim2idaes_smoothing == 1e-6
    assert [eps for _, eps in solver.calls] == pytest.approx([1e-5, 1e-4, 1e-5])


@pytest.mark.solve
@need_ipopt
def test_outlet_states_are_carried_over_a_gap(tmp_path):
    """The file says 280 K behind a cooler that is specified to deliver 230 K."""
    mod, m = _model(fixture.cooler_flash(tmp_path / "cf.dwxmz", guesses={"S2": {"T": 280.0, "vf": 1.0}}))
    mod.initialize(m)
    inlet, outlet = m.fs.u_FLASH.inlet.temperature[0], m.fs.u_COOLER.outlet.temperature[0]
    assert pyo.value(inlet) == pytest.approx(280.0) and pyo.value(outlet) == pytest.approx(230.0)
    assert rt._reconcile(m)
    assert pyo.value(inlet) == pytest.approx(230.0, abs=1e-3)
    assert pyo.value(m.fs.u_FLASH.control_volume.properties_in[0].phase_frac["Vap"]) == pytest.approx(0.5444, abs=1e-3)
    assert not rt._reconcile(m)             # nothing left to do
    assert rt._ok(rt.solve(m))

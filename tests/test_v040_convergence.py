"""Initialisation: models that had no solution or no usable starting point before v0.4.0."""
import logging
import os
import shutil

import pyomo.environ as pyo
import pytest
from pyomo.core.expr.visitor import identify_variables

import fixture
from dwsim2idaes import runtime as rt
from dwsim2idaes.api import convert_file, load_module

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


def test_empty_auxiliaries_are_computed_from_their_constraints():
    m = pyo.ConcreteModel()
    m.x, m.y, m.z, m.free = pyo.Var(initialize=2.0), pyo.Var(), pyo.Var(), pyo.Var()
    m.last = pyo.Constraint(expr=m.z == 3.0 * m.y)       # only solvable after the next one
    m.first = pyo.Constraint(expr=m.y == m.x + 1.0)
    m.two_unknown = pyo.Constraint(expr=m.free * m.x == pyo.exp(m.free))    # no root
    rt._seed_unset_variables(m)
    assert (m.x.value, m.y.value, m.z.value) == pytest.approx((2.0, 3.0, 9.0))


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

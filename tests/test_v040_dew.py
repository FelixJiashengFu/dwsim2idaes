"""Saturated outlets of a cubic package: the solution, and the flash check of it.

The dew and bubble equations of a cubic equation of state have a trivial solution: an
incipient phase that is the feed itself. It holds at every temperature at which the feed
has one compressibility root, so a solver that ends there returns any temperature.
"""
import logging
import os
import shutil

import numpy as np
import pyomo.environ as pyo
import pytest

import fixture
from dwsim2idaes import audit as audit_module
from dwsim2idaes import runtime as rt
from dwsim2idaes.api import Validation, convert_file, load_module, validate
from dwsim2idaes.equilibrium import (
    check_equilibrium, flash, format_equilibrium, fugacity_model, is_saturated, seed_from_flash)
from dwsim2idaes.reader import read_flowsheet
from dwsim2idaes.thermo import thermo_spec

logging.getLogger("idaes").setLevel(logging.ERROR)
need_ipopt = pytest.mark.skipif(
    not (shutil.which("ipopt") or os.path.exists(os.path.expanduser("~/.idaes/bin/ipopt"))),
    reason="IPOPT not installed")

PAIR = ("Vap", "Liq")
# feed, pressure, inlet temperature and saturation temperature of the converted model
CASES = {
    "dew": ({"Methane": 0.984, "Water": 0.016}, 101325.0, 310.0, 290.1511),
    "bubble": (fixture.Z, 1.95e6, 160.0, 179.4224),
}


def saturated_outlet(path, kind, off=0.0):
    """IN -> cooler or heater with a saturated outlet -> OUT, which the file has ``off`` K
    away from the saturation point of the converted model."""
    z, P, T_in, T = CASES[kind]
    vf = 1.0 if kind == "dew" else 0.0
    return fixture.write(path, [
        fixture.stream("MAT-in", "IN", T_in, P, 10.0, z, vf),
        fixture.stream("MAT-out", "OUT", T + off, P, 10.0, z, vf),
    ], [fixture.unit("HX-1", "SAT", "Cooler" if kind == "dew" else "Heater", ["MAT-in"], ["MAT-out"],
                     CalcMode="OutletVaporFraction", OutletVaporFraction=vf)], compounds=tuple(z))


@pytest.fixture(scope="module")
def humid(tmp_path_factory):
    """The package of the humid gas, with an outlet specified as saturated."""
    fs = read_flowsheet(saturated_outlet(tmp_path_factory.mktemp("dew") / "dew.dwxml", "dew"))
    spec = thermo_spec(fs, next(iter(fs.packages.values())), list(fs.compounds))
    spec.pop("notes")
    package = audit_module._Package(spec, list(fs.compounds), fs)
    sb = package.sb
    package._m.spec = pyo.Constraint(expr=sb.temperature == sb.temperature_dew[PAIR])
    return package


def _state(package, T, split=True, T_dew=None):
    """Load the feed at ``T``: with the split of a flash, or as a gas that keeps its water.

    ``T_dew`` puts the dew equations into their trivial solution at that temperature.
    """
    sb, (z, P, _, _) = package.sb, CASES["dew"]
    sb.flow_mol.set_value(10.0)
    sb.pressure.set_value(P)
    sb.temperature.set_value(T)
    for name, x in z.items():
        sb.mole_frac_comp[package.key[name]].set_value(x)
    assert seed_from_flash(sb)
    if not split:
        for phase, share in (("Vap", 1.0), ("Liq", 0.0)):
            sb.phase_frac[phase].set_value(share)
            sb.flow_mol_phase[phase].set_value(10.0 * share)
            for j in sb.component_list:
                sb.mole_frac_phase_comp[phase, j].set_value(sb.mole_frac_comp[j].value)
    if T_dew is not None:
        sb.temperature_dew[PAIR].set_value(T_dew)
        for j in sb.component_list:
            sb._mole_frac_tdew[PAIR, j].set_value(sb.mole_frac_comp[j].value)
    return check_equilibrium(package._m)


@pytest.mark.solve
@need_ipopt
@pytest.mark.parametrize("off", [-0.02, 0.0, 0.02])
@pytest.mark.parametrize("kind", ["dew", "bubble"])
def test_saturated_outlet_is_at_its_saturation_point(tmp_path, kind, off):
    v = validate(convert_file(saturated_outlet(tmp_path / "s.dwxml", kind, off)), keep_model=True)
    assert v.optimal and not v.init_failed
    outlet = v.model.fs.u_SAT.control_volume.properties_out[0]
    assert pyo.value(outlet.temperature) == pytest.approx(CASES[kind][3], abs=5e-3)
    assert v.equilibrium["checked"] == 2 and not v.false_equilibrium and not v.equilibrium["unknown"]


@pytest.mark.parametrize("off", [-0.01, 0.01])
def test_a_specified_dew_point_gets_a_start(humid, off):
    """Also where the flash finds two phases or one root and needs no dew point itself."""
    sb = humid.sb
    sb.temperature_dew[PAIR].set_value(None)
    _state(humid, CASES["dew"][3] + off)
    assert pyo.value(sb.temperature_dew[PAIR]) == pytest.approx(CASES["dew"][3], abs=1e-3)
    assert pyo.value(sb._mole_frac_tdew[PAIR, humid.key["Water"]]) > 0.99       # a liquid


def test_gas_that_keeps_its_water_is_no_equilibrium(humid):
    """0.7 % of the stream should condense, but that is 0.4 of its water."""
    row, = _state(humid, 282.0, split=False)["false_equilibrium"]
    assert abs(row["vapor_fraction"] - row["flash_vapor_fraction"]) < 0.01
    # the same with no dew point specified, so that only the split can give it away
    humid._m.spec.deactivate()
    try:
        assert not _state(humid, 282.0)["false_equilibrium"]
        check = _state(humid, 282.0, split=False)
    finally:
        humid._m.spec.activate()
    row, = check["false_equilibrium"]
    assert row["compound"] == humid.key["Water"] and "not_saturated" not in row
    assert row["compound_in_vapor"] == pytest.approx(1.0)
    assert row["flash_compound_in_vapor"] == pytest.approx(0.5706, abs=1e-3)
    text = "\n".join(format_equilibrium(check))
    assert "NOT AN EQUILIBRIUM" in text and "100.0 % of Water is in the vapour" in text
    v = Validation("optimal", True, 0, [], 0.1, equilibrium=check)
    assert v.assess()["checks"]["equilibrium"]["maximum"] == pytest.approx(0.4294, abs=1e-3)


@pytest.mark.parametrize("T", [270.0, 310.0])
def test_trivial_dew_point_is_found(humid, T):
    """The split fits the temperature, but the temperature is no dew point."""
    check = _state(humid, T, T_dew=T)
    row, = check["false_equilibrium"]
    assert row["not_saturated"] == "dew"
    text = "\n".join(format_equilibrium(check))
    assert "0 of 1" in text and "NOT A DEW POINT" in text and f"{T:.2f} K" in text
    assert not Validation("optimal", True, 0, [], 0.1, equilibrium=check).assess()["passed"]


@pytest.mark.parametrize("off", [-0.05, 0.0, 0.05])
def test_true_dew_point_is_confirmed(humid, off):
    T = CASES["dew"][3] + off               # within the 0.1 K the check allows
    assert not _state(humid, T, T_dew=T)["false_equilibrium"]
    assert not _state(humid, T, split=False)["false_equilibrium"]


def test_saturation_of_a_nearly_pure_fluid(humid):
    """Its two-phase region is narrower than the allowance: liquid on one side, vapour on the other."""
    humid.sb.pressure.set_value(101325.0)
    model = fugacity_model(humid.sb)
    z = np.array([1.0 if j == humid.key["Water"] else 1e-12 for j in model.comps])
    lo, hi = 360.0, 390.0
    while hi - lo > 1e-4:
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if flash(model, mid, z).phase == "Liq" else (lo, mid)
    assert is_saturated(model, lo, z, "dew") and is_saturated(model, lo, z, "bubble")
    assert not is_saturated(model, lo - 5.0, z, "dew") and not is_saturated(model, lo + 5.0, z, "dew")


@pytest.mark.solve
@need_ipopt
def test_solve_leaves_the_trivial_dew_point(tmp_path, monkeypatch):
    """A solver that ends in the trivial solution is started again from a flash."""
    c = convert_file(saturated_outlet(tmp_path / "s.dwxml", "dew"))
    mod = load_module(c.code)
    m = mod.build_model()
    mod.set_specifications(m)
    mod.initialize(m)
    outlet = m.fs.u_SAT.control_volume.properties_out[0]
    real, calls = rt._solve_with_feed_fallback, []

    def solver(model, *args):
        calls.append(1)
        results = real(model, *args)
        if len(calls) == 1:
            for v in (outlet.temperature, outlet.temperature_dew[PAIR]):
                v.set_value(270.0)
            assert seed_from_flash(outlet)
            outlet.temperature_dew[PAIR].set_value(270.0)
        return results

    monkeypatch.setattr(rt, "_solve_with_feed_fallback", solver)
    results = rt.solve(m)
    assert rt._ok(results) and len(calls) == 2
    assert not results.dwsim2idaes_equilibrium["false_equilibrium"]
    assert pyo.value(outlet.temperature) == pytest.approx(CASES["dew"][3], abs=5e-3)

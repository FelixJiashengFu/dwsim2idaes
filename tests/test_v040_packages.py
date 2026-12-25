"""The property package of a unit that names another one than its streams."""
import logging
import os
import shutil
from dataclasses import replace

import numpy as np
import pyomo.environ as pyo
import pytest

import fixture
from dwsim2idaes import audit as audit_module
from dwsim2idaes.api import convert_file, validate
from dwsim2idaes.codegen import HANDLERS, ConversionError, analyze
from dwsim2idaes.equilibrium import flash, fugacity_model
from dwsim2idaes.packages import with_used_packages
from dwsim2idaes.reader import read_flowsheet
from dwsim2idaes.thermo import thermo_spec

logging.getLogger("idaes").setLevel(logging.ERROR)
need_ipopt = pytest.mark.skipif(
    not (shutil.which("ipopt") or os.path.exists(os.path.expanduser("~/.idaes/bin/ipopt"))),
    reason="IPOPT not installed")

PR, OTHER = fixture.PACKAGE_ID, "PP-other"
Z = {"Methane": 0.9, "Propane": 0.1}
T_VALVE = 304.310           # isenthalpic outlet of the valve below with Peng-Robinson; an ideal gas stays at 320 K
PH, PT = "Pressure_and_Enthalpy", "Temperature_and_Pressure"


def _write(path, units, outs, other="Raoult", inlet=PR, feed=(320.0, 4.0e6, 1.0, None, None)):
    """IN -> units -> ``outs``; a stream is T, P, (F,) vf, ... and the compositions y and x."""
    T, P, vf, y, x = feed
    streams = [fixture.stream("MAT-in", "IN", T, P, 10.0, Z, vf, y=y, x=x, pkg=inlet)]
    streams += [fixture.stream(f"MAT-{tag}", tag, T, P, F, Z, vf, spec=spec, pkg=pkg, y=yx[0], x=yx[1])
                for tag, T, P, F, vf, spec, pkg, *yx in (o if len(o) > 7 else (*o, None, None) for o in outs)]
    return fixture.write(path, streams, units, extra_packages=[{"id": OTHER, "kind": other, "tag": f"{other} (2)"}])


def _valve(path, named=OTHER, own=PR, **kw):
    """The valve names one package and its outlet stream another."""
    return _write(path, [fixture.unit("VALV-1", "V", "Valve", ["MAT-in"], ["MAT-OUT"], pkg=named,
                                      CalcMode="OutletPressure", OutletPressure=1.0e6)],
                  [("OUT", T_VALVE, 1.0e6, 10.0, 1.0, PH, own)], **kw)


def _cooler(path, mode, duty_kw=0.0, spec=PT, feed=(320.0, 4.0e6, 1.0, None, None), out=(310.0, 1.0, None, None)):
    T, vf, y, x = out
    return _write(path, [fixture.unit("COOL-1", "C", "Cooler", ["MAT-in"], ["MAT-OUT"], pkg=OTHER, CalcMode=mode,
                                      Eficiencia=100, DeltaP=0, DeltaQ=duty_kw, OutletTemperature=T)],
                  [("OUT", T, 4.0e6, 10.0, vf, spec, PR, y, x)], feed=feed)


def _choice(path):
    """``(package of the only unit, notes)`` after the rule."""
    fs = with_used_packages(read_flowsheet(path), HANDLERS)
    unit, = fs.units.values()
    return unit.package_id, fs.notes


def _package(path, package_id):
    fs = read_flowsheet(path)
    spec = thermo_spec(fs, fs.packages[package_id], list(Z))
    spec.pop("notes")
    return audit_module._Package(spec, list(Z), fs), {s.tag: s for s in fs.streams.values()}


def _duty(path, package_id):
    """Heat the cooler of ``path`` removes with one of the packages, kW, at the saved phase splits."""
    package, streams = _package(path, package_id)
    return 10.0 * (package.enthalpy(streams["IN"]) - package.enthalpy(streams["OUT"])) / 1000.0


def _two_phase(tmp_path, T):
    """``(vapour fraction, y, x)`` of the gas at ``T`` and 4 MPa with Peng-Robinson."""
    package, streams = _package(_cooler(tmp_path / "probe.dwxml", "OutletTemperature"), PR)
    package.set_state(replace(streams["IN"], temperature=T), package.composition(Z))
    model = fugacity_model(package.sb)
    found = flash(model, T, np.array([Z[j] for j in model.comps]))
    assert found.phase == "two"
    return found.vapor_fraction, *(dict(zip(model.comps, c.tolist())) for c in (found.y, found.x))


def test_outlet_stream_decides(tmp_path):
    package, (note,) = _choice(_valve(tmp_path / "a.dwxml"))
    assert package == PR
    assert "Valve 'V' names the property package 'Raoult (2)'" in note and "converted with 'PengRobinson'" in note
    # the outlet, not the inlet: it is the outlet stream that turns the enthalpy into a temperature
    assert _choice(_valve(tmp_path / "b.dwxml", named=PR, own=OTHER))[0] == OTHER
    assert _choice(_valve(tmp_path / "c.dwxml", named=PR, own=PR, inlet=OTHER)) == (PR, [])


def test_two_packages_with_the_same_data_are_one(tmp_path):
    assert _choice(_valve(tmp_path / "a.dwxml", other="PengRobinson")) == (OTHER, [])


def test_outlets_with_different_packages_leave_the_choice_to_the_unit(tmp_path):
    path = _write(tmp_path / "s.dwxml", [fixture.unit("SPL-1", "S", "Splitter", ["MAT-in"], ["MAT-A", "MAT-B"],
                                                      pkg=OTHER, OperationMode="SplitRatios")],
                  [("A", 320.0, 4.0e6, 4.0, 1.0, PH, PR), ("B", 320.0, 4.0e6, 6.0, 1.0, PH, OTHER)])
    assert _choice(path) == (OTHER, [])
    # an empty outlet has no say
    path = _write(tmp_path / "t.dwxml", [fixture.unit("SPL-1", "S", "Splitter", ["MAT-in"], ["MAT-A", "MAT-B"],
                                                      pkg=OTHER, OperationMode="SplitRatios")],
                  [("A", 320.0, 4.0e6, 10.0, 1.0, PH, PR), ("B", 320.0, 4.0e6, 0.0, 1.0, PH, OTHER)])
    assert _choice(path)[0] == PR


def _vessel(path, other):
    return _write(path, [fixture.unit("FLASH-1", "F", "Vessel", ["MAT-in"], ["MAT-VAP", "MAT-LIQ"], pkg=OTHER)],
                  [("VAP", 320.0, 4.0e6, 6.0, 1.0, PH, PR), ("LIQ", 320.0, 4.0e6, 4.0, 0.0, PH, PR)], other=other)


def test_vessel_keeps_the_package_that_splits_its_feed(tmp_path):
    path = _vessel(tmp_path / "v.dwxml", "Raoult")
    assert _choice(path) == (OTHER, [])
    fs = read_flowsheet(path)
    for kind in ("CapeOpenUO", "DistillationColumn", "ShortcutColumn", "Reactor_Gibbs", "Reactor_Equilibrium"):
        next(iter(fs.units.values())).kind = kind
        assert with_used_packages(fs, HANDLERS) is fs


def test_unsupported_package_matters_only_where_it_is_used(tmp_path):
    path = _valve(tmp_path / "a.dwxml", other="GraysonStreed")
    assert analyze(read_flowsheet(path))["convertible"]
    c = convert_file(path)
    assert "THERMO_PACKAGES" not in c.code and any("GraysonStreed (2)" in n for n in c.notes)
    # the other way round the unit keeps a package that can be converted
    assert _choice(_valve(tmp_path / "b.dwxml", named=PR, own=OTHER, other="GraysonStreed")) == (PR, [])
    path = _vessel(tmp_path / "v.dwxml", "GraysonStreed")
    assert analyze(read_flowsheet(path))["unsupported_packages"] == ["GraysonStreed"]
    with pytest.raises(ConversionError, match="GraysonStreed"):
        convert_file(path)


@pytest.mark.parametrize("by", [PR, OTHER])
@pytest.mark.parametrize("two_phase_feed", [False, True])
def test_duty_decides_if_both_reproduce_the_outlet(tmp_path, by, two_phase_feed):
    """The outlet temperature is given and the outlet a gas with either package."""
    kw = {}
    if two_phase_feed:              # heated from 220 K; its split is the saved one with both packages
        kw["feed"] = (220.0, 4.0e6, *_two_phase(tmp_path, 220.0))
    duty = _duty(_cooler(tmp_path / "x.dwxml", "OutletTemperature", **kw), by)
    package, notes = _choice(_cooler(tmp_path / "c.dwxml", "OutletTemperature", duty, **kw))
    assert package == by
    if by == OTHER:
        assert not notes
    else:
        assert "both reproduce the outlet" in notes[0] and notes[0].endswith("0.0% with the second)")


def test_phase_split_of_the_outlet_comes_before_the_duty(tmp_path):
    out = (200.0, *_two_phase(tmp_path, 200.0))         # vapour fraction 0.67, with Raoult's law 0.71
    duty = _duty(_cooler(tmp_path / "x.dwxml", "OutletTemperature", out=out), OTHER)
    package, (note,) = _choice(_cooler(tmp_path / "c.dwxml", "OutletTemperature", duty, out=out))
    assert package == PR and "misses the saved phase split" in note


@pytest.mark.parametrize("by", [PR, OTHER])
def test_temperature_found_by_the_unit(tmp_path, by):
    """DWSIM 5 saves the temperature that the named package gives for a duty. The enthalpies
    tell which package found it."""
    duty = _duty(_cooler(tmp_path / "x.dwxml", "HeatRemoved"), by)
    package, notes = _choice(_cooler(tmp_path / "c.dwxml", "HeatRemoved", duty))
    assert package == by
    if by == OTHER:
        assert not notes
    else:
        assert "310.0 K with the second, 310.0 K in the file" in notes[0]


@pytest.mark.solve
@need_ipopt
def test_valve_reproduces_the_stored_temperature(tmp_path):
    v = validate(convert_file(_valve(tmp_path / "v.dwxml")), keep_model=True)
    assert v.optimal
    assert pyo.value(v.model.fs.u_V.outlet.temperature[0]) == pytest.approx(T_VALVE, abs=0.01)

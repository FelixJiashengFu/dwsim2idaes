"""The property package of a unit that names another one than its streams."""
import logging
import os
import shutil

import pyomo.environ as pyo
import pytest

import fixture
from dwsim2idaes import audit as audit_module
from dwsim2idaes.api import convert_file, validate
from dwsim2idaes.codegen import HANDLERS, ConversionError, analyze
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


def _write(path, units, outs, other="Raoult", inlet=PR):
    streams = [fixture.stream("MAT-in", "IN", 320.0, 4.0e6, 10.0, Z, 1.0, pkg=inlet)]
    streams += [fixture.stream(f"MAT-{tag}", tag, T, P, F, Z, vf, spec=spec, pkg=pkg)
                for tag, T, P, F, vf, spec, pkg in outs]
    return fixture.write(path, streams, units, extra_packages=[{"id": OTHER, "kind": other, "tag": f"{other} (2)"}])


def _valve(path, named=OTHER, own=PR, **kw):
    """The valve names one package and its outlet stream another."""
    return _write(path, [fixture.unit("VALV-1", "V", "Valve", ["MAT-in"], ["MAT-OUT"], pkg=named,
                                      CalcMode="OutletPressure", OutletPressure=1.0e6)],
                  [("OUT", T_VALVE, 1.0e6, 10.0, 1.0, PH, own)], **kw)


def _cooler(path, mode, duty_kw=0.0, spec=PT):
    return _write(path, [fixture.unit("COOL-1", "C", "Cooler", ["MAT-in"], ["MAT-OUT"], pkg=OTHER, CalcMode=mode,
                                      Eficiencia=100, DeltaP=0, DeltaQ=duty_kw, OutletTemperature=310.0)],
                  [("OUT", 310.0, 4.0e6, 10.0, 1.0, spec, PR)])


def _choice(path):
    """``(package of the only unit, notes)`` after the rule."""
    fs = with_used_packages(read_flowsheet(path), HANDLERS)
    unit, = fs.units.values()
    return unit.package_id, fs.notes


def _duty(path, package_id):
    """Heat the cooler of ``path`` removes with one of the packages, kW."""
    fs = read_flowsheet(path)
    spec = thermo_spec(fs, fs.packages[package_id], list(Z))
    spec.pop("notes")
    package = audit_module._Package(spec, list(Z), fs)
    h = {s.tag: package.enthalpy(s) for s in fs.streams.values()}
    return 10.0 * (h["IN"] - h["OUT"]) / 1000.0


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
    assert _choice(_vessel(tmp_path / "v.dwxml", "Raoult")) == (OTHER, [])


def test_unsupported_package_matters_only_where_it_is_used(tmp_path):
    path = _valve(tmp_path / "a.dwxml", other="GraysonStreed")
    assert analyze(read_flowsheet(path))["convertible"]
    c = convert_file(path)
    assert "THERMO_PACKAGES" not in c.code and any("GraysonStreed (2)" in n for n in c.notes)
    path = _vessel(tmp_path / "v.dwxml", "GraysonStreed")
    assert analyze(read_flowsheet(path))["unsupported_packages"] == ["GraysonStreed"]
    with pytest.raises(ConversionError, match="GraysonStreed"):
        convert_file(path)


def test_specified_temperature_needs_no_balance(tmp_path):
    package, (note,) = _choice(_cooler(tmp_path / "c.dwxml", "OutletTemperature"))
    assert package == PR and "saved duty can be that of 'Raoult (2)'" in note


@pytest.mark.parametrize("by", [PR, OTHER])
def test_temperature_found_by_the_unit(tmp_path, by):
    """DWSIM 5 saves the temperature the named package gives for a duty; its enthalpies tell which one that was."""
    duty = _duty(_cooler(tmp_path / "x.dwxml", "HeatRemoved"), by)
    package, (note,) = _choice(_cooler(tmp_path / "c.dwxml", "HeatRemoved", duty))
    assert package == by
    assert "with its saved duty the outlet gets" in note and "310.0 K with" in note and "(saved: 310.0 K)" in note
    # later versions pass the enthalpy on, and the stream finds the temperature
    assert _choice(_cooler(tmp_path / "d.dwxml", "HeatRemoved", duty, spec=PH))[0] == PR


@pytest.mark.solve
@need_ipopt
def test_valve_reproduces_the_stored_temperature(tmp_path):
    v = validate(convert_file(_valve(tmp_path / "v.dwxml")), keep_model=True)
    assert v.optimal
    assert pyo.value(v.model.fs.u_V.outlet.temperature[0]) == pytest.approx(T_VALVE, abs=0.01)

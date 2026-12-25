"""Flash check of solved states, `audit`, and the diagnostics fixed in v0.4.0."""
import importlib.util
import json
import logging
import math
import os
import re
import shutil
from types import SimpleNamespace

import numpy as np
import pyomo.environ as pyo
import pytest

import fixture
from dwsim2idaes import audit as audit_module
from dwsim2idaes import runtime as rt
from dwsim2idaes.analysis import (
    _resolve_target, grid_sweep, optimize_flowsheet, parametric_sweep, sensitivity_analysis)
from dwsim2idaes.api import Validation, convert_file, load_module, validate
from dwsim2idaes.audit import audit_file, audit_flowsheet
from dwsim2idaes.cli import main
from dwsim2idaes.dashboard import render
from dwsim2idaes.equilibrium import (
    NotConverged, _split as _split_from_k, check_equilibrium, flash, format_equilibrium,
    fugacity_model, saturation, seed_from_flash, stored_k_values)
from dwsim2idaes.graph import to_dot, to_mermaid
from dwsim2idaes.ir import PhaseState, Stream
from dwsim2idaes.reader import read_flowsheet
from dwsim2idaes.thermo import thermo_spec

logging.getLogger("idaes").setLevel(logging.ERROR)
need_ipopt = pytest.mark.skipif(
    not (shutil.which("ipopt") or os.path.exists(os.path.expanduser("~/.idaes/bin/ipopt"))),
    reason="IPOPT not installed")

T2, P2, F2 = 230.0, 1.95e6, 10.0        # the two-phase stream of fixture.cooler_flash
MW = {n: float(c["Molar_Weight"]) for n, c in fixture.COMPOUNDS.items()}


# ---------------------------------------------------------------------------
# DWB-21: tags in diagrams
# ---------------------------------------------------------------------------
def test_diagram_labels_are_escaped(tmp_path):
    z = fixture.Z
    tags = ('"Heavy" Product', "in<img src=x onerror=alert(1)>", "V-1\\")
    path = fixture.write(tmp_path / "t.dwxml", [
        fixture.stream("MAT-a", tags[1], 300.0, 2e6, 1.0, z, 1.0),
        fixture.stream("MAT-b", tags[0], 300.0, 1e6, 1.0, z, 1.0),
    ], [fixture.unit("VALV-1", tags[2], "Valve", ["MAT-a"], ["MAT-b"], CalcMode="OutletPressure",
                     OutletPressure=1e6)])
    fs = read_flowsheet(path)
    mermaid, dot = to_mermaid(fs), to_dot(fs)
    quoted = re.compile(r'"(?:[^"\\]|\\.)*"')
    for line in dot.splitlines():
        assert '"' not in quoted.sub("", line), line        # every string ends where it should
    assert r'label="Product: \"Heavy\" Product"' in dot
    assert r'label="V-1\\\n(Valve)"' in dot                 # the line break survives the backslash
    for line in mermaid.splitlines():
        assert line.count('"') % 2 == 0, line
        assert '"' not in re.sub(r'"[^"]*"', "", line)
    assert "Product: #quot;Heavy#quot; Product" in mermaid
    assert "<img" not in mermaid and "&lt;img" in mermaid


# ---------------------------------------------------------------------------
# DWB-23, DWB-24: studies
# ---------------------------------------------------------------------------
def _small_model():
    """y = 2 x with x fixed; both indexed by time like the variables of a unit."""
    m = pyo.ConcreteModel()
    m.fs = pyo.Block()
    m.fs.unit = pyo.Block()
    m.fs.unit.x = pyo.Var([0.0], initialize=1.0)
    m.fs.unit.y = pyo.Var([0.0], initialize=2.0)
    m.fs.unit.con = pyo.Constraint(expr=m.fs.unit.y[0] == 2.0 * m.fs.unit.x[0])
    m.fs.unit.x.fix()
    return m


@pytest.mark.parametrize("path", ["unit.x[0.0]", "unit.x[0]"])
def test_variable_path_with_time_index(path):
    m = _small_model()
    assert _resolve_target(m, path) is m.fs.unit.x[0.0]


def test_unreadable_variable_path():
    with pytest.raises(ValueError, match="cannot read"):
        _resolve_target(_small_model(), "unit.x[0")


def test_dependent_variable_is_no_input(monkeypatch):
    m = _small_model()
    monkeypatch.setattr(rt, "solve", lambda *a, **k: pytest.fail("must not be solved"))
    y = m.fs.unit.y[0]
    with pytest.raises(ValueError, match="1 decision variable.*0 degree.*not a fixed specification: Y"):
        optimize_flowsheet(m, y, {"Y": ("unit.y[0.0]", None, None)})
    with pytest.raises(ValueError, match="2 decision variable"):
        optimize_flowsheet(m, y, {"X": ("unit.x[0]", 0, 1), "Y": ("unit.y[0]", 0, 1)})
    assert m.fs.unit.x[0].fixed and not y.fixed and not hasattr(m.fs, "dwsim2idaes_opt")
    with pytest.raises(ValueError, match="fixed scalar variable"):
        parametric_sweep(m, "unit.y[0]", [1.0], {"X": "unit.x[0]"})
    with pytest.raises(ValueError, match="fixed scalar variable"):
        sensitivity_analysis(m, {"Y": "unit.y[0]"}, {"X": "unit.x[0]"})


def test_failed_optimisation_reports_no_decisions(monkeypatch):
    m = _small_model()

    def solve(model, **kwargs):
        model.fs.unit.x[0].set_value(0.7)       # the last iterate of a failed run
        return SimpleNamespace(solver=SimpleNamespace(termination_condition="infeasible"))

    monkeypatch.setattr(rt, "solve", solve)
    monkeypatch.setattr(rt, "_ok", lambda r: False)
    r = optimize_flowsheet(m, m.fs.unit.y[0], {"X": ("unit.x[0]", 0.0, 1.0)})
    assert not r.optimal and math.isnan(r.optimal_objective)
    assert math.isnan(r.optimal_decisions["X"])


# ---------------------------------------------------------------------------
# DWB-13 / DWB-F2: independent flash
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def package(tmp_path_factory):
    """The converted Peng-Robinson package of the methane/propane fixture."""
    fs = read_flowsheet(fixture.cooler_flash(tmp_path_factory.mktemp("pr") / "cf.dwxmz"))
    spec = thermo_spec(fs, next(iter(fs.packages.values())), list(fs.compounds))
    spec.pop("notes")
    return audit_module._Package(spec, list(fs.compounds), fs)


def _split(package, T=T2, P=P2):
    """Flash of the fixture's feed composition: ``(vapour fraction, y, x)`` by compound."""
    package.sb.pressure.set_value(P)
    model = fugacity_model(package.sb)
    key = {k: n for n, k in package.key.items()}
    found = flash(model, T, np.array([fixture.Z[key[j]] for j in model.comps]))
    y, x = ({key[j]: float(v) for j, v in zip(model.comps, c)} for c in (found.y, found.x))
    return found.vapor_fraction, y, x


def test_flash_reproduces_the_solved_drum(package):
    vf, y, x = _split(package)
    # converged values of the full IDAES model, see fixture.cooler_flash
    assert vf == pytest.approx(0.544359, abs=2e-5)
    assert y["Methane"] == pytest.approx(0.934189, abs=2e-5)
    assert x["Methane"] == pytest.approx(0.200741, abs=2e-5)


def test_flash_on_the_bubble_point(package):
    """A hair above the bubble point the second phase is there or not, but never unknown."""
    package.sb.pressure.set_value(P2)
    model = fugacity_model(package.sb)
    z = np.array([fixture.Z[j] for j in model.comps])
    T, _ = saturation(model, 200.0, z, "bubble")
    for dt in (-1e-3, -1e-9, 0.0, 1e-9, 1e-7, 1e-5, 1e-3):
        found = flash(model, T + dt, z)
        # "fluid": the equation of state has a single root, which needs no name
        assert found.phase in ("Liq", "two") and found.vapor_fraction < 1e-4 or found.phase == "fluid"
    assert flash(model, T + 1.0, z).vapor_fraction > 1e-3


def test_flash_that_settles_slowly():
    """K-values that approach their limit by 5 % per step: no failure, but no guess either."""
    limit = np.log([2.0, 0.5])

    class Slow:
        comps, max_iter = ["a", "b"], 100
        ln_k, rate = limit + 1e-3, 0.95

        def ln_phi(self, T, phase, x):
            if phase == "Vap":
                return np.zeros(2)
            self.ln_k = limit + self.rate * (self.ln_k - limit)
            return self.ln_k

    z = np.array([0.5, 0.5])
    found = flash(Slow(), 300.0, z, limit + 1e-3)
    assert found.phase == "two" and found.vapor_fraction == pytest.approx(0.5, abs=1e-3)
    slower = Slow()
    slower.ln_k, slower.rate = limit + 1.0, 0.99            # still far away after 100 steps
    with pytest.raises(NotConverged):
        _split_from_k(slower, 300.0, z, limit + 1.0)


def test_flash_that_is_thrown_back_and_forth():
    """The K-values of a methanol/water stream (UNIQUAC, contradictory pair records) at its
    bubble point: one step empties the vapour, the next one brings it back, for ever."""
    z = np.array([0.9871272, 0.0128728])

    class Alternating:
        comps, max_iter = ["methanol", "water"], 300

        def ln_phi(self, T, phase, x):
            if phase == "Vap":
                return np.zeros(2)
            return np.array([0.00686852, -0.75162999]) - np.array([0.74, 1.34]) * (x[1] - z[1])

        def ln_k_guess(self, T, z):
            return self.ln_phi(T, "Liq", z)

    model = Alternating()
    found = flash(model, 385.73, z)
    assert found.phase == "two" and 0.0 < found.vapor_fraction < 1e-3
    assert np.log(found.y / found.x) == pytest.approx(model.ln_phi(385.73, "Liq", found.x), abs=1e-7)


def _put(sb, vf, y, x, t_eq):
    sb.flow_mol.set_value(F2)
    sb.temperature.set_value(T2)
    sb.pressure.set_value(P2)
    for n, z in fixture.Z.items():
        sb.mole_frac_comp[n].set_value(z)
        sb.mole_frac_phase_comp["Vap", n].set_value(y[n])
        sb.mole_frac_phase_comp["Liq", n].set_value(x[n])
    for phase, share in (("Vap", vf), ("Liq", 1.0 - vf)):
        sb.flow_mol_phase[phase].set_value(F2 * share)
        sb.phase_frac[phase].set_value(share)
    for v in sb._teq.values():
        v.set_value(t_eq)


def test_false_single_phase_is_found(package):
    sb, model = package.sb, package._m
    vf, y, x = _split(package)
    _put(sb, vf, y, x, T2)
    check = check_equilibrium(model)
    assert check["checked"] == 1 and not check["false_equilibrium"] and not check["unknown"]
    # "all vapour" with both phases alike and T_eq far away solves the cubic
    # complementarity equations, but the stream boils: DWB-13
    _put(sb, 1.0, fixture.Z, fixture.Z, 55.0)
    before = [v.value for v in sb.component_data_objects(pyo.Var)]
    check = check_equilibrium(model)
    assert [v.value for v in sb.component_data_objects(pyo.Var)] == before      # only looked at
    row, = check["false_equilibrium"]
    assert row["vapor_fraction"] == 1.0
    assert row["flash_vapor_fraction"] == pytest.approx(vf, abs=1e-6)
    assert "NOT AN EQUILIBRIUM" in "\n".join(format_equilibrium(check))


def test_seed_from_flash_replaces_a_false_state(package):
    sb = package.sb
    vf, y, _ = _split(package)
    _put(sb, 1.0, fixture.Z, fixture.Z, 55.0)
    assert seed_from_flash(sb)
    assert pyo.value(sb.phase_frac["Vap"]) == pytest.approx(vf, abs=1e-6)
    assert pyo.value(sb.mole_frac_phase_comp["Vap", "Methane"]) == pytest.approx(y["Methane"], abs=1e-6)
    assert not check_equilibrium(package._m)["false_equilibrium"]


def test_stored_k_values(package):
    vf, y, x = _split(package)
    ref = {"temperature": T2, "pressure": P2, "y": y, "xl": x}
    package.sb.pressure.set_value(5e5)
    assert abs(stored_k_values(package.sb, ref)["deviation"]) < 1e-6
    off = {"Methane": y["Methane"] - 0.05, "Propane": y["Propane"] + 0.05}
    gap = stored_k_values(package.sb, {**ref, "y": off})
    assert gap["compound"] == "Propane" and gap["deviation"] < -0.3
    assert package.sb.pressure.value == 5e5
    assert stored_k_values(package.sb, {**ref, "y": x}) is None         # no split was saved


@pytest.mark.solve
@need_ipopt
@pytest.mark.parametrize("times", [1, 2])
def test_solve_starts_again_from_a_flash(tmp_path, monkeypatch, times):
    """The solver "ends" in the false vapour of the cooler outlet once, or every time."""
    c = convert_file(fixture.cooler_flash(tmp_path / "cf.dwxmz"))
    mod = load_module(c.code)
    m = mod.build_model()
    mod.set_specifications(m)
    mod.initialize(m)
    outlet = m.fs.u_COOLER.control_volume.properties_out[0]
    real, calls = rt._solve_with_feed_fallback, []

    def solver(model, *args):
        calls.append(pyo.value(outlet.phase_frac["Vap"]))       # where this solve starts
        results = real(model, *args)
        if len(calls) <= times:
            for v in outlet._teq.values():
                v.set_value(55.0)
            for phase, share in (("Vap", 1.0), ("Liq", 0.0)):
                outlet.phase_frac[phase].set_value(share)
                for j in outlet.component_list:
                    outlet.mole_frac_phase_comp[phase, j].set_value(pyo.value(outlet.mole_frac_comp[j]))
        return results

    monkeypatch.setattr(rt, "_solve_with_feed_fallback", solver)
    results = rt.solve(m)
    assert rt._ok(results) and len(calls) == 2
    assert calls[1] == pytest.approx(0.5444, abs=1e-3)
    false = results.dwsim2idaes_equilibrium["false_equilibrium"]
    if times == 1:
        assert not false and pyo.value(outlet.phase_frac["Vap"]) == pytest.approx(0.544359, abs=1e-4)
    else:                                   # it stays wrong, and says so
        assert [r["block"] for r in false] == ["u_COOLER.control_volume.properties_out[0.0]"]


def test_false_equilibrium_is_reported_and_fails_the_case():
    v = Validation("optimal", True, 0, [], 0.1)
    assert v.assess()["passed"]
    v.equilibrium = {"checked": 3, "unknown": [], "root_condition_dropped": [], "false_equilibrium": [
        {"block": "u_T.properties_out[0.0]", "stream": "MAT-005", "flow_mol": 1.0, "temperature": 244.63,
         "pressure": 980871.0, "equilibrium_temperature": 55.8, "vapor_fraction": 1.0,
         "flash_vapor_fraction": 0.9153}]}
    result = v.assess()
    assert not result["passed"]
    assert result["checks"]["equilibrium"]["maximum"] == pytest.approx(0.0847)
    text = "\n".join(format_equilibrium(v.equilibrium))
    assert "2 of 3" in text and "MAT-005" in text and "0.9153" in text
    v.optimal = False
    assert not v.assess()["checks"]


# ---------------------------------------------------------------------------
# DWB-14: phase errors in the comparison
# ---------------------------------------------------------------------------
def _compare(monkeypatch, ref, ida):
    base = {"temperature": 300.0, "pressure": 1e5, "flow_mol": 1.0, "x": {"a": 1.0}, "ports": ["p"]}
    monkeypatch.setattr(rt, "stream_results", lambda m, s: {"S": {**base, "one_phase": True, **ida}})
    return rt.compare(None, {"S": {**base, **ref}})


@pytest.mark.parametrize("vf_ref, vf, one_phase, dvf", [
    (0.9571, 1.0, True, 0.0429),        # DWSIM found two phases: a real error
    (1.0, 0.6, False, -0.4),            # and so is a split only IDAES sees
    (1.0, 0.0, True, 0.0),              # one phase on both sides: only a label
])
def test_supercritical_flag_hides_labels_only(monkeypatch, vf_ref, vf, one_phase, dvf):
    row, = _compare(monkeypatch, {"vapor_fraction": vf_ref, "supercritical": True},
                    {"vapor_fraction": vf, "one_phase": one_phase})
    assert row["dvf"] == pytest.approx(dvf)


def test_phase_error_of_a_feed_is_visible(monkeypatch):
    rows = _compare(monkeypatch, {"vapor_fraction": 1.0, "is_feed": True},
                    {"vapor_fraction": 0.7809, "one_phase": False})
    s = rt.summarize(rows)
    assert not s["max_abs_dvf"] > 0.0       # the calculated streams, of which there are none
    assert s["max_abs_dvf_feeds"] == pytest.approx(0.2191)
    assert "warning: feed S has vapour fraction 0.7809" in rt.format_comparison(rows)
    v = Validation("optimal", True, 0, [], 0.1, streams=rows, summary=s)
    assert v.assess()["passed"] and not v.assess(vapor=0.05)["passed"]


@pytest.mark.solve
@need_ipopt
def test_reports_show_the_checks(tmp_path, capsys):
    path = fixture.cooler_flash(tmp_path / "cf.dwxmz")
    html = tmp_path / "r.html"
    assert main(["validate", path, "--json", "--html", str(html)]) == 0
    row = json.loads(capsys.readouterr().out)
    assert row["equilibrium_checked"] >= 2 and row["false_equilibrium"] == []
    assert "vapour-liquid states confirmed" in html.read_text(encoding="utf-8")
    # the same record with a contradicted state and a stored K-value off by a factor of two
    row["false_equilibrium"] = [{"block": "b", "temperature": 230.0, "vapor_fraction": 1.0,
                                 "flash_vapor_fraction": None}]
    row["reference_vle"] = [{"stream": "S2", "compound": "Propane", "stored": 0.1, "found": 0.2,
                             "deviation": math.log(2.0)}]
    page = render([row])
    assert "NOT AN EQUILIBRIUM" in page and "a single fluid phase" in page
    assert "K of Propane 0.1 in the file, 0.2 with the model" in page


@pytest.mark.solve
@need_ipopt
def test_validation_compares_the_stored_k_values(tmp_path, package):
    v = validate(convert_file(_file(tmp_path / "a.dwxml", package)))
    assert v.optimal and {r["stream"] for r in v.reference_vle} >= {"S2"}
    assert max(abs(r["deviation"]) for r in v.reference_vle) < 1e-3
    assert "does not reproduce" not in v.report()
    v = validate(convert_file(_file(tmp_path / "b.dwxml", package, dy=0.02)))
    assert "S2: K of Propane" in v.report()


# ---------------------------------------------------------------------------
# DWB-F1 / DWF-9: audit
# ---------------------------------------------------------------------------
def _file(path, package, dy=0.0, dh=0.0, duty=1.0, liquid=None, pkg="PengRobinson", feed_t=300.0,
          compounds=("Methane", "Propane"), unit_pkg=fixture.PACKAGE_ID, **kw):
    """fixture.cooler_flash with phase compositions, enthalpies and duty from the model.

    ``dy`` moves methane from the vapour of S2 to propane, ``dh`` (J/mol) is added to its
    enthalpy, ``duty`` scales the stored duty of the cooler, ``liquid`` the liquid flow.
    """
    vf, y, x = _split(package)

    def record(sid, tag, T, P, F, z, vf, yy=None, xx=None, dh=0.0):
        s = Stream(sid, tag, tag, temperature=T, pressure=P, flow_mol=F, vapor_fraction=vf, z=z,
                   vapor=PhaseState(vf, yy or z), liquid=PhaseState(1.0 - vf, xx or z))
        h = package.enthalpy(s) + dh
        mw = sum(MW[n] * v for n, v in z.items())
        return h * F, fixture.stream(sid, tag, T, P, F, z, vf, h=h / mw, y=yy, x=xx)

    q_in, feed = record("MAT-feed", "FEED", feed_t, 2.0e6, F2, fixture.Z, 1.0)
    q_out, s2 = record("MAT-s2", "S2", T2, P2, F2, fixture.Z, vf, y, x, dh)
    s2["y"] = {"Methane": y["Methane"] - dy, "Propane": y["Propane"] + dy}
    _, vap = record("MAT-vap", "VAP", T2, P2, F2 * vf, y, 1.0)
    _, liq = record("MAT-liq", "LIQ", T2, P2, F2 * (1.0 - vf) * (liquid or 1.0), x, 0.0)
    units = [
        fixture.unit("COOL-1", "COOLER", "Cooler", ["MAT-feed"], ["MAT-s2"], CalcMode="OutletTemperature",
                     OutletTemperature=T2, DeltaP=50000, Eficiencia=100, pkg=unit_pkg,
                     DeltaQ=(q_in - q_out + dh * F2) / 1000.0 * duty),
        fixture.unit("FLASH-1", "FLASH", "Vessel", ["MAT-s2"], ["MAT-vap", "MAT-liq"]),
    ]
    return fixture.write(path, [feed, s2, vap, liq], units, kij={("Methane", "Propane"): 0.0119},
                         package=pkg, compounds=compounds, **kw)


def _found(a):
    return {(f["origin"], f["where"], f["check"]) for f in a.findings}


def test_audit_of_a_consistent_file(tmp_path, package):
    a = audit_file(_file(tmp_path / "a.dwxml", package))
    assert not a.findings and a.exit_code == 0, a.report(verbose=True)
    s2 = next(s for s in a.streams if s["stream"] == "S2")
    assert set(s2["checks"]) == {"k_value", "phase", "enthalpy"}
    assert abs(s2["checks"]["k_value"]["deviation"]) < 1e-6
    assert abs(s2["checks"]["enthalpy"]["deviation"]) < 0.1
    checks = {(u["unit"], u["check"], u["origin"]) for u in a.units}
    assert {("COOLER", "energy balance", "file"), ("COOLER", "energy balance", "model"),
            ("COOLER", "outlet temperature", "file"), ("FLASH", "mass balance", "file")} <= checks
    assert "reproduces the stored results" in a.report()


def test_fast_evaluation_is_exact(package):
    s = Stream("s", "s", "s", temperature=T2, pressure=P2, flow_mol=1.0, vapor_fraction=1.0, z=fixture.Z)
    for vf in (0.0, 1.0):
        s.vapor_fraction = vf
        h = package.enthalpy(s)
        assert h == pytest.approx(pyo.value(package.sb.enth_mol_phase["Vap" if vf else "Liq"]), rel=1e-13)


def test_audit_finds_property_deviations(tmp_path, package):
    a = audit_file(_file(tmp_path / "k.dwxml", package, dy=0.03))
    assert a.exit_code == 1 and ("model", "S2", "k_value") in _found(a)
    assert "K of Propane" in a.report()
    # an enthalpy that is wrong in the file, with a duty that belongs to the right one
    a = audit_file(_file(tmp_path / "h.dwxml", package, dh=400.0))
    assert a.exit_code == 1 and ("model", "S2", "enthalpy") in _found(a)
    assert a.findings[0]["deviation"] == pytest.approx(-400.0, abs=0.5)
    # with a limit of the caller only the contradictions with the units around it are left
    a = audit_file(tmp_path / "h.dwxml", {"enthalpy": 500.0})
    assert a.exit_code == 3
    assert _found(a) == {("file", "COOLER", "energy balance"), ("file", "FLASH", "energy balance")}


def test_audit_separates_contradictions_in_the_file(tmp_path, package):
    a = audit_file(_file(tmp_path / "q.dwxml", package, duty=0.9, liquid=1.02))
    assert a.exit_code == 3
    assert _found(a) == {("file", "COOLER", "energy balance"), ("file", "FLASH", "mass balance"),
                         ("file", "FLASH", "energy balance")}
    assert "The file contradicts itself" in a.report()


def test_audit_without_a_convertible_package(tmp_path, package):
    a = audit_file(_file(tmp_path / "u.dwxml", package, pkg="LKP"))
    assert a.exit_code == 2 and not a.streams
    assert a.units and "not supported" in a.skipped[0]["reason"]      # the file itself is still checked


def test_audit_of_a_file_the_converter_refuses(tmp_path, package):
    """A compound outside the converter's reach matters only to the packages that see it."""
    path = _file(tmp_path / "p.dwxml", package, compounds=("Methane", "Propane", "Hydrogen"),
                 extra_packages=[{"id": "PP-other", "kind": "PengRobinson"}])
    fs = read_flowsheet(path)
    fs.compounds["Hydrogen"].is_petroleum_fraction = True
    fs.streams["MAT-x"] = Stream("MAT-x", "X", "X", temperature=300.0, pressure=1e5, flow_mol=1.0,
                                 vapor_fraction=1.0, z={"Hydrogen": 1.0}, package_id="PP-other")
    a = audit_flowsheet(fs)
    assert a.exit_code == 0 and {s["stream"] for s in a.streams} == {"FEED", "S2", "VAP", "LIQ"}
    assert any("petroleum fraction" in s["reason"] for s in a.skipped)


def test_audit_leaves_out_mixed_packages(tmp_path, package):
    path = _file(tmp_path / "m.dwxml", package, unit_pkg="PP-other", duty=0.5,
                 extra_packages=[{"id": "PP-other", "kind": "SRK"}])
    a = audit_file(path)
    assert not a.findings
    assert any("COOLER" in s["what"] and "different property packages" in s["reason"] for s in a.skipped)


def test_audit_of_a_reactor(tmp_path):
    """The heat of reaction closes the energy balance, per mole of base reactant."""
    fs = read_flowsheet(fixture.conversion_reactor_flowsheet(tmp_path / "r.dwxml", nu=2.0))
    rx = next(iter(fs.units.values()))
    ins, outs = ([fs.streams[i] for i in p.values()] for p in (rx.inlets, rx.outlets))
    assert audit_module._reaction_heat(fs, rx, ins, outs) == pytest.approx(5.4 * 124300.0, rel=1e-9)
    outs[0].z["Hydrogen"] += 0.05                   # no longer what the reaction makes
    assert audit_module._reaction_heat(fs, rx, ins, outs) is None


@pytest.mark.parametrize("params", [{"SplitRatios": [0.16, 0.84]}, {"Ratios": "0.16,0.84,0"}])
def test_audit_reads_both_forms_of_split_ratios(tmp_path, params):
    z = fixture.Z
    streams = [fixture.stream(f"MAT-{i}", t, 300.0, 2e6, f, z, 1.0)
               for i, (t, f) in enumerate((("IN", 10.0), ("A", 1.6), ("B", 8.4)))]
    path = fixture.write(tmp_path / "s.dwxml", streams, [
        fixture.unit("SPLT-1", "SPLIT", "Splitter", ["MAT-0"], ["MAT-1", "MAT-2"],
                     OperationMode="SplitRatios", **params)])
    rows = [u for u in audit_file(path).units if u["check"].startswith("split ratio")]
    assert [u["found"] for u in rows] == pytest.approx([0.16, 0.84]) and all(u["ok"] for u in rows)


def test_audit_survives_a_stream_without_composition(tmp_path, package):
    fs = read_flowsheet(_file(tmp_path / "z.dwxml", package))
    vap = next(s for s in fs.streams.values() if s.tag == "VAP")
    vap.z = dict.fromkeys(vap.z, 0.0)
    a = audit_flowsheet(fs)
    assert not a.findings and any("VAP" in s["what"] for s in a.skipped)


def test_audit_reports_a_flash_that_fails(tmp_path, package, monkeypatch):
    from dwsim2idaes import equilibrium

    def fail(*args, **kwargs):
        raise equilibrium.NotConverged("no")

    monkeypatch.setattr(equilibrium, "compare_split", fail)
    a = audit_file(_file(tmp_path / "n.dwxml", package))
    assert not a.findings
    assert any(s["what"] == "phase split of stream S2" for s in a.skipped)


def test_audit_of_a_file_without_enthalpies(tmp_path):
    a = audit_file(fixture.cooler_flash(tmp_path / "cf.dwxmz"))         # h = 0 everywhere
    assert a.exit_code == 0 and all("enthalpy" not in s["checks"] for s in a.streams)
    assert not any(u["check"] == "energy balance" for u in a.units)
    assert any("enthalpy of zero" in s["reason"] for s in a.skipped)


def test_audit_command(tmp_path, package, capsys):
    path = _file(tmp_path / "a.dwxml", package, duty=0.9)
    assert main(["audit", path]) == 3
    assert "K-values" in capsys.readouterr().out
    assert main(["audit", path, "--limit", "balance=0.2", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["exit_code"] == 0 and data["limits"]["balance"] == 0.2 and len(data["streams"]) == 4
    (tmp_path / "bad.dwxml").write_text("<x/>")
    assert main(["audit", str(tmp_path / "bad.dwxml")]) == 2
    with pytest.raises(SystemExit):
        main(["audit", path, "--limit", "typo=1"])


def test_audit_lists_what_the_file_lacks(tmp_path):
    """Pairs without parameters are ideal in the model; that must not be silent."""
    path = fixture.ethanol_water_flash(tmp_path / "e.dwxml", package="NRTL")
    fs = read_flowsheet(path)
    next(iter(fs.packages.values())).nrtl.clear()
    text = audit_flowsheet(fs).report()
    assert "1 of 1 pairs have no NRTL parameters and are treated as ideal: Ethanol/Water" in text
    assert "liquid density from the Rackett equation: Ethanol, Water" in text


def test_audit_takes_the_stored_mass_flow(tmp_path, package):
    """Stored enthalpies are per kg. DWSIM's mass flow is not always molar flow times molar
    mass: CoolProp's incompressible fluids have another one, and mole fractions of a custom
    unit need not add up to 1."""
    fs = read_flowsheet(_file(tmp_path / "a.dwxml", package))
    for s in fs.streams.values():
        s.flow_mass *= 0.5
    cooler = next(u for u in fs.units.values() if u.tag == "COOLER")
    cooler.params["DeltaQ"] = 0.5 * float(cooler.params["DeltaQ"])
    a = audit_flowsheet(fs)
    assert a.exit_code == 0 and not a.findings, a.report()
    for s in fs.streams.values():
        s.flow_mass = float("nan")              # not stored: molar flow times molar mass
    assert _found(audit_flowsheet(fs)) == {("file", "COOLER", "energy balance")}


def test_audit_accepts_the_enthalpy_of_an_accepted_mass_gap(tmp_path, package):
    """0.07 % too much liquid passes the mass balance. Its enthalpy, 9 J per mole of feed
    from an arbitrary zero, is the same gap and no second contradiction."""
    a = audit_file(_file(tmp_path / "g.dwxml", package, liquid=1.0011))
    rows = {u["check"]: u for u in a.units if u["unit"] == "FLASH" and u["origin"] == "file"}
    assert 5e-4 < abs(rows["mass balance"]["found"]) < 1e-3
    assert abs(rows["energy balance"]["deviation"]) > audit_module.ENERGY_FLOOR * F2
    assert not a.findings and a.exit_code == 0


def _pure_propane(path, T, vf):
    """A valve that lets propane down to 4.73 bar, where the converted model boils it at 273.10 K."""
    z = {"Propane": 1.0}
    return fixture.write(path, [
        fixture.stream("MAT-in", "IN", 290.0, 1.5e6, 1.0, z, 0.0),
        fixture.stream("MAT-out", "OUT", T, 4.73e5, 1.0, z, vf),
    ], [fixture.unit("VALV-1", "V", "Valve", ["MAT-in"], ["MAT-out"], CalcMode="OutletPressure",
                     OutletPressure=4.73e5)], compounds=("Propane",))


@pytest.mark.parametrize("vf", [0.56, 1.0])
def test_audit_of_a_boiling_pure_fluid(tmp_path, vf):
    """0.35 K below the boiling point of the model, 1 % in vapour pressure: T and P do not say
    how much of it is vapour, so a flash that finds none contradicts nothing."""
    a = audit_file(_pure_propane(tmp_path / "p.dwxml", 272.753, vf))
    out = next(s for s in a.streams if s["stream"] == "OUT")
    assert a.exit_code == 0 and not a.findings and "phase" not in out["checks"]
    assert any(s["what"] == "phase split of stream OUT" and "pure fluid" in s["reason"] for s in a.skipped)
    if vf < 1.0:
        assert out["checks"]["k_value"]["deviation"] == pytest.approx(-0.0094, abs=2e-4)
    # 5 K are another vapour pressure (16 %), whatever the phase
    a = audit_file(_pure_propane(tmp_path / "q.dwxml", 268.0, vf))
    assert a.exit_code == 1 and ("model", "OUT", "phase") in _found(a)
    assert vf == 1.0 or ("model", "OUT", "k_value") in _found(a)


def test_split_of_a_nearly_pure_fluid_is_not_confirmed(package):
    """Any vapour fraction fits within the 0.1 K of the check, so none is confirmed."""
    sb = package.sb
    z = {"Methane": 1e-7, "Propane": 1.0 - 1e-7}
    _put(sb, 0.3, z, z, 300.0)
    sb.pressure.set_value(4.73e5)
    model = fugacity_model(sb)
    T, _ = saturation(model, 273.0, np.array([z[j] for j in model.comps]), "bubble")
    for off, checked in ((0.0, 0), (5.0, 1)):
        for v in (sb.temperature, *sb._teq.values()):
            v.set_value(T + off)
        for n, v in z.items():
            sb.mole_frac_comp[n].set_value(v)
        for phase, share in (("Vap", 1.0), ("Liq", 0.0)):
            sb.phase_frac[phase].set_value(share)
        check = check_equilibrium(package._m)
        assert check["checked"] == checked and not check["false_equilibrium"]
        assert len(check["unknown"]) == 1 - checked
    _put(sb, *_split(package), T2)


def test_log_messages_stay_out_of_the_json(capfd, monkeypatch):
    """IDAES sends its log to stdout. One Pyomo error there made `validate --json` unreadable."""
    from dwsim2idaes.cli import _quiet
    monkeypatch.setattr(logging.getLogger(), "handlers", [])    # Pyomo is silent if pytest has one there
    _quiet()
    for name in ("pyomo.core", "idaes.init"):
        logging.getLogger(name).error("no value for a variable")
    out, err = capfd.readouterr()
    assert out == "" and err.count("no value for a variable") == 2


def test_survey_counts_contradicted_states():
    path = os.path.join(os.path.dirname(__file__), "..", "validation", "run_samples.py")
    spec = importlib.util.spec_from_file_location("run_samples", path)
    survey = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(survey)
    row = {"mode": "strict", "units": 1, "cut": 0, "model": "PR", "status": "optimal", "optimal": True, "summary": {}}
    old = [dict(row, file="a.dwxmz"), dict(row, file="b.dwxmz")]        # written before the check existed
    new = [dict(old[0], states_checked=3, states_unknown=0, states_false=["u_T.properties_out[0.0]"]),
           dict(old[1], states_checked=2, states_unknown=1, states_false=[])]
    assert "contradicted" not in survey.report(old)
    assert "independent flash: 1 of 5 (in a.dwxmz); no answer for 1 more" in survey.report(new)
    assert "| ... contradicted by the flash check | 0 | 1 |" in survey.compare(old, new)


@pytest.mark.solve
@need_ipopt
def test_studies_reject_a_false_equilibrium(tmp_path, monkeypatch):
    """At 70 bar the solver leaves the feed "all vapour" at some temperatures, and the duty is
    7.5 % off. Such a point was an optimal row of a sweep, with a line in the log at most."""
    m = validate(convert_file(fixture.cooler_flash(tmp_path / "cf.dwxmz")), keep_model=True).model
    real = rt.solve

    def solve(model, **kwargs):
        results = real(model, **kwargs)
        if pyo.value(model.fs.u_COOLER.outlet.temperature[0]) > 230.5:
            results.dwsim2idaes_equilibrium["false_equilibrium"] = [{"block": "u_COOLER.x"}]
        return results

    monkeypatch.setattr(rt, "solve", solve)
    path, duty = "u_COOLER.outlet.temperature", {"Q": "u_COOLER.heat_duty"}
    good, bad = grid_sweep(m, {"T": (path, [230.0, 231.0])}, duty).rows
    assert good["optimal"] and good["status"] == "optimal" and good["outputs"]["Q"] < 0.0
    assert not bad["optimal"] and bad["status"] == "no phase equilibrium in u_COOLER.x"
    assert math.isnan(bad["outputs"]["Q"])
    # the next point starts from the converged state, and the model is left at a solved point
    starts = []
    monkeypatch.setattr(rt, "solve", lambda model, **kw: (
        starts.append(pyo.value(model.fs.u_COOLER.heat_duty[0])), solve(model, **kw))[1])
    base = pyo.value(m.fs.u_COOLER.heat_duty[0])
    rows = parametric_sweep(m, path, [231.0, 230.0, 232.0], duty, restore=False).rows
    assert [r["optimal"] for r in rows] == [False, True, False]
    assert starts[0] == base and starts[1] != pytest.approx(base, rel=1e-4)
    assert pyo.value(m.fs.u_COOLER.outlet.temperature[0]) == 230.0
    assert pyo.value(m.fs.u_COOLER.heat_duty[0]) == pytest.approx(rows[1]["outputs"]["Q"])
    monkeypatch.setattr(rt, "solve", solve)
    # one side of the difference is left, as after a failed solve
    assert math.isfinite(sensitivity_analysis(m, {"T": path}, duty, rel_step=0.004).jacobian["Q"]["T"])
    r = optimize_flowsheet(m, m.fs.u_COOLER.heat_duty[0], {"T": (path, 231.0, 240.0)}, sense="maximize")
    assert not r.optimal and "no phase equilibrium" in r.status and math.isnan(r.optimal_decisions["T"])

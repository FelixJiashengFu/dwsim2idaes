import csv
import json
import math
import zipfile
from copy import deepcopy
from types import SimpleNamespace

import pyomo.environ as pyo
import pytest
from idaes.core.solvers import get_solver

import fixture
from dwsim2idaes import DwsimReadError, Validation, convert, grid_sweep, load_module, read_flowsheet
from dwsim2idaes import runtime as rt
from dwsim2idaes.cli import main
from dwsim2idaes.batch import _worker
from dwsim2idaes.dashboard import render

need_ipopt = pytest.mark.skipif(
    not get_solver().available(exception_flag=False), reason="ipopt unavailable"
)


def test_same_eos_distinct_interactions(tmp_path):
    fs = read_flowsheet(fixture.cooler_flash(tmp_path / "cf.dwxmz"))
    pkg = next(iter(fs.packages.values()))
    pkg.tag = "PR"
    second = deepcopy(pkg)
    second.id = "other"
    fs.packages[second.id] = second
    fs.unit_by_tag("FLASH").package_id = second.id
    assert list(convert(fs).thermo_packages) == ["default"]
    second.kij["Methane|Propane"] = 0.03
    c = convert(fs)
    assert list(c.thermo_packages) == ["pr", "pr_2"]
    assert c.thermo_packages["pr"]["kij"]["Methane|Propane"] == 0.0119
    assert c.thermo_packages["pr_2"]["kij"]["Methane|Propane"] == 0.03
    assert "Flash(property_package=m.fs.props_pr_2," in c.code
    assert "Heater(property_package=m.fs.props_pr," in c.code
    assert "4 material streams" in c.summary()


def test_generated_notes_are_data(tmp_path):
    fs = read_flowsheet(fixture.cooler_flash(tmp_path / "cf.dwxmz"))
    fs.source_file = 'case """ with \\ and quotes'
    fs.stream_by_tag("FEED").spec_type = 'line one\n"""\nline two'
    fs.stream_by_tag("FEED").vapor_fraction = math.nan
    mod = load_module(convert(fs).code)
    assert 'line one\n"""\nline two' in mod.__doc__
    assert math.isnan(mod.STREAMS["FEED"]["vapor_fraction"])


@pytest.mark.parametrize("data", [b"<bad>", b"PKbroken"])
def test_corrupt_input_isolated(tmp_path, data, capsys):
    path = tmp_path / "broken.dwxml"
    path.write_bytes(data)
    with pytest.raises(DwsimReadError):
        read_flowsheet(path)
    fixture.cooler_flash(tmp_path / "other.dwxmz")
    assert main(["survey", str(tmp_path)]) == 0
    assert "1 of 2" in capsys.readouterr().out


def test_dwxml_member(tmp_path):
    p = tmp_path / "sample.dwxmz"
    with zipfile.ZipFile(p, "w") as z:
        z.write(fixture.cooler_flash(tmp_path / "case.dwxml"), "Flowsheet.DWXML")
    assert len(read_flowsheet(p).units) == 2


def test_limits_skip_feeds_but_detect_spurious_flow():
    v = Validation("optimal", True, 0, [], 0.1)
    v.streams = [
        dict(stream="feed", is_feed=True, negligible_flow=False, dT=99, dF_rel=1),
        dict(stream="dry", is_feed=False, negligible_flow=True, dT=80, dF_rel=-0.04),
        dict(stream="out", is_feed=False, negligible_flow=False, dT=-1, dF_rel=0, dx_max=math.nan),
    ]
    assert v.assess(temperature=1)["passed"]
    a = v.assess(temperature=0.5, flow=0.02, composition=0.01, duty=5)
    assert not a["passed"]
    assert a["checks"]["temperature"]["failed"] == ["out"]
    assert a["checks"]["flow"]["worst"] == "dry"
    assert a["checks"]["composition"]["missing"] == ["out"]
    assert not a["checks"]["duty"]["passed"]
    v.duties = [dict(unit="HX", dwsim_W=0, idaes_W=-2)]
    assert v.assess(duty=2)["passed"]
    v.optimal = False
    assert not v.assess()["passed"] and not v.assess(temperature=2)["checks"]
    assert "calculated streams compared" not in v.report()


@pytest.mark.parametrize(
    "kwargs", [{"typo": 3}, {"flow": -1}, {"pressure": math.nan}, {"duty": math.inf}]
)
def test_reject_bad_limit(kwargs):
    with pytest.raises(ValueError):
        Validation("optimal", True, 0, [], 0.1).assess(**kwargs)


def test_batch_timeout_and_escaping():
    row = _worker("<img>.dwxml", [], 0.001)
    assert not row["optimal"] and "timeout" in row["status"]
    report = render([row])
    assert "&lt;img&gt;" in report and "<img>" not in report


def test_batch_usage_errors(tmp_path):
    assert main(["batch", str(tmp_path)]) == 2
    fixture.cooler_flash(tmp_path / "cf.dwxmz")
    assert main(["batch", str(tmp_path), "--jobs", "0"]) == 2
    assert main(["batch", str(tmp_path), "--timeout", "nan"]) == 2
    assert main(["batch", str(tmp_path), str(tmp_path / "missing.dwxml")]) == 2


def test_grid_rolls_back_failed_points_and_smoothing(monkeypatch, tmp_path):
    m = pyo.ConcreteModel()
    m.fs = pyo.Block()
    m.fs.x = pyo.Var(bounds=(0, 10), initialize=1)
    m.fs.x.fix()
    m.fs.y = pyo.Var(initialize=5)
    m.fs.eps_t = pyo.Param(mutable=True, initialize=0.1)
    starts = []

    def solve(model):
        starts.append((model.fs.y.value, model.fs.eps_t.value))
        model.fs.y.set_value(2 * model.fs.x.value)
        model.fs.eps_t.set_value(model.fs.x.value)
        if model.fs.x.value == 3:
            raise RuntimeError("bad point")
        return SimpleNamespace(solver=SimpleNamespace(termination_condition="optimal"))

    monkeypatch.setattr(rt, "solve", solve)
    monkeypatch.setattr(rt, "_ok", lambda r: True)
    grid = grid_sweep(m, {"X": ("x", [2, 3, 4])}, {"Y": m.fs.y})
    assert grid.n_optimal == 2 and starts == [(5, 0.1), (4, 2), (4, 2)]
    assert math.isnan(grid.rows[1]["outputs"]["Y"])
    assert m.fs.x.fixed and m.fs.x.value == 1 and m.fs.y.value == 5 and m.fs.eps_t.value == 0.1
    grid.rows[1]["status"] = "</script><img>"
    assert "</script><img>" not in grid.to_html()
    grid.to_csv(tmp_path / "points.csv")
    assert list(csv.DictReader((tmp_path / "points.csv").read_text().splitlines()))[1]["Y"] == ""
    for axes in (
        {"X": ("x", [])},
        {"X": ("x", [11])},
        {"X": ("y", [1])},
        {"X": ("x", [1]), "Z": (m.fs.x, [2])},
    ):
        with pytest.raises(ValueError):
            grid_sweep(m, axes, {"Y": "y"})


@pytest.mark.solve
@need_ipopt
def test_live_batch_mixed_cases(tmp_path, capsys):
    fixture.cooler_flash(tmp_path / "a.dwxmz")
    (tmp_path / "broken.dwxml").write_text("<bad>")
    report, summary = tmp_path / "cases.html", tmp_path / "cases.csv"
    assert (
        main(
            [
                "batch",
                str(tmp_path),
                "--limit",
                "temperature=1",
                "--json",
                "--html",
                str(report),
                "--csv",
                str(summary),
            ]
        )
        == 1
    )
    cases = json.loads(capsys.readouterr().out)
    assert cases[0]["assessment"]["passed"] and not cases[1]["optimal"]
    assert "Stream Comparison" in report.read_text() and "cannot read" in report.read_text()
    rows = list(csv.DictReader(summary.read_text(encoding="utf-8-sig").splitlines()))
    assert [r["result"] for r in rows] == ["pass", "error"]


@pytest.mark.solve
@need_ipopt
def test_live_sweep_cli(tmp_path, capsys):
    config = tmp_path / "grid.json"
    config.write_text(
        json.dumps(
            {
                "axes": {
                    "P": {"path": "u_COOLER.inlet.pressure", "values": [1.9e6, 2e6]},
                    "T": {"path": "u_COOLER.outlet.temperature", "values": [225, 235]},
                },
                "outputs": {"L": "u_FLASH.liq_outlet.flow_mol"},
            }
        )
    )
    path = fixture.cooler_flash(tmp_path / "cf.dwxmz")
    html = tmp_path / "grid.html"
    assert main(["sweep", path, str(config), "--json", "--html", str(html)]) == 0
    assert "Operating map" in html.read_text()
    points = json.loads(capsys.readouterr().out)
    assert len(points) == 4 and all(r["optimal"] for r in points)
    assert points[0]["outputs"]["L"] > points[1]["outputs"]["L"]
    assert points[-1]["inputs"] == {"P": 2e6, "T": 235}


@pytest.mark.solve
@need_ipopt
def test_converged_outside_limits(tmp_path, capsys):
    path = fixture.gas_network(tmp_path / "gas.dwxmz", heat_loss_kw=5.0)
    assert main(["validate", path, "--json", "--limit", "temperature=1"]) == 1
    row = json.loads(capsys.readouterr().out)
    assert row["optimal"] and not row["assessment"]["passed"]
    assert row["assessment"]["checks"]["temperature"]["worst"] == "H"


@pytest.mark.solve
@need_ipopt
def test_same_type_packages_are_separate_live_blocks(tmp_path):
    fs = read_flowsheet(fixture.cooler_flash(tmp_path / "cf.dwxmz"))
    primary = next(iter(fs.packages.values()))
    primary.tag = "PR"
    second = deepcopy(primary)
    second.id = "second"
    second.kij["Methane|Propane"] = 0.03
    fs.packages[second.id] = second
    fs.unit_by_tag("FLASH").package_id = second.id
    mod = load_module(convert(fs).code)
    m = mod.build_model()
    assert m.fs.u_FLASH.config.property_package is m.fs.props_pr_2
    assert m.fs.u_COOLER.config.property_package is m.fs.props_pr
    assert pyo.value(m.fs.props_pr_2.PR_kappa["Methane", "Propane"]) == 0.03
    assert pyo.value(m.fs.props_pr.PR_kappa["Methane", "Propane"]) == 0.0119

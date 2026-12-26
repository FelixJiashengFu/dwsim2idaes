"""No solver required. The parser fixtures below are synthetic, not CFD validation."""

from __future__ import annotations

import csv
import json
import math
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from dwsim2idaes import convert, convert_file, read_flowsheet
from dwsim2idaes.cli import main
from dwsim2idaes.openfoam import (
    CFDError,
    PipeFlow,
    Results,
    export_study,
    fit_curve,
    read_results,
    study_from_flowsheet,
)
from dwsim2idaes.openfoam.case import AXIAL, case_files, iterations, point_name
from dwsim2idaes.openfoam.model import friction_factor, geometry

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
WATER = EXAMPLES / "water_pipe.dwxml"
FLASH = EXAMPLES / "ethanol_water_nrtl.dwxmz"


def test_pipe_dimensions_and_transport():
    fs = read_flowsheet(WATER)
    pipe = fs.unit_by_tag("P-101")
    assert geometry(pipe) == pytest.approx((0.0254, 10))
    section = pipe.params["PipeSections"][0]
    assert "Results" not in section
    pipe.params["PipeSections"] += [dict(section, count=2, length_m=2)]
    s = study_from_flowsheet(fs, pipe=pipe.key)
    assert s.length_m == 14
    assert s.dwsim_drop_pa == 1358
    assert s.viscosity_pa_s == 0.00089
    (p,) = s.points
    assert p.nu == pytest.approx(0.00089 / 997)
    assert p.velocity == pytest.approx(0.25 / (997 * math.pi * 0.0127**2))
    assert p.reynolds == pytest.approx(14080.77, rel=1e-5)
    assert p.reference_pa == pytest.approx(1358.052 * 1.4, rel=1e-5)


@pytest.mark.parametrize(
    "changes,reason",
    [
        ({"kind": "Elbow"}, "straight"),
        ({"count": 0.5}, "integer"),
        ({"count": 0}, "positive"),
        ({"rise_m": 3.5}, "horizontal"),
        ({"diameter_m": 0.04}, "same inside"),
        ({"length_m": float("nan")}, "positive"),
    ],
)
def test_never_flatten_nonuniform_geometry(changes, reason):
    fs = read_flowsheet(WATER)
    sections = fs.unit_by_tag("P-101").params["PipeSections"]
    sections.append(dict(sections[0], **changes))
    with pytest.raises(CFDError, match=reason):
        study_from_flowsheet(fs, pipe="P-101")


def test_stream_and_explicit_overrides():
    fs = read_flowsheet(FLASH)
    opts = {"stream": "FEED", "diameter": 0.02, "length": 10}
    with pytest.raises(CFDError, match="density"):
        study_from_flowsheet(fs, **opts)
    with pytest.raises(CFDError, match="viscosity"):
        study_from_flowsheet(fs, density=920, **opts)
    fs.stream_by_tag("FEED").density = 923
    study = study_from_flowsheet(fs, viscosity=0.0015, **opts)
    assert study.density_source == "overall"
    assert study.viscosity_source == "override"
    assert study.points[0].density_kg_m3 == 923
    with pytest.raises(CFDError, match="single liquid"):
        study_from_flowsheet(fs, stream="HEATED", diameter=0.1, length=10, density=900, viscosity=0.002)
    with pytest.raises(CFDError, match="single liquid"):
        study_from_flowsheet(fs, stream="DISTILLATE", diameter=0.1, length=10, density=900, viscosity=0.002)
    fs.streams["other"] = replace(fs.stream_by_tag("FEED"), id="other", key="s_FEED_2")
    with pytest.raises(CFDError, match="ambiguous"):
        study_from_flowsheet(fs, **opts)


@pytest.mark.parametrize(
    "field,value",
    [
        ("calculated", False),
        ("vapor_fraction", 0.1),
        ("liquid2_fraction", 0.001),
        ("solid_fraction", 0.3),
        ("liquid3_fraction", 0.01),
        ("aqueous_fraction", 0.2),
        ("flow_mass", 0.0),
        ("flow_mass", math.inf),
        ("temperature", -1.0),
        ("pressure", math.nan),
    ],
)
def test_block_unusable_inlet_or_outlet(field, value):
    for tag in ("FEED", "PRODUCT"):
        fs = read_flowsheet(WATER)
        setattr(fs.stream_by_tag(tag), field, value)
        with pytest.raises(CFDError):
            study_from_flowsheet(fs, pipe="P-101")


@pytest.mark.parametrize(
    "bad",
    [
        {"factors": []},
        {"factors": [2, 2, 1]},
        {"factors": [0, 1]},
        {"factors": [math.nan]},
        {"factors": [0.2, 1]},
        {"cells": 16},
        {"cells": 257},
        {"density": -3},
        {"viscosity": math.inf},
        {"diameter": 0.1},
        {"stream": "FEED"},
    ],
)
def test_invalid_configuration(bad):
    with pytest.raises(CFDError):
        study_from_flowsheet(read_flowsheet(WATER), pipe="P-101", **bad)


def test_independent_reference_regimes():
    p = PipeFlow(0.01, 2, 998, 0.001, 0.005)
    q = p.mass_flow_kg_s / p.density_kg_m3
    assert p.reference_pa == pytest.approx(128 * p.viscosity_pa_s * p.length_m * q / (math.pi * 0.01**4))
    assert friction_factor(1.0e5) == pytest.approx(0.01798977, rel=1e-6)
    with pytest.raises(CFDError, match="transition"):
        friction_factor(2300)
    with pytest.raises(CFDError, match="transition"):
        friction_factor(3999)
    with pytest.raises(CFDError, match="pressure"):
        study_from_flowsheet(read_flowsheet(WATER), stream="FEED", diameter=0.001, length=100)


def test_no_silent_smooth_wall_override():
    fs = read_flowsheet(WATER)
    fs.unit_by_tag("P-101").params["PipeSections"][0]["material"] = "Steel"
    with pytest.raises(CFDError, match="smooth-wall"):
        study_from_flowsheet(fs, pipe="P-101")
    assert study_from_flowsheet(fs, pipe="P-101", smooth_wall=True).smooth_wall_override


def test_solver_inputs_and_directory_protection(tmp_path):
    fs = read_flowsheet(WATER)
    study = study_from_flowsheet(fs, pipe="P-101")
    root = export_study(study, tmp_path / "pipe")
    point = root / "point-001"
    assert "kOmegaSST" in (point / "constant/turbulenceProperties").read_text()
    assert (point / "0/omega").is_file() and (point / "0/nut").is_file()
    assert "type cyclic" in (point / "0/U").read_text()
    assert "meanVelocityForce" in (point / "constant/fvOptions").read_text()
    assert "0.00089" not in (point / "constant/transportProperties").read_text()
    assert str(study.points[0].nu) in (point / "constant/transportProperties").read_text()
    assert b"\r" not in (root / "Allrun").read_bytes()
    assert all("#codeStream" not in v for v in case_files(study.points[0], study.cells).values())
    with pytest.raises(CFDError, match="already exists"):
        export_study(study, root)
    with pytest.raises(CFDError, match="log.checkMesh"):
        read_results(root)


def test_optional_runner_stops_at_first_failure(tmp_path, monkeypatch):
    calls = []

    def simulated_failure(argv, **kwargs):
        calls.append(argv)
        if argv == ["checkMesh"]:
            raise subprocess.TimeoutExpired(argv, kwargs["timeout"])

    monkeypatch.setattr(subprocess, "run", simulated_failure)
    with pytest.raises(CFDError, match="checkMesh failed"):
        export_study(study_from_flowsheet(read_flowsheet(WATER), pipe="P-101"), tmp_path / "new", run=True)
    assert calls == [["blockMesh"], ["checkMesh"]]


def synthetic_case(root, study):
    """A discrete parabola sampled on uniform annuli. Exercise reader and gates."""
    export_study(study, root)
    for i, point in enumerate(study.points):
        assert point.laminar
        case = root / point_name(i)
        end = iterations(point, study.cells)
        g = point.reference_pa / (point.density_kg_m3 * point.length_m)
        (case / "log.checkMesh").write_text("Mesh OK.\nEnd\n")
        (case / "log.simpleFoam").write_text(
            f"Build : test OPENFOAM=2512\nTime = {end}\n" + f"pressure gradient = {g}\n" * 20 + "End\n"
        )
        n = study.cells
        velocities = [point.velocity * (2 - (j**2 + (j + 1) ** 2) / n**2) for j in range(n)]
        for step in (end, 3 * end // 4):
            target = case / str(step)
            (target / "uniform").mkdir(parents=True)
            (target / "uniform/driveProperties").write_text(f"gradient  {g};\n")
            vectors = "".join(f"({u} 0 0)\n" * AXIAL for u in velocities)
            (target / "U").write_text(f"internalField nonuniform List<vector>\n{n * AXIAL}\n(\n{vectors})\n;")
    return root


@pytest.fixture
def solved(tmp_path):
    study = study_from_flowsheet(
        read_flowsheet(WATER), pipe="P-101", viscosity=0.02, cells=32, factors=(1.4, 1.0, 0.6)
    )
    return synthetic_case(tmp_path / "case", study)


def test_cli_roundtrip_and_static_outputs(solved, tmp_path, capsys):
    html, csvfile = tmp_path / "report.html", tmp_path / "summary.csv"
    assert main(["cfd", "report", str(solved), "--html", str(html), "--csv", str(csvfile), "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["passed"]
    rows = data["points"]
    assert [r["factor"] for r in rows] == [0.6, 1.0, 1.4]
    assert rows[0]["drop_pa"] == pytest.approx(0.6 * rows[1]["reference_pa"])
    assert rows[0]["bulk_flow_error"] < 1e-10
    assert len(rows[0]["profile"]) == 32
    assert rows[0]["outlet_pa"] == pytest.approx(350000 - rows[0]["drop_pa"])
    with csvfile.open() as f:
        assert len(list(csv.DictReader(f))) == 3
    page = html.read_text(encoding="utf8")
    assert "直管压降" in page and "/*RECORD*/" not in page and "<script src=" not in page
    assert main(["convert", str(WATER), "--openfoam", str(solved), "-o", str(tmp_path / "model.py")]) == 0
    code = (tmp_path / "model.py").read_text(encoding="utf8")
    assert "u.cfd_loss" in code and "u.deltaP.fix(" not in code
    assert "u.heat_duty.fix(0.0)" in code
    assert "u.deltaP.fix(-1358.0)" in convert_file(WATER).code


def test_labels_never_become_markup_or_commands(tmp_path):
    label = "</script><script>alert(1)</script>"
    study = study_from_flowsheet(read_flowsheet(WATER), pipe="P-101", viscosity=0.02, cells=32)
    root = synthetic_case(tmp_path / "case", replace(study, pipe_tag=label, stream_tag=label))
    assert label not in read_results(root).to_html()
    assert label not in (root / "Allrun").read_text()


def test_portable_archive_rechecks_fields_and_excludes_scripts(solved, tmp_path, capsys):
    import zipfile

    arc = tmp_path / "portable.zip"
    (solved / "unrelated-file").write_text("private note")
    assert main(["cfd", "report", str(solved), "--archive", str(arc), "--json"]) == 0
    raw = json.loads(capsys.readouterr().out)
    assert json.loads(json.dumps(read_results(arc).to_dict())) == raw
    assert (
        convert_file(WATER, openfoam_cases=arc).code == convert_file(WATER, openfoam_cases=str(solved)).code
    )
    with zipfile.ZipFile(arc) as z:
        assert "Allrun" not in z.namelist() and "unrelated-file" not in z.namelist()
    assert main(["cfd", "report", str(solved), "--archive", str(arc)]) == 2


def test_failed_checks_are_visible_but_not_applied(solved, capsys):
    case = solved / "point-002"
    point = read_results(solved).study.points[1]
    step = iterations(point, 32)
    old = case / str(3 * step // 4) / "uniform/driveProperties"
    old.write_text("gradient 1;\n")
    assert main(["cfd", "report", str(solved), "--json"]) == 1
    rows = json.loads(capsys.readouterr().out)["points"]
    assert "unsteady" in rows[1]["failures"][0]
    with pytest.raises(CFDError, match="failed"):
        convert_file(WATER, openfoam_cases=[solved])


@pytest.mark.parametrize(
    "file,content",
    [
        ("log.checkMesh", "Failed 1 mesh checks."),
        ("log.simpleFoam", "Time = 2\nEnd"),
        ("0/U", "changed data"),
        ("system/fvSolution", "changed solver"),
        ("2000/uniform/driveProperties", "gradient nan;"),
        ("2000/U", "invalid velocity"),
    ],
)
def test_reject_incomplete_or_changed_case(solved, file, content, capsys):
    (solved / "point-001" / file).write_text(content)
    assert main(["cfd", "report", str(solved)]) == 2
    assert "CFD:" in capsys.readouterr().err


def test_pressure_curve_and_range():
    s = study_from_flowsheet(read_flowsheet(WATER), pipe="P-101", factors=(0.7, 1.0, 1.3))
    rows = [{"regime": "kOmegaSST", "drop_pa": 50 * f**1.75, "failures": []} for f in s.factors]
    result = Results(s, rows)
    curve = fit_curve(result)
    assert curve.exponent == pytest.approx(1.75)
    assert curve.max_error < 1e-10
    assert (curve.lower, curve.upper) == (0.7, 1.3)
    with pytest.raises(CFDError, match="span"):
        fit_curve(Results(s, [dict(rows[0], regime="laminar"), *rows[1:]]))
    with pytest.raises(CFDError, match="increase"):
        fit_curve(Results(s, [*rows[:-1], dict(rows[-1], drop_pa=40)]))
    with pytest.raises(CFDError, match="power law"):
        fit_curve(Results(s, [*rows[:-1], dict(rows[-1], drop_pa=120)]))
    with pytest.raises(CFDError, match="below and above"):
        fit_curve(Results(replace(s, factors=(1.0,)), rows[1:2]))


def test_require_exact_pipe_source(solved):
    fs = read_flowsheet(WATER)
    r = read_results(solved)
    with pytest.raises(CFDError, match="duplicate"):
        convert(fs, openfoam_results=[r, r])
    fs.stream_by_tag("FEED").temperature += 1
    with pytest.raises(CFDError, match="no longer match"):
        convert(fs, openfoam_results=[r])
    with pytest.raises(CFDError, match="--stream"):
        convert(read_flowsheet(WATER), feed_pipes=[r])


def test_stream_insertion_preserves_input_and_existing_comparison(tmp_path):
    fs = read_flowsheet(FLASH)
    s = study_from_flowsheet(
        fs,
        stream="FEED",
        density=920,
        viscosity=0.02,
        diameter=0.025,
        length=2,
        cells=32,
        factors=(0.8, 1.0, 1.2),
    )
    r = read_results(synthetic_case(tmp_path / "study", s))
    before = convert(fs)
    c = convert(fs, feed_pipes=[r])
    assert before.code == convert(fs).code
    assert c.flowsheet is not fs
    assert len(c.units) == len(before.units) + 1
    (outlet,) = [v for v in c.streams.values() if v.get("design_only")]
    assert outlet["ports"] == ["u_pipe_s_FEED.outlet", "u_PREHEAT.inlet"]
    assert c.streams["FEED"]["ports"] == ["u_pipe_s_FEED.inlet"]
    with pytest.raises(CFDError, match="cannot replace"):
        convert(fs, openfoam_results=[r])
    with pytest.raises(CFDError, match="duplicate"):
        convert(fs, feed_pipes=[r, r])


def test_cli_preview_never_claims_cfd_solved(tmp_path, capsys):
    assert main(["cfd", "list", str(FLASH), "--json"]) == 0
    states = json.loads(capsys.readouterr().out)
    assert not any(r["ready"] for r in states)
    root = tmp_path / "a study"
    assert main(["cfd", "export", str(WATER), "--pipe", "P-101", "-o", str(root), "--json"]) == 0
    preview = json.loads(capsys.readouterr().out)
    assert not preview["solved"] and len(preview["points"]) == 3
    assert "reference_pa" in preview["points"][0] and "drop_pa" not in preview["points"][0]
    assert (
        main(
            [
                "cfd",
                "export",
                str(FLASH),
                "--stream",
                "HEATED",
                "--diameter",
                ".1",
                "--length",
                "2",
                "-o",
                str(tmp_path / "bad"),
            ]
        )
        == 2
    )
    assert not (tmp_path / "bad").exists()


@pytest.mark.solve
def test_ipopt_feedback_sweep_and_design_only_stream(solved, tmp_path):
    import pyomo.environ as pyo
    from pyomo.util.check_units import assert_units_consistent

    from dwsim2idaes import parametric_sweep, validate

    if not pyo.SolverFactory("ipopt").available(exception_flag=False):
        pytest.skip("ipopt is not available")
    v = validate(convert_file(WATER, openfoam_cases=[solved]), keep_model=True)
    assert v.optimal and not v.init_failed and v.degrees_of_freedom == 0
    u = v.model.fs.u_P_101
    assert_units_consistent(u.cfd_flow)
    assert_units_consistent(u.cfd_loss)
    assert_units_consistent(u.cfd_hydraulic_power)
    assert not u.deltaP[0].fixed
    drop = read_results(solved).rows[1]["drop_pa"]
    assert u.deltaP[0].value == pytest.approx(-drop)
    assert v.hydraulics[0]["hydraulic_power_w"] == pytest.approx(drop * 0.25 / 997)
    assert u.cfd_ratio.bounds == (0.6, 1.4)
    initial = u.inlet.flow_mol[0].value
    grid = parametric_sweep(
        v.model, u.inlet.flow_mol[0], [1.2 * initial, 1.6 * initial, initial], {"dp": "u_P_101.deltaP"}
    )
    assert [r["optimal"] for r in grid.rows] == [True, False, True]
    assert grid.rows[0]["outputs"]["dp"] == pytest.approx(-1.2 * drop)
    s = study_from_flowsheet(
        read_flowsheet(FLASH),
        stream="FEED",
        density=920,
        viscosity=0.02,
        diameter=0.025,
        length=2,
        cells=32,
        factors=(0.8, 1.0, 1.2),
    )
    root = synthetic_case(tmp_path / "insertion", s)
    design = validate(convert_file(FLASH, feed_pipes=[root]))
    assert design.optimal and design.degrees_of_freedom == 0
    assert len(design.hydraulics) == 1
    assert {r["stream"] for r in design.streams} == {"FEED", "HEATED", "DISTILLATE", "BOTTOMS"}
    assert design.hydraulics[0]["outlet_pa"] == pytest.approx(101325 - s.points[1].reference_pa)

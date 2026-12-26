"""Replay the actual OpenCFD v2512 pressure gradients and fields without a solver."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pytest

from dwsim2idaes import convert_file, validate
from dwsim2idaes.cli import main
from dwsim2idaes.openfoam import CFDError, fit_curve, read_results

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
ARCHIVE = EXAMPLES / "water_pipe_openfoam.zip"
WATER = EXAMPLES / "water_pipe.dwxml"


def test_actual_solver_fields_and_live_checks(capsys):
    result = read_results(ARCHIVE)
    assert result.passed and result.study.factors == (0.6, 0.8, 1.0, 1.2, 1.4)
    assert {row["solver_version"] for row in result.rows} == {"2512"}
    assert [row["drop_pa"] for row in result.rows] == pytest.approx(
        [557.806913, 907.246317, 1327.789933, 1816.159484, 2369.850634], abs=0.00001
    )
    assert max(r["shear_error"] for r in result.rows) < 0.002
    assert max(r["bulk_flow_error"] for r in result.rows) < 1e-9
    curve = fit_curve(result)
    assert curve.exponent == pytest.approx(1.7061381)
    assert curve.max_error < 0.006
    assert main(["cfd", "report", str(ARCHIVE), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["curve"]["exponent"] == curve.exponent
    with zipfile.ZipFile(ARCHIVE) as z:
        assert len([key for key in z.namelist() if key.endswith("driveProperties")]) == 10
        assert all("Allrun" not in key for key in z.namelist())


def test_rejected_archive(tmp_path):
    file = tmp_path / "bad.zip"
    file.write_bytes(b"not a zip file")
    with pytest.raises(CFDError):
        read_results(file)
    with zipfile.ZipFile(file, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("study.json", b"0" * (2**21 + 1))
    with pytest.raises(CFDError, match="oversized"):
        read_results(file)


def test_extra_solver_runs_check_the_pressure_constraint():
    curve = fit_curve(read_results(ARCHIVE))
    direct = read_results(EXAMPLES / "water_pipe_recheck.zip")
    assert direct.passed
    nominal, lower, optimum = direct.rows
    assert nominal["drop_pa"] == pytest.approx(curve.drop_pa)
    assert curve.drop_pa * optimum["factor"] ** curve.exponent == pytest.approx(1700)
    assert curve.drop_pa * lower["factor"] ** curve.exponent == pytest.approx(1683)
    assert lower["drop_pa"] < 1700 < optimum["drop_pa"]
    assert optimum["drop_pa"] == pytest.approx(1702.6482)
    assert lower["drop_pa"] == pytest.approx(1685.4782)


@pytest.mark.solve
def test_measured_curve_feeds_optimization_and_sweep(tmp_path, capsys):
    import pyomo.environ as pyo

    from dwsim2idaes import optimize_flowsheet

    if not pyo.SolverFactory("ipopt").available(exception_flag=False):
        pytest.skip("ipopt is not available")
    conversion = convert_file(WATER, openfoam_cases=[ARCHIVE])
    validation = validate(conversion, keep_model=True)
    assert validation.optimal and validation.degrees_of_freedom == 0
    assert not validation.init_failed
    pipe = validation.model.fs.u_P_101
    assert pipe.cfd_hydraulic_power() == pytest.approx(0.3329463223)
    initial = pipe.inlet.flow_mol[0].value
    result = optimize_flowsheet(
        validation.model,
        objective=pipe.inlet.flow_mol[0],
        decision_vars={"feed": (pipe.inlet.flow_mol[0], 0.6 * initial, 1.4 * initial)},
        constraints={"budget": pipe.cfd_pressure_loss <= 1700 * pyo.units.Pa},
        sense="maximize",
    )
    assert result.optimal
    assert result.optimal_objective == pytest.approx(16.0398766, rel=1e-5)
    assert pipe.cfd_pressure_loss() == pytest.approx(1700, rel=1e-6)
    capsys.readouterr()
    path = tmp_path / "study.json"
    path.write_text(
        json.dumps(
            {
                "axes": {
                    "inlet": {
                        "path": "u_P_101.inlet.flow_mol",
                        "values": [0.8 * initial, initial, 1.2 * initial],
                    }
                },
                "outputs": {"pressure_loss": "u_P_101.cfd_pressure_loss"},
            }
        )
    )
    assert main(["sweep", str(WATER), str(path), "--openfoam", str(ARCHIVE), "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert [r["outputs"]["pressure_loss"] for r in rows] == pytest.approx([907.3765, 1327.7899, 1812.2726])

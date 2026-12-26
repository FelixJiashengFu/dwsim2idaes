"""Read solver output as data, without executing an imported case or its scripts."""

from __future__ import annotations

import csv
import json
import math
import re
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path

from .case import AXIAL, FORMAT, case_files, grading, iterations, point_name
from .model import CFDError, PipeFlow, Study, positive


@dataclass
class Results:
    study: Study
    rows: list[dict]

    @property
    def passed(self):
        return all(not row["failures"] for row in self.rows)

    def to_dict(self):
        from .coupling import fit_curve

        data = {"study": asdict(self.study), "passed": self.passed, "points": self.rows, "curve": None}
        if self.study.pipe_id is not None or len(self.rows) > 1:
            try:
                data["curve"] = asdict(fit_curve(self))
            except CFDError as exc:
                data["curve_error"] = str(exc)
        return data

    def to_csv(self, path):
        keys = [k for k in self.rows[0] if k not in ("profile", "failures")]
        with Path(path).open("w", newline="", encoding="utf-8") as out:
            writer = csv.DictWriter(out, keys + ["failures"], extrasaction="ignore")
            writer.writeheader()
            for row in self.rows:
                writer.writerow({**row, "failures": " | ".join(row["failures"])})

    def to_html(self):
        from .report import render

        return render(self)


def _gradient(path: Path):
    # meanVelocityForce writes the pressure gradient divided by density.
    # https://api.openfoam.com/2512/meanVelocityForce_8C_source.html
    text = (path / "uniform/driveProperties").read_text(encoding="ascii")
    matches = re.findall(r"^\s*gradient\s+(\S+?)\s*;", text, re.MULTILINE)
    if len(matches) != 1:
        raise CFDError(f"expected one gradient at {path}")
    return positive(float(matches[0]), "driving pressure gradient [m/s²]")


def _velocity(path: Path, cells: int):
    text = (path / "U").read_text(encoding="ascii")
    match = re.search(r"internalField\s+nonuniform\s+List<vector>\s+(\d+)\s*\((.*?)\)\s*;", text, re.DOTALL)
    if not match or int(match[1]) != AXIAL * cells:
        raise CFDError(f"expected {AXIAL * cells} serial velocity vectors at {path}")
    vectors = [tuple(map(float, v.split())) for v in re.findall(r"\(([^()]*)\)", match[2])]
    if len(vectors) != AXIAL * cells or any(len(v) != 3 or not all(map(math.isfinite, v)) for v in vectors):
        raise CFDError(f"invalid velocity field at {path}")
    return vectors


def _profile(point: PipeFlow, cells: int, vectors):
    # blockMesh numbers cells axial-fastest. Each radial shell's wedge volume
    # is proportional to r_outer² - r_inner², including the collapsed axis cell.
    q = grading(point, cells) ** (1 / (cells - 1))
    widths = [q**i for i in range(cells)]
    total = sum(widths)
    r, mean, profile = 0.0, 0.0, []
    for i, width in enumerate(widths):
        b = r + width / total
        u = sum(v[0] for v in vectors[AXIAL * i : AXIAL * (i + 1)]) / AXIAL
        profile.append(((r + b) / 2, u))
        mean += (b * b - r * r) * u
        r = b
    return profile, mean


def _solver_log(case):
    with (case / "log.simpleFoam").open("rb") as log:
        header = log.read(4096).decode("utf-8", errors="replace")
        log.seek(max(log.seek(0, 2) - 65536, 0))
        tail = log.read().decode("utf-8", errors="replace")
    return header, tail


def _read_point(case, point: PipeFlow, cells: int, factor: float, pressure: float):
    for name, expected in case_files(point, cells).items():
        if (case / name).read_text(encoding="ascii") != expected:
            raise CFDError(f"input {case / name} differs from the study, re-export and re-run")
    if "Mesh OK." not in (case / "log.checkMesh").read_text(encoding="utf-8", errors="replace"):
        raise CFDError(f"mesh did not pass checkMesh at {case}")
    end = iterations(point, cells)
    header, tail = _solver_log(case)
    build = re.search(r"OPENFOAM=(\d+)", header)
    if not re.search(rf"^Time = {end}\s*$", tail, re.MULTILINE) or not tail.rstrip().endswith("End"):
        raise CFDError(f"incomplete simpleFoam run at {case}, expected iteration {end}")
    now, before = case / str(end), case / str(3 * end // 4)
    g = _gradient(now)
    gradients = [float(x) for x in re.findall(r"pressure gradient = (\S+)", tail)]
    if (
        len(gradients) < 10
        or not all(map(math.isfinite, gradients))
        or not math.isclose(gradients[-1], g, rel_tol=1e-7)
    ):
        raise CFDError(f"gradient log and final field disagree at {case}")
    drift = max(abs(x / g - 1) for x in [_gradient(before), *gradients[-40:]])
    field = _velocity(now, cells)
    old = _velocity(before, cells)
    profile, mean = _profile(point, cells, field)
    velocity = point.velocity
    change = max(abs(v[0] - w[0]) for v, w in zip(field, old)) / velocity
    cross_flow = max(math.hypot(v[1], v[2]) for v in field) / velocity
    axial_change = max(abs(v[0] - profile[i // AXIAL][1]) for i, v in enumerate(field)) / velocity
    flow_error = abs(mean / velocity - 1)
    dp = positive(g * point.density_kg_m3 * point.length_m, "CFD drop [Pa]")
    friction = 2 * g * point.diameter_m / velocity**2
    tau = g * point.density_kg_m3 * point.diameter_m / 4
    wall_distance = (1 - profile[-1][0]) * point.diameter_m / 2
    y_plus = wall_distance * math.sqrt(tau / point.density_kg_m3) / point.nu
    # Low-Re SST has zero eddy viscosity at the wall. Compare the wall-normal
    # finite difference against the stress inferred from the momentum source.
    shear_error = abs(point.viscosity_pa_s * profile[-1][1] / wall_distance / tau - 1)
    error = abs(dp / point.reference_pa - 1)
    profile_error = max(abs(u / velocity - 2 * (1 - r * r)) for r, u in profile) if point.laminar else None
    failures = []
    if max(drift, change) > 0.001:
        failures.append("unsteady pressure gradient or velocity profile")
    if flow_error > 0.0005 or cross_flow > 0.0001 or min(u for _, u in profile) <= 0:
        failures.append("bulk flow or flow direction mismatch")
    if axial_change > 0.001 or shear_error > 0.05:
        failures.append("axial variation or wall shear mismatch")
    if dp >= pressure:
        failures.append("non-positive predicted outlet pressure")
    if error > (0.01 if point.laminar else 0.15):
        failures.append("outside the straight-pipe pressure loss check")
    if point.laminar and profile_error > 0.02:
        failures.append("non-parabolic laminar profile")
    if not point.laminar and y_plus > 1.5:
        failures.append("first cell too far from wall for low-Re SST")
    return dict(
        factor=factor,
        **point.summary(),
        drop_pa=dp,
        outlet_pa=pressure - dp,
        hydraulic_power_w=dp * point.mass_flow_kg_s / point.density_kg_m3,
        darcy_f=friction,
        wall_shear_pa=tau,
        shear_error=shear_error,
        y_plus=y_plus,
        axial_variation=axial_change,
        reference_error=error,
        bulk_flow_error=flow_error,
        transverse_ratio=cross_flow,
        gradient_drift=drift,
        velocity_drift=change,
        parabola_error=profile_error,
        solver_version=build[1] if build else "unknown",
        iterations=end,
        profile=profile,
        failures=failures,
    )


def _read_study(root):
    data = json.loads((root / "study.json").read_text(encoding="utf-8"))
    if data["format"] != FORMAT:
        raise CFDError(f"expected study format {FORMAT}")
    info = data["study"]
    info["factors"] = tuple(info["factors"])
    study = Study(**info)
    rows = [
        _read_point(root / point_name(i), point, study.cells, study.factors[i], study.pressure_pa)
        for i, point in enumerate(study.points)
    ]
    return Results(study, rows)


def read_results(directory: str | Path) -> Results:
    """Recompute checks from field data in a case directory or compact archive."""
    root = Path(directory)
    try:
        if not root.is_file():
            return _read_study(root)
        with zipfile.ZipFile(root) as z:
            # Never extract files or invoke any program in an archive.
            members = z.infolist()
            if (
                len(members) > 1000
                or len(set(z.namelist())) != len(members)
                or any(m.file_size > 2**21 for m in members)
                or sum(m.file_size for m in members) > 2**26
            ):
                raise CFDError("oversized study archive or duplicate entries")
            return _read_study(zipfile.Path(z))
    except CFDError:
        raise
    except (
        OSError,
        KeyError,
        TypeError,
        ValueError,
        ArithmeticError,
        RuntimeError,
        zipfile.BadZipFile,
    ) as exc:
        raise CFDError(f"cannot read OpenFOAM study {root}: {exc}") from exc


def archive_results(directory: str | Path, target: str | Path):
    """Pack only the inputs, two saved U/gradient fields and relevant solver-log excerpts.

    This is a portable record for rechecking a calculation, not a restart directory.
    Discard unrelated files, absolute paths, machine names and executable scripts.
    """
    root = Path(directory)
    if not root.is_dir():
        raise CFDError("archive a solved directory, not another archive")
    result = read_results(root)
    study = result.study
    with zipfile.ZipFile(target, "x") as z:

        def write(name, content):
            z.writestr(zipfile.ZipInfo(name), content, compress_type=zipfile.ZIP_DEFLATED)

        write("study.json", (root / "study.json").read_bytes())
        for i, point in enumerate(study.points):
            case = root / point_name(i)
            end = iterations(point, study.cells)
            names = list(case_files(point, study.cells))
            for step in (3 * end // 4, end):
                names += [f"{step}/uniform/driveProperties", f"{step}/U"]
            for name in names:
                write(f"{case.name}/{name}", (case / name).read_bytes())
            header, tail = _solver_log(case)
            build = [line for line in header.splitlines() if line.startswith("Build ")]
            excerpt = [
                line
                for line in tail.splitlines()
                if line.startswith("Time = ") or "pressure gradient = " in line or line == "End"
            ]
            write(f"{case.name}/log.simpleFoam", "\n".join(build + excerpt) + "\n")
            mesh = (case / "log.checkMesh").read_text(encoding="utf-8", errors="replace")
            geometry = (
                mesh[mesh.rfind("Checking geometry...") :]
                if "Checking geometry..." in mesh
                else (
                    "\n".join(line for line in mesh.splitlines() if line.strip() in ("Mesh OK.", "End"))
                    + "\n"
                )
            )
            write(f"{case.name}/log.checkMesh", geometry)

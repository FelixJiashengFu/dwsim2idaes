"""Generate deterministic OpenCFD simpleFoam periodic pipe cases. No solver dependency."""

from __future__ import annotations

import json
import math
import os
import subprocess
from dataclasses import asdict
from pathlib import Path

from .model import CFDError, PipeFlow, Study

FORMAT = "dwsim2idaes.pipe.v1"
AXIAL = 2
HALF_ANGLE = math.radians(1)


def grading(point: PipeFlow, cells: int) -> float:
    """End/start radial cell size ratio. Target first centre y+ ≤ 1 for SST."""
    if point.laminar:
        return 1.0
    u_tau = math.sqrt(point.reference_pa * point.diameter_m / (4 * point.length_m * point.density_kg_m3))
    target = 2 * 0.8 * point.nu / u_tau
    # A geometric series, starting at the wall. Limit cell-to-cell growth.
    low, high = 1.0, 1.15
    for _ in range(32):
        q = (low + high) / 2
        if target * (q**cells - 1) / (q - 1) < point.diameter_m / 2:
            low = q
        else:
            high = q
    if low > 1.14999:
        raise CFDError("mesh cannot resolve this Reynolds number, increase --cells")
    return high ** (1 - cells)


def iterations(point, cells):
    return max(2000 if point.laminar else 3000, 1000 * math.ceil((cells / 48) ** 2))


def _file(name, body, kind="dictionary"):
    return f"""FoamFile
{{
    version 2.0;
    format ascii;
    class {kind};
    object {name};
}}
{body.strip()}
"""


def _mesh(point, cells):
    # A single wedge layer about z=0. Paired axial faces are translations.
    # https://doc.openfoam.com/2306/tools/processing/boundary-conditions/rtm/constraint/wedge/
    x = point.diameter_m / 2
    y, z = x * math.cos(HALF_ANGLE), x * math.sin(HALF_ANGLE)
    return _file(
        "blockMeshDict",
        f"""
scale 1;
vertices
(
    (0 0 0)
    ({x} 0 0)
    ({x} {y} -{z})
    (0 {y} -{z})
    ({x} {y} {z})
    (0 {y} {z})
);
blocks
(
    hex (0 1 2 3 0 1 4 5) ({AXIAL} {cells} 1) simpleGrading (1 {grading(point, cells)} 1)
);
edges ();
boundary
(
    upstream   {{ type cyclic; neighbourPatch downstream; faces ((0 0 5 3)); }}
    downstream {{ type cyclic; neighbourPatch upstream; faces ((1 2 4 1)); }}
    axis       {{ type empty; faces ((0 1 1 0)); }}
    wall       {{ type wall; faces ((3 5 4 2)); }}
    front      {{ type wedge; faces ((0 3 2 1)); }}
    back       {{ type wedge; faces ((0 1 4 5)); }}
);
mergePatchPairs ();
""",
    )


def _field(name, dimensions, value, wall):
    return _file(
        name,
        f"""
dimensions [{dimensions} 0 0 0 0];
internalField uniform {value};
boundaryField
{{
    upstream   {{ type cyclic; }}
    downstream {{ type cyclic; }}
    axis       {{ type empty; }}
    wall       {{ type {wall}; }}
    front      {{ type wedge; }}
    back       {{ type wedge; }}
}}
""",
        "volVectorField" if name == "U" else "volScalarField",
    )


def case_files(point: PipeFlow, cells: int) -> dict[str, str]:
    """One fully developed flow, with the mean flow fixed by an axial body force.

    https://doc.openfoam.com/2212/tools/processing/numerics/fvoptions/sources/rtm/meanVelocityForce/
    https://doc.openfoam.com/2212/tools/processing/solvers/rtm/incompressible/simpleFoam/
    """
    end = iterations(point, cells)
    turbulence = (
        "simulationType laminar;"
        if point.laminar
        else """
simulationType RAS;
RAS
{
    RASModel kOmegaSST;
    turbulence on;
    printCoeffs on;
}"""
    )
    files = {
        "system/blockMeshDict": _mesh(point, cells),
        "0/U": _field("U", "0 1 -1", f"({point.velocity} 0 0)", "noSlip"),
        "0/p": _field("p", "0 2 -2", "0", "zeroGradient"),
        "constant/transportProperties": _file(
            "transportProperties",
            f"""
transportModel Newtonian;
nu [0 2 -1 0 0 0 0] {point.nu};
""",
        ),
        "constant/turbulenceProperties": _file("turbulenceProperties", turbulence),
        "constant/fvOptions": _file(
            "fvOptions",
            f"""
drive
{{
    type meanVelocityForce;
    selectionMode all;
    fields (U);
    Ubar ({point.velocity} 0 0);
}}
""",
        ),
        "system/controlDict": _file(
            "controlDict",
            f"""
application simpleFoam;
startFrom startTime;
startTime 0;
stopAt endTime;
endTime {end};
deltaT 1;
writeControl timeStep;
writeInterval {end // 4};
purgeWrite 2;
writeFormat ascii;
writePrecision 12;
writeCompression off;
runTimeModifiable false;
""",
        ),
        "system/fvSchemes": _file(
            "fvSchemes",
            """
ddtSchemes { default steadyState; }
gradSchemes { default Gauss linear; }
divSchemes
{
    default none;
    div(phi,U) bounded Gauss linearUpwind grad(U);
    div(phi,k) bounded Gauss upwind;
    div(phi,omega) bounded Gauss upwind;
    div((nuEff*dev2(T(grad(U))))) Gauss linear;
}
laplacianSchemes { default Gauss linear corrected; }
interpolationSchemes { default linear; }
snGradSchemes { default corrected; }
wallDist { method meshWave; }
""",
        ),
        "system/fvSolution": _file(
            "fvSolution",
            f"""
solvers
{{
    p
    {{
        solver PCG;
        preconditioner DIC;
        tolerance 1e-9;
        relTol 0.05;
    }}
    "(U|k|omega)"
    {{
        solver smoothSolver;
        smoother symGaussSeidel;
        tolerance 1e-10;
        relTol 0.01;
    }}
}}
SIMPLE
{{
    nNonOrthogonalCorrectors 0;
    pRefCell 0;
    pRefValue 0;
}}
relaxationFactors
{{
    fields {{ p 0.2; }}
    equations {{ U {0.7 if point.laminar else 0.85}; k 0.7; omega 0.7; }}
}}
""",
        ),
    }
    if not point.laminar:
        # Isotropic 5% initial turbulence, not an imposed inlet condition.
        k = 1.5 * (0.05 * point.velocity) ** 2
        omega = math.sqrt(k) / (0.09**0.25 * 0.07 * point.diameter_m)
        files.update(
            {
                "0/k": _field("k", "0 2 -2", k, "kqRWallFunction; value uniform 0"),
                "0/omega": _field("omega", "0 0 -1", omega, f"omegaWallFunction; value uniform {omega}"),
                "0/nut": _field("nut", "0 2 -1", 0, "nutLowReWallFunction; value uniform 0"),
            }
        )
    return files


def point_name(i):
    return f"point-{i + 1:03d}"


def export_study(study: Study, directory: str | Path, *, run=False, timeout=300) -> Path:
    """Create a new directory. Only run freshly generated dictionaries, never imported cases."""
    root = Path(directory)
    files = [case_files(point, study.cells) for point in study.points]
    if root.exists():
        raise CFDError(f"{root} already exists, choose a new output directory")
    root.mkdir(parents=True)
    data = {"format": FORMAT, "study": asdict(study)}
    (root / "study.json").write_text(json.dumps(data, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    for i, contents in enumerate(files):
        case = root / point_name(i)
        for name, body in contents.items():
            path = case / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(body, encoding="ascii", newline="\n")
        (case / "pipe.foam").touch()
    # No DWSIM names or other free-form text is interpolated into the script.
    script = """#!/bin/sh
set -eu
cd "$(dirname "$0")"
for point in POINT_LIST; do
    echo "Solving $point"
    (
        cd "$point"
        blockMesh > log.blockMesh 2>&1
        checkMesh > log.checkMesh 2>&1
        grep -q 'Mesh OK' log.checkMesh
        simpleFoam > log.simpleFoam 2>&1
    )
done
"""
    script = script.replace("POINT_LIST", " ".join(map(point_name, range(len(files)))))
    (root / "Allrun").write_text(script, encoding="ascii", newline="\n")
    if os.name == "posix":
        (root / "Allrun").chmod(0o755)
    if run:
        for i in range(len(files)):
            case = root / point_name(i)
            for tool in ("blockMesh", "checkMesh", "simpleFoam"):
                log = case / f"log.{tool}"
                with log.open("wb") as out:
                    try:
                        subprocess.run(
                            [tool],
                            cwd=case,
                            stdout=out,
                            stderr=subprocess.STDOUT,
                            check=True,
                            timeout=timeout,
                        )
                    except (OSError, subprocess.SubprocessError) as exc:
                        raise CFDError(f"{tool} failed ({exc}), see {log}") from exc
                if tool == "checkMesh" and "Mesh OK" not in log.read_text(encoding="utf-8", errors="replace"):
                    raise CFDError(f"mesh failed validation, see {log}")
    return root

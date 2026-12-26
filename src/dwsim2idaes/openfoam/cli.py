"""CLI commands for the optional OpenFOAM workflow."""

from __future__ import annotations

import json
import math
from pathlib import Path

from ..reader import read_flowsheet
from .case import export_study
from .coupling import fit_curve
from .model import CFDError, check_liquid, geometry, study_from_flowsheet
from .results import archive_results, read_results


def _json(data):
    print(json.dumps(data, indent=2, allow_nan=False))


def _list(args):
    fs = read_flowsheet(args.file)
    rows = []
    for stream in fs.streams.values():
        row = {"kind": "stream", "tag": stream.tag, "key": stream.key}
        try:
            check_liquid(stream)
            missing = []
            if not any(0 < x < math.inf for x in (stream.liquid_density, stream.density)):
                missing.append("--density")
            if not 0 < stream.liquid_viscosity < math.inf:
                missing.append("--viscosity")
            row.update(
                ready=not missing,
                mass_flow_kg_s=stream.flow_mass,
                reason=f"supply {' '.join(missing)}" if missing else "single liquid",
            )
        except CFDError as exc:
            row.update(ready=False, reason=str(exc))
        rows.append(row)
    for unit in fs.units.values():
        if unit.kind != "Pipe":
            continue
        row = {"kind": "pipe", "tag": unit.tag, "key": unit.key}
        try:
            diameter, length = geometry(unit)
            study = study_from_flowsheet(fs, pipe=unit.key)
            row.update(
                ready=True,
                diameter_m=diameter,
                length_m=length,
                reason=f"{diameter:g} m bore, {length:g} m long, Re={study.points[0].reynolds:.5g}",
            )
        except CFDError as exc:
            row.update(ready=False, reason=str(exc))
        rows.append(row)
    if args.json:
        _json(rows)
    else:
        for r in rows:
            print(f"{'OK' if r['ready'] else '--'}  {r['kind']:6}  {r['key']:22}  {r['tag']}  {r['reason']}")
        print("Stream checks cover the inlet only. Export checks geometry and flow range.")
    return 0


def _export(args):
    if not args.run and (args.html or args.csv or args.archive):
        raise CFDError("use --run for solver reports, or run 'cfd report' after solving")
    study = study_from_flowsheet(
        read_flowsheet(args.file),
        stream=args.stream,
        pipe=args.pipe,
        diameter=args.diameter,
        length=args.length,
        density=args.density,
        viscosity=args.viscosity,
        factors=args.factors or ((0.8, 1.0, 1.2) if args.pipe else (1.0,)),
        cells=args.cells,
        smooth_wall=args.smooth_wall,
    )
    root = export_study(study, args.directory, run=args.run)
    if args.run:
        return _report(args)
    preview = [dict(factor=f, **p.summary()) for f, p in zip(study.factors, study.points)]
    if args.json:
        _json({"directory": str(root), "solved": False, "points": preview})
    else:
        print(
            f"{study.stream_tag}  D={study.diameter_m:g} m  L={study.length_m:g} m  "
            f"rho={study.density_kg_m3:g} kg/m3 ({study.density_source})  "
            f"mu={study.viscosity_pa_s:g} Pa s ({study.viscosity_source})"
        )
        print("Smooth horizontal pipe, constant properties. Reference predictions only, CFD not run.")
        for row in preview:
            print(
                f"{row['factor']:8g} x  {row['regime']:10}  Re={row['reynolds']:.6g}  "
                f"{row['reference']} {row['reference_pa']:.6g} Pa"
            )
        print(
            f"Wrote {root}. Run 'sh Allrun' there in an OpenCFD shell, then 'dwsim2idaes cfd report' "
            "with the study directory."
        )
    return 0


def _report(args):
    result = read_results(args.directory)
    if args.archive:
        archive_results(args.directory, args.archive)
    if args.html:
        Path(args.html).write_text(result.to_html(), encoding="utf-8")
    if args.csv:
        result.to_csv(args.csv)
    if args.json:
        _json(result.to_dict())
    else:
        print(f"{result.study.pipe_tag or result.study.stream_tag} | OpenFOAM | smooth, fully developed flow")
        for row in result.rows:
            print(
                f"{row['factor']:7g} x   Re={row['reynolds']:10.6g}   loss={row['drop_pa']:.7g} Pa   "
                f"{row['reference']} difference={row['reference_error']:.3%}   "
                f"{'FAIL: ' + ', '.join(row['failures']) if row['failures'] else 'PASS'}"
            )
        if result.study.pipe_id is not None:
            print(f"Saved nominal loss: {result.study.dwsim_drop_pa:.7g} Pa")
        if result.study.pipe_id is not None or len(result.rows) > 1:
            try:
                curve = fit_curve(result)
                print(
                    f"Pressure curve: {curve.drop_pa:.7g} Pa x (F/F0)^{curve.exponent:.6g}, "
                    f"range [{curve.lower:g}, {curve.upper:g}], maximum fit error {curve.max_error:.3%}"
                )
            except CFDError as exc:
                print(f"No pressure curve: {exc}")
    return 0 if result.passed else 1


def add_parser(sub):
    top = sub.add_parser("cfd", help="check liquid streams and model straight pipes with OpenFOAM")
    actions = top.add_subparsers(dest="action", required=True)
    listing = actions.add_parser("list", help="show stream and pipe keys, missing data and exclusions")
    listing.add_argument("file")
    listing.add_argument("--json", action="store_true")
    listing.set_defaults(func=_list)
    export = actions.add_parser(
        "export",
        help="write periodic simpleFoam cases, optionally solve",
        description="Fully developed Newtonian liquid flow, horizontal smooth tube, "
        "constant inlet density and viscosity. All inputs in SI.",
    )
    export.add_argument("file")
    select = export.add_mutually_exclusive_group(required=True)
    select.add_argument("--stream", help="stream tag or key for a design study")
    select.add_argument("--pipe", help="Pipe tag or key to use its inlet and native straight sections")
    export.add_argument("--diameter", type=float, help="inside diameter in m (stream studies)")
    export.add_argument("--length", type=float, help="straight length in m (stream studies)")
    export.add_argument("--density", type=float, help="override density in kg/m3")
    export.add_argument("--viscosity", type=float, help="override dynamic viscosity in Pa s")
    export.add_argument(
        "--smooth-wall",
        action="store_true",
        help="explicitly idealize a rough or unspecified wall as smooth for turbulent flow",
    )
    export.add_argument(
        "--factors",
        type=float,
        nargs="+",
        help="flow multipliers including 1 (pipe default 0.8 1 1.2, stream default 1)",
    )
    export.add_argument("--cells", type=int, default=64, help="radial cells, default 64")
    export.add_argument("-o", "--output", dest="directory", required=True, help="new study directory")
    export.add_argument("--run", action="store_true", help="run blockMesh, checkMesh and simpleFoam on PATH")
    export.set_defaults(func=_export)
    report = actions.add_parser("report", help="check completed cases and compare to reference correlations")
    report.add_argument("directory", help="solved study directory or portable study ZIP")
    report.set_defaults(func=_report)
    for p in (export, report):
        p.add_argument("--json", action="store_true", help="write machine-readable results to stdout")
        p.add_argument("--html", help="write a standalone report after solving")
        p.add_argument("--csv", help="write one row per solved point")
        p.add_argument("--archive", metavar="ZIP", help="save input and result records for offline checks")

"""Command line interface for flowsheet conversion, studies, CFD and validation."""
from __future__ import annotations

import argparse
import contextlib
import glob
import json
import logging
import math
import os
import sys
from pathlib import Path
from typing import List, Optional

from . import __version__
from .codegen import ConversionError, SUPPORTED_UNITS, analyze
from .openfoam import CFDError
from .reader import DwsimReadError, read_flowsheet
from .thermo import SUPPORTED_PACKAGES


def _quiet():
    for name in ("idaes", "pyomo"):
        logger = logging.getLogger(name)
        logger.setLevel(logging.ERROR)
        for handler in logger.handlers:
            # IDAES logs to the stdout it found when it was imported, which breaks --json
            if type(handler) is logging.StreamHandler:
                handler.setStream(sys.__stderr__ or sys.stderr)


def _conversion_args(p):
    p.add_argument("--cut-unsupported", action="store_true",
                   help="cut out unit operations that cannot be converted; the streams they produce "
                        "become feeds fixed at the DWSIM values")
    p.add_argument("--phases", choices=("auto", "vle"), default="auto",
                   help="'auto' (default): give each unit the phase set DWSIM found around it; "
                        "'vle': vapour-liquid equilibrium everywhere")
    p.add_argument("--translate-controllers", action="store_true",
                   help="translate supported Adjust and linear Spec blocks into simultaneous Pyomo constraints")


def _cmd_inspect(a) -> int:
    fs = read_flowsheet(a.file)
    info = analyze(fs)
    print(f"{fs.source_file}  (DWSIM {fs.dwsim_version or 'unknown version'})")
    print(f"  compounds ({len(fs.compounds)}): " + ", ".join(fs.compounds))
    for p in fs.packages.values():
        ok = "supported" if p.kind in SUPPORTED_PACKAGES else "not supported"
        print(f"  property package: {p.kind} ({p.tag}) - {ok}")
    if fs.reactions:
        print(f"  reactions: {fs.reactions} ({len(fs.reaction_sets)} set(s))")
    print(f"  material streams: {len(fs.streams)}, energy streams: {len(fs.energy_streams)}")
    print("  unit operations:")
    for kind, n in sorted(info["unit_kinds"].items()):
        state = ("unsupported" if kind in info["unsupported_units"] else
                 "converted" if kind in SUPPORTED_UNITS else "passed through / ignored")
        if state == "unsupported" and kind in SUPPORTED_UNITS and n > 1:
            state = "not all convertible"       # columns are judged one by one
        print(f"    {n:3d} x {kind:<28} {state}")
    try:
        from .codegen import convert
        c = convert(fs, cut_unsupported=a.cut_unsupported, phases=a.phases,
                    translate_controllers=a.translate_controllers)
        print("\nconvertible" + (" (with cuts)" if c.cut_units else "") + ":")
        print(c.summary())
        return 0
    except ConversionError as e:
        print("\nnot convertible:")
        for p in e.problems:
            print("  - " + p)
        if not a.cut_unsupported:
            print("  (try --cut-unsupported to convert the rest of the flowsheet)")
        return 2


def _cmd_convert(a) -> int:
    from .api import convert_file
    c = convert_file(a.file, cut_unsupported=a.cut_unsupported, phases=a.phases,
                     translate_controllers=a.translate_controllers, openfoam_cases=a.openfoam, feed_pipes=a.feed_pipe)
    out = a.output or os.path.splitext(os.path.basename(a.file))[0].replace(" ", "_") + "_idaes.py"
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(c.code)
    print(c.summary())
    print(f"\nwrote {out}  (run it with: python {out})")
    return 0


def _clean(obj):
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean(v) for v in obj]
    return obj


def _limit(text):
    from .quality import check_limits
    try:
        key, raw = text.split("=", 1)
        value = float(raw)
        check_limits({key: value})
        return key, value
    except ValueError as err:
        raise argparse.ArgumentTypeError(f"invalid METRIC=VALUE {text!r} ({err})") from err


def _report_args(p):
    p.add_argument("--json", action="store_true", help="print machine-readable JSON to stdout")
    p.add_argument("--html", help="write an offline HTML report")
    p.add_argument("--limit", type=_limit, action="append", default=[], metavar="METRIC=VALUE",
                   help="require agreement (repeatable): temperature (K), duty (W), "
                        "pressure, flow (fraction of peak), vapor, composition (fractions)")
    _conversion_args(p)


def _cmd_validate(a) -> int:
    _quiet()
    from .api import convert_file, validate
    from .batch import case_record
    from .quality import describe_checks
    c = convert_file(a.file, cut_unsupported=a.cut_unsupported, phases=a.phases,
                     translate_controllers=a.translate_controllers, openfoam_cases=a.openfoam, feed_pipes=a.feed_pipe)
    if not a.json:
        print(c.summary(), end="\n\n")
    with contextlib.redirect_stdout(sys.stderr if a.json else sys.stdout):
        v = validate(c, tee=a.tee)
    row = _clean(case_record(a.file, c, v, dict(a.limit)))
    if a.html:
        from .dashboard import render
        Path(a.html).write_text(render([row]), encoding="utf-8")
    if a.json:
        print(json.dumps(row, indent=1, allow_nan=False))
    else:
        print(v.report())
        for line in describe_checks(row["assessment"]):
            print(line)
        if a.html:
            print(f"wrote HTML report to {a.html}")
    return 0 if row["assessment"]["passed"] else 1


def _audit_limit(text):
    from .audit import check_audit_limits
    try:
        key, raw = text.split("=", 1)
        value = float(raw)
        check_audit_limits({key: value})
        return key, value
    except ValueError as err:
        raise argparse.ArgumentTypeError(f"invalid METRIC=VALUE {text!r} ({err})") from err


def _cmd_audit(a) -> int:
    _quiet()
    from .audit import audit_file
    with contextlib.redirect_stdout(sys.stderr if a.json else sys.stdout):
        result = audit_file(a.file, dict(a.limit))
    if a.json:
        print(json.dumps(_clean(result.to_dict()), indent=1, allow_nan=False))
    else:
        print(result.report(verbose=a.verbose))
    return result.exit_code


def _files(patterns: List[str], *, strict=False) -> List[str]:
    paths = {}
    for pat in patterns:
        matches = [pat] if os.path.exists(pat) else glob.glob(pat, recursive=True)
        if strict and not matches:
            raise FileNotFoundError(f"no files match {pat}")
        for match in matches:
            root = Path(match)
            recursive = root.is_dir()
            for f in root.rglob("*") if recursive else [root]:
                if f.name.startswith("._") or not f.is_file():
                    continue
                if recursive and f.suffix.lower() not in (".dwxmz", ".dwxml"):
                    continue
                paths.setdefault(f.resolve(), str(f))
    return sorted(paths.values())


def _cmd_batch(a) -> int:
    from .batch import run_batch, verdict, write_csv
    from .quality import describe_checks
    files = _files(a.paths, strict=True)
    if not files:
        print("no DWSIM files found", file=sys.stderr)
        return 2
    if a.jobs < 1 or not math.isfinite(a.timeout) or a.timeout <= 0:
        print("jobs and timeout must be positive", file=sys.stderr)
        return 2
    args = ["--phases", a.phases]
    if a.cut_unsupported:
        args.append("--cut-unsupported")
    if a.translate_controllers:
        args.append("--translate-controllers")
    for name, value in a.limit:
        args.extend(["--limit", f"{name}={value}"])
    rows = run_batch(files, args, a.jobs, a.timeout)
    if a.html:
        from .dashboard import render
        Path(a.html).write_text(render(rows), encoding="utf-8")
    if a.csv:
        write_csv(rows, a.csv)
    count = sum(verdict(row) == "pass" for row in rows)
    if a.json:
        print(json.dumps(rows, indent=1, allow_nan=False))
    else:
        for row in rows:
            print(f"{verdict(row).upper():6} {row['file']}  {row['status']}")
            if verdict(row) == "review":
                for line in describe_checks(row["assessment"]):
                    print(f"       {line}")
        print(f"{count} of {len(rows)} passed")
    return 0 if count == len(rows) else 1


def _cmd_sweep(a):
    from .analysis import grid_sweep
    from .api import convert_file, validate
    _quiet()
    try:
        config = json.loads(Path(a.config).read_text(encoding="utf-8"))
        axes = {key: (axis["path"], axis["values"]) for key, axis in config["axes"].items()}
        outputs = config["outputs"]
        if (not isinstance(outputs, dict) or not all(isinstance(v, str) for v in outputs.values())
                or not all(isinstance(p, str) and isinstance(v, list) for p, v in axes.values())):
            raise ValueError("expected an object of output paths and a list of values for each axis")
    except (AttributeError, TypeError, KeyError, ValueError) as err:
        print(f"invalid sweep configuration: {err}", file=sys.stderr)
        return 2
    c = convert_file(a.file, cut_unsupported=a.cut_unsupported, phases=a.phases,
                     translate_controllers=a.translate_controllers, openfoam_cases=a.openfoam, feed_pipes=a.feed_pipe)
    with contextlib.redirect_stdout(sys.stderr if a.json else sys.stdout):
        base = validate(c, keep_model=True)
        if not base.optimal:
            print(f"base case failed: {base.status}", file=sys.stderr)
            return 1
        try:
            grid = grid_sweep(base.model, axes, outputs)
        except (AttributeError, KeyError, TypeError, ValueError, IndexError) as err:
            print(f"invalid sweep configuration: {err}", file=sys.stderr)
            return 2
    if a.html:
        Path(a.html).write_text(grid.to_html(), encoding="utf-8")
    if a.csv:
        grid.to_csv(a.csv)
    if a.json:
        print(json.dumps(_clean(grid.rows), indent=1, allow_nan=False))
    else:
        for r in grid.rows:
            print(f"{r['inputs']}  {r['status']}  {r['outputs']}")
        print(f"{grid.n_optimal} of {len(grid.rows)} points converged")
    return 0 if grid.n_optimal == len(grid.rows) else 1


def _cmd_survey(a) -> int:
    from .codegen import convert
    files = _files(a.paths)
    if not files:
        print("no DWSIM files found", file=sys.stderr)
        return 2
    ok = 0
    reasons: dict = {}
    for f in files:
        name = os.path.basename(f)
        try:
            fs = read_flowsheet(f)
            c = convert(fs, cut_unsupported=a.cut_unsupported, phases=a.phases,
                        translate_controllers=a.translate_controllers)
            ok += 1
            cut = f", {len(c.cut_units)} cut" if c.cut_units else ""
            print(f"OK    {name}  ({len(c.units)} units{cut}, {c.thermo['model']}, "
                  f"{len(c.thermo['components'])} compounds)")
        except ConversionError as e:
            first = e.problems[0]
            print(f"NO    {name}  - {first[:150]}")
            for p in e.problems:
                key = p.split(":")[0].split("(")[0].strip()[:70]
                reasons[key] = reasons.get(key, 0) + 1
        except DwsimReadError as e:
            print(f"ERROR {name}  - {e}")
    print(f"\n{ok} of {len(files)} files convertible"
          + (" (with --cut-unsupported)" if a.cut_unsupported else ""))
    for k, n in sorted(reasons.items(), key=lambda kv: -kv[1]):
        print(f"  {n:4d}  {k}")
    return 0


def _cmd_graph(a) -> int:
    from .codegen import convert
    from .graph import to_dot, to_mermaid
    fs = read_flowsheet(a.file)
    conv = None
    try:
        conv = convert(fs, cut_unsupported=a.cut_unsupported, phases=a.phases,
                       translate_controllers=a.translate_controllers)
    except ConversionError:
        pass
    out_text = to_dot(fs, conversion=conv) if a.format == "dot" else to_mermaid(fs, conversion=conv)
    if a.output:
        with open(a.output, "w", encoding="utf-8") as fh:
            fh.write(out_text)
        print(f"wrote {a.output}")
    else:
        print(out_text, end="")
    return 0


def _cmd_ir(a) -> int:
    fs = read_flowsheet(a.file)
    txt = json.dumps(_clean(fs.to_dict()), indent=2)
    if a.output:
        with open(a.output, "w", encoding="utf-8") as fh:
            fh.write(txt + "\n")
        print(f"wrote {a.output}")
    else:
        print(txt)
    return 0


def _cmd_diff(a) -> int:
    fa, fb = read_flowsheet(a.file_a), read_flowsheet(a.file_b)
    print(f"Comparing {fa.source_file} vs {fb.source_file}")
    ca, cb = set(fa.compounds), set(fb.compounds)
    if ca != cb:
        print(f"  compounds added:   {sorted(cb - ca)}")
        print(f"  compounds removed: {sorted(ca - cb)}")
    ua = {u.tag: u.kind for u in fa.units.values()}
    ub = {u.tag: u.kind for u in fb.units.values()}
    if ua != ub:
        print(f"  units added:       {sorted(set(ub) - set(ua))}")
        print(f"  units removed:     {sorted(set(ua) - set(ub))}")
    sa = {s.tag: s for s in fa.streams.values()}
    sb = {s.tag: s for s in fb.streams.values()}
    common = sorted(set(sa) & set(sb))
    print(f"\n{'stream':<22}{'dT [K]':>10}{'dP [%]':>10}{'dF [%]':>10}{'dVF':>9}")
    print("-" * 61)
    for tag in common:
        x, y = sa[tag], sb[tag]
        dt = y.temperature - x.temperature
        dp = 100.0 * (y.pressure - x.pressure) / x.pressure if x.pressure else float("nan")
        df = 100.0 * (y.flow_mol - x.flow_mol) / x.flow_mol if x.flow_mol else float("nan")
        dvf = y.vapor_fraction - x.vapor_fraction
        print(f"{tag[:21]:<22}{dt:>+10.3f}{dp:>+10.2f}{df:>+10.2f}{dvf:>+9.4f}")
    return 0


def _cfd_arg(p):
    p.add_argument("--openfoam", action="append", default=[], metavar="STUDY",
                   help="use a checked OpenFOAM pressure curve for a Pipe (repeatable)")
    p.add_argument("--feed-pipe", action="append", default=[], metavar="STUDY",
                   help="insert an adiabatic pipe on an external feed from a --stream study (repeatable)")


def main(argv: Optional[List[str]] = None) -> int:
    from .openfoam.cli import add_parser
    ap = argparse.ArgumentParser(
        prog="dwsim2idaes",
        description="Convert DWSIM flowsheets (.dwxmz/.dwxml) into equation-oriented IDAES/Pyomo models.")
    ap.add_argument("--version", action="version", version=f"dwsim2idaes {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    add_parser(sub)

    p = sub.add_parser("inspect", help="list what a file contains and whether it can be converted")
    p.add_argument("file")
    _conversion_args(p)
    p.set_defaults(func=_cmd_inspect)

    p = sub.add_parser("convert", help="write a Python script with the IDAES model")
    p.add_argument("file")
    p.add_argument("-o", "--output", help="output .py file (default: <name>_idaes.py)")
    _conversion_args(p)
    _cfd_arg(p)
    p.set_defaults(func=_cmd_convert)

    p = sub.add_parser("validate", help="convert, solve with IPOPT and compare with the DWSIM results")
    p.add_argument("file")
    p.add_argument("--tee", action="store_true", help="show the IPOPT log")
    _report_args(p)
    _cfd_arg(p)
    p.set_defaults(func=_cmd_validate)

    p = sub.add_parser(
        "audit", help="check the results stored in a file against the converted property model, without solving",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description="Compare the K-values, phase splits, enthalpies and duties stored in a DWSIM file with the\n"
                    "converted property model, and the stored unit specifications with the stored streams.\n"
                    "Nothing is solved, and the flowsheet need not be convertible as a whole.",
        epilog="exit codes:\n"
               "  0  the converted property model reproduces the stored results\n"
               "  1  the converted property model deviates by more than a limit\n"
               "  2  the file cannot be read, or no stored stream has a convertible property package\n"
               "  3  the property model agrees, but numbers inside the file contradict each other\n"
               "     (an unconverged or edited flowsheet)")
    p.add_argument("file")
    p.add_argument("--json", action="store_true", help="print machine-readable JSON to stdout")
    p.add_argument("-v", "--verbose", action="store_true", help="list every stream and unit check, not only the "
                   "ones outside a limit")
    p.add_argument("--limit", type=_audit_limit, action="append", default=[], metavar="METRIC=VALUE",
                   help="change a limit (repeatable): k_value (|ln K ratio|, 0.05), phase (vapour fraction, 0.01), "
                        "enthalpy (J/mol, 100), duty (relative, model against stored streams, 0.05), "
                        "balance (relative, stored duty against stored streams, 0.01)")
    p.set_defaults(func=_cmd_audit)

    p = sub.add_parser("batch", help="solve files in isolation and compare against DWSIM")
    p.add_argument("paths", nargs="+", help="files, folders or glob patterns")
    p.add_argument("--csv", help="write one summary row per file")
    p.add_argument("--jobs", type=int, default=1, help="concurrent workers (default 1)")
    p.add_argument("--timeout", type=float, default=300, help="seconds per case, including startup")
    _report_args(p)
    p.set_defaults(func=_cmd_batch)

    p = sub.add_parser("sweep", help="solve a Cartesian grid of fixed inputs from a JSON study")
    p.add_argument("file")
    p.add_argument("config", help="study JSON containing axes and outputs")
    p.add_argument("--json", action="store_true", help="print the grid as JSON")
    p.add_argument("--csv", help="save all points as a CSV")
    p.add_argument("--html", help="write an interactive offline operating map")
    _conversion_args(p)
    _cfd_arg(p)
    p.set_defaults(func=_cmd_sweep)

    p = sub.add_parser("survey", help="check which files in a folder can be converted")
    p.add_argument("paths", nargs="+", help="files, folders or glob patterns")
    _conversion_args(p)
    p.set_defaults(func=_cmd_survey)

    p = sub.add_parser("graph", help="export flowsheet topology as Mermaid or Graphviz DOT")
    p.add_argument("file")
    p.add_argument("--format", choices=("mermaid", "dot"), default="mermaid")
    p.add_argument("-o", "--output", help="write diagram to a file instead of stdout")
    _conversion_args(p)
    p.set_defaults(func=_cmd_graph)

    p = sub.add_parser("ir", help="dump the parsed SI intermediate representation as JSON")
    p.add_argument("file")
    p.add_argument("-o", "--output", help="write JSON IR to a file instead of stdout")
    p.set_defaults(func=_cmd_ir)

    p = sub.add_parser("diff", help="compare two DWSIM flowsheets stream-by-stream")
    p.add_argument("file_a")
    p.add_argument("file_b")
    p.set_defaults(func=_cmd_diff)

    a = ap.parse_args(argv)
    try:
        return a.func(a)
    except CFDError as e:
        print(f"CFD: {e}", file=sys.stderr)
        return 2
    except ConversionError as e:
        print("cannot convert this flowsheet:", file=sys.stderr)
        for prob in e.problems:
            print("  - " + prob, file=sys.stderr)
        if not getattr(a, "cut_unsupported", False):
            print("  (try --cut-unsupported to convert the rest of the flowsheet)", file=sys.stderr)
        return 2
    except OSError as e:
        print(str(e), file=sys.stderr)
        return 2
    except DwsimReadError as e:
        print(f"cannot read {a.file if hasattr(a, 'file') else 'file'}: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())

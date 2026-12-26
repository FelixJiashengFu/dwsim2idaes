"""Batch validation. Each file gets its own interpreter and solver process group."""

from __future__ import annotations

import csv
import json
import os
import signal
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

from .quality import describe_checks


def case_record(path, conversion, validation, limits):
    from .graph import to_mermaid

    c, v = conversion, validation
    return {
        "file": path,
        "status": v.status,
        "optimal": v.optimal,
        "seconds": v.seconds,
        "degrees_of_freedom": v.degrees_of_freedom,
        "init_failed": v.init_failed,
        "notes": c.notes,
        "cut_units": c.cut_units,
        "summary": v.summary,
        "streams": v.streams,
        "duties": v.duties,
        **({"hydraulics": v.hydraulics} if v.hydraulics else {}),
        "equilibrium_checked": v.equilibrium.get("checked", 0),
        "false_equilibrium": v.false_equilibrium,
        "equilibrium_unknown": v.equilibrium.get("unknown", []),
        "root_condition_dropped": v.equilibrium.get("root_condition_dropped", []),
        "reference_vle": v.reference_vle,
        "columns": v.columns,
        "assessment": v.assess(**limits),
        "models": {k: spec["model"] for k, spec in c.thermo_packages.items()},
        "compounds": len(c.thermo["components"]),
        "units": [{"tag": u.tag, "kind": u.kind, "idaes": u.idaes} for u in c.units],
        "dwsim_version": c.flowsheet.dwsim_version,
        "mermaid": to_mermaid(c.flowsheet, c),
    }


def run_isolated(command, timeout):
    """Return (exit code, stdout, stderr). A timeout leaves the exit code unset."""
    group = os.name == "posix"
    with subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
        start_new_session=group,
    ) as child:
        try:
            out, err = child.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            if group:
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            else:
                child.kill()
            out, err = child.communicate()
            return None, out, err
        return child.returncode, out, err


def _worker(path, args, timeout):
    command = [sys.executable, "-m", "dwsim2idaes.cli", "validate", "--json", *args, "--", path]
    try:
        code, out, err = run_isolated(command, timeout)
    except OSError as exc:
        return {"file": path, "status": str(exc), "optimal": False}
    if code is None:
        return {"file": path, "status": f"timeout after {timeout:g} s", "optimal": False}
    if code in (0, 1):
        try:
            return json.loads(out)
        except json.JSONDecodeError:
            pass
    reason = err.strip() or f"worker exit {code}"
    return {"file": path, "status": reason[:800], "optimal": False}


def run_batch(files, args, jobs, timeout):
    """Keep input order independent of completion order."""
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        return list(pool.map(lambda path: _worker(path, args, timeout), files))


def verdict(row):
    if not row["optimal"]:
        return "error"
    return "pass" if row["assessment"]["passed"] else "review"


def write_csv(rows, path):
    fields = [
        "file",
        "result",
        "status",
        "models",
        "units",
        "cuts",
        "columns_held",
        "seconds",
        "degrees_of_freedom",
        "streams_compared",
        "max_abs_dT_K",
        "max_rel_dP",
        "max_rel_dF",
        "max_abs_dvf",
        "max_abs_dx",
        "max_abs_dvf_feeds",
        "false_equilibria",
        "checks",
    ]
    with open(path, "w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            record = dict(
                row,
                result=verdict(row),
                models=" / ".join(row.get("models", {}).values()),
                units=len(row.get("units", [])),
                cuts=len(row.get("cut_units", [])),
                columns_held=sum(r["held"] for r in row.get("columns", [])),
                false_equilibria=len(row.get("false_equilibrium", [])),
                checks=" | ".join(describe_checks(row.get("assessment", {"checks": {}}))),
                **row.get("summary", {}),
            )
            # File names and diagnostics can originate in third-party documents.
            for k, v in record.items():
                if isinstance(v, str) and v.lstrip().startswith(("=", "+", "-", "@")):
                    record[k] = "'" + v
            writer.writerow(record)

"""Render validation records as a self-contained, printable report."""

from __future__ import annotations

import math
from html import escape
from importlib.resources import files
from pathlib import Path
from string import Template

from . import __version__
from .batch import verdict
from .quality import describe_checks


def _num(value, spec=".4g"):
    return format(value, spec) if value is not None and math.isfinite(value) else "—"


def _table(labels, rows):
    cells = "".join(f"<th>{escape(h)}</th>" for h in labels)
    body = "".join("<tr>" + "".join(f"<td>{escape(v)}</td>" for v in row) + "</tr>" for row in rows)
    if not body:
        return ""
    return (
        f'<div class="scroll"><table><thead><tr>{cells}</tr></thead><tbody>{body}</tbody></table></div>'
    )


def _equilibrium_lines(row):
    """The flash check and the reference K-values in the words of the text report, plus
    the warnings about feeds."""
    if not row["optimal"]:
        return []
    from .equilibrium import format_equilibrium
    from .runtime import feed_warnings, format_reference_vle
    check = {
        "checked": row.get("equilibrium_checked", 0),
        "false_equilibrium": row.get("false_equilibrium", []),
        "unknown": row.get("equilibrium_unknown", []),
        "root_condition_dropped": row.get("root_condition_dropped", []),
    }
    streams = [r for r in row["streams"] if r["dvf"] is not None]
    return [line.strip() for line in format_equilibrium(check) + feed_warnings(streams)
            + format_reference_vle(row.get("reference_vle", []))]


def _details(row):
    parts = [f'<p class="path">{escape(row["file"])}</p>']
    if "units" not in row:
        return "".join(parts) + f"<pre>{escape(row['status'])}</pre>"
    parts.append(
        f"<p>Solver <b>{escape(row['status'])}</b> · DOF {row['degrees_of_freedom']} · "
        f"{_num(row['seconds'], '.2f')} s · {row['compounds']} compounds · DWSIM {escape(row['dwsim_version'] or 'unknown')}</p>"
    )
    for line in describe_checks(row["assessment"]):
        parts.append(f'<p class="check">{escape(line)}</p>')
    parts.extend(f'<p class="check">{escape(line)}</p>' for line in _equilibrium_lines(row))
    held = [r["unit"] for r in row.get("columns", []) if r["held"]]
    if held:
        parts.append('<p class="check">Columns not solved, their products are held at the DWSIM values · '
                     + escape(", ".join(held)) + "</p>")
    if row["init_failed"]:
        parts.append("<p>Initialization fallback · " + escape(", ".join(row["init_failed"])) + "</p>")
    if row["notes"]:
        parts.append("<ul>" + "".join(f"<li>{escape(n)}</li>" for n in row["notes"]) + "</ul>")
    if row["optimal"]:
        parts.append("<h3>Stream Comparison</h3>")
        parts.append(
            _table(
                [
                    "Stream",
                    "T ref · K",
                    "T · K",
                    "ΔT · K",
                    "P ref · Pa",
                    "P · Pa",
                    "F ref · mol/s",
                    "F · mol/s",
                    "VF ref",
                    "VF",
                    "max |Δx|",
                ],
                (
                    [
                        r["stream"]
                        + (" · feed" if r["is_feed"] else " · trace" if r["negligible_flow"] else ""),
                        *(
                            _num(r[k], ".6g")
                            for k in (
                                "T_dwsim",
                                "T_idaes",
                                "dT",
                                "P_dwsim",
                                "P_idaes",
                                "F_dwsim",
                                "F_idaes",
                                "vf_dwsim",
                                "vf_idaes",
                                "dx_max",
                            )
                        ),
                    ]
                    for r in row["streams"]
                ),
            )
        )
        if row["duties"]:
            parts.append("<h3>Duty &amp; power</h3>")
            parts.append(
                _table(
                    ["Unit", "Quantity", "Reference · W", "IDAES · W", "Deviation"],
                    (
                        [
                            d["unit"],
                            d["kind"],
                            _num(d["dwsim_W"], ".6g"),
                            _num(d["idaes_W"], ".6g"),
                            _num(d["rel"], ".3%"),
                        ]
                        for d in row["duties"]
                    ),
                )
            )
    parts.append("<h3>Unit mapping</h3>")
    parts.append(
        _table(["Tag", "DWSIM", "IDAES"], ([u["tag"], u["kind"], u["idaes"]] for u in row["units"]))
    )
    parts.append(
        "<details><summary>Mermaid source</summary><pre>" + escape(row["mermaid"]) + "</pre></details>"
    )
    return "".join(parts)


def _case(row, expanded):
    status = verdict(row)
    s = row.get("summary", {})
    models = " / ".join(row.get("models", {}).values())
    mapped = len(row.get("units", []))
    cut = len(row.get("cut_units", []))
    label = f"{models} · {mapped} mapped · {cut} cut" if models else "No result"
    values = [
        _num(s.get("max_abs_dT_K"), ".3g"),
        _num(s.get("max_rel_dF"), ".3%"),
        _num(s.get("max_abs_dx"), ".2g"),
    ]
    metrics = "".join(f'<span class="metric">{v}</span>' for v in values)
    name = escape(Path(row["file"]).name)
    return f"""
    <details class="case" data-status="{status}" {"open" if expanded else ""}>
      <summary class="line">
        <span class="file">{name}<small>{escape(label)}</small></span>
        {metrics}<span class="pill {status}">{status.upper()}</span><span class="chev">+</span>
      </summary>
      <div class="body">{_details(row)}</div>
    </details>"""


def render(rows):
    template = Template(files("dwsim2idaes").joinpath("dashboard.html").read_text(encoding="utf-8"))
    passed = sum(verdict(r) == "pass" for r in rows)
    optimal = sum(r["optimal"] for r in rows)
    limits = next((r["assessment"]["limits"] for r in rows if "assessment" in r), {})
    rule = "Solver convergence only" if not limits else "Solver convergence + selected limits"
    first = next((i for i, r in enumerate(rows) if verdict(r) != "pass"), 0)
    return template.substitute(
        version=__version__,
        total=len(rows),
        passed=passed,
        optimal=optimal,
        review=optimal - passed,
        errors=len(rows) - optimal,
        rule=rule,
        percent=round(100 * passed / max(1, len(rows))),
        cases="".join(_case(row, i == first) for i, row in enumerate(rows)),
    )

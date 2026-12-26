"""A self-contained, bilingual report. No plotting package, server or CDN needed."""

from __future__ import annotations

import json
from html import escape
from importlib.resources import files


def render(result):
    template = files(__package__).joinpath("report.html").read_text(encoding="utf-8")
    data = result.to_dict()
    # A table remains available if scripts are disabled. No file-supplied label
    # becomes HTML or executable JavaScript, even inside the JSON script tag.
    rows = []
    for i, r in enumerate(result.rows):
        status = escape(", ".join(r["failures"]) or "PASS")
        rows.append(
            f'<tr><td><button data-point="{i}">{r["factor"]:g}×</button></td>'
            f"<td>{r['mass_flow_kg_s']:.6g}</td><td>{r['reynolds']:.6g}</td>"
            f"<td>{r['drop_pa']:.7g}</td><td>{r['reference_pa']:.7g}</td>"
            f"<td>{r['reference_error']:.3%}</td><td>{r['wall_shear_pa']:.5g}</td>"
            f"<td>{r['hydraulic_power_w']:.5g}</td><td>{status}</td></tr>"
        )
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    return template.replace("<!--ROWS-->", "\n".join(rows)).replace("/*RECORD*/", payload)

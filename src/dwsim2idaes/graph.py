"""Flowsheet topology export (Mermaid, Graphviz DOT) and standalone HTML reports."""
from __future__ import annotations

import html
import math
from typing import Dict, Optional

from .codegen import COLUMN_KINDS, Conversion, LOGICAL, PASSTHROUGH, PHASE_TOL, has_handler
from .ir import Flowsheet, Stream


def _phase_badge(s: Stream) -> str:
    if not math.isfinite(s.vapor_fraction):
        return "?"
    if s.vapor_fraction >= 1.0 - PHASE_TOL:
        return "V"
    if s.vapor_fraction <= PHASE_TOL:
        return "L"
    return f"2φ({s.vapor_fraction:.0%})"


def _stream_label(s: Stream) -> str:
    parts = [s.tag]
    if math.isfinite(s.temperature):
        parts.append(f"{s.temperature:.1f} K")
    if math.isfinite(s.pressure):
        parts.append(f"{s.pressure / 1e5:.2f} bar")
    if math.isfinite(s.flow_mol):
        parts.append(f"{s.flow_mol:.3g} mol/s")
    parts.append(_phase_badge(s))
    return " · ".join(parts)


def _mermaid_text(text: str) -> str:
    """A tag as text inside a quoted Mermaid label.

    Mermaid has no backslash escapes: a quote is written as the entity ``#quot;``
    (so a literal ``#`` must be escaped first) and the label is rendered as HTML.
    """
    for char, entity in (("#", "#35;"), ("&", "&amp;"), ("<", "&lt;"), (">", "&gt;"),
                         ('"', "#quot;"), ("`", "#96;")):
        text = text.replace(char, entity)
    return " ".join(text.splitlines())


def _dot_text(text: str) -> str:
    """A tag as text inside a double-quoted DOT string."""
    return "\\n".join(text.replace("\\", "\\\\").replace('"', '\\"').splitlines())


def to_mermaid(fs: Flowsheet, conversion: Optional[Conversion] = None, direction: str = "LR") -> str:
    """Export a DWSIM flowsheet as a GitHub-renderable Mermaid flowchart."""
    cut_tags = set(conversion.cut_units) if conversion is not None else set()
    lines = [
        f"flowchart {direction}",
        "    classDef unit fill:#0f172a,stroke:#38bdf8,stroke-width:1.5px,color:#f8fafc;",
        "    classDef reactor fill:#1e1b4b,stroke:#a78bfa,stroke-width:1.5px,color:#f8fafc;",
        "    classDef hx fill:#082f49,stroke:#22d3ee,stroke-width:1.5px,color:#f8fafc;",
        "    classDef column fill:#172554,stroke:#60a5fa,stroke-width:1.5px,color:#f8fafc;",
        "    classDef cut fill:#292524,stroke:#f97316,stroke-width:1.5px,stroke-dasharray:5 3,color:#fed7aa;",
        "    classDef recycle fill:#1e293b,stroke:#facc15,stroke-width:1.5px,stroke-dasharray:4 3,color:#fef08a;",
        "    classDef terminal fill:#064e3b,stroke:#34d399,stroke-width:1.5px,color:#ecfdf5;",
    ]
    unit_nodes: Dict[str, str] = {}
    for uid, u in fs.units.items():
        if u.kind in LOGICAL:
            continue
        nid = u.key
        unit_nodes[uid] = nid
        lbl = f"{_mermaid_text(u.tag)}<br/><i>{_mermaid_text(u.kind)}</i>"
        if u.kind in PASSTHROUGH:
            lines.append(f'    {nid}{{{{"{lbl}"}}}}:::recycle')
        elif u.tag in cut_tags or not has_handler(fs, u):
            lines.append(f'    {nid}["{lbl} (cut)"]:::cut')
        elif u.kind in COLUMN_KINDS:
            lines.append(f'    {nid}[("{lbl}")]:::column')
        elif u.kind.startswith("Reactor"):
            lines.append(f'    {nid}[["{lbl}"]]:::reactor')
        elif u.kind in ("HeatExchanger", "Heater", "Cooler"):
            lines.append(f'    {nid}("{lbl}"):::hx')
        else:
            lines.append(f'    {nid}["{lbl}"]:::unit')

    for sid, s in fs.streams.items():
        src = unit_nodes.get(s.source) if s.source else None
        dst = unit_nodes.get(s.sink) if s.sink else None
        if src is None and dst is None:
            continue
        lbl = _mermaid_text(_stream_label(s))
        if src is None:
            fnid = f"feed_{s.key}"
            lines.append(f'    {fnid}(["Feed: {_mermaid_text(s.tag)}"]):::terminal')
            lines.append(f'    {fnid} -->|"{lbl}"| {dst}')
        elif dst is None:
            pnid = f"prod_{s.key}"
            lines.append(f'    {pnid}(["Product: {_mermaid_text(s.tag)}"]):::terminal')
            lines.append(f'    {src} -->|"{lbl}"| {pnid}')
        else:
            is_rec = (s.source in fs.units and fs.units[s.source].kind in PASSTHROUGH) or (
                s.sink in fs.units and fs.units[s.sink].kind in PASSTHROUGH
            )
            arrow = "-.->" if is_rec else "-->"
            lines.append(f'    {src} {arrow}|"{lbl}"| {dst}')
    return "\n".join(lines) + "\n"


def to_dot(fs: Flowsheet, conversion: Optional[Conversion] = None) -> str:
    """Export a DWSIM flowsheet as a Graphviz DOT digraph."""
    cut_tags = set(conversion.cut_units) if conversion is not None else set()
    lines = [
        f'digraph "{_dot_text(fs.name)}" {{',
        '  rankdir=LR;',
        '  graph [bgcolor="#0b1120", fontname="Helvetica", pad="0.4"];',
        '  node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=10, color="#38bdf8", fillcolor="#0f172a", fontcolor="#f8fafc"];',
        '  edge [fontname="Helvetica", fontsize=9, color="#94a3b8", fontcolor="#cbd5e1"];',
    ]
    unit_nodes: Dict[str, str] = {}
    for uid, u in fs.units.items():
        if u.kind in LOGICAL:
            continue
        nid = u.key
        unit_nodes[uid] = nid
        label = f"{_dot_text(u.tag)}\\n({_dot_text(u.kind)})"
        extra = ""
        if u.kind in PASSTHROUGH:
            extra = ', style="dashed,filled", color="#facc15", fillcolor="#1e293b"'
        elif u.tag in cut_tags or not has_handler(fs, u):
            extra = ', style="dashed,filled", color="#f97316", fillcolor="#292524"'
        lines.append(f'  "{nid}" [label="{label}"{extra}];')

    for sid, s in fs.streams.items():
        src = unit_nodes.get(s.source) if s.source else None
        dst = unit_nodes.get(s.sink) if s.sink else None
        if src is None and dst is None:
            continue
        lbl = _dot_text(_stream_label(s))
        if src is None:
            fnid = f"feed_{s.key}"
            lines.append(f'  "{fnid}" [shape=oval, color="#34d399", fillcolor="#064e3b", label="Feed: {_dot_text(s.tag)}"];')
            lines.append(f'  "{fnid}" -> "{dst}" [label="{lbl}"];')
        elif dst is None:
            pnid = f"prod_{s.key}"
            lines.append(f'  "{pnid}" [shape=oval, color="#34d399", fillcolor="#064e3b", label="Product: {_dot_text(s.tag)}"];')
            lines.append(f'  "{src}" -> "{pnid}" [label="{lbl}"];')
        else:
            lines.append(f'  "{src}" -> "{dst}" [label="{lbl}"];')
    lines.append("}")
    return "\n".join(lines) + "\n"


def to_html_report(fs: Flowsheet, conversion: Optional[Conversion] = None,
                   validation=None) -> str:
    """Build a self-contained HTML report for a converted/validated DWSIM flowsheet."""
    if validation is not None and conversion is not None:
        return validation.to_html(conversion)
    esc = html.escape
    title = f"dwsim2idaes Report — {fs.source_file or fs.name}"
    n_units = len(conversion.units) if conversion else len(fs.units)
    n_cut = len(conversion.cut_units) if conversion else 0
    model_name = (", ".join(spec["model"] for spec in conversion.thermo_packages.values())
                  if conversion else ", ".join(p.kind for p in fs.packages.values()))
    status_badge = "Converted"
    status_color = "#0284c7"
    if validation is not None:
        status_badge = f"{validation.status} ({validation.seconds:.2f} s)"
        status_color = "#15803d" if validation.optimal else "#dc2626"

    kpi_cards = [
        ("Units Converted", f"{n_units}" + (f" ({n_cut} cut)" if n_cut else "")),
        ("Compounds", str(len(conversion.thermo["components"]) if conversion else len(fs.compounds))),
        ("Property Model", model_name),
        ("Solve Status", status_badge),
    ]
    if validation is not None and validation.summary:
        s = validation.summary
        kpi_cards.append(("Max |ΔT|", f"{s.get('max_abs_dT_K', float('nan')):.3g} K"))
        kpi_cards.append(("Max |ΔF|", f"{s.get('max_rel_dF', float('nan')):.2%}"))

    kpi_html = "".join(
        f'<div class="kpi"><div class="kpi-val">{esc(v)}</div><div class="kpi-lbl">{esc(k)}</div></div>'
        for k, v in kpi_cards
    )

    unit_rows = ""
    if conversion is not None:
        for u in conversion.units:
            unit_rows += f"<tr><td>{esc(u.tag)}</td><td><code>{esc(u.kind)}</code></td><td><code>{esc(u.idaes)}</code></td></tr>"
    else:
        for u in fs.units.values():
            unit_rows += f"<tr><td>{esc(u.tag)}</td><td><code>{esc(u.kind)}</code></td><td>—</td></tr>"

    stream_section = ""
    if validation is not None and validation.streams:
        srows = ""
        for r in validation.streams:
            cls = "feed" if r["is_feed"] else ("ok" if abs(r["dT"]) <= 1.0 and abs(r["dF_rel"]) <= 0.01 else "warn")
            tag = r["stream"] + (" (feed)" if r["is_feed"] else "")
            srows += (
                f'<tr class="{cls}">'
                f'<td>{esc(tag)}</td>'
                f'<td>{r["T_dwsim"]:.2f}</td><td>{r["T_idaes"]:.2f}</td><td>{r["dT"]:+.3f}</td>'
                f'<td>{r["P_dwsim"]/1e5:.3f}</td><td>{r["P_idaes"]/1e5:.3f}</td>'
                f'<td>{r["F_dwsim"]:.4g}</td><td>{r["F_idaes"]:.4g}</td>'
                f'<td>{r["vf_dwsim"]:.4f}</td><td>{r["vf_idaes"]:.4f}</td>'
                f'<td>{r["dx_max"]:.2e}</td></tr>'
            )
        stream_section = f"""
        <h2>Stream Comparison (DWSIM vs IDAES/IPOPT)</h2>
        <table>
          <thead><tr>
            <th>Stream</th><th>T DWSIM (K)</th><th>T IDAES (K)</th><th>ΔT (K)</th>
            <th>P DWSIM (bar)</th><th>P IDAES (bar)</th>
            <th>F DWSIM (mol/s)</th><th>F IDAES (mol/s)</th>
            <th>VF DW</th><th>VF ID</th><th>max |Δx|</th>
          </tr></thead>
          <tbody>{srows}</tbody>
        </table>
        """

    duty_section = ""
    if validation is not None and validation.duties:
        drows = ""
        for d in validation.duties:
            rel_s = f"{d['rel']:+.2%}" if math.isfinite(d["rel"]) else "—"
            drows += (
                f"<tr><td>{esc(d['unit'])}</td><td><code>{esc(d['kind'])}</code></td>"
                f"<td>{d['dwsim_W']:.6g}</td><td>{d['idaes_W']:.6g}</td><td>{rel_s}</td></tr>"
            )
        duty_section = f"""
        <h2>Unit Duties &amp; Mechanical Power</h2>
        <table>
          <thead><tr><th>Unit</th><th>Quantity</th><th>DWSIM (W)</th><th>IDAES (W)</th><th>Rel. Dev.</th></tr></thead>
          <tbody>{drows}</tbody>
        </table>
        """

    notes_section = ""
    if conversion is not None and conversion.notes:
        items = "".join(f"<li>{esc(n)}</li>" for n in conversion.notes)
        notes_section = f"<h2>Conversion Notes</h2><ul>{items}</ul>"

    mermaid_src = esc(to_mermaid(fs, conversion=conversion))

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{esc(title)}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
         background: #0b1120; color: #e2e8f0; margin: 0; padding: 32px; line-height: 1.55; }}
  .wrap {{ max-width: 1120px; margin: 0 auto; }}
  h1 {{ margin: 0 0 6px; font-size: 26px; color: #f8fafc; }}
  h2 {{ margin: 28px 0 12px; font-size: 18px; color: #38bdf8; border-bottom: 1px solid #1e293b; padding-bottom: 6px; }}
  .sub {{ color: #94a3b8; margin-bottom: 20px; }}
  .badge {{ display: inline-block; padding: 3px 10px; border-radius: 6px; background: {status_color}; color: #fff; font-size: 13px; font-weight: 600; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 12px; margin: 18px 0 24px; }}
  .kpi {{ background: #111c33; border: 1px solid #1e293b; border-radius: 10px; padding: 14px 16px; }}
  .kpi-val {{ font-size: 20px; font-weight: 700; color: #f8fafc; }}
  .kpi-lbl {{ font-size: 12px; color: #94a3b8; margin-top: 4px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; background: #0f172a; border-radius: 8px; overflow: hidden; }}
  th, td {{ padding: 8px 10px; border-bottom: 1px solid #1e293b; text-align: right; }}
  th:first-child, td:first-child, th:nth-child(2), td:nth-child(2) {{ text-align: left; }}
  th {{ background: #1e293b; color: #cbd5e1; font-weight: 600; }}
  tr.ok td:nth-child(4) {{ color: #34d399; }}
  tr.warn td:nth-child(4) {{ color: #fb923c; font-weight: 600; }}
  tr.feed td {{ color: #94a3b8; }}
  pre {{ background: #0f172a; border: 1px solid #1e293b; border-radius: 8px; padding: 14px; overflow-x: auto; font-size: 12px; color: #bae6fd; }}
  code {{ font-family: 'SF Mono', Menlo, Consolas, monospace; color: #7dd3fc; }}
  ul {{ color: #cbd5e1; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>{esc(title)}</h1>
  <div class="sub">DWSIM {esc(fs.dwsim_version or "unknown")} &nbsp;·&nbsp; <span class="badge">{esc(status_badge)}</span></div>
  <div class="kpis">{kpi_html}</div>
  <h2>Unit Operation Mapping</h2>
  <table>
    <thead><tr><th>DWSIM Tag</th><th>DWSIM Class</th><th>IDAES Model</th></tr></thead>
    <tbody>{unit_rows}</tbody>
  </table>
  {stream_section}
  {duty_section}
  {notes_section}
  <h2>Flowsheet Topology (Mermaid)</h2>
  <pre>{mermaid_src}</pre>
</div>
</body>
</html>
"""

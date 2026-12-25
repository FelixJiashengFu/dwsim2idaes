"""Synthetic flowsheets with a distillation column, as DWSIM and ChemSep save them.

    FEED -> PREHEAT -> S1 -> COLUMN -> DIST -> COOLER -> COLD
                                    -> BOT

Ethanol/water, 8 stages, total condenser. As in ``fixture.py`` nothing here comes from DWSIM
or ChemSep: the stage profiles in ``column_profiles.json`` are converged solutions of
``column.MeshColumn``, written by running this file (needs IPOPT)::

    PYTHONPATH=src:tests python tests/column_fixture.py
"""
from __future__ import annotations

import base64
import json
import os

import fixture

HERE = os.path.dirname(os.path.abspath(__file__))
STORE = os.path.join(HERE, "column_profiles.json")
NAMES = ("Ethanol", "Water")
N, FEED_STAGE, P = 8, 5, 101325.0
FLOW, Z = 10.0, {"Ethanol": 0.30, "Water": 0.70}
REFLUX, BOTTOMS = 2.0, 6.5
NRTL_J_MOL = (-458.7, 5574.5, 0.3031)        # A12, A21 in J/mol as ChemSep writes them, alpha
# ln K = model + a + b (1/T - 1/Tm): stands for ChemSep's vapour pressures, which differ from DWSIM's
K_OFFSET = {"Ethanol": (0.020, 150.0), "Water": (-0.015, -90.0)}


def profile(kind: str) -> dict:
    with open(STORE, encoding="utf-8") as fh:
        return json.load(fh)[kind]


def _flowsheet_parts(p, column, bottoms_shift=0.0, distillate_vapor=0.0):
    """Streams and units around the column; ``p`` is the stored profile."""
    dist = {n: v for n, v in zip(NAMES, p["x"][0])}
    bot = {n: v for n, v in zip(NAMES, p["x"][-1])}
    D, B = p["distillate"], p["liquid"][-1]
    s = fixture.stream
    streams = [
        s("MAT-feed", "FEED", 320.0, P, FLOW, Z, 0.0),
        s("MAT-s1", "S1", p["feed_temperature"], P, FLOW, Z, 0.0),
        s("MAT-dist", "DIST", p["temperature"][0], P, D, dist, distillate_vapor),
        s("MAT-bot", "BOT", p["temperature"][-1] + bottoms_shift, P, B, bot, 0.0),
        s("MAT-cold", "COLD", 310.0, P, D, dist, 0.0),
    ]
    units = [
        fixture.unit("HT-1", "PREHEAT", "Heater", ["MAT-feed"], ["MAT-s1"], CalcMode="OutletTemperature",
                     OutletTemperature=p["feed_temperature"], DeltaP=0.0, Eficiencia=100),
        column,
        fixture.unit("CL-1", "COOLER", "Cooler", ["MAT-dist"], ["MAT-cold"], CalcMode="OutletTemperature",
                     OutletTemperature=310.0, DeltaP=0.0, Eficiencia=100),
    ]
    return streams, units


def _braces(values):
    return "{" + "; ".join(repr(float(v)) for v in values) + "}"


def native(path, cls="DistillationColumn", specs=None, profile_edit=None, results=True, package="Raoult",
           bottoms_shift=0.0, around=None, **params):
    """The plant with DWSIM's own column.

    ``specs`` overrides ``{"C": (type, value, unit, compound), "R": ...}``; ``around(streams, units)``
    may change the flowsheet around the column.
    """
    p = profile("native")
    if profile_edit:
        profile_edit(p)
    kw = dict(CondenserType="Total_Condenser", NumberOfStages=N, CondenserDuty=-p["condenser_duty"] / 1e3,
              ReboilerDuty=-p["reboiler_duty"] / 1e3)       # DWSIM: heat removed > 0, heat added < 0
    kw.update(params)
    unit = fixture.unit("DC-1", "COLUMN", cls, ["MAT-s1"], ["MAT-dist", "MAT-bot"], **kw)
    streams, units = _flowsheet_parts(p, unit, bottoms_shift)
    if around:
        around(p, streams, units)
    tree = fixture.build_xml(streams, units, compounds=NAMES, package=package)
    obj = next(o for o in tree.getroot().find("SimulationObjects") if o.findtext("Name") == "DC-1")

    sub = fixture._sub
    stages = sub(obj, "Stages")
    for j in range(N):
        st = sub(stages, "Stage")
        sub(st, "Name", "Condenser" if j == 0 else "Reboiler" if j == N - 1 else f"Stage{j}")
        sub(st, "ID", f"stage-{j}")
        sub(st, "P", P)
        sub(st, "T", p["temperature"][j])
        sub(st, "Efficiency", 1)
    ms = sub(obj, "MaterialStreams")
    for sid, role, phase, stage in (("MAT-dist", "Distillate", "L", ""), ("MAT-bot", "BottomsLiquid", "L", ""),
                                    ("MAT-s1", "Feed", "B", f"stage-{FEED_STAGE - 1}")):
        m = sub(ms, "MaterialStream", ID=sid + "-info")
        for tag, text in (("StreamID", sid), ("StreamPhase", phase), ("StreamBehavior", role), ("AssociatedStage", stage)):
            sub(m, tag, text)
    table = {"C": ("Stream_Ratio", REFLUX, "", ""), "R": ("Product_Molar_Flow_Rate", BOTTOMS * 3.6, "kmol/h", "")}
    table.update(specs or {})
    sp = sub(obj, "Specs")
    for sid, (kind, value, unit_, comp) in table.items():
        e = sub(sp, "Spec", ID=sid)
        for tag, text in (("SType", kind), ("SpecValue", value), ("SpecUnit", unit_), ("ComponentID", comp)):
            sub(e, tag, text)
    if results:
        r = sub(obj, "Results")
        sub(r, "compids", ",".join(NAMES))
        sub(r, "Tf", _braces(p["temperature"]))
        sub(r, "Vf", _braces([5e-4] + p["vapor"][1:]))       # DWSIM's placeholder above a total condenser
        sub(r, "Lf", _braces(p["liquid"]))
        sub(r, "VSSf", _braces([0.0] * N))
        sub(r, "LSSf", _braces([p["distillate"]] + [0.0] * (N - 1)))
        for tag, rows in (("xf", p["x"]), ("yf", p["y"]),
                          ("Kf", [[b / a for a, b in zip(x, y)] for x, y in zip(p["x"], p["y"])])):
            e = sub(r, tag)
            for row in rows:
                sub(e, "data", _braces(row))
    tree.write(str(path), encoding="utf-8", xml_declaration=True)
    return str(path)


def recycle(path, makeup=0.0):
    """Half of the bottoms goes back to the preheater; ``makeup`` mol/s of water vanish in the stored results."""
    def around(p, streams, units):
        s = {q["tag"]: q for q in streams}
        bot, half = s["BOT"], 0.5 * s["BOT"]["F"]
        back = {n: half * v for n, v in bot["z"].items()}
        fresh = {n: FLOW * Z[n] - back[n] for n in NAMES}
        fresh["Water"] += makeup
        total = sum(fresh.values())
        s["FEED"].update(F=total, z={n: v / total for n, v in fresh.items()})
        for sid, tag in (("MAT-purge", "PURGE"), ("MAT-to", "TO"), ("MAT-back", "BACK")):
            streams.append(fixture.stream(sid, tag, bot["T"], P, half, bot["z"], 0.0))
        streams.append(fixture.stream("MAT-mix", "MIXED", 335.0, P, FLOW, Z, 0.0))
        next(u for u in units if u["tag"] == "PREHEAT")["inlets"] = ["MAT-mix"]
        units += [fixture.unit("MX-1", "MIX", "Mixer", ["MAT-feed", "MAT-back"], ["MAT-mix"], PressureCalculation="Minimum"),
                  fixture.unit("SP-1", "SPLIT", "Splitter", ["MAT-bot"], ["MAT-purge", "MAT-to"],
                               OperationMode="SplitRatios", Ratios=[0.5, 0.5]),
                  fixture.unit("RE-1", "REC", "Recycle", ["MAT-to"], ["MAT-back"])]
    return native(path, around=around)


# ---------------------------------------------------------------------------
# ChemSep's text
# ---------------------------------------------------------------------------
def _record(title, stage, flow, T, vf, z, y=None, x=None):
    lines = [f"[{title}]", "", f"            {stage} Stage Number", f"  {flow / 1e3:.13E} Flow rate",
             f"  {T:.13E} Temperature [K]", f"  {P:.13E} Pressure [Pa]", "  0.0000000000000E+00 Enthalpy [J/kmol]",
             f"  {vf:.13E} Vapour fraction [-]"]
    for block in (z, y, x):
        if block:
            lines += [f"  {v:.13E} Mole fraction of component    {i + 1}" for i, v in enumerate(block)]
            lines.append(f"  {flow / 1e3:.13E} Flow rate")   # the phase flows repeat this label
    return lines + [""]


def _table(title, rows):
    """Compositions in blocks of five stages, one row per component."""
    lines = [f"[{title}]", ""]
    for first in range(0, len(rows), 5):
        part = rows[first:first + 5]
        lines += [f" Component     Mole fractions on stages: {first + 1:8d} to {first + len(part):2d}", ""]
        for i in range(len(NAMES)):
            lines.append(f"  {i + 1:10d}  " + "  ".join(f"{row[i]:.9E}" for row in part))
        lines.append("")
    return lines


def chemsep_text(p, operation="2 Operation Column", kind="1 Operation kind Simple Distillation", k_model="4 K model DECHEMA",
                 reactions=0, condenser_spec=("1", REFLUX, None), reboiler_spec=("4", BOTTOMS / 1e3, None),
                 unit="J/mol", results=True, feed="split"):
    """The parts of a ChemSep file that ``chemsep.parse`` reads."""
    scale = {"J/mol": 1.0, "cal/mol": 1 / 4.184, "K": 1 / 8.314462618}[unit]
    a12, a21, alpha = NRTL_J_MOL

    def spec(title, s):
        code, value, comp = s
        out = [f"[{title}]", f"{code} Type something", f"{value!r} Value Q{title.lower()}"]
        if comp:
            out.append(f"{comp} 1st comp.")
        # the lines of the initial guess repeat the label
        return out + ["4 Type Initial guess", "0.001 Initialization guess", ""]

    L = ["[ChemSep]", "Version=7.41", "", "[Cape-Open]", "unitname=COLUMN", f"{len(NAMES)} components"]
    for n in NAMES:
        L += [n, fixture.COMPOUNDS[n]["CAS_Number"], fixture.COMPOUNDS[n]["Molar_Weight"] + " Mw"]
    L += ["1 thermo", "", "[Units]", "Temperature=K", f"Interaction parameter={unit}", "",
          "[Operation]", operation, kind, "1 Condenser Total (Liquid product)", "1 Reboiler Partial (Liquid product)",
          f"{N} Stages", "1 Feed stages", "0 Sidestream stages", "0 Pumparound stages", "",
          "[Thermodynamics]", k_model, "6 1 Activity coefficient NRTL", "*  UNIQUAC model *", "*  Cubic EOS *", "",
          "[Enthalpy]", "2 Enthalpy Ideal", "1 Enthalpy reference state Vapour", "1 Formation enthalpies Excluded", "",
          "[NRTL Data]", "      i      j          Aij          Aji          aij  Component Component",
          "      1      2            *            *            *  Ethanol/Water", "",
          "[Reaction data]", f"{reactions} Number of reactions", "",
          "[Heaters/Coolers]", "0 Number", "0 Column duty Qcolumn", "",
          "[Efficiencies]", "1 Default efficiency", "0 Number", "",
          "[Feeds]", "1 Number", f"{FEED_STAGE} Stage Feed1{{{feed}}}", ""]
    L += spec("Condenser", condenser_spec) + spec("Reboiler", reboiler_spec)
    if not results:
        return "\n".join(L) + "\n"
    L += ["[Results]", "  1 Converged", "", "[Profiles]", "",
          " Stage  Temperature      Pressure     Vapour Flow     Liquid Flow   Duties", ""]
    for j in range(N):
        v = p["distillate"] if j == 0 else p["vapor"][j]     # ChemSep prints the distillate as V1
        q = p["condenser_duty"] if j == 0 else p["reboiler_duty"] if j == N - 1 else 0.0
        L.append(f"{j + 1:4d} {p['temperature'][j]:.6f} {P:.6E} {v / 1e3:.9E} {p['liquid'][j] / 1e3:.9E} {q:.8E}")
    L += ["", "[Enthalpies/Entropies]", "", " Stage  Vap.Enthalpy    Liq.Enthalpy", ""]
    L += [f"{j + 1:4d} {hv * 1e3:.8E} {hl * 1e3:.8E} 0.0 0.0" for j, (hv, hl) in enumerate(zip(p["h_vapor"], p["h_liquid"]))]
    L += [""] + _table("Vapour phase compositions", p["y"]) + _table("Liquid phase compositions", p["x"])
    L += _table("K-values", [[b / a for a, b in zip(x, y)] for x, y in zip(p["x"], p["y"])])
    L += ["[Condenser Heat Duty]", f" {p['condenser_duty']:.9E} Duty [J/s]", "",
          "[Reboiler Heat Duty]", f" {p['reboiler_duty']:.9E} Duty [J/s]", ""]
    z = [Z[n] for n in NAMES]
    L += _record("Feed stream 1", FEED_STAGE, FLOW, p["feed_temperature"], 0.0, z)
    L += _record("Reflashed Feed stream 1", FEED_STAGE, FLOW, p["feed_temperature"], 0.0, z)
    L += _record("Top product", 1, p["distillate"], p["temperature"][0], 0.0, p["x"][0])
    L += _record("Bottom product", N, p["liquid"][-1], p["temperature"][-1], 0.0, p["x"][-1])
    # pairs that ChemSep estimated are listed only here
    L += ["[Applied NRTL Data]", "      i      j          Aij          Aji          aij",
          f"      1      2   {a12 * scale:.7E}   {a21 * scale:.7E}   {alpha:.7E}  * Ethanol/Water", "", "[End of Results]"]
    return "\n".join(L) + "\n"


def chemsep(path, profile_edit=None, text=None, distillate_vapor=0.0, **kw):
    """The plant with a ChemSep column."""
    p = profile("chemsep")
    if profile_edit:
        profile_edit(p)
    body = text if text is not None else chemsep_text(p, **kw)
    data = base64.b64encode(b"\x00\x01head" + body.replace("\n", "\r\n").encode("latin-1")).decode()
    unit = fixture.unit("CO-1", "COLUMN", "CapeOpenUO", ["MAT-s1"], ["MAT-dist", "MAT-bot"], PersistedData=data)
    streams, units = _flowsheet_parts(p, unit, distillate_vapor=distillate_vapor)
    a12, a21, alpha = NRTL_J_MOL
    cal = 1.98721 / 8.314462618
    nrtl = {NAMES: dict(A12=a12 * cal, A21=a21 * cal, B12=0.0, B21=0.0, C12=0.0, C21=0.0, alpha12=alpha)}
    return fixture.write(path, streams, units, compounds=NAMES, package="NRTL", nrtl=nrtl)


# ---------------------------------------------------------------------------
# writing column_profiles.json
# ---------------------------------------------------------------------------
def solve_profile(kind: str, efficiency: float = 1.0) -> dict:
    """Solve the column with ``MeshColumn`` from a straight-line start."""
    import tempfile

    import pyomo.environ as pyo
    from idaes.core import FlowsheetBlock
    from idaes.models.properties.modular_properties import GenericParameterBlock

    from dwsim2idaes import read_flowsheet, runtime as rt
    from dwsim2idaes.column import MeshColumn, column_property_config
    from dwsim2idaes.ir import PropertyPackage
    from dwsim2idaes.thermo import R_CAL, thermo_spec

    with tempfile.TemporaryDirectory() as tmp:
        fs = read_flowsheet(fixture.ethanol_water_flash(os.path.join(tmp, "f.dwxmz")))
    spec = thermo_spec(fs, PropertyPackage(id="", kind="Raoult"), NAMES)
    column = {}
    if kind == "chemsep":
        a12, a21, alpha = (v * f for v, f in zip(NRTL_J_MOL, (R_CAL / 8.314462618, R_CAL / 8.314462618, 1.0)))
        spec["column_liquid"] = {"activity": "nrtl", "enthalpy": "ideal", "nrtl": {"Ethanol|Water": dict(
            A12=a12, A21=a21, B12=0.0, B21=0.0, C12=0.0, C21=0.0, alpha12=alpha)}}
        column = {"k_correction": K_OFFSET, "k_correction_temperature": 360.0}
    D = FLOW - BOTTOMS
    w = [j / (N - 1) for j in range(N)]
    x = [[0.6 * (1 - a) + 0.05 * a, 0.4 * (1 - a) + 0.95 * a] for a in w]
    y = [[0.7 * (1 - a) + 0.15 * a, 0.3 * (1 - a) + 0.85 * a] for a in w]
    column.update(
        tag="COLUMN", components=list(NAMES), pressure=[P] * N, condenser="total", reboiler="partial", energy="enthalpy",
        efficiency=efficiency, side_draws={},
        feeds={"feed_1": {"stage": FEED_STAGE, "split": "stage", "inlet": "port", "flow": FLOW, "z": Z}},
        products={"distillate": {"stage": 1, "phase": "Liq"}, "bottoms": {"stage": N, "phase": "Liq"}},
        specs=[{"section": "condenser", "type": "ratio", "value": REFLUX, "component": None},
               {"section": "reboiler", "type": "product_flow", "value": BOTTOMS, "component": None}],
        profile={"temperature": [352.0 + 20.0 * a for a in w], "vapor": [0.0] + [D * (REFLUX + 1)] * (N - 1),
                 "liquid": [D * REFLUX] * (FEED_STAGE - 1) + [D * REFLUX + FLOW] * (N - FEED_STAGE) + [BOTTOMS],
                 "distillate": D, "x": x, "y": y})
    m = pyo.ConcreteModel()
    m.fs = FlowsheetBlock(dynamic=False)
    m.fs.liq = GenericParameterBlock(**column_property_config(spec, "Liq"))
    m.fs.vap = GenericParameterBlock(**column_property_config(spec, "Vap"))
    m.fs.col = MeshColumn(liquid_package=m.fs.liq, vapor_package=m.fs.vap, column=column,
                          port_packages=dict.fromkeys(("feed_1", "distillate", "bottoms"), m.fs.liq))
    c = m.fs.col
    c.pressure_top.fix(P)
    c.reflux_ratio.fix(REFLUX)
    c.bottoms_flow.fix(BOTTOMS)
    if efficiency != 1.0:
        c.efficiency.fix(efficiency)
    T_feed = 345.0
    rt.fix_feed(c.feed_1, flow_mol=FLOW, temperature=T_feed, pressure=P, mole_frac=Z)
    assert rt.dof(m) == 0
    c.initialize()
    v = pyo.value
    stages = list(c.stages)
    return {
        "feed_temperature": T_feed, "distillate": v(c.distillate_liquid),
        "temperature": [v(c.temperature[j]) for j in stages], "vapor": [v(c.flow_vapor[j]) for j in stages],
        "liquid": [v(c.flow_liquid[j]) for j in stages], "x": [[v(c.x[j, n]) for n in NAMES] for j in stages],
        "y": [[v(c.y[j, n]) for n in NAMES] for j in stages],
        "y_star": [[v(c._fugacity(c.liquid[j], n)) / P for n in NAMES] for j in stages],
        "condenser_duty": v(c.condenser_duty[0]), "reboiler_duty": v(c.reboiler_duty[0]),
        "h_vapor": [v(c.vapor[j].enth_mol_phase["Vap"]) for j in stages],
        "h_liquid": [v(c.liquid[j].enth_mol_phase["Liq"]) for j in stages]}


if __name__ == "__main__":
    def digits(o):
        if isinstance(o, dict):
            return {k: digits(q) for k, q in o.items()}
        return [digits(q) for q in o] if isinstance(o, list) else float(f"{o:.9g}")
    with open(STORE, "w", encoding="utf-8") as out:
        json.dump({k: {q: w for q, w in digits(solve_profile(k)).items() if q != "y_star"} for k in ("native", "chemsep")}, out, indent=1)
        out.write("\n")
    print("wrote", STORE)

"""Read the column that ChemSep saves inside a DWSIM file.

ChemSep plugs into DWSIM as a CAPE-OPEN unit operation (``CapeOpenUO``). DWSIM stores its
state as base64 in ``PersistedData``; inside is ChemSep's own INI-like text with the column
specification, the thermodynamic model with its parameters, and the converged stage
profile. This module turns that text into plain data in SI units (K, Pa, mol/s, W, J/mol)
and knows nothing about IDAES.

A section may occur more than once, because results are appended to the input: the last one
is the current one. The interaction parameters are the exception: pairs that ChemSep
estimates itself are listed only in the ``[Applied ...]`` tables among the results.
"""
from __future__ import annotations

import base64
import binascii
import math
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

R_GAS = 8.314462618  # J/mol/K

_MARKER = b"[ChemSep]"

CONDENSERS = {"1": "total", "3": "partial", "4": "partial_mixed", "5": "none"}
REBOILERS = {"1": "partial", "2": "total_vapor", "3": "total_liquid", "5": "none"}

# condenser/reboiler specification codes -> our names (see column.SPEC_TYPES)
SPEC_CODES = {
    "1": "ratio",                 # reflux ratio L/D, boilup ratio V/B
    "2": "duty",                  # W into the column
    "3": "temperature",           # K
    "4": "product_flow",          # mol/s
    "5": "internal_flow",         # reflux or boilup flow, mol/s
    "7": "mole_fraction",         # of one component in the product
    "8": "recovery",              # of one component: product / combined feeds
    "9": "feed_fraction",         # product / combined feeds
}

K_MODELS = {"1": "raoult", "2": "eos", "3": "gamma_phi", "4": "dechema", "5": "chao_seader",
            "7": "liquid_liquid", "10": "relative_volatility"}
ACTIVITY_MODELS = {"*": "ideal", "1": "ideal", "5": "wilson", "6": "nrtl", "7": "uniquac", "8": "unifac",
                   "11": "modified_unifac"}
VAPORS = {"*": "ideal gas", "1": "ideal gas", "2": "virial", "3": "cubic"}      # with the gamma-phi model only
CUBICS = {"3": "SRK", "5": "PR", "8": "PR78"}
_CUBIC_SECTIONS = {"SRK": "Soave-RK Data", "PR": "Peng-Robinson 76 Data", "PR78": "Peng-Robinson 78 Data"}
ENTHALPIES = {"1": "none", "2": "ideal", "3": "excess", "4": "SRK", "6": "PR", "9": "PR78"}

# J/mol per unit of an interaction parameter
_BIP_UNITS = {"J/mol": 1.0, "J/gmol": 1.0, "kJ/kmol": 1.0, "J/kmol": 1e-3, "kJ/mol": 1e3,
              "cal/mol": 4.184, "cal/gmol": 4.184, "K": R_GAS}


class ChemSepError(Exception):
    """The block is damaged or holds something this reader does not know."""


@dataclass
class Feed:
    stage: int                         # 1-based
    split: str                         # "split": vapour to the stage above; "split-below"/"not-split": all on the stage
    flow: float                        # mol/s
    temperature: float
    pressure: float
    vapor_fraction: float
    enthalpy: float                    # J/mol
    z: List[float]
    y: Optional[List[float]] = None    # phase compositions if ChemSep found two phases
    x: Optional[List[float]] = None
    # the same feed after the adiabatic flash to the stage pressure
    flash_temperature: Optional[float] = None
    flash_vapor_fraction: Optional[float] = None
    flash_y: Optional[List[float]] = None
    flash_x: Optional[List[float]] = None


@dataclass
class Product:
    stage: int
    phase: str                         # "Liq" or "Vap"
    flow: float
    temperature: float
    pressure: float
    vapor_fraction: float
    z: List[float]


@dataclass
class ChemSepColumn:
    version: str = ""
    names: List[str] = field(default_factory=list)
    cas: List[str] = field(default_factory=list)
    own_thermo: bool = True            # False: DWSIM's property package was used
    operation: str = ""                # first field of [Operation]: 1 flash, 2 column
    kind: str = ""                     # operation kind: 1 simple distillation, 8 extractor, ...
    n_stages: int = 0
    condenser: str = "none"
    reboiler: str = "none"
    subcooling: float = 0.0            # K, of the reflux or the bottoms; superheating of the boilup
    condenser_spec: Optional[Tuple[str, float, Optional[int]]] = None   # (type, value, component index)
    reboiler_spec: Optional[Tuple[str, float, Optional[int]]] = None
    efficiency: float = 1.0
    n_efficiencies: int = 0            # stages with an own efficiency
    n_reactions: int = 0
    n_heaters: int = 0
    column_duty: float = 0.0
    n_pumparounds: int = 0
    interconnected: bool = False
    converged: bool = False
    k_model: str = ""
    activity: str = ""
    cubic: str = ""
    vapor_model: str = "ideal gas"
    uniquac_q_prime: bool = False
    enthalpy: str = ""
    bip: Dict[str, Dict[Tuple[int, int], List[float]]] = field(default_factory=dict)   # J/mol
    unifac: Optional[dict] = None
    feeds: List[Feed] = field(default_factory=list)
    top: Optional[Product] = None
    bottom: Optional[Product] = None
    sides: List[Product] = field(default_factory=list)
    # stage profile, one entry per stage
    temperature: List[float] = field(default_factory=list)
    pressure: List[float] = field(default_factory=list)
    vapor: List[float] = field(default_factory=list)          # vapour leaving the stage, mol/s
    liquid: List[float] = field(default_factory=list)
    x: List[List[float]] = field(default_factory=list)
    y: List[List[float]] = field(default_factory=list)
    k_values: List[List[float]] = field(default_factory=list)
    h_vapor: List[float] = field(default_factory=list)        # J/mol
    h_liquid: List[float] = field(default_factory=list)
    condenser_duty: float = float("nan")                      # W into the column
    reboiler_duty: float = float("nan")

    @property
    def has_profile(self) -> bool:
        return bool(self.temperature)


# ---------------------------------------------------------------------------
# text level
# ---------------------------------------------------------------------------
def extract(persisted: Optional[str]) -> Optional[str]:
    """ChemSep's text from a ``PersistedData`` element, or None for another CAPE-OPEN unit."""
    raw = "".join((persisted or "").split())
    if not raw:
        return None
    try:
        data = base64.b64decode(raw + "=" * (-len(raw) % 4))
    except (binascii.Error, ValueError):
        return None
    start = data.find(_MARKER)
    if start < 0:
        return None
    return data[start:].decode("latin-1").replace("\r\n", "\n").replace("\r", "\n")


def _number(text: str) -> Optional[float]:
    try:
        v = float(text.replace("D", "E").replace("d", "e"))
    except ValueError:
        return None
    return v if math.isfinite(v) else None


def _sections(text: str) -> List[Tuple[str, List[str]]]:
    out: List[Tuple[str, List[str]]] = []
    for line in text.split("\n"):
        m = re.match(r"^\[([^\]]+)\]\s*$", line)
        if m:
            out.append((m.group(1).strip(), []))
        elif out:
            out[-1][1].append(line)
    return out


def _last(sections, name: str) -> Optional[List[str]]:
    body = None
    for n, b in sections:
        if n.lower() == name.lower():
            body = b
    return body


def _field(body: Optional[List[str]], label: str, default: str = "") -> str:
    """The value in front of ``label`` (ChemSep writes ``value label``)."""
    for line in body or []:
        parts = line.split(None, 1)
        if len(parts) == 2 and parts[1].startswith(label):
            return parts[0]
    return default


def _int(text: str, default: int = 0) -> int:
    v = _number(text)
    return default if v is None else int(v)


def _stage_table(body: Optional[List[str]], n_comp: int, n_stages: int) -> List[List[float]]:
    """Composition tables, printed in blocks of a few stages: rows are components."""
    out = [[0.0] * n_comp for _ in range(n_stages)]
    first = last = None
    for line in body or []:
        m = re.search(r"stages?:?\s*(\d+)\s*to\s*(\d+)", line)
        if m:
            first, last = int(m.group(1)) - 1, int(m.group(2))
            continue
        cells = line.split()
        if first is None or len(cells) != last - first + 1 or not cells[0].isdigit():
            continue
        values = [_number(c) for c in cells[1:]]
        i = int(cells[0]) - 1
        if None in values or not 0 <= i < n_comp or last > n_stages:
            continue
        for k, v in enumerate(values):
            out[first + k][i] = v
    return out


def _state(body: List[str], n_comp: int) -> dict:
    """A ``[... stream k]`` / ``[Top product]`` record: stage, F, T, P, h, s, vapour fraction, compositions."""
    head: Dict[str, float] = {}
    fractions: List[float] = []
    for line in body:
        parts = line.split(None, 1)
        if len(parts) != 2:
            continue
        v = _number(parts[0])
        if "ole fraction of component" in parts[1]:
            fractions.append(v or 0.0)
        elif v is not None:
            # the first line with a label counts; the phase flows below repeat "Flow rate"
            head.setdefault(parts[1].split("[")[0].strip().lower(), v)
    try:
        z = fractions[:n_comp]
        total = sum(z)
        rec = {
            "stage": int(head.get("stage number", head.get("stage", 0))),
            "flow": head["flow rate"] * 1e3, "temperature": head["temperature"],
            "pressure": head["pressure"], "enthalpy": head.get("enthalpy", float("nan")) / 1e3,
            "vapor_fraction": min(max(head.get("vapour fraction", 0.0), 0.0), 1.0),
            "z": [v / total for v in z],
        }
    except (KeyError, ZeroDivisionError) as err:
        raise ChemSepError(f"incomplete stream record ({err})") from err
    if len(z) != n_comp:
        raise ChemSepError("a stream record does not list every component")
    if len(fractions) >= 3 * n_comp:           # two phases: overall, vapour, liquid
        rec["y"], rec["x"] = fractions[n_comp:2 * n_comp], fractions[2 * n_comp:3 * n_comp]
    return rec


def _pairs(sections, key: str, n_values: int) -> Dict[Tuple[int, int], List[float]]:
    """Binary parameters of one model: input table merged with the estimates ChemSep applied."""
    out: Dict[Tuple[int, int], List[float]] = {}
    for name, body in sections:
        if name not in (f"{key} Data", f"Applied {key} Data"):
            continue
        for line in body:
            cells = line.split()
            if len(cells) < 3 or not (cells[0].isdigit() and cells[1].isdigit()):
                continue
            values: List[float] = []
            for c in cells[2:2 + n_values]:
                v = 0.0 if c == "*" else _number(c)
                if v is None:
                    break
                values.append(v)
            pair = (int(cells[0]) - 1, int(cells[1]) - 1)
            old = out.get(pair, [0.0] * n_values)
            if any(values):
                out[pair] = values + old[len(values):]
            else:
                out.setdefault(pair, old)
    return out


def _unifac(body: List[str], n_comp: int) -> dict:
    """Group table of ``[UNIFAC Data]`` or ``[Modified UNIFAC Data]``.

    Returns subgroup data ``R``, ``Q``, ``main`` (index of the main group), the group
    counts ``nu[component][subgroup]`` and the interaction matrices ``a``, ``b``, ``c`` in
    K, 1 and 1/K: ``psi_mn = exp(-(a_mn + b_mn*T + c_mn*T^2)/T)``.
    """
    lines = [ln for ln in body if ln.strip()]
    cells = [ln.split("#")[0].split() for ln in lines]
    try:
        n = int(cells[0][0])
        if n != n_comp:
            raise ChemSepError("the UNIFAC table does not cover every component")
        n_sub = int(cells[1 + n][0])
        rows = range(2 + n, 2 + n + n_sub)
        sub_id = [int(re.search(r"#\s*(\d+)", lines[k]).group(1)) for k in rows]
        r_k, q_k = [float(cells[k][1]) for k in rows], [float(cells[k][2]) for k in rows]
        main_id = [int(cells[k][3]) for k in rows]
        nu = [[0.0] * n_sub for _ in range(n)]
        for row in cells[1:1 + n]:
            v = [int(c) for c in row]
            for gid, count in zip(v[1::2], v[2::2]):
                nu[v[0] - 1][sub_id.index(gid)] += count
    except (IndexError, ValueError, AttributeError) as err:
        raise ChemSepError(f"unreadable UNIFAC table ({err})") from err
    mains = list(dict.fromkeys(main_id))
    size = len(mains)
    mats = {k: [[0.0] * size for _ in range(size)] for k in "ABC"}
    current = None
    for line, row in zip(lines[3 + n + n_sub:], cells[3 + n + n_sub:]):
        if len(row) == 1 and row[0] in mats:
            current = row[0]
        elif current and len(row) == 4:
            # "1 3 98.656 632.22 # 1-11 = ...": the ids behind the # are the main groups
            m = re.search(r"#\s*(\d+)-(\d+)", line)
            if m and int(m.group(1)) in mains and int(m.group(2)) in mains:
                i, j = mains.index(int(m.group(1))), mains.index(int(m.group(2)))
                mats[current][i][j], mats[current][j][i] = float(row[2]), float(row[3])
    return {"R": r_k, "Q": q_k, "main": [mains.index(m) for m in main_id], "nu": nu,
            "a": mats["A"], "b": mats["B"], "c": mats["C"]}


def _spec(body: Optional[List[str]], value_label: str) -> Optional[Tuple[str, float, Optional[int]]]:
    """The specification of a condenser or reboiler. A second Type line belongs to the initial guess."""
    code = None
    for line in body or []:
        m = re.match(r"^\s*(\S+)\s+(Type|Spec)\b", line)
        if m:
            code = m.group(1)
            break
    if code is None or code == "*":
        return None
    kind = SPEC_CODES.get(code)
    if kind is None:
        raise ChemSepError(f"unknown {value_label.lower()} specification code {code}")
    value = _number(_field(body, "Value " + value_label))
    if value is None:
        raise ChemSepError(f"the {value_label.lower()} specification has no value")
    comp = _number(_field(body, "1st comp"))
    if kind in ("mole_fraction", "recovery") and comp is None:
        raise ChemSepError(f"the {value_label.lower()} specification names no component")
    if kind in ("product_flow", "internal_flow"):
        value *= 1e3                                    # kmol/s -> mol/s
    return kind, value, int(comp) - 1 if comp is not None else None


# ---------------------------------------------------------------------------
# the column
# ---------------------------------------------------------------------------
def parse(text: str) -> ChemSepColumn:
    """Parse ChemSep's text. Raises :class:`ChemSepError` for a damaged block."""
    S = _sections(text)
    c = ChemSepColumn()
    c.version = _field_eq(_last(S, "ChemSep"), "Version")

    co = _last(S, "Cape-Open") or []
    for i, line in enumerate(co):
        m = re.match(r"^\s*(\d+)\s+components\s*$", line)
        if m:
            for k in range(int(m.group(1))):
                block = co[i + 1 + 3 * k:i + 4 + 3 * k]
                if len(block) < 3:
                    raise ChemSepError("the component list is cut off")
                c.names.append(block[0].strip())
                c.cas.append(block[1].strip())
            break
    n = len(c.names)
    if not n:
        raise ChemSepError("no component list")
    c.own_thermo = _field(co, "thermo", "1") != "0"

    op = _last(S, "Operation")
    c.operation = _field(op, "Operation")
    c.kind = _field(op, "Operation kind")
    c.n_stages = _int(_field(op, "Stages"))
    c.condenser = CONDENSERS.get(_field(op, "Condenser"), _field(op, "Condenser"))
    c.reboiler = REBOILERS.get(_field(op, "Reboiler"), _field(op, "Reboiler"))
    c.n_pumparounds = _int(_field(op, "Pumparound stages"))
    c.n_reactions = _int(_field(_last(S, "Reaction data"), "Number of reactions"))
    heaters = _last(S, "Heaters/Coolers")
    c.n_heaters = _int(_field(heaters, "Number"))
    c.column_duty = _number(_field(heaters, "Column duty", "0")) or 0.0
    eff = _last(S, "Efficiencies")
    c.efficiency = _number(_field(eff, "Default efficiency", "1")) or 1.0
    c.n_efficiencies = _int(_field(eff, "Number"))
    links = _last(S, "Interconnections")
    c.interconnected = _int(_field(links, "Number")) > 0

    # --- thermodynamics -----------------------------------------------------
    th = _last(S, "Thermodynamics")
    km = _field(th, "K model")
    c.k_model = K_MODELS.get(km, km)
    act = "*"
    for line in th or []:
        m = re.match(r"^\s*(\S+)\s+\S+\s+Activity coefficient", line)
        if m:
            act = m.group(1)
    c.activity = ACTIVITY_MODELS.get(act, act)
    eos = _field(th, "Cubic EOS")
    c.cubic = CUBICS.get(eos, "" if eos in ("", "*") else eos)
    eos = _field(th, "Equation of State", "*")
    c.vapor_model = VAPORS.get(eos, eos)
    c.uniquac_q_prime = _field(th, "UNIQUAC model") == "2"
    en = _last(S, "Enthalpy")
    code = _field(en, "Enthalpy")
    c.enthalpy = ENTHALPIES.get(code, code)
    if c.own_thermo:
        unit = _field_eq(_last(S, "Units"), "Interaction parameter") or "J/mol"
        for key, name, n_par, scaled in (("NRTL", "nrtl", 3, 2), ("UNIQUAC", "uniquac", 2, 2),
                                         ("Wilson", "wilson", 2, 2)):
            if c.activity != name:
                continue
            if unit not in _BIP_UNITS:
                raise ChemSepError(f"unknown unit '{unit}' of the interaction parameters")
            f = _BIP_UNITS[unit]
            c.bip[name] = {p: [v * f if i < scaled else v for i, v in enumerate(vals)]
                           for p, vals in _pairs(S, key, n_par).items()}
            if any(name_ == f"{key}-B Data" and any(_number(x) for ln in body for x in ln.split()[2:4])
                   for name_, body in S):
                raise ChemSepError(f"temperature-dependent {key} parameters")
        if c.k_model == "eos" and c.cubic in _CUBIC_SECTIONS:
            c.bip["kij"] = _pairs(S, _CUBIC_SECTIONS[c.cubic][:-5], 1)
        table = {"unifac": "UNIFAC Data", "modified_unifac": "Modified UNIFAC Data"}.get(c.activity)
        if table:
            body = _last(S, table)
            if body is None:
                raise ChemSepError(f"no [{table}] section")
            c.unifac = _unifac(body, n)

    # --- specifications -----------------------------------------------------
    if c.condenser != "none":
        c.condenser_spec = _spec(_last(S, "Condenser"), "Qcondenser")
    if c.reboiler != "none":
        c.reboiler_spec = _spec(_last(S, "Reboiler"), "Qreboiler")
    c.subcooling = max((abs(_number(_field(_last(S, end), what)) or 0.0) for end in ("Condenser", "Reboiler")
                        for what in ("Subcooling", "Superheating")), default=0.0)

    # --- results --------------------------------------------------------------
    results = _last(S, "Results")
    c.converged = "converged" in (results or [""])[0].lower()
    if results is None:
        return c
    rows = []
    for line in _last(S, "Profiles") or []:
        cells = line.split()
        if len(cells) >= 6 and cells[0].isdigit():
            v = [_number(q) for q in cells[1:6]]
            if None not in v:
                rows.append(v)
    if not rows:
        return c
    N = len(rows)
    if c.n_stages and N != c.n_stages:
        raise ChemSepError(f"the profile has {N} stages, the column {c.n_stages}")
    c.n_stages = N
    c.temperature = [r[0] for r in rows]
    c.pressure = [r[1] for r in rows]
    c.vapor, c.liquid = [r[2] * 1e3 for r in rows], [r[3] * 1e3 for r in rows]
    c.x = _stage_table(_last(S, "Liquid phase compositions"), n, N)
    c.y = _stage_table(_last(S, "Vapour phase compositions"), n, N)
    c.k_values = _stage_table(_last(S, "K-values"), n, N)
    if min(sum(r) for r in c.x) < 0.9 or min(sum(r) for r in c.y) < 0.9:
        # a total reboiler's or a dry stage's vapour is still printed, so this is a damaged table
        raise ChemSepError("the stage compositions are incomplete")
    for line in _last(S, "Enthalpies/Entropies") or []:
        cells = line.split()
        if len(cells) >= 3 and cells[0].isdigit():
            hv, hl = _number(cells[1]), _number(cells[2])
            if hv is not None and hl is not None:
                c.h_vapor.append(hv / 1e3)
                c.h_liquid.append(hl / 1e3)
    qc = _number(_field(_last(S, "Condenser Heat Duty"), "Duty"))
    qr = _number(_field(_last(S, "Reboiler Heat Duty"), "Duty"))
    c.condenser_duty = float("nan") if qc is None else qc
    c.reboiler_duty = float("nan") if qr is None else qr

    # feed k of the results is feed k of [Feeds]; only [Feeds] says how it enters the stage
    modes = [m.group(1) for ln in _last(S, "Feeds") or [] for m in [re.search(r"\{(.*?)\}\s*$", ln)] if m]
    for k in range(1, 100):
        body = _last(S, f"Feed stream {k}")
        if body is None:
            break
        f = _state(body, n)
        feed = Feed(stage=f["stage"], split=modes[k - 1] if k <= len(modes) else "split", flow=f["flow"],
                    temperature=f["temperature"], pressure=f["pressure"],
                    vapor_fraction=f["vapor_fraction"], enthalpy=f["enthalpy"], z=f["z"],
                    y=f.get("y"), x=f.get("x"))
        body = _last(S, f"Reflashed Feed stream {k}")
        if body is not None:
            r = _state(body, n)
            feed.flash_temperature, feed.flash_vapor_fraction = r["temperature"], r["vapor_fraction"]
            feed.flash_y, feed.flash_x = r.get("y"), r.get("x")
        c.feeds.append(feed)

    def product(body, phase=None):
        p = _state(body, n)
        vf = p["vapor_fraction"]
        return Product(stage=p["stage"], phase=phase or ("Vap" if vf > 0.5 else "Liq"), flow=p["flow"],
                       temperature=p["temperature"], pressure=p["pressure"], vapor_fraction=vf, z=p["z"])

    for name, body in S:
        if name == "Top product":
            c.top = product(body)
        elif name == "Bottom product":
            c.bottom = product(body)
    seen: Dict[str, Product] = {}
    for name, body in S:
        if re.match(r"^Side ?stream \d+", name, re.I):
            seen[name.split(" from ")[0]] = product(body)
    c.sides = [s for s in seen.values() if s.flow > 0.0]
    return c


def _field_eq(body: Optional[List[str]], key: str) -> str:
    """``key=value`` lines."""
    for line in body or []:
        if line.startswith(key + "="):
            return line[len(key) + 1:].strip()
    return ""


def unsupported_reason(c: ChemSepColumn) -> Optional[str]:
    """Why this column cannot be rebuilt, or None."""
    if c.operation == "1":
        return "it is a single flash stage, not a column"
    if c.kind == "8" or c.k_model == "liquid_liquid":
        return "liquid-liquid extraction is not supported"
    if c.n_reactions:
        return f"it has {c.n_reactions} reaction(s) on the stages; reactive columns are not supported"
    if c.interconnected:
        return "its sections are interconnected (divided-wall or thermally coupled column)"
    if c.n_heaters or c.column_duty:
        return "it has side heaters or coolers"
    if c.n_pumparounds:
        return "it has pumparounds"
    if c.subcooling:
        return f"its condenser or reboiler works {c.subcooling:g} K away from saturation"
    if c.n_efficiencies:
        return "it has different efficiencies per stage"
    if not c.has_profile:
        return "the file holds no converged stage profile"
    if not c.converged:
        return "ChemSep did not converge it"
    if c.condenser not in CONDENSERS.values() or c.reboiler not in REBOILERS.values():
        return f"unknown condenser or reboiler type ({c.condenser}/{c.reboiler})"
    if c.condenser != "none" and c.condenser_spec is None:
        return "its condenser has no specification"
    if c.reboiler != "none" and c.reboiler_spec is None:
        return "its reboiler has no specification"
    if c.own_thermo:
        if c.k_model not in ("raoult", "eos", "gamma_phi", "dechema"):
            return f"K-value model '{c.k_model or '?'}' is not supported"
        if c.k_model == "eos":
            if c.cubic not in CUBICS.values():
                return f"equation of state '{c.cubic or '?'}' is not supported"
        elif c.activity not in ACTIVITY_MODELS.values():
            return f"activity-coefficient model '{c.activity}' is not supported"
        if c.enthalpy not in ENTHALPIES.values():
            return f"enthalpy model '{c.enthalpy or '?'}' is not supported"
    if not c.feeds or c.top is None or c.bottom is None:
        return "its feed or product records are missing"
    if any(not 1 <= f.stage <= c.n_stages for f in c.feeds):
        return "a feed stage lies outside the column"
    return None

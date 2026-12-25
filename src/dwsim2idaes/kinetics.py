"""DWSIM's plug-flow and stirred-tank reactors with the rate laws saved in the file.

A ``Reactor_PFR`` becomes an IDAES ``PFR`` (orthogonal collocation over the volume), a
``Reactor_CSTR`` an IDAES ``CSTR``. Both evaluate the saved rate law at the state of the
IDAES property package::

    Kinetic                   r = k_f prod(a_i^o_i) - k_r prod(a_i^p_i),  k = A exp(-E/(8.314 T))
    Heterogeneous_Catalytic   r = numerator / denominator, expressions in T, R1.., P1.., N1..

with ``a_i`` the molar concentration, partial pressure or mole fraction in the unit the
file states, and r per mole of the base reactant.

A rate law with a wrong unit or basis still gives a plausible number, so nothing is taken on
trust: at conversion time the reactor is recalculated from its saved inlet (:func:`check`), and
it is only converted if that gives the saved outlet. Everything else is refused with the reason,
and the reactor stays cut.
"""
from __future__ import annotations

import ast
import logging
import math
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pyomo.environ as pyo
from pyomo.common.config import Bool, ConfigValue, In
from pyomo.common.errors import IterationLimitError
from pyomo.util.calc_var_value import calculate_variable_from_constraint

from idaes.core import declare_process_block_class
from idaes.core.util.exceptions import InitializationError
from idaes.core.util.model_statistics import degrees_of_freedom
from idaes.models.properties.modular_properties.reactions.dh_rxn import constant_dh_rxn
from idaes.models.unit_models.cstr import CSTRData
from idaes.models.unit_models.plug_flow_reactor import PFRData

from . import correlations as corr
from .thermo import ACTIVITY_MODELS, CUBIC_MODELS, SUPPORTED_PACKAGES, ThermoError, _dw, thermo_spec

_log = logging.getLogger("dwsim2idaes")

R_GAS = corr.R_GAS          # J/mol/K, for the properties
R_RATE = 8.314              # J/mol/K, the rounded value DWSIM has in its Arrhenius terms
T_REF = 298.15              # K, reference of the ideal-gas enthalpies

# Units the DWSIM samples confirm -> value of one such unit in SI. An unknown unit is
# refused: DWSIM itself treats a unit it does not know (or a blank) as SI without a word.
VOLUME_RATE_UNITS = {"mol/[m3.s]": 1.0, "kmol/[m3.s]": 1e3, "mol/[L.s]": 1e3, "kmol/[m3.h]": 1.0 / 3.6}
CATALYST_RATE_UNITS = {"mol/[kg.s]": 1.0, "kmol/[kg.s]": 1e3, "kmol/[kg.h]": 1.0 / 3.6}
CONCENTRATION_UNITS = {"mol/m3": 1.0, "kmol/m3": 1e3, "mol/L": 1e3}
PRESSURE_UNITS = {"Pa": 1.0, "bar": 1e5, "atm": 101325.0}
ENERGY_UNITS = {"": 1.0, "J/mol": 1.0, "kJ/kmol": 1.0}      # activation energy; old files carry no unit


class KineticsError(ValueError):
    """The rate law or the reactor cannot be represented; the message says why."""


# ---------------------------------------------------------------------------
# rate expressions: text from an untrusted file, so parsed and never executed
# ---------------------------------------------------------------------------
_FUNCTIONS = ("exp", "log", "log10", "sqrt", "pow")
_OPERATORS = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b, ast.Mult: lambda a, b: a * b,
              ast.Div: lambda a, b: a / b, ast.Pow: lambda a, b: a**b}
MAX_EXPRESSION_LENGTH = 4000


def _integer_valued(node) -> bool:
    if isinstance(node, ast.Constant):
        return isinstance(node.value, int)
    if isinstance(node, ast.UnaryOp):
        return _integer_valued(node.operand)
    return isinstance(node, ast.BinOp) and _integer_valued(node.left) and _integer_valued(node.right)


def parse_expression(text: str, names: Sequence[str]) -> ast.expr:
    """Parse a DWSIM rate expression (``^`` is the power, names ignore case).

    Allowed are numbers, ``names``, ``+ - * / ^`` and exp, log, log10, sqrt, pow. Two
    constructs in which the .NET evaluator of DWSIM and common notation part are refused
    instead of guessed: a quotient of two whole numbers (``1/2`` is 0 there) and a
    power without parentheses next to another power or a leading minus.
    """
    source = text.strip().lower().replace("**", "^").replace("^", "**")
    if not source:
        raise KineticsError("a rate expression is empty")
    if len(source) > MAX_EXPRESSION_LENGTH:
        raise KineticsError("a rate expression is unreasonably long")
    source = " ".join(source.split())
    try:
        tree = ast.parse(source, mode="eval").body
    except (SyntaxError, ValueError, MemoryError, RecursionError) as err:
        raise KineticsError(f"rate expression '{text.strip()[:60]}' cannot be read") from err
    known = {n.lower() for n in names}

    def bare_power(node) -> bool:
        """A power that is not written in parentheses."""
        return (isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow)
                and not source[:node.col_offset].rstrip().endswith("("))

    def check(node):
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise KineticsError(f"rate expression '{text.strip()[:60]}' contains {node.value!r}")
        elif isinstance(node, ast.Name):
            if node.id not in known:
                raise KineticsError(f"rate expression uses the unknown name '{node.id}'")
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            if bare_power(node.operand):
                raise KineticsError("rate expression has a sign directly before a power; "
                                    "its meaning depends on the evaluator")
            check(node.operand)
        elif isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
            if isinstance(node.op, ast.Div) and _integer_valued(node.left) and _integer_valued(node.right):
                raise KineticsError("rate expression divides two whole numbers, which DWSIM's evaluator truncates")
            if isinstance(node.op, ast.Pow) and (bare_power(node.right) or isinstance(node.right, ast.UnaryOp)
                                                 and bare_power(node.right.operand)):
                raise KineticsError("rate expression chains powers without parentheses; "
                                    "their order depends on the evaluator")
            check(node.left)
            check(node.right)
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCTIONS
              and not node.keywords and len(node.args) == (2 if node.func.id == "pow" else 1)):
            for a in node.args:
                check(a)
        else:
            raise KineticsError(f"rate expression '{text.strip()[:60]}' uses {type(node).__name__}, "
                                "which is not supported")
    try:
        check(tree)
    except RecursionError as err:
        raise KineticsError("a rate expression is nested too deeply") from err
    return tree


def evaluate(node: ast.expr, values: Dict[str, object], lib=math):
    """Value of a parsed expression; ``lib`` is ``math`` or ``pyomo.environ``."""
    if isinstance(node, ast.Constant):
        return float(node.value)
    if isinstance(node, ast.Name):
        return values[node.id]
    if isinstance(node, ast.UnaryOp):
        v = evaluate(node.operand, values, lib)
        return -v if isinstance(node.op, ast.USub) else v
    if isinstance(node, ast.BinOp):
        return _OPERATORS[type(node.op)](evaluate(node.left, values, lib), evaluate(node.right, values, lib))
    args = [evaluate(a, values, lib) for a in node.args]
    return args[0] ** args[1] if node.func.id == "pow" else getattr(lib, node.func.id)(*args)


# ---------------------------------------------------------------------------
# reading
# ---------------------------------------------------------------------------
_TEXT_FIELDS = ("ReactionBasis", "VelUnit", "ConcUnit", "E_Forward_Unit", "E_Reverse_Unit", "ReactionKinetics",
                "ReactionKinFwdType", "ReactionKinRevType", "ReactionKinFwdExpression", "ReactionKinRevExpression",
                "RateEquationNumerator", "RateEquationDenominator")
_NUMBER_FIELDS = ("Tmin", "Tmax", "A_Forward", "E_Forward", "A_Reverse", "E_Reverse")


def read_kinetics(element, number: Callable) -> dict:
    """The kinetic data of a ``Reactions/Reaction`` element as saved; ``number`` parses DWSIM numbers.

    ``orders`` keeps every compound in file order, because the names R1, P1, N1 of the
    catalytic rate expressions count in that order.
    """
    if (element.findtext("ReactionType") or "").strip() not in ("Kinetic", "Heterogeneous_Catalytic"):
        return {}
    data: dict = {k: (element.findtext(k) or "").strip() for k in _TEXT_FIELDS}
    data.update({k: number(element.findtext(k), 0.0) for k in _NUMBER_FIELDS})
    if element.findtext("Tmax") is None:
        data["Tmax"] = math.inf
    data["orders"] = [((c.get("Name") or "").strip(), number(c.get("StoichCoeff"), 0.0),
                       number(c.get("DirectOrder"), 0.0), number(c.get("ReverseOrder"), 0.0))
                      for c in element.findall("Compounds/Compound") if (c.get("Name") or "").strip()]
    return data


# ---------------------------------------------------------------------------
# rate laws as plain data
# ---------------------------------------------------------------------------
def rate_law(rxn, key_of: Dict[str, str], formation: Dict[str, float]) -> dict:
    """A :class:`~dwsim2idaes.ir.Reaction` as a JSON-friendly rate law in SI units.

    The result goes into the generated script. ``rate_unit`` is the size of the saved rate
    unit in mol/(m3 s) or, for a catalytic reaction, mol/(kg s); ``amount_unit`` that of the
    concentration or pressure the law is written in. ``formation`` holds the ideal-gas
    enthalpies of formation (J/mol), which are what DWSIM takes the reaction heat from.
    """
    k, name = rxn.kinetics, rxn.name or rxn.id

    def fail(msg):
        raise KineticsError(f"reaction '{name}' {msg}")
    if k.get("ReactionKinetics", "") not in ("", "Expression"):
        fail("takes its rate from a Python script")
    catalytic = rxn.reaction_type == "Heterogeneous_Catalytic"
    missing = [n for n, *_ in k["orders"] if n not in key_of]
    if missing:
        fail(f"needs {', '.join(missing)}, which no converted stream contains")
    if not rxn.stoichiometry.get(rxn.base_reactant, 0.0) < 0.0:
        fail(f"has no valid base reactant ('{rxn.base_reactant}')")
    basis = k["ReactionBasis"]
    tables = {"MolarConc": CONCENTRATION_UNITS, "PartialPress": PRESSURE_UNITS, "MolarFrac": None}
    if basis not in tables:
        fail(f"is written in terms of '{basis}'; supported are {', '.join(tables)}")
    units, stated = CATALYST_RATE_UNITS if catalytic else VOLUME_RATE_UNITS, bool(k["VelUnit"])
    if stated and k["VelUnit"] not in units:
        fail(f"has the rate unit '{k['VelUnit']}'; supported are {', '.join(units)}")
    if stated and tables[basis] is not None and k["ConcUnit"] not in tables[basis]:
        fail(f"has the unit '{k['ConcUnit']}' for {basis}; supported are {', '.join(tables[basis])}")
    if not (math.isfinite(k["Tmin"]) and k["Tmax"] > k["Tmin"]):
        fail("has no valid temperature range")
    keys = {n: key_of[n] for n, *_ in k["orders"]}
    law = {
        "name": name, "base": key_of[rxn.base_reactant],
        "stoichiometry": {keys[n]: float(nu) for n, nu in rxn.stoichiometry.items()},
        # Without a rate unit DWSIM's result has both the rate and the concentrations in SI,
        # whatever ConcUnit says: five stirred tanks in two samples agree with that and nothing else.
        "basis": basis, "amount_unit": tables[basis][k["ConcUnit"]] if stated and tables[basis] else 1.0,
        "rate_unit": units[k["VelUnit"]] if stated else 1.0, "unit_stated": stated, "catalytic": catalytic,
        "t_range": [k["Tmin"], k["Tmax"]],
        "dh_rxn_ref": sum(nu * formation[n] for n, nu in rxn.stoichiometry.items()),
    }
    if catalytic:
        symbols, count = {}, {"r": 0, "p": 0, "n": 0}
        for n, nu, *_ in k["orders"]:
            kind = "r" if nu < 0.0 else "p" if nu > 0.0 else "n"
            count[kind] += 1
            symbols[f"{kind}{count[kind]}"] = keys[n]
        law["symbols"] = symbols
        law["numerator"], law["denominator"] = k["RateEquationNumerator"], k["RateEquationDenominator"]
        used = {node.id for part in ("numerator", "denominator")
                for node in ast.walk(parse_expression(law[part], ["t", *symbols])) if isinstance(node, ast.Name)}
        law["amounts"] = sorted({symbols[s] for s in used if s in symbols})
        return law
    for side, tag, col in (("forward", "Forward", 2), ("reverse", "Reverse", 3)):
        kind = k[f"ReactionKin{tag[:1] + ('wd' if tag == 'Forward' else 'ev')}Type"]
        rec: dict = {"orders": {keys[row[0]]: row[col] for row in k["orders"] if row[col] != 0.0}}
        if kind in ("", "Arrhenius"):
            unit = k[f"E_{tag}_Unit"]
            if unit not in ENERGY_UNITS:
                fail(f"has the activation energy unit '{unit}'; supported are J/mol and kJ/kmol")
            rec["A"], rec["E"] = k[f"A_{tag}"], k[f"E_{tag}"] * ENERGY_UNITS[unit]
        else:
            fail(f"gives its {side} rate constant as an expression, which no DWSIM sample confirms")
        law[side] = rec
    if not law["forward"]["A"]:
        fail("has no forward rate constant")
    law["amounts"] = sorted({c for s in ("forward", "reverse") if law[s]["A"] for c in law[s]["orders"]})
    return law


class RateLaw:
    """Evaluates a law of :func:`rate_law` for numbers or Pyomo expressions."""

    def __init__(self, law: dict):
        self.law = law
        self.base_order = abs(law["stoichiometry"][law["base"]])
        if law["catalytic"]:
            names = ["t", *law["symbols"]]
            self.numerator = parse_expression(law["numerator"], names)
            self.denominator = parse_expression(law["denominator"], names)

    def __call__(self, amounts: Dict[str, object], T, lib=math):
        """Reaction extent per second and per m3 (or kg of catalyst), in mol.

        ``amounts`` are in SI (mol/m3, Pa or mole fractions). The extent refers to the
        reaction as written; DWSIM's rate refers to one mole of the base reactant.
        """
        if lib is not math:
            return self._rate(amounts, T, lib)
        try:
            r = self._rate(amounts, T, lib)
            finite = math.isfinite(r)
        except (ArithmeticError, ValueError, TypeError):       # exp(1e4), 1/0, log(-1), exp of a complex root
            finite = False
        if not finite:                                         # the integrators would not return from it
            raise KineticsError(f"the rate of reaction '{self.law['name']}' is not a finite number at {T:.2f} K")
        return r

    def _rate(self, amounts, T, lib):
        law, u = self.law, self.law["amount_unit"]
        if law["catalytic"]:
            values = {"t": T, **{s: amounts[c] / u for s, c in law["symbols"].items() if c in amounts}}
            r = evaluate(self.numerator, values, lib) / evaluate(self.denominator, values, lib)
        else:
            r = 0.0
            for side, sign in (("forward", 1.0), ("reverse", -1.0)):
                rec = law[side]
                if not rec["A"]:
                    continue
                term = sign * rec["A"] * (lib.exp(-rec["E"] / (R_RATE * T)) if rec["E"] else 1.0)
                for c, order in rec["orders"].items():
                    a = amounts[c] / u
                    term = term * (a if order == 1.0 else a**order)
                r = r + term
        return r * (law["rate_unit"] / self.base_order)

    def in_range(self, T: float) -> bool:
        """DWSIM sets the rate to zero outside the validity range of the reaction."""
        return self.law["t_range"][0] <= T <= self.law["t_range"][1]


# ---------------------------------------------------------------------------
# properties outside IDAES, for the check at conversion time
# ---------------------------------------------------------------------------
class Fluid:
    """Molar volume and enthalpy of one phase from a ``thermo_spec``, as plain numbers.

    The same equations as the IDAES model: the root of the cubic equation of state or an
    ideal gas; a liquid volume is always the mixture of the compounds' density correlations,
    which is also what DWSIM has by default (not the liquid root of the cubic).
    ``volume_ratio`` scales it to the density DWSIM saved.
    """

    volume_ratio = 1.0

    def __init__(self, spec: dict, phase: str):
        self.keys = list(spec["components"])
        self.comps = [spec["components"][k] for k in self.keys]
        self.phase, self.model = phase, spec["model"]
        self.cubic = self.model in CUBIC_MODELS
        self.ideal_vapor = self.model == "Ideal" or self.model in ACTIVITY_MODELS
        if self.cubic and self.model not in ("PR", "PR78", "SRK") or not (self.cubic or self.ideal_vapor):
            raise KineticsError(f"the property model {self.model} is not known to the reactor check")
        if self.cubic:
            tc, pc = (np.array([c[k] for c in self.comps]) for k in ("tc", "pc"))
            w = np.array([c["omega"] for c in self.comps])
            om_a, om_b, self.u, self.w = ((0.42748, 0.08664, 1.0, 0.0) if self.model == "SRK"
                                          else (0.45724, 0.0778, 2.0, -1.0))
            if self.model == "SRK":
                self.m = 0.48 + 1.574 * w - 0.176 * w**2
            else:
                self.m = 0.37464 + 1.54226 * w - 0.26992 * w**2
                if self.model == "PR78":
                    self.m = np.where(w > 0.491, 0.379642 + 1.48503 * w - 0.164423 * w**2 + 0.016666 * w**3, self.m)
            self.a_c, self.b, self.tc = om_a * (R_GAS * tc) ** 2 / pc, om_b * R_GAS * tc / pc, tc
            kij = spec.get("kij", {})
            self.one_minus_k = np.array([[1.0 - kij.get(f"{i}|{j}", kij.get(f"{j}|{i}", 0.0)) for j in self.keys]
                                         for i in self.keys])

    def _cubic(self, T, P, x):
        root = 1.0 + self.m * (1.0 - np.sqrt(T / self.tc))
        s = np.sqrt(self.a_c) * root                               # sqrt(a_i)
        ds = -np.sqrt(self.a_c) * self.m / (2.0 * np.sqrt(T * self.tc))
        a = (x * s) @ self.one_minus_k @ (x * s)
        da = 2.0 * (x * ds) @ self.one_minus_k @ (x * s)
        b = x @ self.b
        A, B, u, w = a * P / (R_GAS * T) ** 2, b * P / (R_GAS * T), self.u, self.w
        roots = np.roots([1.0, -(1.0 + B - u * B), A + w * B * B - u * B - u * B * B, -(A * B + w * B * B + w * B**3)])
        real = [r.real for r in roots if abs(r.imag) < 1e-9 * max(1.0, abs(r.real)) and r.real > B]
        return (max(real) if self.phase == "Vap" else min(real)), a, da, b, B

    def volume(self, T: float, P: float, x) -> float:
        """m3/mol"""
        if self.phase == "Vap":
            return (self._cubic(T, P, x)[0] if self.cubic else 1.0) * R_GAS * T / P
        return self.volume_ratio * float(sum(xi / corr.dens_liq_value(c["dens_liq"], T, c["tc"], c["pc"])
                                             for xi, c in zip(x, self.comps) if xi > 0.0))

    def enthalpy(self, T: float, P: float, x) -> float:
        """J/mol above the ideal gas at 298.15 K"""
        h = float(sum(xi * corr.enth_ig_value(c["cp_ig"], T, T_REF) for xi, c in zip(x, self.comps)))
        if self.cubic:
            z, a, da, b, B = self._cubic(T, P, x)
            s = math.sqrt(self.u**2 - 4.0 * self.w)
            return h + R_GAS * T * (z - 1.0) + (T * da - a) / (b * s) * math.log(
                (2.0 * z + B * (self.u + s)) / (2.0 * z + B * (self.u - s)))
        if self.phase == "Liq":
            if self.model != "Ideal":
                raise KineticsError(f"the enthalpy of a {self.model} liquid is not part of the reactor check")
            h -= float(sum(xi * corr.hvap_value(c["hvap"], T, c["tc"]) for xi, c in zip(x, self.comps)))
        return h


# ---------------------------------------------------------------------------
# recalculating the reactors
# ---------------------------------------------------------------------------
class ReactorCase:
    """A reactor in numbers: inlet, saved outlet, volume and rate laws.

    ``scale`` maps the rate of each law to mol/s per m3 of *reactor* volume.
    """

    def __init__(self, fluid: Fluid, laws: List[dict], scale: List[float], volume: float, mode: str,
                 inlet: dict, outlet: dict, formation: Dict[str, float], ranks: Optional[List[int]] = None):
        self.fluid, self.volume, self.mode = fluid, float(volume), mode
        self.laws = [RateLaw(law) for law in laws]
        self.scale, self.ranks = list(scale), list(ranks or [0] * len(laws))
        keys = fluid.keys
        self.n0, self.n1 = (s["flow_mol"] * np.array([s["x"].get(k, 0.0) for k in keys]) for s in (inlet, outlet))
        self.t0, self.p0, self.t1, self.p1 = (inlet["temperature"], inlet["pressure"],
                                              outlet["temperature"], outlet["pressure"])
        self.nu = np.array([[law["stoichiometry"].get(k, 0.0) for k in keys] for law in laws])
        self.hf = np.array([formation[k] for k in keys])
        self.index = {k: i for i, k in enumerate(keys)}

    def amounts(self, rate: RateLaw, n, T, P, total=None, flow=None) -> Dict[str, float]:
        """Concentrations, partial pressures or mole fractions of the flows ``n`` (mol/s)."""
        total = n.sum() if total is None else total
        basis = rate.law["basis"]
        if basis == "MolarConc":
            q = total * self.fluid.volume(T, P, n / n.sum()) if flow is None else flow
            f = 1.0 / q
        else:
            f = (P if basis == "PartialPress" else 1.0) / total
        return {c: n[self.index[c]] * f for c in rate.law["amounts"]}

    def rates(self, n, T, P, active=None, **frozen) -> np.ndarray:
        """Extents of the reactions per volume, mol/s/m3, at the flows ``n``."""
        return np.array([
            self.scale[k] * rate(self.amounts(rate, n, T, P, **frozen), T)
            if (active is None or k in active) and rate.in_range(T) else 0.0
            for k, rate in enumerate(self.laws)])

    def enthalpy_flow(self, n, T, P) -> float:
        """W, enthalpies of formation included"""
        return float(n.sum() * self.fluid.enthalpy(T, P, n / n.sum()) + n @ self.hf)

    def temperature(self, n, P, H, guess) -> float:
        """Temperature at which the flows ``n`` carry the enthalpy ``H`` (secant, it is nearly linear)."""
        t0, t1 = guess, guess + 0.5
        f0, f1 = self.enthalpy_flow(n, t0, P) - H, self.enthalpy_flow(n, t1, P) - H
        for _ in range(30):
            if f1 == f0:
                break
            t0, f0, t1 = t1, f1, min(max(t1 - f1 * (t1 - t0) / (f1 - f0), t1 - 200.0, 50.0), t1 + 200.0)
            if abs(t1 - t0) < 1e-9:
                return t1
            f1 = self.enthalpy_flow(n, t1, P) - H
        raise KineticsError("the adiabatic temperature of the reactor was not found")

    def deviation(self, n) -> float:
        """Largest error of an outlet flow relative to the largest change over the reactor."""
        return float(np.abs(n - self.n1).max() / max(np.abs(self.n1 - self.n0).max(), 1e-300))

    def scaled(self, factors) -> "ReactorCase":
        """The same reactor with every rate multiplied by ``factors``, one number or one per reaction."""
        import copy
        other = copy.copy(self)
        other.scale = list(np.array(self.scale) * factors)
        return other


# Mole fraction a compound absent from the feed gets, as in runtime.clean_composition: rate laws
# with a negative order in a product are infinite without it.
MIN_MOLE_FRAC = 1e-8


MAX_EVALUATIONS = 20000     # of the rates in one integration; the samples need fewer than 2000


def _integrate(slope, end: float, start: np.ndarray, **options):
    """``solve_ivp`` with LSODA from 0 to ``end``, which gives up on absurd rates instead of never returning."""
    from scipy.integrate import solve_ivp
    calls = 0

    def counted(x, y):
        nonlocal calls
        calls += 1
        if calls > MAX_EVALUATIONS:
            raise KineticsError("its rates change too fast to be integrated")
        return slope(x, y)
    with np.errstate(all="ignore"):
        s = solve_ivp(counted, (0.0, end), start, method="LSODA", **options)
    return s


class _PlugFlow:
    """The plug-flow equations of a case in the relative volume w, unknowns: reaction extents.

    Temperature: ``Isothermic`` stays at the inlet, ``OutletTemperature`` is linear in the volume (as
    DWSIM has it), ``Adiabatic`` follows from the enthalpy. The pressure falls in proportion to the
    volumetric flow, which is the friction loss of a given mass flow in a tube and in a packed bed
    alike, and is scaled to the saved pressure drop; ``linear_pressure`` is DWSIM's user-defined drop.
    """

    def __init__(self, case: ReactorCase, linear_pressure: bool = False):
        self.case = case
        total = case.n0.sum()
        n0 = np.maximum(case.n0, MIN_MOLE_FRAC * total)
        self.n0 = n0 * (total / n0.sum())
        self.total = total
        self.linear = linear_pressure or case.p1 == case.p0
        self.h0 = case.enthalpy_flow(self.n0, case.t0, case.p0) if case.mode == "Adiabatic" else 0.0
        self.q0 = total * case.fluid.volume(case.t0, case.p0, self.n0 / total)
        self.friction = case.p0 - case.p1             # Pa over the reactor at the inlet flow
        self._last_t = case.t0

    def flows(self, y) -> np.ndarray:
        return np.maximum(self.n0 + self.total * (y[:-1] @ self.case.nu), 1e-16 * self.total)

    def temperature(self, w, n, P) -> float:
        c = self.case
        if c.mode == "Adiabatic":
            self._last_t = c.temperature(n, P, self.h0, self._last_t)
            return self._last_t
        return c.t0 + (c.t1 - c.t0) * w if c.mode == "OutletTemperature" else c.t0

    def __call__(self, w, y) -> np.ndarray:
        """Derivatives of the extents (relative to the feed) and of the relative pressure."""
        c, n, P = self.case, self.flows(y), y[-1] * self.case.p0
        T = self.temperature(w, n, P)
        q = 1.0 if self.linear else n.sum() * c.fluid.volume(T, P, n / n.sum()) / self.q0
        return np.append(c.rates(n, T, P) * (c.volume / self.total), -self.friction * q / c.p0)

    @property
    def start(self) -> np.ndarray:
        return np.append(np.zeros(len(self.case.laws)), 1.0)

    def solve(self):
        """Reference solution as a function of w, with the friction that gives the saved pressure drop."""
        wanted, before = self.case.p0 - self.case.p1, None
        for _ in range(20):
            s = _integrate(self, 1.0, self.start, rtol=1e-10, atol=1e-13, dense_output=True)
            if not s.success or not np.isfinite(s.y).all():
                raise KineticsError("the plug-flow equations could not be integrated")
            now = (self.friction, self.case.p0 * (1.0 - s.y[-1, -1]) - wanted)
            if abs(now[1]) <= 1e-9 * self.case.p0:
                return s.sol
            if before is None or now[1] == before[1]:          # then the secant through the last two
                self.friction *= wanted / (now[1] + wanted)
            else:
                self.friction -= now[1] * (now[0] - before[0]) / (now[1] - before[1])
            before = now
        raise KineticsError("no friction factor gives the saved pressure drop")


# Radau IIA with three points: what Pyomo's LAGRANGE-RADAU collocation does in one element
_S6 = math.sqrt(6.0)
RADAU_POINTS = np.array([(4.0 - _S6) / 10.0, (4.0 + _S6) / 10.0, 1.0])
RADAU_WEIGHTS = ((16.0 - _S6) / 36.0, (16.0 + _S6) / 36.0, 1.0 / 9.0)
_RADAU_A = np.array([
    [(88.0 - 7.0 * _S6) / 360.0, (296.0 - 169.0 * _S6) / 1800.0, (-2.0 + 3.0 * _S6) / 225.0],
    [(296.0 + 169.0 * _S6) / 1800.0, (88.0 + 7.0 * _S6) / 360.0, (-2.0 - 3.0 * _S6) / 225.0],
    list(RADAU_WEIGHTS)])


def _element(f: _PlugFlow, w: float, h: float, y: np.ndarray, reference) -> np.ndarray:
    """States at the points of one collocation element that starts at ``w`` with ``y``."""
    from scipy.optimize import root
    points = w + h * RADAU_POINTS

    def residual(z):
        z = z.reshape(3, -1)
        return (z - y - h * (_RADAU_A @ np.array([f(p, zi) for p, zi in zip(points, z)]))).ravel()
    with np.errstate(all="ignore"):
        s = root(residual, np.array([reference(p) for p in points]).ravel(), method="hybr", options={"xtol": 1e-12})
    if not np.abs(s.fun).max() < 1e-9:
        raise KineticsError("collocation did not converge in an element")
    return s.x.reshape(3, -1)


def collocate(case: ReactorCase, mesh: Sequence[float], linear_pressure: bool = False, _solved=None) -> np.ndarray:
    """Outlet flows (mol/s) of the collocation the IDAES model uses, on the relative volumes ``mesh``."""
    f = _solved[0] if _solved else _PlugFlow(case, linear_pressure)
    reference = _solved[1] if _solved else f.solve()
    y = f.start
    for a, b in zip(mesh[:-1], mesh[1:]):
        y = _element(f, a, b - a, y, reference)[-1]
    return f.flows(y)


# What the discretisation may add, relative to the largest change of a flow over the reactor: to
# the outlet, far below what separates DWSIM's own steps from the exact solution, and to the
# profile between inlet and outlet.
MESH_TOL = 1e-5
PROFILE_TOL = 1e-3
# If a compound reacts away completely within an element, collocation gives slightly negative flows at
# the inner points. The mole fractions of the model are bounded by zero (IPOPT relaxes that by 1e-8).
NEGATIVE_TOL = 1e-9
MAX_ELEMENTS = 40
MAX_ELEMENT_SIZE = 0.2


def refine_mesh(mesh: Sequence[float], parts: int = 2) -> List[float]:
    """``mesh`` with every element divided into ``parts`` equal ones."""
    out = [float(mesh[0])]
    for a, b in zip(mesh[:-1], mesh[1:]):
        out += [a + (b - a) * (i + 1) / parts for i in range(parts)]
    return out


def _graded_mesh(f: _PlugFlow, reference, scale: float, share: float) -> List[float]:
    """Elements that each add less than ``share`` to the error of the flows and keep them positive."""
    mesh, y, h, w, before = [0.0], f.start, 0.1, 0.0, 0.0
    while w < 1.0:
        left = 1.0 - w
        h = left if left <= 1.01 * h else min(h, 0.5 * left)
        try:
            points = _element(f, w, h, y, reference)
            new = points[-1]
            error = np.abs(f.flows(new) - f.flows(reference(w + h))).max() / scale
            if min((f.n0 / f.total + p[:-1] @ f.case.nu).min() for p in points) < -NEGATIVE_TOL:
                error = math.inf
        except KineticsError:
            error = math.inf
        if error - before > share:
            h *= 0.5
            if h < 1e-9:
                raise KineticsError("no practical mesh resolves the concentration profile")
            continue
        w = 1.0 if h == left else w + h
        mesh.append(w)
        if len(mesh) > MAX_ELEMENTS + 1:
            raise KineticsError(f"more than {MAX_ELEMENTS} elements would be needed for the concentration profile")
        y = new
        if error - before < 0.05 * share:
            h = min(2.0 * h, MAX_ELEMENT_SIZE)
        before = error
    return mesh


def solve_pfr(case: ReactorCase, linear_pressure: bool = False) -> dict:
    """Solve the plug-flow equations and choose the collocation mesh that reproduces them.

    The coarsest graded mesh is taken that keeps the profile within :data:`PROFILE_TOL` and the
    outlet within :data:`MESH_TOL`. ``grid_change`` is the change of the outlet when every element
    is halved, ``grid_error`` the difference to the solution without discretisation, both
    relative to the largest change of a flow over the reactor.
    """
    f = _PlugFlow(case, linear_pressure)
    reference = f.solve()
    end = f.flows(reference(1.0))
    scale = max(np.abs(end - f.n0).max(), 1e-300)
    share = PROFILE_TOL
    while True:
        mesh = _graded_mesh(f, reference, scale, share)
        coarse, fine = (collocate(case, m, linear_pressure, (f, reference)) for m in (mesh, refine_mesh(mesh)))
        change, error = np.abs(fine - coarse).max() / scale, np.abs(coarse - end).max() / scale
        if max(change, error) <= MESH_TOL:
            break
        share *= 0.1
        if share < 1e-8:
            raise KineticsError(f"the discretisation did not converge (halving the elements changes the outlet by "
                                f"{change:.1e})")
    states = [reference(p) for p in mesh]
    flows = np.array([f.flows(s) for s in states])
    f._last_t = case.t0
    return {"outlet": end, "mesh": mesh, "flows": flows, "pressures": np.array([s[-1] * case.p0 for s in states]),
            "temperatures": np.array([f.temperature(p, n, s[-1] * case.p0) for p, n, s in zip(mesh, flows, states)]),
            "grid_change": float(change), "grid_error": float(error)}


def replay_pfr(case: ReactorCase, step: float, extra_step: bool = False, linear_pressure: bool = False) -> dict:
    """March through the reactor in the relative volume steps the file states (``dV``).

    DWSIM holds temperature, pressure, volumetric flow and the total moles at their values at
    the start of a step and lets only the reacting compounds change in it; reactions of a higher
    rank act after those of a lower one. That is accurate to first order in the step, so its saved
    outlet differs from :func:`solve_pfr` even with the same rate law. Reproducing the steps
    shows whether a difference is this error or a rate law that was read wrongly. Rounding makes
    some DWSIM versions take one step more than 1/dV (``extra_step``).
    """
    steps = max(int(round(1.0 / step)), 1) + int(extra_step)
    ranks = sorted(set(case.ranks))
    friction, before = 1.0, None                        # of the first step, relative to the mean
    for _ in range(1 if linear_pressure or case.p0 == case.p1 else 8):
        n, T, P, q0 = np.maximum(case.n0, 1e-10), case.t0, case.p0, None
        h = case.enthalpy_flow(n, T, P) if case.mode == "Adiabatic" else 0.0
        for _ in range(steps):
            for rank in ranks:
                active = [i for i, r in enumerate(case.ranks) if r == rank]
                total = n.sum()
                flow = total * case.fluid.volume(T, P, n / total)
                q0 = q0 or flow

                def rhs(_, y, T=T, P=P, total=total, flow=flow, active=active):
                    return case.rates(np.maximum(y, 1e-14 * total), T, P, active, total=total, flow=flow) @ case.nu
                s = _integrate(rhs, step * case.volume, n, rtol=1e-7, atol=1e-11 * total)
                if not s.success or not np.isfinite(s.y).all():
                    raise KineticsError("the steps DWSIM takes could not be repeated")
                n = np.maximum(s.y[:, -1], 1e-30)
                if case.mode == "Adiabatic":
                    T = case.temperature(n, P, h, T)
            if case.mode == "OutletTemperature":
                T += (case.t1 - case.t0) / steps
            P += (case.p1 - case.p0) / steps * (1.0 if linear_pressure else friction * flow / q0)
        now = (friction, P - case.p1)
        if P == case.p0 or abs(now[1]) < 1e-4 * case.p0:
            break
        if before is None or now[1] == before[1]:
            friction *= (case.p1 - case.p0) / (P - case.p0)
        else:
            friction -= now[1] * (now[0] - before[0]) / (now[1] - before[1])
        before = now
    return {"outlet": n, "temperature": T}


def solve_cstr(case: ReactorCase) -> dict:
    """Outlet flows of a stirred tank at the saved outlet temperature and pressure."""
    from scipy.optimize import least_squares
    total = case.n0.sum()
    n0 = np.maximum(case.n0, MIN_MOLE_FRAC * total)

    # unknown are the extents: they keep the element balance, whatever the iteration does
    def flows(xi):
        return np.maximum(n0 + total * (xi @ case.nu), 1e-16 * total)

    def residual(xi):
        return xi - case.rates(flows(xi), case.t1, case.p1) * (case.volume / total)
    start = np.linalg.lstsq(case.nu.T, (case.n1 - case.n0) / total, rcond=None)[0]
    with np.errstate(all="ignore"):
        s = least_squares(residual, start, x_scale=np.maximum(np.abs(start), 1e-6), xtol=1e-15, ftol=1e-15, gtol=1e-15)
    if not np.abs(s.fun).max() < 1e-8:
        raise KineticsError("the stirred-tank equations could not be solved")
    return {"outlet": flows(s.x), "temperature": case.t1}


# ---------------------------------------------------------------------------
# IDAES models
# ---------------------------------------------------------------------------
class DwsimRate:
    """Rate form of the modular reaction framework that evaluates a law of :func:`rate_law`."""

    @staticmethod
    def build_parameters(rblock, config):
        pass

    @staticmethod
    def return_expression(b, rblock, r_idx, T):
        law = b.params.config.rate_reactions[r_idx].parameter_data["dwsim_rate"]
        state, phase, u = b.state_ref, law["phase"], pyo.units
        x = state.mole_frac_comp                       # the reactor holds a single phase
        if law["basis"] == "MolarFrac":
            factor = 1.0
        elif law["basis"] == "PartialPress":
            factor = state.pressure / u.Pa
        elif phase == "Vap":
            factor = state.dens_mol_phase[phase] / (u.mol / u.m**3)
        else:
            # DWSIM's liquid volume: the mixture of the compounds' density correlations, for a
            # cubic equation of state as well
            data = {j: _dw(state.params.get_component(j)) for j in state.component_list}
            factor = 1.0 / (law["volume_ratio"] * sum(
                x[j] / corr.dens_liq_value(d["dens_liq"], T / u.K, d["tc"], d["pc"]) for j, d in data.items()))
        rate = RateLaw(law)({j: x[j] * factor for j in law["amounts"]}, T / u.K, pyo)
        return law["scale"] * rate * u.mol / u.m**3 / u.s


def build_rate_config(spec: dict) -> dict:
    """Configuration of the ``GenericReactionParameterBlock`` of a reactor.

    ``spec`` is the reactor's entry of ``KINETICS`` in the generated script. Each reaction carries
    its rate law in ``parameter_data["dwsim_rate"]``; ``scale`` in it turns the saved rate into one
    per volume of the reactor (bed voidage, catalyst loading).
    """
    u = pyo.units
    return {
        "base_units": {"time": u.s, "length": u.m, "mass": u.kg, "amount": u.mol, "temperature": u.K},
        "rate_reactions": {
            key: {
                "stoichiometry": {(law["phase"], c): float(nu) for c, nu in law["stoichiometry"].items()},
                "heat_of_reaction": constant_dh_rxn,
                "rate_form": DwsimRate,
                "parameter_data": {"dh_rxn_ref": (float(law["dh_rxn_ref"]), u.J / u.mol), "dwsim_rate": law},
            } for key, law in spec["reactions"].items()},
    }


def _solve_square(unit, t, what: str):
    """Solve a unit on its own at its current inlet; its inlets stay free afterwards."""
    from . import runtime as rt
    held = [v for v in unit.inlet.iter_vars(fixed=False)]
    for v in held:
        v.fix()
    try:
        n = degrees_of_freedom(unit)
        if n != 0:
            raise InitializationError(f"{unit.name} has {n} degrees of freedom with a fixed inlet")
        if not (rt._quiet_solve(unit) or rt._quiet_solve(unit, {})):
            raise InitializationError(f"{unit.name}: the {what} equations did not converge")
    finally:
        for v in held:
            v.unfix()


def _calculate(var, con):
    """Start value of ``var`` from a constraint that is linear in it."""
    if not var.fixed:
        try:
            calculate_variable_from_constraint(var, con)
        except (ValueError, IterationLimitError) as err:
            # the value is the solution up to rounding: the absolute tolerance is out of reach for
            # terms of 1e9 W/m
            _log.debug("start value of %s: %s", var.name, err)


@declare_process_block_class("KineticPFR")
class KineticPFRData(PFRData):
    """IDAES plug-flow reactor with DWSIM's operating modes.

    ``temperature_profile`` is DWSIM's ``ReactorOperationMode``: ``Isothermic`` (inlet temperature
    throughout), ``OutletTemperature`` (linear in the volume, the outlet temperature is a
    specification) or ``Adiabatic``. ``pressure_drop`` (Pa) is a specification too; along the reactor
    it is distributed in proportion to the volumetric flow, or evenly with ``linear_pressure``.
    ``profile`` holds start values at the points of ``length_domain_set``.
    ``total_heat_duty`` (W) is the integral of the heat transferred per length.
    """

    CONFIG = PFRData.CONFIG()
    CONFIG.declare("temperature_profile", ConfigValue(
        default="Isothermic", domain=In(("Isothermic", "OutletTemperature", "Adiabatic")),
        description="Operating mode of the reactor"))
    CONFIG.declare("linear_pressure", ConfigValue(
        default=False, domain=Bool, description="Pressure falls linearly instead of with the volumetric flow"))
    CONFIG.declare("profile", ConfigValue(default=None, description="Start values along the reactor"))
    CONFIG.transformation_method = "dae.collocation"
    CONFIG.transformation_scheme = "LAGRANGE-RADAU"
    CONFIG.collocation_points = 3
    CONFIG.has_heat_of_reaction = True
    CONFIG.has_heat_transfer = True
    CONFIG.has_pressure_change = True

    def build(self):
        super().build()
        cv, time = self.control_volume, self.flowsheet().time
        xs = list(cv.length_domain)
        first, last = xs[0], xs[-1]
        phase = next(iter(self.config.reaction_package.config.rate_reactions.values())
                     ).parameter_data["dwsim_rate"]["phase"]
        # Radau collocation does not use the inlet point, where a rate law with a negative
        # order in a product is close to infinite
        for t in time:
            for r in self.config.reaction_package.rate_reaction_idx:
                self.performance_eqn[t, first, r].deactivate()
                cv.rate_reaction_extent[t, first, r].fix(0.0)
            cv.heat[t, first].fix(0.0)
            cv.deltaP[t, first].fix(0.0)

        self.pressure_drop = pyo.Var(time, initialize=0.0, units=pyo.units.Pa,
                                     doc="Pressure drop between inlet and outlet")
        if self.config.linear_pressure:
            relative_flow = None
        else:
            self.friction = pyo.Var(time, initialize=0.0, units=pyo.units.Pa,
                                    doc="Pressure drop if the volumetric flow stayed at its inlet value")

            def relative_flow(t, x):
                return _flow_vol(cv.properties[t, x], phase) / _flow_vol(cv.properties[t, first], phase)

            @self.Constraint(time, doc="The friction gives the specified pressure drop")
            def pressure_drop_eqn(b, t):
                return cv.properties[t, last].pressure == cv.properties[t, first].pressure - b.pressure_drop[t]

        @self.Constraint(time, xs[1:], doc="Distribution of the pressure drop")
        def pressure_gradient_eqn(b, t, x):
            drop = b.pressure_drop[t] if relative_flow is None else b.friction[t] * relative_flow(t, x)
            return b.length * cv.deltaP[t, x] == -drop

        mode = self.config.temperature_profile
        if mode != "Adiabatic":
            @self.Constraint(time, xs[1:] if mode == "Isothermic" else xs[1:-1], doc="Temperature profile")
            def temperature_eqn(b, t, x):
                sb = cv.properties
                if mode == "Isothermic":
                    return sb[t, x].temperature == sb[t, first].temperature
                return sb[t, x].temperature == sb[t, first].temperature + (
                    sb[t, last].temperature - sb[t, first].temperature) * x

        ends = list(self.config.length_domain_set)
        weights = [((b - a) * w, x) for a, b in zip(ends[:-1], ends[1:])
                   for w, x in zip(RADAU_WEIGHTS, [x for x in xs if a < x <= b])]

        @self.Expression(time, doc="Heat transferred to the fluid")
        def total_heat_duty(b, t):
            return b.length * sum(w * cv.heat[t, x] for w, x in weights)

    def initialize_build(self, outlvl=None, optarg=None, solver=None, **kwargs):
        """Start from ``profile``, shifted to the present inlet, and solve the reactor."""
        cv, t = self.control_volume, self.flowsheet().time.first()
        if self.config.profile is None:
            return super().initialize_build(optarg=optarg, solver=solver, **kwargs)
        xs, prof = list(cv.length_domain), self.config.profile
        at = prof["position"]
        sb0 = cv.properties[t, xs[0]]
        comps, phase = list(sb0.mole_frac_comp), sb0.phase_list.first()
        n0 = {j: pyo.value(sb0.flow_mol * sb0.mole_frac_comp[j]) for j in comps}
        t0, p0 = pyo.value(sb0.temperature), pyo.value(sb0.pressure)
        total = sum(n0.values())
        for x in xs[1:]:
            flow = {j: max(n0[j] + float(np.interp(x, at, prof["flow_mol_comp"][j])) - prof["flow_mol_comp"][j][0],
                           1e-10 * total) for j in comps}
            sb, f = cv.properties[t, x], sum(flow.values())
            guess = {"flow_mol": f}
            for name, start in (("temperature", t0), ("pressure", p0)):
                guess[name] = start + float(np.interp(x, at, prof[name])) - prof[name][0]
            for name, v in guess.items():
                if not getattr(sb, name).fixed:
                    getattr(sb, name).set_value(v)
            for j in comps:
                sb.mole_frac_comp[j].set_value(flow[j] / f)
                sb.mole_frac_phase_comp[phase, j].set_value(flow[j] / f)
            sb.flow_mol_phase[phase].set_value(f)
        if not self.config.linear_pressure:
            self.friction[t].set_value(pyo.value(self.pressure_drop[t]))
        _calculate(self.area, self.geometry)
        self._seed_balances(t, xs)
        _solve_square(self, t, "plug-flow")

    def _seed_balances(self, t, xs):
        """Values of the flow, derivative and source variables that belong to the states."""
        cv = self.control_volume
        for (tt, x, p, j), con in cv.material_flow_linking_constraints.items():
            _calculate(cv._flow_terms[tt, x, p, j], con)
        for (tt, x, p), con in cv.enthalpy_flow_linking_constraint.items():
            _calculate(cv._enthalpy_flow[tt, x, p], con)
        for x in xs[1:]:
            _calculate(cv.deltaP[t, x], self.pressure_gradient_eqn[t, x])
            _calculate(cv.pressure_dx[t, x], cv.pressure_balance[t, x])
            for r in self.config.reaction_package.rate_reaction_idx:
                _calculate(cv.rate_reaction_extent[t, x, r], self.performance_eqn[t, x, r])
        for idx, con in cv.rate_reaction_stoichiometry_constraint.items():
            _calculate(cv.rate_reaction_generation[idx], con)
        for var, disc in ((cv.material_flow_dx, cv.material_flow_dx_disc_eq),
                          (cv.enthalpy_flow_dx, cv.enthalpy_flow_dx_disc_eq)):
            for idx, con in disc.items():
                if con.active:
                    _calculate(var[idx], con)
        if self.config.temperature_profile != "Adiabatic":
            for x in xs[1:]:
                _calculate(cv.heat[t, x], cv.enthalpy_balances[t, x])


@declare_process_block_class("KineticCSTR")
class KineticCSTRData(CSTRData):
    """IDAES stirred tank that is initialised at the outlet state already loaded in it."""

    CONFIG = CSTRData.CONFIG()
    CONFIG.has_heat_of_reaction = True
    CONFIG.has_heat_transfer = True
    CONFIG.has_pressure_change = True

    def initialize_build(self, outlvl=None, optarg=None, solver=None, **kwargs):
        cv, t = self.control_volume, self.flowsheet().time.first()
        inlet, outlet = cv.properties_in[t], cv.properties_out[t]
        rxns = self.config.reaction_package
        # extents from the change of the flows between the two states
        comps, keys = list(outlet.mole_frac_comp), list(rxns.rate_reaction_idx)
        nu = np.array([[rxns.rate_reaction_stoichiometry[r, outlet.phase_list.first(), j] for r in keys]
                       for j in comps], float)
        change = np.array([pyo.value(outlet.flow_mol * outlet.mole_frac_comp[j]
                                     - inlet.flow_mol * inlet.mole_frac_comp[j]) for j in comps])
        for r, xi in zip(keys, np.linalg.lstsq(nu, change, rcond=None)[0]):
            cv.rate_reaction_extent[t, r].set_value(float(xi))
        for idx, con in cv.rate_reaction_stoichiometry_constraint.items():
            _calculate(cv.rate_reaction_generation[idx], con)
        phase = outlet.phase_list.first()
        outlet.flow_mol_phase[phase].set_value(pyo.value(outlet.flow_mol))
        for j in comps:
            outlet.mole_frac_phase_comp[phase, j].set_value(pyo.value(outlet.mole_frac_comp[j]))
        _calculate(cv.deltaP[t], cv.pressure_balance[t])
        _calculate(cv.heat[t], cv.enthalpy_balances[t])
        _solve_square(self, t, "stirred-tank")


def _flow_vol(state, phase: str):
    """Volumetric flow of a single-phase state, m3/s, as a plain expression."""
    u = pyo.units
    if phase == "Vap":
        return state.flow_mol / state.dens_mol_phase[phase]
    data = {j: _dw(state.params.get_component(j)) for j in state.component_list}
    return state.flow_mol * sum(
        state.mole_frac_comp[j] / corr.dens_liq_value(d["dens_liq"], state.temperature / u.K, d["tc"], d["pc"])
        for j, d in data.items()) * u.m**3 / u.mol


# ---------------------------------------------------------------------------
# conversion
# ---------------------------------------------------------------------------
REACTORS = ("Reactor_CSTR", "Reactor_PFR")
# How well the reactor has to be reproduced, as the largest error of an outlet flow relative to
# the largest change over the reactor (for one reaction: the relative error of its extent).
CHECK_TOL = 0.01
# ... and the error of the temperature change of an adiabatic one
CHECK_TOL_DT = 0.02
# Many files of DWSIM 5 and 6.0 hold a duty that misses part of the reaction heat; a saved duty further
# than this from the enthalpies of the saved streams is not a reference.
DUTY_TOL = 0.01
# The check fixes the rate to about deviation / response, where response is the relative change of the
# outlet per relative change of the rate. At complete conversion or equilibrium that says nothing about
# the rate: the response vanishes (MIN_RESPONSE, far above the rounding noise of about 1e-9), or the
# accuracy is worse than USELESS. An accuracy worse than RATE_ACCURACY is mentioned.
MIN_RESPONSE = 1e-5
RATE_ACCURACY = 0.05
USELESS = 0.5
# A compound whose own change is missed by more than USELESS refuses the reactor, if the error is more than
# this part of the largest change (below it the saved flows themselves are not that accurate).
BYPRODUCT_TOL = 1e-3


def _mixture(streams, key_of: Dict[str, str]) -> dict:
    total = sum(s.flow_mol for s in streams)
    return {"flow_mol": total, "temperature": streams[0].temperature, "pressure": streams[0].pressure,
            "x": {k: sum(s.flow_mol * s.z.get(n, 0.0) for s in streams) / total for n, k in key_of.items()}}


def _volume_ratio(fluid: Fluid, state: dict, density: float) -> Optional[float]:
    """Liquid volume behind the density (kg/m3) DWSIM saved over that of the converted model."""
    if not (math.isfinite(density) and density > 0.0):
        return None
    x = np.array([state["x"].get(k, 0.0) for k in fluid.keys])
    mw = sum(xi * c["mw"] for xi, c in zip(x, fluid.comps)) / 1000.0
    ratio = mw / density / fluid.volume(state["temperature"], state["pressure"], x)
    return ratio if 0.5 < ratio < 2.0 else None


def _case(fs, u, key_of: Optional[Dict[str, str]] = None) -> Tuple[ReactorCase, List, bool]:
    """The reactor as numbers, its reactions in the order of its laws, and whether the pressure drop
    is a user-defined, linear one. Raises :class:`KineticsError` if it is outside the scope."""
    from .codegen import _Ctx
    ctx, pfr = _Ctx(fs), u.kind == "Reactor_PFR"
    if len(u.inlets) != 1 or 0 not in u.outlets:
        raise KineticsError(f"it has {len(u.inlets)} connected inlet(s) and {len(u.outlets)} outlet(s), "
                            "expected 1 and 1")
    inlet, outs = fs.streams[next(iter(u.inlets.values()))], {i: fs.streams[s] for i, s in u.outlets.items()}
    for s in (inlet, *outs.values()):
        if not (math.isfinite(s.temperature) and math.isfinite(s.pressure) and math.isfinite(s.flow_mol)):
            raise KineticsError(f"its stream '{s.tag}' has no calculated state in the file")
    out = outs.pop(0)
    for s in outs.values():
        if ctx.label(s) or s.sink:
            raise KineticsError("it has a second outlet in use; only a single outlet is supported")
    labels = {ctx.label(inlet), ctx.label(out)}
    if labels not in ({"V"}, {"L"}):
        raise KineticsError("its contents are not a single phase from inlet to outlet")
    phase = "Vap" if labels == {"V"} else "Liq"
    if max(s.solid_fraction for s in (inlet, out)) > 1e-6:
        raise KineticsError("DWSIM found a solid in it")

    reaction_set = fs.reaction_sets.get(ctx.s(u, "ReactionSetID"))
    entries = reaction_set.reactions if reaction_set else []
    active = [(fs.reaction_defs[e["reaction_id"]], e["rank"]) for e in entries
              if e.get("active", True) and e["reaction_id"] in fs.reaction_defs]
    active = [(r, rank) for r, rank in active if r.kinetics]
    if not active:
        raise KineticsError("its reaction set holds no active kinetic reaction")
    for r, _ in active:
        kind = r.phase.lower()
        if kind not in ("mixture", "vapor" if phase == "Vap" else "liquid"):
            raise KineticsError(f"reaction '{r.name}' runs in the {kind.replace('_', ' and ')} phase, but the "
                                f"reactor holds {'vapour' if phase == 'Vap' else 'liquid'} only")

    if key_of is None:
        names = [n for n in fs.compounds if any(s.z.get(n, 0.0) > 1e-12 for s in (inlet, out))
                 or any(n == c for r, _ in active for c, *_ in r.kinetics["orders"])]
        key_of = {n: fs.compounds[n].key for n in names}
    ids = dict.fromkeys((u.package_id, inlet.package_id, out.package_id))
    packages = [fs.packages[i] for i in ids if i in fs.packages] or list(fs.packages.values())[:1]
    for p in packages:
        if p.kind not in SUPPORTED_PACKAGES:
            raise KineticsError(f"its property package '{p.kind}' is not supported")
    try:
        spec = thermo_spec(fs, packages[0], list(key_of))
    except (ThermoError, IndexError) as err:
        raise KineticsError(str(err)) from err

    formation = {n: fs.compounds[n].ig_hf for n in key_of}
    laws = [rate_law(r, key_of, formation) for r, _ in active]
    volume = ctx.f(u, "Volume", 0.0)
    if not volume > 0.0:
        raise KineticsError("it has no volume")
    mode = ctx.s(u, "ReactorOperationMode", "Isothermic")
    if mode not in (("Isothermic", "OutletTemperature", "Adiabatic") if pfr else ("Isothermic", "OutletTemperature")):
        raise KineticsError(f"its operating mode '{mode}' is not supported")
    if pfr:
        loading, voids = ctx.f(u, "CatalystLoading", 0.0), ctx.f(u, "CatalystVoidFraction", 0.0)
        packed = loading > 0.0 and voids > 0.0
        # DWSIM integrates over the voids and divides the catalytic rate by the void fraction
        scale = [loading if law["catalytic"] else (voids if packed else 1.0) for law in laws]
        if any(law["catalytic"] for law in laws) and not packed:
            raise KineticsError("it has a catalytic reaction but no catalyst loading or no void fraction")
    else:
        if ctx.f(u, "Headspace", 0.0) > 0.0:
            raise KineticsError("it has a headspace, which no DWSIM sample confirms")
        catalyst = ctx.f(u, "CatalystAmount", 0.0)
        scale = [catalyst / volume if law["catalytic"] else 1.0 for law in laws]
        if any(law["catalytic"] for law in laws) and not catalyst > 0.0:
            raise KineticsError("it has a catalytic reaction but no catalyst")
    fluid = Fluid(spec, phase)
    mixtures = [_mixture([s], key_of) for s in (inlet, out)]
    if not all(math.isfinite(x) for m in mixtures for x in m["x"].values()):
        raise KineticsError("the composition saved at its inlet or outlet is not a number")
    if phase == "Liq":
        # a stirred tank reacts at its outlet state, a tube between the two
        ratios = [r for r in (_volume_ratio(fluid, m, s.liquid_density)
                              for m, s in list(zip(mixtures, (inlet, out)))[0 if pfr else 1:]) if r]
        if ratios:
            fluid.volume_ratio = float(np.mean(ratios))
    for law, s in zip(laws, scale):
        law["phase"], law["scale"] = phase, s
        if phase == "Liq" and law["basis"] == "MolarConc":
            law["volume_ratio"] = fluid.volume_ratio
    linear = ctx.s(u, "UseUserDefinedPressureDrop", "false").lower() == "true"
    case = ReactorCase(fluid, laws, scale, volume, mode, *mixtures, {k: formation[n] for n, k in key_of.items()},
                       [rank for _, rank in active])
    return case, [r for r, _ in active], linear


def _duty_of_streams(case: ReactorCase, inlet, outlet) -> Optional[float]:
    """W, from the enthalpies DWSIM saved with the two streams and the change in composition."""
    h = outlet.flow_mass * outlet.enth_mass - inlet.flow_mass * inlet.enth_mass
    return float(h + (case.n1 - case.n0) @ case.hf) if math.isfinite(h) else None


def _out_of_range(case: ReactorCase, temperatures: Sequence[float]) -> Optional[str]:
    lo, hi = min(temperatures), max(temperatures)
    for rate in case.laws:
        if not (rate.in_range(lo) and rate.in_range(hi)):
            a, b = rate.law["t_range"]
            return (f"reaction '{rate.law['name']}' is only valid from {a:g} to {b:g} K and DWSIM switches it off "
                    f"outside; the reactor runs from {lo:.1f} to {hi:.1f} K")
    return None


def _accuracy_of_each_rate(slopes: np.ndarray, error: np.ndarray) -> List[float]:
    """Relative accuracy to which the saved outlet confirms each rate of several reactions.

    ``slopes`` holds the change of the outlet flows per relative change of each rate (a column per
    reaction), ``error`` the remaining difference of the flows. Only the part of a column that the
    other reactions cannot give tells anything about its rate; near equilibrium, or if one
    reaction is the sum of others, there is none.
    """
    out = []
    for i in range(slopes.shape[1]):
        others = np.delete(slopes, i, axis=1)
        own = slopes[:, i] - others @ np.linalg.lstsq(others, slopes[:, i], rcond=1e-9)[0]
        size = float(np.linalg.norm(own))
        a = abs(float(own @ error)) / size**2 if size > MIN_RESPONSE else math.inf
        out.append(math.inf if a > USELESS else a)
    return out


def check(fs, u) -> dict:
    """Recalculate a reactor from its saved inlet and compare it with its saved outlet.

    Returns the ``deviation`` and the relative ``rate_accuracy`` to which it confirms the rate
    (infinite if the outlet does not depend on it), and ``rate_accuracies`` for each reaction on its
    own; raises :class:`KineticsError` with the reason if the reactor is out of scope or not
    reproduced.
    """
    case, _, linear = _case(fs, u)
    reason = _out_of_range(case, (case.t0, case.t1))
    if reason:
        raise KineticsError(reason)
    if case.mode == "Isothermic" and abs(case.t1 - case.t0) > 0.1:
        raise KineticsError(f"it is isothermal, but its saved outlet ({case.t1:.2f} K) is not at the inlet "
                            f"temperature ({case.t0:.2f} K)")
    if not np.abs(case.n1 - case.n0).max() > 1e-9 * case.n0.sum():
        raise KineticsError("nothing reacts in the saved result, so its rate law cannot be checked")
    if u.kind == "Reactor_PFR":
        try:
            step = float(u.params.get("dV", 0.01)) or 0.01
        except (TypeError, ValueError):
            step = 0.01
        if not 1e-4 <= step <= 1.0:
            raise KineticsError(f"its volume step {step:g} is not usable")
        # A step more is a larger reactor: with coarse steps that would hide a wrong rate constant,
        # and only files with 100 steps show it.
        runs = {extra: replay_pfr(case, step, extra, linear) for extra in ((False, True) if step <= 0.02 else (False,))}
        extra = min(runs, key=lambda e: case.deviation(runs[e]["outlet"]))
        run = runs[extra]

        def outlet(factors):
            return replay_pfr(case.scaled(factors), step, extra, linear)["outlet"]
    else:
        run = solve_cstr(case)

        def outlet(factors):
            return solve_cstr(case.scaled(factors))["outlet"]
    deviation = case.deviation(run["outlet"])
    if deviation > CHECK_TOL:
        base = case.index[case.laws[0].law["base"]]
        x = [f"{1.0 - n[base] / case.n0[base]:.4g}" for n in (run["outlet"], case.n1)] if case.n0[base] > 0.0 else []
        if len(set(x)) == 2:
            conv = "conversion of {} {} calculated against {} saved".format(case.fluid.comps[base]["name"], *x)
        else:
            conv = f"outlet flows off by {deviation:.1%} of the largest change"
        raise KineticsError(f"the saved rate law does not reproduce the saved outlet ({conv})")
    # The largest change hides a by-product: its own rate law may be wrong by any factor.
    largest = np.abs(case.n1 - case.n0).max()
    error = run["outlet"] - case.n1
    wrong = np.abs(error) > np.maximum(USELESS * np.abs(case.n1 - case.n0), BYPRODUCT_TOL * largest)
    if wrong.any():
        i = int(np.argmax(np.where(wrong, np.abs(error), 0.0)))
        raise KineticsError("the saved rate laws do not reproduce the saved outlet (change of {} {:.4g} mol/s "
                            "calculated against {:.4g} saved)".format(
                                case.fluid.comps[i]["name"], *(n[i] - case.n0[i] for n in (run["outlet"], case.n1))))
    dt_tol = max(CHECK_TOL_DT * abs(case.t1 - case.t0), 0.05)
    if case.mode == "Adiabatic" and abs(run["temperature"] - case.t1) > dt_tol:
        raise KineticsError(f"the adiabatic outlet temperature is {run['temperature']:.1f} K calculated against "
                            f"{case.t1:.1f} K saved")
    # change of the outlet per relative change of the rate; about 1 at low conversion
    response = float(np.abs(outlet(1.1) - run["outlet"]).max() / largest) / 0.1
    accuracy = deviation / response if response > MIN_RESPONSE else math.inf
    accuracy = math.inf if accuracy > USELESS else accuracy
    each = [accuracy]
    if len(case.laws) > 1:
        slopes = np.array([outlet(1.0 + 0.1 * row) - run["outlet"] for row in np.eye(len(case.laws))]).T / 0.1
        each = _accuracy_of_each_rate(slopes / largest, error / largest)
    if any(a > RATE_ACCURACY and not rate.law["unit_stated"] and rate.law["basis"] != "MolarFrac"
           for a, rate in zip(each, case.laws)):
        raise KineticsError("it states no unit for its rate, and the saved outlet does not depend on the rate enough "
                            "to tell which one is meant")
    return {"deviation": deviation, "rate_accuracy": accuracy, "rate_accuracies": each}


EXHAUSTED = 1e-10           # mole fraction of a compound that has reacted away completely


def _solved(fs, u, key_of: Dict[str, str]):
    """Check a reactor and solve it as the converted model will: the results of :func:`check`,
    :func:`_case` and :func:`solve_pfr` or :func:`solve_cstr`."""
    result = check(fs, u)
    case, rxns, linear = _case(fs, u, key_of)
    if u.kind == "Reactor_PFR":
        solution = solve_pfr(case, linear)
        reason = _out_of_range(case, list(solution["temperatures"]))
        if reason:
            raise KineticsError(reason)
    else:
        solution = solve_cstr(case)
    x = solution["outlet"] / solution["outlet"].sum()
    for rate in case.laws:
        orders = {} if rate.law["catalytic"] else rate.law["forward"]["orders"]
        used_up = [c for c, order in orders.items() if 0.0 < order < 1.0 and x[case.index[c]] < EXHAUSTED]
        if used_up:
            name = case.fluid.comps[case.index[used_up[0]]]["name"]
            raise KineticsError(f"{name} reacts away completely with an order below one; the rate has no derivative "
                                "there and the model could not be solved")
    return result, case, rxns, linear, solution


def blocker(fs, u) -> Optional[str]:
    """Why a kinetic reactor cannot be converted, or None.

    This runs before the flowsheet is converted, so that a reactor that stays cut leaves the
    compounds, streams and property packages of the rest as they are without it.
    """
    present = {n: c.key for n, c in fs.compounds.items() if any(s.z.get(n, 0.0) > 1e-12 for s in fs.streams.values())}
    try:
        _solved(fs, u, present)
    except KineticsError as err:
        return str(err)
    except (ArithmeticError, ValueError, np.linalg.LinAlgError) as err:
        # whatever a file holds, a reactor that cannot be recalculated must not take the rest with it
        return f"it cannot be recalculated from the saved data ({err})"
    return None


def kinetic_reactor(ctx, u):
    """Unit handler of ``Reactor_PFR`` and ``Reactor_CSTR`` (after :func:`blocker` let them pass)."""
    from .codegen import ConversionError, UnitPlan, _num
    from .ir import sanitize
    pfr, tag = u.kind == "Reactor_PFR", u.tag
    try:
        result, case, rxns, linear, solution = _solved(ctx.fs, u, ctx.key_of)
    except KineticsError as err:
        raise ConversionError([f"{u.kind} '{tag}': {err}"]) from err

    laws: Dict[str, dict] = {}
    for r, rate in zip(rxns, case.laws):
        key = sanitize(r.name or r.id)
        while key in laws:
            key += "_2"
        laws[key] = rate.law
    spec: dict = {"reactions": laws}
    inlet, outlet = ctx.in_stream(u, next(iter(u.inlets))), ctx.out_stream(u)
    # A reactor that passed the check holds one phase, so it always gets the single-phase variant of
    # its package, with phases="vle" too: a flash at every collocation point would only add trouble.
    package = u.package_id if u.package_id in ctx.pkg_key_of else inlet.package_id
    phase_set = (ctx.pkg_key_for(package), case.fluid.phase)
    ctx.phase_sets.add(phase_set)
    props = ctx._props_attr(*phase_set)
    cls = "KineticPFR" if pfr else "KineticCSTR"
    ctx.imports.update({cls, "GenericReactionParameterBlock", "build_rate_config"})
    ctx.kinetics[u.key] = spec
    p = UnitPlan(u.key, tag, u.kind, idaes="PFR (collocation, saved kinetics)" if pfr else "CSTR (saved kinetics)")
    p.in_ports, p.out_ports, p.init = {next(iter(u.inlets)): f"{u.key}.inlet"}, {0: f"{u.key}.outlet"}, [u.key]
    p.build.append(f"m.fs.{u.key}_rates = GenericReactionParameterBlock(\n"
                   f"        property_package={props}, **build_rate_config(KINETICS[{u.key!r}]))")
    if pfr:
        keys = case.fluid.keys

        def short(values):
            return [float(f"{v:.6g}") for v in values]
        spec["mesh"] = [float(f"{x:.12g}") for x in solution["mesh"]]
        spec["profile"] = {"position": spec["mesh"], "temperature": short(solution["temperatures"]),
                           "pressure": short(solution["pressures"]),
                           "flow_mol_comp": {k: short(solution["flows"][:, i]) for i, k in enumerate(keys)}}
        p.build.append(
            f"m.fs.{u.key} = KineticPFR(property_package={props}, reaction_package=m.fs.{u.key}_rates,\n"
            f"        temperature_profile={case.mode!r}, linear_pressure={linear},\n"
            f"        length_domain_set=KINETICS[{u.key!r}][\"mesh\"], finite_elements={len(spec['mesh']) - 1},\n"
            f"        profile=KINETICS[{u.key!r}][\"profile\"])")
        length = ctx.f(u, "Length", 0.0)
        p.specs += [f"u.volume.fix({_num(case.volume)})  # m3",
                    f"u.length.fix({_num(length if length > 0.0 else 1.0)})  # m",
                    f"u.pressure_drop.fix({_num(case.p0 - case.p1)})  # Pa (DWSIM result)"]
        if case.mode == "Adiabatic":
            p.specs.append("u.heat_duty.fix(0.0)  # W/m, adiabatic")
    else:
        p.build.append(f"m.fs.{u.key} = KineticCSTR(property_package={props}, reaction_package=m.fs.{u.key}_rates)")
        p.specs += [f"u.volume.fix({_num(case.volume)})  # m3",
                    f"u.deltaP.fix({_num(case.p1 - case.p0)})  # Pa (DWSIM result)"]
    if case.mode == "Isothermic" and not pfr:
        p.specs.append("rt.fix_temperature_change(u, 0.0)  # isothermal")
    elif case.mode == "OutletTemperature":
        p.specs.append(f"u.outlet.temperature.fix({_num(case.t1)})  # K")
        stated = ctx.f(u, "OutletTemperature")
        if math.isfinite(stated) and abs(stated - case.t1) > 0.01:
            ctx.note(f"reactor '{tag}' is specified with an outlet of {stated:g} K, but DWSIM saved {case.t1:.2f} K "
                     "(older versions go one volume step too far); the saved temperature is used, because the "
                     "streams behind the reactor belong to it")
    dq = ctx.f(u, "DeltaQ")
    if math.isfinite(dq) and case.mode != "Adiabatic":
        p.duty = {"unit": u.key, "var": "total_heat_duty" if pfr else "heat_duty", "dwsim": dq * 1000.0}
        implied = _duty_of_streams(case, inlet, outlet)
        if implied is not None and abs(dq * 1000.0 - implied) > DUTY_TOL * max(abs(implied), abs(dq * 1000.0)):
            p.duty["dwsim"] = implied
            ctx.note(f"reactor '{tag}': DWSIM saved a duty of {dq:.5g} kW, but the enthalpies of its own saved streams "
                     f"and the enthalpies of formation give {implied / 1000.0:.5g} kW; the converted model is compared "
                     "with the latter")

    exact = case.deviation(solution["outlet"])
    if pfr:
        ctx.note(f"reactor '{tag}': recalculating it from the saved inlet with the volume steps of DWSIM gives the "
                 f"saved outlet to {result['deviation']:.1e} of the largest change; the converted model solves the "
                 f"plug-flow equations without that step error and differs by {exact:.1e} "
                 f"({len(solution['mesh']) - 1} elements; halving them changes the outlet by "
                 f"{solution['grid_change']:.0e})")
        if abs(case.p0 - case.p1) > 1e-6 * case.p0:
            ctx.note(f"reactor '{tag}': the pressure drop of {case.p0 - case.p1:.4g} Pa is fixed from the DWSIM result "
                     + ("and linear in the volume" if linear else
                        "and distributed in proportion to the volumetric flow; the friction model is not converted"))
    else:
        ctx.note(f"reactor '{tag}': recalculating it from the saved inlet gives the saved outlet to "
                 f"{result['deviation']:.1e} of the largest change")
        if abs(case.p0 - case.p1) > 1e-6 * case.p0:
            ctx.note(f"reactor '{tag}': the pressure change of {case.p1 - case.p0:.4g} Pa is fixed from the DWSIM "
                     "result")
    ratio = max((rate.law.get("volume_ratio", 1.0) for rate in case.laws), key=lambda r: abs(r - 1.0))
    if abs(ratio - 1.0) > 1e-3:
        ctx.note(f"reactor '{tag}': the liquid volume behind the concentrations is scaled by {ratio:.4f} to the "
                 "density DWSIM saved (volume_ratio in KINETICS)")
    if math.isinf(result["rate_accuracy"]):
        ctx.note(f"reactor '{tag}': its saved outlet does not depend on the reaction rate (complete conversion or "
                 "equilibrium), so the agreement does not confirm the rate constant")
    elif result["rate_accuracy"] > RATE_ACCURACY:
        ctx.note(f"reactor '{tag}': its saved outlet depends little on the reaction rate; the agreement confirms the "
                 f"rate only to about {result['rate_accuracy']:.0%}")
    if len(rxns) > 1 and math.isfinite(result["rate_accuracy"]):
        poor = [f"'{r.name or r.id}' ({'not at all' if math.isinf(a) else f'only to about {a:.0%}'})"
                for r, a in zip(rxns, result["rate_accuracies"]) if a > RATE_ACCURACY]
        if poor:
            ctx.note(f"reactor '{tag}': the saved outlet confirms the rates of single reactions poorly, because they "
                     "contribute little to it, run near equilibrium or replace each other: " + ", ".join(poor))
    if not all(rate.law["unit_stated"] for rate in case.laws):
        amounts = {rate.law["basis"] for rate in case.laws if not rate.law["unit_stated"]} - {"MolarFrac"}
        ctx.note(f"reactor '{tag}': the file states no unit for a reaction rate; the rate is taken in SI units "
                 "(mol/(m3 s), or mol/(kg s) with a catalyst)"
                 + (", and so are the concentrations or pressures in it, whatever unit the file names for them; the "
                    "saved outlet confirms that" if amounts else ""))
    return p

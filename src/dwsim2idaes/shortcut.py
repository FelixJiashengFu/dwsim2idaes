"""DWSIM's ShortcutColumn as an equation-oriented IDAES unit model.

The unit is a component separator whose split fractions follow the Fenske line,
so it answers to changes of feed, specifications and reflux ratio:

* relative volatilities ``alpha_i = K_i / K_HK`` at the feed temperature and pressure;
* ``ln(d_i / b_i) = ln(d_HK / b_HK) + Nmin ln(alpha_i)`` for every component, where
  the two parameters of the line follow from the two specifications (heavy key in
  the distillate, light key in the bottoms);
* Underwood's equations for the minimum reflux ratio, Gilliland's correlation in
  Eduljee's form for the number of stages;
* saturated products at the condenser and reboiler pressures, and the condenser
  and reboiler duties from the energy balances.

Saturated states are not taken from a vapour-liquid state block: its smoothed phase
split is least accurate exactly at a bubble or dew point. Every saturated stream is
a single-phase state block paired with the block of its *incipient* phase, the first
bubble or drop, so the fugacity equations hold without smoothing.
"""
from __future__ import annotations

import math
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Tuple

import pyomo.environ as pyo
from pyomo.common.config import ConfigBlock, ConfigValue, In
from pyomo.common.numeric_types import native_numeric_types

from idaes.core import UnitModelBlockData, declare_process_block_class
from idaes.core.solvers import get_solver
from idaes.core.util.config import is_physical_parameter_block
from idaes.core.util.exceptions import ConfigurationError, InitializationError
from idaes.core.util.model_statistics import degrees_of_freedom
from idaes.core.util.tables import create_stream_table_dataframe
import idaes.logger as idaeslog

from .thermo import refresh_lee_kesler

if TYPE_CHECKING:                                  # codegen imports this module
    from .codegen import UnitPlan, _Ctx
    from .ir import Unit

# Added to the split fractions of the non-key components so that no mole fraction
# underflows to zero (their logarithms are needed). It has to be this small: a dew point
# depends on y_i / K_i, and K_i of a salt or a glycol can be 1e-15.
TRACE_SPLIT = 1e-30
# A key specification below this cannot be resolved next to the other component flows.
MIN_KEY_FRAC = 1e-10
GAS_CONSTANT = 8.314462618
# A cubic equation of state with a single root is liquid-like below about this
# compressibility factor and gas-like above (0.307 is Z at the Peng-Robinson critical point).
CUBIC_CRITICAL_Z = 0.307
# Lower temperature bound of the reflux of a partial condenser.
MIN_REFLUX_K = 20.0
# Components with less than this in the feed do not enter Underwood's equations.
UNDERWOOD_MIN_Z = 1e-6
# ln of the relative volatility of a component that leaves completely with one product.
BEYOND = 50.0

_OTHER = {"Liq": "Vap", "Vap": "Liq"}


# ---------------------------------------------------------------------------
# the method on plain numbers (initialisation, conversion checks and tests)
# ---------------------------------------------------------------------------
def _sigmoid(u: float) -> float:
    e = math.exp(-abs(u))                          # accurate for a share of 1e-30 as well
    return 1.0 / (1.0 + e) if u > 0.0 else e / (1.0 + e)


def _bisect(f, lo: float, hi: float, flo: float) -> float:
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if mid in (lo, hi):
            break
        if (f(mid) > 0.0) == (flo > 0.0):
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def fenske_split(z: Dict[str, float], ln_alpha: Dict[str, float], light: str, heavy: str,
                 x_light_bottoms: float, x_heavy_distillate: float, near: Optional[float] = None) -> dict:
    """Product split of the Fenske line through the two key specifications.

    ``z``: feed mole fractions, ``ln_alpha``: ln(K_i / K_heavy). Returns the distillate
    fraction ``D`` (mol per mol of feed), the line parameters ``a`` = ln(d_HK/b_HK) and
    ``nmin``, and the product compositions ``xd`` and ``xb``. With components beside the
    keys and loose specifications, two distillate rates can meet both of them; the one
    closest to ``near`` is returned, without ``near`` the one of the sharper separation.
    """
    if not ln_alpha[light] > 0.0:
        raise ValueError(f"the light key {light} is not more volatile than the heavy key {heavy} "
                         "at the feed conditions")
    zl, zh = z[light], z[heavy]

    def line(d):
        """(a, nmin) for a distillate fraction d; None where a key balance is impossible."""
        dh, bl = d * x_heavy_distillate, (1.0 - d) * x_light_bottoms
        if not (0.0 < dh < zh and 0.0 < bl < zl):
            return None
        a = math.log(dh / (zh - dh))
        return a, (math.log((zl - bl) / bl) - a) / ln_alpha[light]

    def residual(d):
        a, n = line(d)
        nonkeys = sum(z[j] * _sigmoid(a + n * ln_alpha[j]) for j in z if j not in (light, heavy))
        return d * x_heavy_distillate + zl - (1.0 - d) * x_light_bottoms + nonkeys - d

    # both key balances are possible for lo < D < hi
    lo = max(0.0, 1.0 - zl / x_light_bottoms)
    hi = min(1.0, zh / x_heavy_distillate)
    n = 400
    grid = [lo + (hi - lo) * (k + 0.5) / n for k in range(n)]
    # the ends matter when nearly all of the feed leaves on one side
    grid = [lo + (hi - lo) * 10.0 ** -k for k in range(9, 2, -1)] + grid \
        + [hi - (hi - lo) * 10.0 ** -k for k in range(3, 10)]
    points = [(d, residual(d)) for d in grid if line(d) is not None]
    roots = []
    for (d0, r0), (d1, r1) in zip(points, points[1:]):
        if r0 == 0.0 or (r0 > 0.0) != (r1 > 0.0):
            d = d0 if r0 == 0.0 else _bisect(residual, d0, d1, r0)
            a, nmin = line(d)
            if nmin > 0.0:                         # else the light key would leave at the bottom
                roots.append((d, a, nmin))
    if not roots:
        raise ValueError("the key specifications leave no distillate rate that closes the mass balance "
                         "with a positive number of stages")
    d, a, nmin = max(roots, key=lambda r: r[2]) if near is None else min(roots, key=lambda r: abs(r[0] - near))
    u = {j: a + nmin * ln_alpha[j] for j in z}
    return {"D": d, "a": a, "nmin": nmin,
            "xd": {j: z[j] * _sigmoid(u[j]) / d for j in z},
            "xb": {j: z[j] * _sigmoid(-u[j]) / (1.0 - d) for j in z}}


def _solve_linear(a: List[List[float]], b: List[float]) -> List[float]:
    """Gaussian elimination with partial pivoting (a handful of unknowns)."""
    n = len(b)
    m = [row[:] + [rhs] for row, rhs in zip(a, b)]
    for i in range(n):
        p = max(range(i, n), key=lambda r: abs(m[r][i]))
        if m[p][i] == 0.0:
            raise ValueError("singular system")
        m[i], m[p] = m[p], m[i]
        for r in range(n):
            if r != i:
                f = m[r][i] / m[i][i]
                m[r] = [x - f * y for x, y in zip(m[r], m[i])]
    return [m[i][n] / m[i][i] for i in range(n)]


def underwood(z: Dict[str, float], ln_alpha: Dict[str, float], xd: Dict[str, float],
              light: str, heavy: str, q: float, distributed: Sequence[str] = ()) -> dict:
    """Minimum reflux ratio from Underwood's equations.

    ``distributed`` are the components between the keys, by rising volatility. Every gap
    between neighbouring volatilities holds one root theta; the roots give one equation
    each for the minimum reflux ratio and the distillate content of the distributed
    components at minimum reflux. ``z`` holds only the components to be counted.
    """
    nodes = [ln_alpha[c] for c in (heavy, *distributed, light)]
    if any(hi <= lo for lo, hi in zip(nodes, nodes[1:])):
        raise ValueError("the volatilities of the components between the keys are not in rising order")

    def term(j, ln_theta):
        return 1.0 / (1.0 - math.exp(min(ln_theta - ln_alpha[j], 700.0)))

    w = []
    for lo, hi in zip(nodes, nodes[1:]):
        def f(x, lo=lo, hi=hi):
            t = lo + (hi - lo) * x
            return sum(z[j] * term(j, t) for j in z) - (1.0 - q)
        # f rises from -inf to +inf between two neighbouring poles
        w.append(_bisect(f, 1e-14, 1.0 - 1e-14, -1.0))
    ln_theta = [lo + (hi - lo) * x for lo, hi, x in zip(nodes, nodes[1:], w)]
    rows, rhs = [], []
    for t in ln_theta:
        rows.append([1.0] + [-term(j, t) for j in distributed])
        rhs.append(sum(xd[j] * term(j, t) for j in z if j not in distributed) - 1.0)
    rmin, *x_dist = _solve_linear(rows, rhs)
    return {"rmin": rmin, "w": w, "theta": [math.exp(t) for t in ln_theta],
            "x_distributed": dict(zip(distributed, x_dist))}


def gilliland_stages(nmin: float, rmin: float, reflux: float) -> float:
    """Theoretical stages, Gilliland's correlation in Eduljee's form (as DWSIM)."""
    x = (reflux - rmin) / (reflux + 1.0)
    if x < 0.0:
        return float("inf")                       # below minimum reflux
    y = 0.75 * (1.0 - x ** 0.5668)
    return (nmin + y) / (1.0 - y)


# ---------------------------------------------------------------------------
# IDAES unit model
# ---------------------------------------------------------------------------
def _ln_phi(sb, phase: str, j: str):
    """ln(fugacity coefficient) of component ``j`` in ``phase``, from any equation of state.

    Written as fugacity / (x P), so an activity-coefficient liquid or a Henry constant
    works as well as a cubic equation of state.
    """
    return pyo.log(sb.fug_phase_comp[phase, j] / (sb.mole_frac_phase_comp[phase, j] * sb.pressure))


def _evaluate(expr, memo: dict) -> float:
    """Value of a Pyomo expression that visits every shared named expression once.

    ``pyo.value`` walks the same named expression again wherever it is used; in a cubic
    equation of state that makes one fugacity coefficient cost tens of milliseconds.
    """
    if expr.__class__ in native_numeric_types:
        return expr
    if not expr.is_expression_type():
        return pyo.value(expr)
    if expr.is_named_expression_type():
        if id(expr) not in memo:
            memo[id(expr)] = _evaluate(expr.expr, memo)
        return memo[id(expr)]
    return expr._apply_operation([_evaluate(a, memo) for a in expr.args])


def _ln_phi_values(sb, phase: str) -> Dict[str, float]:
    memo: dict = {}
    return {j: _evaluate(_ln_phi(sb, phase, j), memo) for j in sb.component_list}


def _load_state(sb, phase: str, flow: float, temperature: float, pressure: float, x: Dict[str, float]):
    """Set every variable of a single-phase state block (fixed ones are left alone)."""
    def put(v, val):
        if not v.fixed:
            v.set_value(val, skip_validation=True)
    put(sb.flow_mol, flow)
    put(sb.flow_mol_phase[phase], flow)
    put(sb.temperature, temperature)
    put(sb.pressure, pressure)
    put(sb.phase_frac[phase], 1.0)
    for j, v in x.items():
        v = max(v, 1e-300)                         # its logarithm is needed
        put(sb.mole_frac_comp[j], v)
        put(sb.mole_frac_phase_comp[phase, j], v)
    refresh_lee_kesler(sb)                         # its densities are variables; nothing is solved here


def _load_wilson_trial(inc, phase: str, temperature: float, pressure: float, x: Dict[str, float]):
    """Load a start composition for the incipient phase of ``x`` (in ``phase``).

    Wilson's K-values put the trial phase on the right side, so that successive
    substitution with a cubic equation of state does not fall into y = x.
    """
    sign = 1.0 if phase == "Liq" else -1.0
    y = {}
    for j, v in x.items():
        c = inc.params.get_component(j)
        tc, pc, omega = (pyo.value(p) for p in (c.temperature_crit, c.pressure_crit, c.omega))
        ln_k = math.log(pc / pressure) + 5.373 * (1.0 + omega) * (1.0 - tc / temperature)
        y[j] = v * math.exp(max(min(sign * ln_k, 200.0), -200.0))
    total = sum(y.values())
    _load_state(inc, _OTHER[phase], 1.0, temperature, pressure, {j: v / total for j, v in y.items()})


@declare_process_block_class("ShortcutColumn")
class ShortcutColumnData(UnitModelBlockData):
    """Shortcut distillation column (Fenske, Underwood, Gilliland).

    Fix ``heavy_key_in_distillate``, ``light_key_in_bottoms``, ``reflux_ratio`` and the
    pressures of the ``distillate`` and ``bottoms`` ports. Results besides the products:
    ``condenser_duty`` and ``reboiler_duty`` (W into the fluid, so the condenser's is
    negative), ``minimum_stages``, ``minimum_reflux_ratio``, ``number_of_stages`` and
    ``feed_stage``, counted from the bottom.

    Loose key fractions can be met by two distillate flows; :meth:`initialize` picks the
    one closest to the start value of ``distillate.flow_mol``.
    """

    CONFIG = ConfigBlock()
    CONFIG.declare("dynamic", ConfigValue(default=False, domain=In([False])))
    CONFIG.declare("has_holdup", ConfigValue(default=False, domain=In([False])))
    CONFIG.declare("property_package", ConfigValue(
        domain=is_physical_parameter_block,
        doc="Package of the feed. Its phases decide how K-values are found: with both phases from "
            "the feed's flash, with one phase from the incipient other phase at the feed's T and P."))
    CONFIG.declare("liquid_property_package", ConfigValue(domain=is_physical_parameter_block))
    CONFIG.declare("vapor_property_package", ConfigValue(domain=is_physical_parameter_block))
    CONFIG.declare("light_key", ConfigValue(domain=str))
    CONFIG.declare("heavy_key", ConfigValue(domain=str))
    CONFIG.declare("condenser_type", ConfigValue(
        default="total", domain=In(["total", "partial"]),
        doc="total: liquid distillate at its bubble point; partial: vapour distillate at its dew point, "
            "with a reflux of the same composition at its bubble point (DWSIM's simplification)"))
    CONFIG.declare("minimum_reflux", ConfigValue(
        default=True, domain=bool, doc="Build Underwood's equations and the stage count"))
    CONFIG.declare("distributed_components", ConfigValue(
        default=[], domain=list, doc="Components between the keys, by rising volatility"))
    CONFIG.declare("trace_components", ConfigValue(
        default=[], domain=list, doc="Components left out of Underwood's equations"))

    # -- construction --------------------------------------------------------
    def build(self):
        super().build()
        cfg = self.config
        time = self.flowsheet().time
        comps = cfg.liquid_property_package.component_list
        lk, hk = cfg.light_key, cfg.heavy_key
        for c in (lk, hk, *cfg.distributed_components, *cfg.trace_components):
            if c not in comps:
                raise ConfigurationError(f"{self.name}: '{c}' is not a component of the property package")
        if lk == hk:
            raise ConfigurationError(f"{self.name}: light and heavy key are the same component")

        feed_phases = [str(p) for p in cfg.property_package.phase_list]
        two_phase = len(feed_phases) > 1
        self.feed_state = cfg.property_package.build_state_block(
            time, defined_state=True, has_phase_equilibrium=two_phase, doc="Feed")
        total = cfg.condenser_type == "total"
        self._top_phase = "Liq" if total else "Vap"
        self.distillate_state = self._package(self._top_phase).build_state_block(
            time, defined_state=False, has_phase_equilibrium=False, doc="Saturated distillate")
        self.bottoms_state = self._package("Liq").build_state_block(
            time, defined_state=False, has_phase_equilibrium=False, doc="Bottoms at its bubble point")
        # total condenser: the overhead vapour at its dew point;
        # partial condenser: the reflux, taken like DWSIM as the liquid of the distillate's
        # composition at its bubble point
        self.condenser_state = self._package(_OTHER[self._top_phase]).build_state_block(
            time, defined_state=True, has_phase_equilibrium=False, doc="Overhead vapour or reflux")
        self.add_port(name="inlet", block=self.feed_state, doc="Feed")
        self.add_port(name="distillate", block=self.distillate_state, doc="Distillate")
        self.add_port(name="bottoms", block=self.bottoms_state, doc="Bottoms")

        # specifications
        self.heavy_key_in_distillate = pyo.Var(time, initialize=0.01, bounds=(0.0, 1.0),
                                               doc="Mole fraction of the heavy key in the distillate")
        self.light_key_in_bottoms = pyo.Var(time, initialize=0.01, bounds=(0.0, 1.0),
                                            doc="Mole fraction of the light key in the bottoms")
        self.reflux_ratio = pyo.Var(time, initialize=1.5, bounds=(0.0, None), doc="L / D")

        # K-values at the feed
        self.feed_log_k = pyo.Var(time, comps, initialize=0.0, doc="ln(K) at the feed T and P")
        if two_phase:
            self._feed_phase = None

            @self.Constraint(time, comps, doc="K-values of the flashed feed")
            def feed_log_k_eqn(b, t, j):
                s = b.feed_state[t]
                return b.feed_log_k[t, j] == _ln_phi(s, "Liq", j) - _ln_phi(s, "Vap", j)
        else:
            self._feed_phase = feed_phases[0]
            self._add_incipient("feed", self.feed_state, self._feed_phase, saturated=False)

        @self.Expression(time, comps, doc="ln of the volatility relative to the heavy key")
        def log_relative_volatility(b, t, j):
            return b.feed_log_k[t, j] - b.feed_log_k[t, hk]

        # Fenske line
        self.heavy_key_log_split = pyo.Var(time, initialize=-5.0, bounds=(-60.0, 60.0),
                                           doc="ln(d/b) of the heavy key")
        self.minimum_stages = pyo.Var(time, initialize=5.0, bounds=(0.0, None),
                                      doc="Minimum number of theoretical stages (Fenske)")

        @self.Expression(time, comps, doc="ln(distillate flow / bottoms flow) of a component")
        def log_split_ratio(b, t, j):
            return b.heavy_key_log_split[t] + b.minimum_stages[t] * b.log_relative_volatility[t, j]

        @self.Expression(time, ("distillate", "bottoms"), comps, doc="Component split fraction")
        def split_fraction(b, t, o, j):
            u = b.log_split_ratio[t, j] if o == "distillate" else -b.log_split_ratio[t, j]
            if j in (lk, hk):
                return 1.0 / (1.0 + pyo.exp(-u))
            # the same function twice: neither form overflows on its own side, however far
            # the component is from the keys, and small shares keep their relative accuracy
            return TRACE_SPLIT + pyo.Expr_if(
                u > 0.0, 1.0 / (1.0 + pyo.exp(-u)), pyo.exp(u) / (1.0 + pyo.exp(u)))

        @self.Constraint(time, ("distillate", "bottoms"), comps, doc="Component balances")
        def component_split(b, t, o, j):
            s, f = getattr(b, o + "_state")[t], b.feed_state[t]
            return s.flow_mol * s.mole_frac_comp[j] == \
                f.flow_mol * f.mole_frac_comp[j] * b.split_fraction[t, o, j]

        # the two specifications in logarithmic form, so that a fraction of 1e-6 is met
        # with a relative and not an absolute tolerance
        @self.Constraint(time)
        def heavy_key_spec(b, t):
            f = b.feed_state[t]
            return pyo.log(b.heavy_key_in_distillate[t]) + pyo.log(b.distillate_state[t].flow_mol / f.flow_mol) \
                == pyo.log(f.mole_frac_comp[hk]) - pyo.log(1.0 + pyo.exp(-b.log_split_ratio[t, hk]))

        @self.Constraint(time)
        def light_key_spec(b, t):
            f = b.feed_state[t]
            return pyo.log(b.light_key_in_bottoms[t]) + pyo.log(b.bottoms_state[t].flow_mol / f.flow_mol) \
                == pyo.log(f.mole_frac_comp[lk]) - pyo.log(1.0 + pyo.exp(b.log_split_ratio[t, lk]))

        # saturated products and condenser
        self._add_incipient("distillate", self.distillate_state, self._top_phase, saturated=True)
        self._add_incipient("bottoms", self.bottoms_state, "Liq", saturated=True)

        @self.Constraint(time, comps)
        def condenser_composition(b, t, j):
            return b.condenser_state[t].mole_frac_comp[j] == b.distillate_state[t].mole_frac_comp[j]

        @self.Constraint(time)
        def condenser_pressure(b, t):
            return b.condenser_state[t].pressure == b.distillate_state[t].pressure

        @self.Constraint(time)
        def condenser_flow(b, t):
            ratio = b.reflux_ratio[t] + 1.0 if total else b.reflux_ratio[t]
            return b.condenser_state[t].flow_mol == ratio * b.distillate_state[t].flow_mol
        self._add_incipient("condenser", self.condenser_state, _OTHER[self._top_phase], saturated=True)
        if not total:
            # the bubble point of a distillate with permanent gases can lie far below every
            # stream of the flowsheet, which set the temperature bounds of the package
            for sb in (*self.condenser_state.values(), *self.condenser_incipient.values()):
                sb.temperature.setlb(min(MIN_REFLUX_K, sb.temperature.lb))

        # IPOPT moves a start value away from its bounds by 1e-8, far more than a trace
        # component holds; the equations keep every mole fraction positive without a bound
        for sb in (self.distillate_state, self.bottoms_state, self.condenser_state,
                   self.distillate_incipient, self.bottoms_incipient, self.condenser_incipient,
                   *(() if two_phase else (self.feed_incipient,))):
            for data in sb.values():
                for v in (*data.mole_frac_comp.values(), *data.mole_frac_phase_comp.values()):
                    v.setlb(None)

        # duties
        watt = pyo.units.J / pyo.units.s
        self.condenser_duty = pyo.Var(time, initialize=-1e5, units=watt, doc="Heat into the condenser")
        self.reboiler_duty = pyo.Var(time, initialize=1e5, units=watt, doc="Heat into the reboiler")

        @self.Constraint(time)
        def condenser_balance(b, t):
            c, d = b.condenser_state[t], b.distillate_state[t]
            dh = d.enth_mol - c.enth_mol if total else c.enth_mol - d.enth_mol
            return b.condenser_duty[t] == c.flow_mol * dh

        @self.Constraint(time)
        def enthalpy_balance(b, t):
            return sum(s[t].flow_mol * s[t].enth_mol for s in (b.distillate_state, b.bottoms_state)) == \
                b.feed_state[t].flow_mol * b.feed_state[t].enth_mol + b.condenser_duty[t] + b.reboiler_duty[t]

        # internal flows
        self.feed_liquid_fraction = pyo.Var(
            time, initialize=0.0 if self._feed_phase == "Vap" else 1.0,
            doc="Share of the feed that joins the liquid (Underwood's q)")
        if two_phase:
            @self.Constraint(time)
            def feed_liquid_fraction_eqn(b, t):
                return b.feed_liquid_fraction[t] == b.feed_state[t].phase_frac["Liq"]
        else:
            self.feed_liquid_fraction.fix()

        @self.Expression(time, doc="Liquid flow above the feed")
        def rectifying_liquid(b, t):
            return b.reflux_ratio[t] * b.distillate_state[t].flow_mol

        @self.Expression(time, doc="Vapour flow above the feed")
        def rectifying_vapor(b, t):
            return (b.reflux_ratio[t] + 1.0) * b.distillate_state[t].flow_mol

        @self.Expression(time, doc="Liquid flow below the feed")
        def stripping_liquid(b, t):
            return b.rectifying_liquid[t] + b.feed_liquid_fraction[t] * b.feed_state[t].flow_mol

        @self.Expression(time, doc="Vapour flow below the feed")
        def stripping_vapor(b, t):
            return b.stripping_liquid[t] - b.bottoms_state[t].flow_mol

        if cfg.minimum_reflux:
            self._add_minimum_reflux(time, comps)

    def _package(self, phase: str):
        return self.config.liquid_property_package if phase == "Liq" else self.config.vapor_property_package

    def _add_incipient(self, name: str, parent, phase: str, saturated: bool):
        """Pair ``parent`` (a single-phase state in ``phase``) with its incipient other phase.

        The other phase has the same T and P and the composition y_i = K_i x_i (or
        x_i = y_i / K_i). For a saturated state those fractions sum to one, which fixes
        the temperature; otherwise they are normalised.
        """
        time = self.flowsheet().time
        comps = self.config.liquid_property_package.component_list
        other = _OTHER[phase]
        inc = self._package(other).build_state_block(
            time, defined_state=True, has_phase_equilibrium=False, doc=f"First bubble or drop of {name}")
        self.add_component(name + "_incipient", inc)
        for t in time:
            inc[t].flow_mol.fix(1.0)               # an amount without meaning: only x, T, P matter
        if saturated:
            log_k = pyo.Var(time, comps, initialize=0.0, doc=f"ln(K) of the saturated {name}")
            self.add_component(name + "_log_k", log_k)
            log_sum = None
        else:
            log_k = self.component(name + "_log_k")
            log_sum = pyo.Var(time, initialize=0.0, doc="ln of the sum of the trial-phase fractions")
            self.add_component(name + "_log_sum", log_sum)
        sign = 1.0 if phase == "Liq" else -1.0

        def eq_k(b, t, j):
            liq, vap = (parent[t], inc[t]) if phase == "Liq" else (inc[t], parent[t])
            return log_k[t, j] == _ln_phi(liq, "Liq", j) - _ln_phi(vap, "Vap", j)

        def eq_x(b, t, j):
            u = sign * log_k[t, j] - (0.0 if saturated else log_sum[t])
            return inc[t].mole_frac_comp[j] == parent[t].mole_frac_comp[j] * pyo.exp(u)

        for suffix, con in (
                ("_log_k_eqn", pyo.Constraint(time, comps, rule=eq_k)),
                ("_incipient_composition", pyo.Constraint(time, comps, rule=eq_x)),
                ("_incipient_sum", pyo.Constraint(
                    time, rule=lambda b, t: sum(inc[t].mole_frac_comp[j] for j in comps) == 1.0)),
                ("_incipient_temperature", pyo.Constraint(
                    time, rule=lambda b, t: inc[t].temperature == parent[t].temperature)),
                ("_incipient_pressure", pyo.Constraint(
                    time, rule=lambda b, t: inc[t].pressure == parent[t].pressure))):
            self.add_component(name + suffix, con)

    def _add_minimum_reflux(self, time, comps):
        cfg = self.config
        lk, hk = cfg.light_key, cfg.heavy_key
        dist = list(cfg.distributed_components)
        nodes = [hk, *dist, lk]
        gaps = list(range(len(nodes) - 1))
        counted = [j for j in comps if j not in cfg.trace_components or j in (lk, hk)]

        # theta lies between the volatilities of neighbouring components; its position in
        # that gap (0..1 on a logarithmic scale) stays inside whatever the feed does
        self.underwood_position = pyo.Var(time, gaps, initialize=0.5, bounds=(1e-12, 1.0 - 1e-12))

        @self.Expression(time, gaps, doc="ln of Underwood's root in each gap")
        def log_underwood_root(b, t, k):
            lo, hi = (b.log_relative_volatility[t, nodes[i]] for i in (k, k + 1))
            return lo + (hi - lo) * b.underwood_position[t, k]

        def term(b, t, k, j):                      # alpha / (alpha - theta), without overflow
            return 1.0 / (1.0 - pyo.exp(b.log_underwood_root[t, k] - b.log_relative_volatility[t, j]))

        def pole(b, t, k):                         # removes the poles at both ends of the gap
            w = b.underwood_position[t, k]
            return w * (1.0 - w)

        @self.Constraint(time, gaps, doc="Underwood's feed equation")
        def underwood_feed(b, t, k):
            z = b.feed_state[t].mole_frac_comp
            return pole(b, t, k) * (sum(z[j] * term(b, t, k, j) for j in counted)
                                    - (1.0 - b.feed_liquid_fraction[t])) == 0.0

        def top(b, t, k):
            x = b.distillate_state[t].mole_frac_comp
            return sum(x[j] * term(b, t, k, j) for j in counted if j not in dist)

        if not dist:
            @self.Expression(time, doc="Minimum reflux ratio (Underwood)")
            def minimum_reflux_ratio(b, t):
                return top(b, t, 0) - 1.0
        else:
            self.minimum_reflux_ratio = pyo.Var(time, initialize=1.0, doc="Minimum reflux ratio (Underwood)")
            self.distributed_at_minimum_reflux = pyo.Var(
                time, dist, initialize=0.1, doc="Distillate mole fraction at minimum reflux")

            @self.Constraint(time, gaps, doc="Underwood's distillate equation")
            def underwood_distillate(b, t, k):
                return pole(b, t, k) * (
                    top(b, t, k) - 1.0 - b.minimum_reflux_ratio[t]
                    + sum(b.distributed_at_minimum_reflux[t, j] * term(b, t, k, j) for j in dist)) == 0.0

        @self.Expression(time, doc="Theoretical stages, Gilliland's correlation (Eduljee); "
                                   "infinite below the minimum reflux ratio")
        def number_of_stages(b, t):
            r = b.reflux_ratio[t]
            x = (r - b.minimum_reflux_ratio[t]) / (r + 1.0)
            y = 0.75 * (1.0 - x ** 0.5668)
            # without the switch a negative x gives a complex number
            return pyo.Expr_if(x >= 0.0, (b.minimum_stages[t] + y) / (1.0 - y), math.inf)

        @self.Expression(time, doc="Feed stage from the bottom: the stages that take the keys from the bottoms to the "
                                   "feed composition (Fenske), scaled to the actual stages; DWSIM's optimal feed stage")
        def feed_stage(b, t):
            z, xb = b.feed_state[t].mole_frac_comp, b.bottoms_state[t].mole_frac_comp
            below = pyo.log(z[lk] / z[hk] * xb[hk] / xb[lk]) / b.log_relative_volatility[t, lk]
            return below * b.number_of_stages[t] / b.minimum_stages[t]

    # -- initialisation ------------------------------------------------------
    def _k_values(self, parent, inc, phase: str, tol: float = 1e-11) -> Tuple[Dict[str, float], float]:
        """ln K and ln(sum) of the incipient phase at the T, P, x loaded in ``parent``.

        Successive substitution on the composition of the incipient phase, starting from
        the composition loaded in it.
        """
        other = _OTHER[phase]
        comps = list(parent.component_list)
        x = {j: parent.mole_frac_comp[j].value for j in comps}
        t, p = parent.temperature.value, parent.pressure.value
        own = _ln_phi_values(parent, phase)
        y = {j: inc.mole_frac_comp[j].value for j in comps}
        last = None
        for _ in range(200):
            _load_state(inc, other, 1.0, t, p, y)
            trial = _ln_phi_values(inc, other)
            # y_i phi_i(y) = x_i phi_i(x) in either direction
            ln_n = {j: math.log(x[j]) + own[j] - trial[j] for j in comps}
            big = max(ln_n.values())
            ln_s = big + math.log(sum(math.exp(v - big) for v in ln_n.values()))
            y = {j: math.exp(v - ln_s) for j, v in ln_n.items()}
            if last is not None and max(abs(trial[j] - last[j]) for j in comps) < tol:
                break
            last = trial
        _load_state(inc, other, 1.0, t, p, y)
        sign = 1.0 if phase == "Liq" else -1.0
        return {j: sign * (own[j] - trial[j]) for j in comps}, ln_s

    def _same_phase(self, parent, inc) -> bool:
        """True when a cubic equation of state found one and the same root for both phases."""
        return abs(_evaluate(parent.enth_mol, {}) - _evaluate(inc.enth_mol, {})) < 1.0

    def _saturate(self, name: str, t, phase: str, flow: float, pressure: float, x: Dict[str, float],
                  t_guess: float):
        """Solve the bubble or dew temperature on plain numbers and load both state blocks."""
        parent = getattr(self, name + "_state")[t]
        inc = getattr(self, name + "_incipient")[t]
        lo, hi = parent.temperature.bounds
        sign = 1.0 if phase == "Liq" else -1.0

        def excess(temp):
            """Rises with T for either phase, zero at saturation, infinite without a second phase."""
            _load_state(parent, phase, flow, temp, pressure, x)
            _load_wilson_trial(inc, phase, temp, pressure, x)
            log_k, ln_s = self._k_values(parent, inc, phase)
            if len(x) > 1 and self._same_phase(parent, inc):
                # one fluid root only; Z tells on which side of the two-phase region it lies
                rho = _evaluate(parent.dens_mol_phase[phase], {})
                gas_like = pressure / (rho * GAS_CONSTANT * temp) > CUBIC_CRITICAL_Z
                return (math.inf if gas_like else -math.inf), log_k
            return sign * ln_s, log_k

        # ln(sum) is close to linear in 1/T: secant steps on 1/T, held inside a bracket
        temp = min(max(t_guess, lo), hi)
        points: List[Tuple[float, float]] = []
        below, above = lo, hi
        for _ in range(60):
            g, log_k = excess(temp)
            if abs(g) < 1e-10:
                break
            below, above = (temp, above) if g < 0.0 else (below, temp)
            if math.isinf(g):
                temp = 0.5 * (below + above)
                continue
            points.append((1.0 / temp, g))
            if len(points) > 1 and points[-1][1] != points[-2][1]:
                (u0, g0), (u1, g1) = points[-2:]
                u = u1 - g1 * (u1 - u0) / (g1 - g0)
                new = 1.0 / u if u > 0.0 else hi
            else:
                new = temp * (1.0 - 0.02 * math.copysign(1.0, g))
            new = min(max(new, 0.8 * temp), 1.25 * temp)
            if not below < new < above:
                new = 0.5 * (below + above)
            if abs(new - temp) < 1e-12 * temp:
                break
            temp = new
        if not abs(g) < 1e-6:                      # also a jump that the bracket closed in on
            raise InitializationError(f"{self.name}: no {'bubble' if phase == 'Liq' else 'dew'} point "
                                      f"found for the {name} at {pressure:.6g} Pa")
        for j, v in log_k.items():
            getattr(self, name + "_log_k")[t, j].set_value(v)

    def initialize_build(self, state_args=None, outlvl=idaeslog.NOTSET, solver=None, optarg=None):
        """Solve the method step by step on plain numbers, then the unit as a square problem."""
        from .runtime import WARM_START

        init_log = idaeslog.getInitLogger(self.name, outlvl, tag="unit")
        solve_log = idaeslog.getSolveLogger(self.name, outlvl, tag="unit")
        cfg = self.config
        lk, hk = cfg.light_key, cfg.heavy_key
        flags = self.feed_state.initialize(
            outlvl=outlvl, optarg=optarg, solver=solver, state_args=state_args, hold_state=True)
        try:
            for t in self.flowsheet().time:
                self._initialize_at(t, lk, hk)
            if degrees_of_freedom(self) != 0:
                raise InitializationError(f"{self.name}: {degrees_of_freedom(self)} degrees of freedom left; fix "
                                          "both key fractions, the reflux ratio and both product pressures")
            opt = get_solver(solver, optarg if optarg is not None else dict(WARM_START))
            with idaeslog.solver_log(solve_log, idaeslog.DEBUG) as slc:
                res = opt.solve(self, tee=slc.tee)
            init_log.info_high(f"Shortcut column solve: {idaeslog.condition(res)}.")
            if not pyo.check_optimal_termination(res):
                raise InitializationError(f"{self.name} did not converge: {idaeslog.condition(res)}")
        finally:
            self.feed_state.release_state(flags, outlvl=outlvl)

    def _initialize_at(self, t, lk: str, hk: str):
        cfg = self.config
        feed, dist, bott, cond = (getattr(self, n + "_state")[t]
                                  for n in ("feed", "distillate", "bottoms", "condenser"))
        comps = list(feed.component_list)
        z = {j: feed.mole_frac_comp[j].value for j in comps}
        if self._feed_phase is None:
            liq, vap = _ln_phi_values(feed, "Liq"), _ln_phi_values(feed, "Vap")
            log_k = {j: liq[j] - vap[j] for j in comps}
            q = feed.phase_frac["Liq"].value
            self.feed_liquid_fraction[t].set_value(q)
        else:
            inc = self.feed_incipient[t]
            tk, p = feed.temperature.value, feed.pressure.value
            # to more digits than the state block was solved for: traces matter here
            _load_state(feed, self._feed_phase, feed.flow_mol.value, tk, p, z)
            _load_wilson_trial(inc, self._feed_phase, tk, p, z)
            log_k, ln_s = self._k_values(feed, inc, self._feed_phase)
            if self._same_phase(feed, inc):
                raise InitializationError(f"{self.name}: the property model finds a single fluid phase at the "
                                          "feed conditions, so relative volatilities are not defined there")
            self.feed_log_sum[t].set_value(ln_s)
            q = self.feed_liquid_fraction[t].value
        for j in comps:
            self.feed_log_k[t, j].set_value(log_k[j])
        ln_a = {j: log_k[j] - log_k[hk] for j in comps}

        try:
            # the start value of the distillate flow (DWSIM's result) picks the branch
            f = feed.flow_mol.value
            sp = fenske_split(z, ln_a, lk, hk, self.light_key_in_bottoms[t].value,
                              self.heavy_key_in_distillate[t].value, near=dist.flow_mol.value / f)
        except ValueError as err:
            raise InitializationError(f"{self.name}: {err}") from err
        self.heavy_key_log_split[t].set_value(sp["a"])
        self.minimum_stages[t].set_value(sp["nmin"])
        d, b = f * sp["D"], f * (1.0 - sp["D"])

        def with_trace(x, flow):                   # as in split_fraction
            return {j: v if j in (lk, hk) else v + TRACE_SPLIT * f * z[j] / flow for j, v in x.items()}
        xd, xb = with_trace(sp["xd"], d), with_trace(sp["xb"], b)
        r = self.reflux_ratio[t].value
        pd, pb = dist.pressure.value, bott.pressure.value
        total = cfg.condenser_type == "total"
        self._saturate("distillate", t, self._top_phase, d, pd, xd, dist.temperature.value)
        self._saturate("bottoms", t, "Liq", b, pb, xb, bott.temperature.value)
        self._saturate("condenser", t, _OTHER[self._top_phase], d * (r + 1.0 if total else r), pd, xd,
                       dist.temperature.value)

        hd, hb, hc, hf = (_evaluate(s.enth_mol, {}) for s in (dist, bott, cond, feed))
        qc = cond.flow_mol.value * (hd - hc if total else hc - hd)
        self.condenser_duty[t].set_value(qc)
        self.reboiler_duty[t].set_value(d * hd + b * hb - f * hf - qc)

        if cfg.minimum_reflux:
            use = {j: z[j] for j in comps if j not in cfg.trace_components or j in (lk, hk)}
            try:
                u = underwood(use, ln_a, xd, lk, hk, q, cfg.distributed_components)
            except ValueError as err:
                raise InitializationError(f"{self.name}: {err}") from err
            for k, w in enumerate(u["w"]):
                self.underwood_position[t, k].set_value(w)
            if cfg.distributed_components:
                self.minimum_reflux_ratio[t].set_value(u["rmin"])
                for j, v in u["x_distributed"].items():
                    self.distributed_at_minimum_reflux[t, j].set_value(v)

    def _get_performance_contents(self, time_point=0):
        t = time_point
        rows = {"Condenser duty": self.condenser_duty[t], "Reboiler duty": self.reboiler_duty[t],
                "Reflux ratio": self.reflux_ratio[t], "Minimum stages": self.minimum_stages[t]}
        exprs = {}
        if self.config.minimum_reflux:
            exprs = {"Minimum reflux ratio": self.minimum_reflux_ratio[t],
                     "Theoretical stages": self.number_of_stages[t],
                     "Feed stage from the bottom": self.feed_stage[t]}
        return {"vars": rows, "exprs": exprs}

    def _get_stream_table_contents(self, time_point=0):
        return create_stream_table_dataframe(
            {"Inlet": self.inlet, "Distillate": self.distillate, "Bottoms": self.bottoms}, time_point=time_point)


# ---------------------------------------------------------------------------
# conversion
# ---------------------------------------------------------------------------
def _key_order(split: Dict[str, float], light: str, heavy: str) -> Tuple[List[str], bool]:
    """Components between the keys by rising volatility, from DWSIM's own product split.

    ``split`` holds ln(xD/xB), which is linear in ln(alpha) on DWSIM's Fenske line. The
    flag is False if two of the volatilities are too close to separate Underwood's roots.
    """
    lo, hi = split[heavy], split[light]
    pos = {j: (v - lo) / (hi - lo) for j, v in split.items()}
    between = sorted((j for j, v in pos.items() if -0.01 < v < 1.01 and j not in (light, heavy)), key=pos.get)
    nodes = [0.0] + [pos[j] for j in between] + [1.0]
    return between, all(b - a > 0.01 for a, b in zip(nodes, nodes[1:]))


def shortcut_column(ctx: "_Ctx", u: "Unit") -> "UnitPlan":
    from .codegen import ConversionError, UnitPlan, _num, _require

    def fail(msg):
        raise ConversionError([f"ShortcutColumn '{u.tag}': {msg}"])

    _require(ctx, u, 1, 2)
    if set(u.outlets) != {0, 1}:
        fail("distillate and bottoms must both be connected")
    feed = ctx.stream(next(iter(u.inlets.values())))
    dist, bott = ctx.out_stream(u, 0), ctx.out_stream(u, 1)
    label = ctx.label(feed)
    if not label:
        fail("the feed carries no material")
    names = {"light": ctx.s(u, "m_lightkey"), "heavy": ctx.s(u, "m_heavykey")}
    for what, n in names.items():
        if not feed.z.get(n, 0.0) > 0.0 or n not in ctx.key_of:
            fail(f"the {what} key '{n}' is not in the feed")
    light, heavy = names["light"], names["heavy"]
    x_lk, x_hk = ctx.f(u, "m_lightkeymolarfrac"), ctx.f(u, "m_heavykeymolarfrac")
    reflux = ctx.f(u, "m_refluxratio")
    if not (0.0 <= x_lk < 1.0 and 0.0 <= x_hk < 1.0 and reflux > 0.0):
        fail(f"incomplete specifications (light key in bottoms {x_lk:g}, heavy key in distillate "
             f"{x_hk:g}, reflux ratio {reflux:g})")
    cond = ctx.s(u, "condtype", "TotalCond")
    if cond not in ("TotalCond", "PartialCond"):
        fail(f"condenser type '{cond}' is not supported")
    small = min(dist.flow_mol, bott.flow_mol)
    if not small > 1e-4 * feed.flow_mol:
        # both key balances are then met by differences of nearly equal numbers
        fail(f"one product carries only {small / feed.flow_mol:.1g} of the feed; the key specifications "
             "do not describe a separation")
    if x_lk < MIN_KEY_FRAC or x_hk < MIN_KEY_FRAC:
        ctx.note(f"shortcut column '{u.tag}': a key specification below {MIN_KEY_FRAC:g} was raised to that value "
                 f"(DWSIM: light key in bottoms {x_lk:g}, heavy key in distillate {x_hk:g}); the minimum number "
                 "of stages is smaller than DWSIM's")
        x_lk, x_hk = max(x_lk, MIN_KEY_FRAC), max(x_hk, MIN_KEY_FRAC)

    # property blocks: the unit pairs single-phase states, only a two-phase feed is flashed
    pkg = ctx.pkg_key_for(u.package_id or feed.package_id)
    mode = {"V": "Vap", "L": "Liq", "2": "VLE"}[label]
    for m in {mode, "Vap", "Liq"}:
        ctx.phase_sets.add((pkg, m))
    q = 1.0 - feed.vapor_fraction

    split = {n: math.log(dist.z[n] / bott.z[n]) for n, z in feed.z.items()
             if z > UNDERWOOD_MIN_Z and dist.z.get(n, 0.0) > 0.0 and bott.z.get(n, 0.0) > 0.0}
    keys_ok = light in split and heavy in split and split[light] > split[heavy]
    between, distinct = _key_order(split, light, heavy) if keys_ok else ([], False)
    trace = [n for n in ctx.key_of if n not in split and feed.z.get(n, 0.0) <= UNDERWOOD_MIN_Z]
    if not keys_ok or not distinct:
        ctx.note(f"shortcut column '{u.tag}': components with nearly the volatility of a key leave no distinct "
                 "Underwood roots; the minimum reflux ratio and the number of stages are not calculated")
    minimum_reflux = keys_ok and distinct

    q_stored = (ctx.f(u, "L_") - ctx.f(u, "L")) / feed.flow_mol
    q_line = ""
    if label != "2" and math.isfinite(q_stored) and abs(q_stored - q) > 1e-3:
        # newer DWSIM versions count the sensible heat of a subcooled or superheated feed
        q_line = f"u.feed_liquid_fraction.fix({_num(q_stored)})  # DWSIM result"
        ctx.note(f"shortcut column '{u.tag}': the thermal condition of the feed (q = {q_stored:.4g}, used only for the "
                 "minimum reflux ratio) is fixed at the DWSIM result")

    ctx.imports.add("ShortcutColumn")
    p = UnitPlan(u.key, u.tag, u.kind, idaes="ShortcutColumn (Fenske-Underwood-Gilliland)")
    key = ctx.key_of
    args = [f"property_package={ctx._props_attr(pkg, mode)}",
            f"liquid_property_package={ctx._props_attr(pkg, 'Liq')}",
            f"vapor_property_package={ctx._props_attr(pkg, 'Vap')}",
            f"light_key={key[light]!r}, heavy_key={key[heavy]!r}",
            "condenser_type=" + repr("total" if cond == "TotalCond" else "partial")]
    if not minimum_reflux:
        args.append("minimum_reflux=False")
    else:
        if between:
            args.append(f"distributed_components={[key[n] for n in between]!r}")
        if trace:
            args.append(f"trace_components={[key[n] for n in trace]!r}")
    p.build.append(f"m.fs.{u.key} = ShortcutColumn(\n        " + ",\n        ".join(args) + ")")
    p.in_ports = {next(iter(u.inlets)): f"{u.key}.inlet"}
    p.out_ports = {0: f"{u.key}.distillate", 1: f"{u.key}.bottoms"}
    p.init = [u.key]
    p.specs += [
        f"u.heavy_key_in_distillate.fix({_num(x_hk)})  # mole fraction of {heavy}",
        f"u.light_key_in_bottoms.fix({_num(x_lk)})  # mole fraction of {light}",
        f"u.reflux_ratio.fix({_num(reflux)})",
        f"u.distillate.pressure.fix({_num(ctx.f(u, 'm_condenserpressure', dist.pressure))})  # Pa",
        f"u.bottoms.pressure.fix({_num(ctx.f(u, 'm_boilerpressure', bott.pressure))})  # Pa",
    ]
    if q_line:
        p.specs.append(q_line)
    for name, field, sign in (("condenser", "m_Qc", -1.0), ("reboiler", "m_Qb", 1.0)):
        duty = ctx.f(u, field)
        if math.isfinite(duty):
            # DWSIM stores the heat removed in the condenser as a positive number
            p.duties[f"{u.tag} ({name})"] = {
                "unit": u.key, "var": name + "_duty", "dwsim": duty * 1000.0, "sign": sign}

    if cond == "PartialCond":
        # against a reflux in equilibrium with the distillate: condenser duty -3 %, -37 % and +17 %
        # for the three partial condensers of the DWSIM samples
        ctx.note(f"shortcut column '{u.tag}': as in DWSIM, the reflux of the partial condenser has the composition of "
                 "the distillate and its bubble-point temperature. It is not in equilibrium with the distillate, so "
                 "both duties are approximations")
    if ctx.phase_mode == "vle":
        ctx.note(f"shortcut column '{u.tag}' pairs single-phase states whatever the phase option says: a saturated "
                 "product is not blurred by the smoothed phase split of a vapour-liquid state, and the feed keeps the "
                 "phases DWSIM found")
    _reference_notes(ctx, u, feed, dist, bott, light, heavy, reflux, q_stored if q_line else q,
                     split, between if minimum_reflux else None)
    return p


def _reference_notes(ctx, u, feed, dist, bott, light: str, heavy: str, reflux: float, q: float,
                     split: Dict[str, float], between: Optional[List[str]]):
    """Say where DWSIM's saved numbers are not a solution of the method's own equations."""
    from .codegen import PHASE_TOL

    stale = [s.tag for s in (dist, bott) if s.spec_type != "Temperature_and_Pressure"]
    if stale:
        ctx.note(f"shortcut column '{u.tag}': DWSIM recalculated its product stream(s) {', '.join(stale)} from a stored "
                 "enthalpy after the column had set the saturation temperature, so the saved temperature need not be "
                 "the one of a saturated product; the converted model uses the saturated state, and its reboiler duty "
                 "differs as far as the saved state does")
    top_vf = 1.0 if ctx.s(u, "condtype", "TotalCond") == "PartialCond" else 0.0
    off = [f"{s.tag} ({s.vapor_fraction:.3g} instead of {vf:g})" for s, vf in ((dist, top_vf), (bott, 0.0))
           if s.tag not in stale and abs(s.vapor_fraction - vf) > PHASE_TOL]
    if off:
        # DWSIM flashes the product once more at the saturation temperature it found, and that
        # temperature is the one of a small vapour fraction (0.001) rather than of the first bubble
        ctx.note(f"shortcut column '{u.tag}': DWSIM saved the vapour fraction of saturated product(s) as {', '.join(off)}; "
                 "the converted model uses the exact bubble or dew point, so the temperature of the product and the "
                 "reboiler duty differ, most for a product with dissolved gas")
    nmin, rmin = ctx.f(u, "m_Nmin"), ctx.f(u, "m_Rmin")
    if between is None or not nmin > 0.0:
        return
    ln_a = {n: (v - split[heavy]) / nmin for n, v in split.items()}
    for n, z in feed.z.items():
        if z > UNDERWOOD_MIN_Z and n not in split:   # saved with exactly nothing in one product
            ln_a[n] = -BEYOND if bott.z.get(n, 0.0) > 0.0 else BEYOND
    try:
        own = underwood({n: feed.z[n] for n in ln_a}, ln_a, {n: dist.z.get(n, 0.0) for n in ln_a},
                        light, heavy, q, between)["rmin"]
    except ValueError:
        return
    if reflux < own:
        ctx.note(f"shortcut column '{u.tag}': its reflux ratio of {reflux:.4g} is below the minimum reflux ratio "
                 f"({own:.4g}), so no number of stages reaches the specified separation; products and duties are "
                 "calculated all the same, as in DWSIM")
    if math.isfinite(rmin) and abs(own - rmin) > 0.02 * max(1.0, abs(own)):
        ctx.note(f"shortcut column '{u.tag}': DWSIM saved a minimum reflux ratio of {rmin:.4g}, which does not solve "
                 f"Underwood's equations for its own volatilities ({own:.4g}, {gilliland_stages(nmin, own, reflux):.3g} "
                 f"stages instead of {ctx.f(u, 'm_N'):.3g}); products and duties do not depend on it")

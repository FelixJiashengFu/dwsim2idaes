"""Independent flash check of the vapour-liquid states in a solved model.

"Optimal" means that IPOPT satisfied the equations it was given. The smooth VLE
formulations of IDAES have solutions that are not equilibria: with the cubic
complementarity form a two-phase stream can end up as "all vapour" with its
equilibrium temperature hundreds of kelvin away, where both phases have the same
composition and every equation holds. This module takes temperature, pressure and
overall composition of each solved state block and finds the phase split again, by
a stability test and successive substitution, with the fugacities of the same
property package but none of the VLE equations of the model.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pyomo.environ as pyo
from pyomo.core.expr.visitor import identify_variables

from idaes.core.base.property_base import StateBlock

_log = logging.getLogger("dwsim2idaes")

# A state counts as wrong if the part of the stream, or of one of its compounds, that
# is in the vapour differs by more than VF_TOL from that of a flash ...
VF_TOL = 0.01
# ... at every temperature this close to the solved one. Close to a bubble or dew
# point, and for a nearly pure fluid, the smoothing of the VLE formulation and the
# solver tolerance move the split at practically the same temperature.
T_TOL = 0.1
# A stream with a compound above this mole fraction can boil completely within T_TOL
NEARLY_PURE = 0.99
# streams below this share of the largest flow in the model are not checked
NEGLIGIBLE_FLOW = 1e-6
# ln K below this for every compound: both phases are the same fluid
TRIVIAL_LNK = 1e-3
# Compounds below this mole fraction of the stream are not compared one by one: what
# condenses of them is of the size of the smoothing (1e-4 of the flow)
MINOR = 1e-3
# K-values of compounds below this mole fraction in either phase are not compared:
# they carry no material and are the least converged numbers of a flash
TRACE = 1e-5
# error in ln K accepted from a flash that has not settled after its last step
SLOW_TOL = 1e-3
_TINY = 1e-60
_SLACK = 1e-6


# ---------------------------------------------------------------------------
# fugacity coefficients of a property package as functions of plain numbers
# ---------------------------------------------------------------------------
class _BlockFugacity:
    """ln(f_j / x_j) of any modular property package.

    Evaluates the fugacity expressions of the state block itself, by writing trial
    values into its variables. :func:`_untouched` puts the solution back.
    """

    max_iter = 300

    def __init__(self, sb):
        self.sb = sb
        self.pair = next(iter(sb.params._pe_pairs))
        p1, p2 = self.pair
        self.comps = [j for j in sb.component_list if (p1, p2, j) in sb.equilibrium_constraint]
        if len(self.comps) != len(sb.component_list):
            raise NotImplementedError("compounds that exist in one phase only")
        self.exprs: Dict[str, list] = {p1: [], p2: []}
        self.is_log = []
        for j in self.comps:
            form = sb.params.get_component(j).config.phase_equilibrium_form
            form = form[self.pair] if self.pair in form else form[(p2, p1)]
            eq = form.return_expression(sb, p1, p2, j)
            self.exprs[p1].append(eq.arg(0))
            self.exprs[p2].append(eq.arg(1))
            self.is_log.append("log" in form.__name__)

    def _set(self, T, phase, x):
        sb = self.sb
        sb._teq[self.pair].set_value(T, skip_validation=True)
        logs = sb.component("log_mole_frac_phase_comp")
        for j, v in zip(self.comps, x):
            sb.mole_frac_phase_comp[phase, j].set_value(v, skip_validation=True)
            if logs is not None:
                logs[phase, j].set_value(math.log(v), skip_validation=True)

    def ln_phi(self, T: float, phase: str, x: np.ndarray) -> np.ndarray:
        x = np.maximum(x, _TINY)
        self._set(T, phase, x)
        f = [pyo.value(e) if is_log else math.log(pyo.value(e))
             for e, is_log in zip(self.exprs[phase], self.is_log)]
        return np.array(f) - np.log(x)

    def ln_k_guess(self, T: float, z: np.ndarray) -> np.ndarray:
        return self.ln_phi(T, "Liq", z) - self.ln_phi(T, "Vap", z)


class _CubicFugacity(_BlockFugacity):
    """The same for a cubic equation of state with van der Waals mixing rules, in numpy.

    The expressions of the state block cost seconds per flash with twenty compounds.
    Only a(T), b and k_ij are taken from the model; the mixing rules, the compressibility
    root and the fugacity coefficients are evaluated here.
    """

    max_iter = 1000

    def __init__(self, sb):
        from idaes.models.properties.modular_properties.eos.ceos import Cubic, EoS_param, MixingRuleA, MixingRuleB
        self.sb = sb
        self.pair = next(iter(sb.params._pe_pairs))
        self.comps = list(sb.component_list)
        phase = sb.params.get_phase("Liq")
        eos = phase.config.equation_of_state
        if not (isinstance(eos, type) and issubclass(eos, Cubic)
                and eos.log_fug_phase_comp_eq is Cubic.log_fug_phase_comp_eq and eos.common is Cubic.common
                and phase._mixing_rule_a == MixingRuleA.default and phase._mixing_rule_b == MixingRuleB.default):
            raise NotImplementedError("not a plain cubic equation of state")
        name = phase._cubic_type.name
        self.u, self.w = (float(EoS_param[phase._cubic_type][k]) for k in ("u", "w"))
        self._a_expr = [getattr(sb, f"_{name}_a_eq")[(*self.pair, j)] for j in self.comps]
        self._a_at: Dict[float, np.ndarray] = {}
        self.b = np.array([pyo.value(getattr(sb, f"{name}_b")[j]) for j in self.comps])
        kappa = getattr(sb.params, f"{name}_kappa")
        self.kij = np.array([[pyo.value(kappa[i, j]) for j in self.comps] for i in self.comps])
        self.R = pyo.value(eos.gas_constant(sb))
        self.P = pyo.value(sb.pressure)
        crit = [sb.params.get_component(j) for j in self.comps]
        self.tc = np.array([pyo.value(c.temperature_crit) for c in crit])
        self.pc = np.array([pyo.value(c.pressure_crit) for c in crit])
        self.omega = np.array([pyo.value(c.omega) for c in crit])

    def _aij(self, T):
        if T not in self._a_at:
            self.sb._teq[self.pair].set_value(T, skip_validation=True)
            a = np.array([pyo.value(e) for e in self._a_expr])
            self._a_at[T] = np.sqrt(np.outer(a, a)) * (1.0 - self.kij)
        return self._a_at[T]

    def _root(self, T, phase, x):
        """``(A, B, Z, a_ij @ x)`` of a phase."""
        RT, u, w = self.R * T, self.u, self.w
        ax = self._aij(T) @ x
        A, B = (x @ ax) * self.P / RT**2, (x @ self.b) * self.P / RT
        roots = np.roots([1.0, -(1.0 + B - u * B), A + w * B**2 - u * B - u * B**2,
                          -(A * B + w * B**2 + w * B**3)])
        real = [r.real for r in roots if abs(r.imag) < 1e-9 and r.real > B]
        if not real:
            raise ArithmeticError("no compressibility root above the covolume")
        return A, B, min(real) if phase == "Liq" else max(real), ax

    def is_liquid_like(self, T, x) -> bool:
        """For a fluid with one compressibility root: whether IDAES takes it for a liquid.

        Its complementarity form decides by the curvature of the cubic at the root.
        """
        _, B, Z, _ = self._root(T, "Liq", x)
        return 3.0 * Z < 1.0 + B - self.u * B

    def ln_phi(self, T, phase, x):
        u, w = self.u, self.w
        A, B, Z, ax = self._root(T, phase, x)
        am, bm = x @ ax, x @ self.b
        s = math.sqrt(u * u - 4.0 * w)
        ln = math.log((2.0 * Z + B * (u + s)) / (2.0 * Z + B * (u - s)))
        return self.b / bm * (Z - 1.0) - math.log(Z - B) + A / (B * s) * (self.b / bm - 2.0 * ax / am) * ln

    def ln_k_guess(self, T, z):
        """Wilson's estimate."""
        return np.log(self.pc / self.P) + 5.373 * (1.0 + self.omega) * (1.0 - self.tc / T)


def fugacity_model(sb):
    """The fugacity functions of a state block with vapour and liquid in equilibrium.

    Raises NotImplementedError for a block without such an equilibrium.
    """
    if (sb.component("_teq") is None or sb.component("equilibrium_constraint") is None
            or not {"Vap", "Liq"} <= set(sb.phase_list) or len(sb.params._pe_pairs) != 1
            or set(next(iter(sb.params._pe_pairs))) != {"Vap", "Liq"}):
        raise NotImplementedError("no vapour-liquid equilibrium in this state block")
    try:
        return _CubicFugacity(sb)
    except (NotImplementedError, AttributeError):
        return _BlockFugacity(sb)


class _untouched:
    """Restore the variables of a state block that evaluating fugacities overwrites."""

    def __init__(self, sb):
        self.variables = [v for name in ("_teq", "mole_frac_phase_comp", "log_mole_frac_phase_comp")
                          if sb.component(name) is not None for v in sb.component(name).values()]

    def __enter__(self):
        self.values = [v.value for v in self.variables]

    def __exit__(self, *exc):
        for v, value in zip(self.variables, self.values):
            v.set_value(value, skip_validation=True)


# ---------------------------------------------------------------------------
# flash at given temperature and pressure
# ---------------------------------------------------------------------------
@dataclass
class Flash:
    """``phase`` is "two", "Vap", "Liq" or "fluid" (one compressibility root: the
    distinction between vapour and liquid is only a label)."""
    phase: str
    vapor_fraction: float
    x: Optional[np.ndarray] = None
    y: Optional[np.ndarray] = None


class NotConverged(ArithmeticError):
    pass


class _Vanished(NotConverged):
    """The K-values settled, with nothing left of one phase."""

    def __init__(self, vapor_fraction: float):
        super().__init__("one phase vanished")
        self.vapor_fraction = vapor_fraction


def _rachford_rice(z: np.ndarray, K: np.ndarray) -> float:
    """Vapour fraction for given K-values, limited to [0, 1]."""
    if z @ (K - 1.0) <= 0.0:
        return 0.0
    if z @ (1.0 - 1.0 / K) >= 0.0:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if np.sum(z * (K - 1.0) / (1.0 + mid * (K - 1.0))) > 0.0:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-14:
            break
    return 0.5 * (lo + hi)


def _split(model, T: float, z: np.ndarray, ln_k: np.ndarray) -> Flash:
    """Successive substitution from given K-values.

    Liquids with positive deviations from Raoult's law can throw it back and forth
    between two points, for a narrow boiling range for ever. A step that turns back is
    therefore shortened to where a straight line through the last two steps is zero.
    """
    ln_k = np.clip(ln_k, -300.0, 300.0)
    change, last = math.inf, np.zeros(len(z))
    for step in range(model.max_iter):
        K = np.exp(ln_k)
        vf = _rachford_rice(z, K)
        x = z / (1.0 + vf * (K - 1.0))
        y = K * x
        x, y = x / x.sum(), y / y.sum()
        new = np.clip(model.ln_phi(T, "Liq", x) - model.ln_phi(T, "Vap", y), -300.0, 300.0)
        step_k = new - ln_k
        before, change = change, np.abs(step_k).max()
        turn = min(step_k @ last / max(last @ last, _TINY), 0.0)
        last = step_k / (1.0 - turn)
        ln_k = ln_k + last
        # Strongly non-ideal liquids shrink the change by a few per cent per step only.
        # The steps still missing add up to a geometric series, which is enough to know
        # at the end of the patience.
        slow = (step == model.max_iter - 1 and change < 1e-4 and change < before
                and change * change / (before - change) < SLOW_TOL)
        if change < 1e-9 or slow:
            if np.abs(ln_k).max() < TRIVIAL_LNK:
                break
            if not 0.0 < vf < 1.0:
                raise _Vanished(vf)
            return Flash("two", vf, x, y)
    raise NotConverged("no phase split found")


def _second_phase(model, T: float, d: np.ndarray, phase: str, ln_w: np.ndarray, z: np.ndarray):
    """Michelsen's stability test: ln W of a second phase, or None if none can form.

    ``d`` is ln z + ln(phi) of the feed as one phase. A trial phase whose mole numbers
    W = exp(d - ln(phi(W))) add up to more than 1 lowers the Gibbs energy.
    """
    for _ in range(model.max_iter):
        w = np.exp(np.clip(ln_w, -300.0, 300.0))
        new = d - model.ln_phi(T, phase, w / w.sum())
        change = np.abs(new - ln_w).max()
        ln_w = new
        if change < 1e-9:
            break
        if np.abs(ln_w - np.log(z)).max() < 0.1 * TRIVIAL_LNK:
            return None             # on its way to the feed itself
    else:
        raise NotConverged("the stability test did not converge")
    total = np.exp(np.clip(ln_w, -300.0, 300.0)).sum()
    if total <= 1.0 + 1e-8 or np.abs(ln_w - np.log(z)).max() < TRIVIAL_LNK:
        return None
    return ln_w


def flash(model, T: float, z: np.ndarray, ln_k: Optional[np.ndarray] = None) -> Flash:
    """Phase split at ``T`` and the pressure of the model; ``ln_k`` is an optional first guess.

    Raises :class:`NotConverged` when the iteration does not settle, which happens
    close to a critical point.
    """
    z = np.maximum(z / z.sum(), _TINY)
    if ln_k is not None:
        try:
            return _split(model, T, z, ln_k)
        except ArithmeticError:
            pass
    as_liquid, as_vapor = model.ln_phi(T, "Liq", z), model.ln_phi(T, "Vap", z)
    one_root = np.abs(as_liquid - as_vapor).max() < 1e-9
    liquid = z @ as_liquid <= z @ as_vapor
    d = np.log(z) + (as_liquid if liquid else as_vapor)
    guess = model.ln_k_guess(T, z)
    for phase, sign in (("Vap", 1.0), ("Liq", -1.0)):
        if not one_root and phase == ("Liq" if liquid else "Vap"):
            continue                # a second liquid is outside this model
        ln_w = _second_phase(model, T, d, phase, np.log(z) + sign * guess, z)
        if ln_w is not None:
            try:
                return _split(model, T, z, sign * (ln_w - np.log(z)))
            except _Vanished as end:
                # unstable by a rounding error only: the feed sits on its bubble or dew point
                return Flash("Vap" if end.vapor_fraction else "Liq", end.vapor_fraction)
    phase = "fluid" if one_root else "Liq" if liquid else "Vap"
    return Flash(phase, {"Liq": 0.0, "Vap": 1.0}.get(phase, float("nan")))


def saturation(model, T: float, z: np.ndarray, kind: str):
    """``(temperature, composition of the incipient phase)`` at the "bubble" or "dew" point.

    Starts at ``T``. Raises :class:`NotConverged` if there is none, e.g. for a mixture
    with a compound far above its critical temperature.
    """
    z = np.maximum(z / z.sum(), _TINY)
    sign, start = 1.0 if kind == "bubble" else -1.0, T

    def incipient(t, ln_w):
        """ln of the mole numbers of the new phase in equilibrium with the feed at ``t``."""
        w = np.exp(np.clip(ln_w - ln_w.max(), -300.0, 0.0))
        w /= w.sum()
        if kind == "bubble":
            return np.log(z) + model.ln_phi(t, "Liq", z) - model.ln_phi(t, "Vap", w)
        return np.log(z) + model.ln_phi(t, "Vap", z) - model.ln_phi(t, "Liq", w)

    def total(ln_w):
        top = ln_w.max()
        return top + math.log(np.exp(np.clip(ln_w - top, -300.0, 0.0)).sum())

    ln_w = np.log(z) + sign * model.ln_k_guess(T, z)
    for _ in range(model.max_iter):
        new = incipient(T, ln_w)
        moved = np.abs((new - total(new)) - (ln_w - total(ln_w))).max()
        ln_w = new
        if np.abs(ln_w - total(ln_w) - np.log(z)).max() < TRIVIAL_LNK and len(z) > 1:
            break
        f = sign * total(ln_w)              # rises with T for both kinds
        slope = (sign * total(incipient(T * 1.0001, ln_w)) - sign * total(incipient(T, ln_w))) / 1e-4
        if not slope > 0.0:
            break
        step = min(max(-f / slope, -0.1), 0.1)
        T *= math.exp(step)
        if not 5.0 < T < 5000.0:
            break
        if abs(step) < 1e-9 and moved < 1e-7:
            w = np.exp(np.clip(ln_w - total(ln_w), -300.0, 0.0))
            return T, w / w.sum()
    if isinstance(model, _CubicFugacity):   # the two phases have become the same fluid
        raise NotConverged(f"no {kind} point found")

    # Newton's method cannot cross a jump: DWSIM changes from vapour pressure to Henry's
    # law at the critical temperature of a compound, which moves ln(K) by up to 10. The
    # sign of f does not mind, so the root nearest to the first temperature is bracketed.
    def settled(t, ln_w):
        for _ in range(model.max_iter):
            new = incipient(t, ln_w)
            moved = np.abs(new - ln_w).max()
            ln_w = new
            if moved < 1e-9:
                break
        return sign * total(ln_w), ln_w

    f, ln_w = settled(start, np.log(z) + sign * model.ln_k_guess(start, z))
    direction = -1.0 if f > 0.0 else 1.0
    here = start
    while True:
        there = here * math.exp(0.04 * direction)
        if not 5.0 < there < 5000.0:
            raise NotConverged(f"no {kind} point found")
        g, ln_w = settled(there, ln_w)
        if (g > 0.0) != (f > 0.0):
            break
        here = there
    lo, hi = min(here, there), max(here, there)
    while hi - lo > 1e-9 * hi:
        mid = 0.5 * (lo + hi)
        f, ln_w = settled(mid, ln_w)
        lo, hi = (lo, mid) if f > 0.0 else (mid, hi)
    w = np.exp(np.clip(ln_w - total(ln_w), -300.0, 0.0))
    return 0.5 * (lo + hi), w / w.sum()


def _temperature_of_one_root(model, T: float, z: np.ndarray, direction: float) -> Optional[float]:
    """The first temperature from ``T`` upwards (or downwards) where vapour and liquid of
    composition ``z`` are the same fluid; None within a factor of 3."""
    for step in range(56):
        t = T * math.exp(0.02 * step * direction)
        if np.abs(model.ln_phi(t, "Liq", z) - model.ln_phi(t, "Vap", z)).max() < 1e-9:
            return t
    return None


# ---------------------------------------------------------------------------
# starting values for a state block
# ---------------------------------------------------------------------------
def seed_from_flash(sb, ln_k: Optional[np.ndarray] = None) -> bool:
    """Give a state block the phase split its property package has at its F, T, P and x.

    Writes phase flows, phase compositions, the equilibrium temperature and the
    auxiliary variables of the VLE formulation, all of them as starting values.
    Returns False if no flash is possible; the block is then unchanged.
    """
    try:
        model = fugacity_model(sb)
        T, F = pyo.value(sb.temperature), pyo.value(sb.flow_mol)
        z = np.array([max(pyo.value(sb.mole_frac_comp[j]), _TINY) for j in model.comps])
        ends = {}
        with _untouched(sb):
            found = flash(model, T, z, ln_k)
            if found.phase == "fluid":
                # one root: whichever phase the VLE formulation accepts it for
                liquid = model.is_liquid_like(T, z)
                found = Flash("Liq" if liquid else "Vap", 0.0 if liquid else 1.0)
            smooth = sb.component("_t1_" + "_".join(model.pair)) is not None
            for kind, phase in (("bubble", "Liq"), ("dew", "Vap")):
                # A block has the variable if a specification asks for it. Without a start,
                # its equations end in the trivial solution (incipient phase = feed), which
                # holds at every temperature with one compressibility root.
                if smooth or found.phase == phase or sb.component(f"temperature_{kind}") is not None:
                    try:
                        ends[kind] = saturation(model, T, z, kind)
                    except ArithmeticError:
                        if smooth:
                            raise           # T_bub and T_dew are variables there
                        # No such point, e.g. for a gas above its critical temperature or a
                        # liquid far above its critical pressure. The equations hold for two
                        # equal phases instead, where the cubic has one root.
                        same = _temperature_of_one_root(model, T, z, 1.0 if kind == "bubble" else -1.0)
                        if same is not None:
                            ends[kind] = same, z
    except Exception as err:                # a starting value is best effort
        _log.debug("no flash for %s: %s", sb.name, str(err)[:120])
        return False

    # one phase: the equilibrium equations hold between the feed and the incipient
    # phase, at the bubble or dew point
    vf, x, y, t_eq = found.vapor_fraction, found.x, found.y, T
    if found.phase != "two":
        x = y = z
        if vf == 0.0 and "bubble" in ends:
            t_eq, y = ends["bubble"]
        elif vf == 1.0 and "dew" in ends:
            t_eq, x = ends["dew"]

    def put(component, index, value):
        var = sb.component(component)
        if var is not None and index in var and not var[index].fixed:
            var[index].set_value(value, skip_validation=True)

    pair, comps = model.pair, model.comps
    for phase, share, comp in (("Vap", vf, y), ("Liq", 1.0 - vf, x)):
        put("flow_mol_phase", phase, F * share)
        put("phase_frac", phase, share)
        for j, value in zip(comps, comp):
            put("mole_frac_phase_comp", (phase, j), value)
            put("log_mole_frac_phase_comp", (phase, j), math.log(max(value, _TINY)))
    for j, value in zip(comps, z):
        put("log_mole_frac_comp", j, math.log(value))
    for kind, short in (("bubble", "tbub"), ("dew", "tdew")):
        if kind in ends:
            put(f"temperature_{kind}", pair, ends[kind][0])
            for j, value in zip(comps, ends[kind][1]):
                put(f"_mole_frac_{short}", (*pair, j), value)
                put(f"log_mole_frac_{short}", (*pair, j), math.log(max(value, _TINY)))
    put("_teq", pair, t_eq)
    suffix = "_" + "_".join(pair)
    if smooth:
        put("_t1" + suffix, None, max(T, ends["bubble"][0]))
    if sb.component("gp" + suffix) is not None:
        # complementarity form: T_eq - T = s_V - s_L, and the curvature of the cubic at
        # the root of each phase is g+ - g-; every slack stays a little off its bound
        for phase, slack in (("Vap", t_eq - T), ("Liq", T - t_eq)):
            put("s" + suffix, phase, max(slack, 0.0) + _SLACK)
            curvature = pyo.value(sb.component("cubic_second_derivative" + suffix)[phase])
            put("gp" + suffix, phase, max(curvature, 0.0) + _SLACK)
            put("gn" + suffix, phase, max(-curvature, 0.0) + _SLACK)
    return True


def temperature_of_split(sb, vapor_fraction: float, reach: float) -> Optional[float]:
    """The temperature within ``reach`` K of the present one at which a flash of the
    block's F, P and x gives ``vapor_fraction``; None if there is none."""
    try:
        model = fugacity_model(sb)
        T = pyo.value(sb.temperature)
        z = np.array([max(pyo.value(sb.mole_frac_comp[j]), _TINY) for j in model.comps])
        with _untouched(sb):
            def excess(t):
                vf = flash(model, t, z).vapor_fraction
                if not math.isfinite(vf):
                    raise NotConverged("a single fluid phase")
                return vf - vapor_fraction

            lo, hi = T - reach, T + reach
            if excess(lo) > 0.0 or excess(hi) < 0.0:
                return None
            while hi - lo > 1e-7:
                mid = 0.5 * (lo + hi)
                if excess(mid) > 0.0:
                    hi = mid
                else:
                    lo = mid
            return 0.5 * (lo + hi)
    except Exception as err:
        _log.debug("no temperature for the split of %s: %s", sb.name, str(err)[:120])
        return None


def drop_excluded_root_conditions(sb) -> List[str]:
    """Allow a two-phase state that the cubic complementarity form of IDAES excludes.

    That form tells the liquid root of the cubic from the vapour root by its curvature,
    6 Z + 2 b <= 0 for a liquid that exists. A liquid with a heavy compound (glycols,
    amines) can have a single root with positive curvature, next to a gas with one root
    of its own: a genuine equilibrium with no solution in that form, which then ends in
    a false single phase. Call this on a block just seeded by :func:`seed_from_flash`.
    Where the seeded split breaks the condition, it is dropped for that phase and its
    two slack variables are fixed, which keeps the block square. Returns those phases.
    """
    pair = next(iter(sb.params._pe_pairs))
    suffix = "_" + "_".join(pair)
    curvature = sb.component("cubic_second_derivative" + suffix)
    if curvature is None or min(pyo.value(sb.phase_frac[p]) for p in pair) <= 0.0:
        return []
    dropped = []
    for phase, sign in (("Vap", -1.0), ("Liq", 1.0)):
        if sign * pyo.value(curvature[phase]) > 0.0:
            for name in ("cubic_root_complementarity", "cubic_slack_complementarity"):
                sb.component(name + suffix)[phase].deactivate()
            for name in ("gp", "gn"):
                sb.component(name + suffix)[phase].fix()
            dropped.append(phase)
    return dropped


def root_conditions_dropped(sb) -> bool:
    con = sb.component("cubic_root_complementarity_" + "_".join(next(iter(sb.params._pe_pairs))))
    return con is not None and any(not c.active for c in con.values())


# ---------------------------------------------------------------------------
# check of a solved model
# ---------------------------------------------------------------------------
def vle_states(m):
    """Every active state block of ``m`` in which vapour and liquid are in equilibrium."""
    for block in m.component_objects(pyo.Block, descend_into=True):
        if isinstance(block, StateBlock):
            for sb in block.values():
                if sb.active and sb.component("_teq") is not None:
                    yield sb


def _vapor_shares(z: np.ndarray, vapor_fraction: float, y: Optional[np.ndarray]) -> np.ndarray:
    """Part of the stream, then of each compound above MINOR, that is in the vapour."""
    main = z > MINOR
    each = np.full(main.sum(), 1.0) if y is None else y[main] / z[main]
    return vapor_fraction * np.append(1.0, each)


def compare_split(model, T: float, z: np.ndarray, vapor_fraction: float,
                  x: Optional[np.ndarray] = None, y: Optional[np.ndarray] = None,
                  tol: float = VF_TOL, t_tol: float = T_TOL):
    """``(flash, True if it agrees)`` for a given phase split at ``T``.

    ``x`` and ``y`` are the compositions of that split if they are known. It agrees if
    the vapour fraction of a flash is within ``tol``, or lies within ``tol`` of the
    range the flash covers when ``T`` moves by ``t_tol``. With ``y`` the same must hold
    for the part of each compound in the vapour: humid air that should lose half of its
    water has a vapour fraction of 0.99.
    """
    known = x is not None and y is not None
    two_phase = known and tol < vapor_fraction < 1.0 - tol
    own_k = np.log(np.maximum(y, _TINY) / np.maximum(x, _TINY)) if two_phase else None
    homogeneous = two_phase and np.abs(y - x).max() < 1e-4
    own = _vapor_shares(z, vapor_fraction, y)

    def shares(found: Flash) -> np.ndarray:
        if found.phase == "fluid":      # its name is free: the one of the given state
            return own if homogeneous else np.full(len(own), float(vapor_fraction > 0.5))
        return _vapor_shares(z, found.vapor_fraction, found.y)

    def agrees(found: Flash) -> bool:
        off = np.abs(shares(found) - own)
        return (off.max() if known else off[0]) <= tol

    found = flash(model, T, z, own_k)
    if not agrees(found):
        found = flash(model, T, z)      # its own composition may lead nowhere
    if agrees(found):
        return found, True
    near = [flash(model, T + dt, z) for dt in (-t_tol, t_tol)]
    if any(agrees(f) for f in near):
        return found, True
    split = np.array([shares(f) for f in near + [found]])
    inside = (split.min(axis=0) - tol <= own) & (own <= split.max(axis=0) + tol)
    return found, bool(inside.all() if known else inside[0])


def is_saturated(model, T: float, z: np.ndarray, kind: str, t_tol: float = T_TOL) -> bool:
    """True if a flash finds a "bubble" or "dew" point within ``t_tol`` of ``T``.

    There the two-phase region ends, or a pure fluid changes from liquid to vapour. The
    bubble and dew equations of a cubic equation of state also hold elsewhere, with an
    incipient phase that is the feed itself.
    """
    sides = {flash(model, T + dt, z).phase for dt in (-t_tol, t_tol)}
    return sides in ({"two", "Vap" if kind == "dew" else "Liq"}, {"two", "fluid"}, {"Liq", "Vap"})


def k_value_gap(model, T: float, x: np.ndarray, y: np.ndarray) -> Optional[dict]:
    """Largest difference between given phase compositions and the K-values of a model.

    Compares y/x with the ratio of the fugacity coefficients at these compositions;
    ``deviation`` is ln(K_model / K_given). None if there is nothing to compare.
    """
    main = [i for i in range(len(model.comps)) if x[i] > TRACE and y[i] > TRACE]
    if not main or max(abs(math.log(y[i] / x[i])) for i in main) < 1e-6:
        return None                 # the same composition twice: no split was saved
    ln_k = model.ln_phi(T, "Liq", x) - model.ln_phi(T, "Vap", y)
    worst = max(main, key=lambda i: abs(ln_k[i] - math.log(y[i] / x[i])))
    given = float(y[worst] / x[worst])
    return {"compound": model.comps[worst], "stored": given,
            "found": math.exp(min(ln_k[worst], 700.0)),
            "deviation": float(ln_k[worst] - math.log(given))}


def stored_k_values(sb, ref: dict) -> Optional[dict]:
    """:func:`k_value_gap` of a state block for a stored state: ``ref`` has temperature,
    pressure and the compositions ``xl`` and ``y`` of the phases."""
    before = sb.pressure.value
    try:
        sb.pressure.set_value(ref["pressure"], skip_validation=True)
        model = fugacity_model(sb)
        x, y = (np.array([max(ref[p].get(j, 0.0), 0.0) for j in model.comps]) for p in ("xl", "y"))
        if min(x.sum(), y.sum()) < 0.5:
            return None
        with _untouched(sb):
            return k_value_gap(model, ref["temperature"], x / x.sum(), y / y.sum())
    except Exception as err:            # information about the reference, never worth a failure
        _log.debug("K-values of %s not compared: %s", sb.name, str(err)[:120])
        return None
    finally:
        sb.pressure.set_value(before, skip_validation=True)


def _specified_saturation(m) -> Dict[int, str]:
    """``{id(state block): "bubble" or "dew"}`` where an equation outside the property
    package uses that temperature, such as "outlet temperature = dew point"."""
    kinds = {"temperature_bubble": "bubble", "temperature_dew": "dew"}
    used: Dict[int, str] = {}
    if any(sb.component(name) is not None for sb in vle_states(m) for name in kinds):
        for con in m.component_data_objects(pyo.Constraint, active=True, descend_into=True):
            if not isinstance(con.parent_block().parent_component(), StateBlock):
                for v in identify_variables(con.body, include_fixed=False):
                    if v.parent_component().local_name in kinds:
                        used[id(v.parent_block())] = kinds[v.parent_component().local_name]
    return used


def _check_block(sb, tol: float, t_tol: float, saturated: Optional[str] = None) -> dict:
    """Compare one solved state block with a flash at its temperature and pressure.

    ``saturated``: the "bubble" or "dew" temperature of the block is specified; it must be one.
    """
    model = fugacity_model(sb)
    T = pyo.value(sb.temperature)
    row = {"block": sb.name.replace("fs.", "", 1), "flow_mol": pyo.value(sb.flow_mol),
           "temperature": T, "pressure": pyo.value(sb.pressure),
           "equilibrium_temperature": pyo.value(sb._teq[model.pair]),
           "vapor_fraction": pyo.value(sb.phase_frac["Vap"])}
    z = np.array([max(pyo.value(sb.mole_frac_comp[j]), _TINY) for j in model.comps])
    x, y = (np.array([max(pyo.value(sb.mole_frac_phase_comp[p, j]), _TINY) for j in model.comps])
            for p in ("Liq", "Vap"))
    with _untouched(sb):
        if z.max() / z.sum() > NEARLY_PURE and {
                flash(model, T + dt, z).phase for dt in (-t_tol, t_tol)} == {"Liq", "Vap"}:
            # compare_split() would accept every split, which confirms none
            raise NotConverged(f"a nearly pure fluid at its boiling point: within {t_tol:g} K the flash "
                               "goes from all liquid to all vapour")
        found, ok = compare_split(model, T, z, row["vapor_fraction"], x, y, tol, t_tol)
        if saturated:
            T_sat = pyo.value(sb.component(f"temperature_{saturated}")[model.pair])
            if not is_saturated(model, T_sat, z, saturated, t_tol):
                row.update(not_saturated=saturated, saturation_temperature=T_sat)
                ok = False
    row["flash_vapor_fraction"] = found.vapor_fraction
    if not ok and found.phase != "fluid":
        own, other = (_vapor_shares(z, *split)[1:] for split in ((row["vapor_fraction"], y),
                                                                 (found.vapor_fraction, found.y)))
        worst = int(np.abs(own - other).argmax())
        row.update(compound=[j for j, v in zip(model.comps, z) if v > MINOR][worst],
                   compound_in_vapor=float(own[worst]), flash_compound_in_vapor=float(other[worst]))
    row["false"] = not ok
    return row


def check_equilibrium(m, tol: float = VF_TOL, t_tol: float = T_TOL) -> dict:
    """Flash every vapour-liquid state of a solved model again and compare the split.

    Returns ``checked`` (number of states compared), ``false_equilibrium`` (rows with
    the state block, its T, P, equilibrium temperature, its vapour fraction and the one
    of the flash, the same for the compound that differs most, and ``not_saturated`` and
    ``saturation_temperature`` if its specified bubble or dew temperature is none), ``unknown`` (states where the flash
    gave no answer, with the reason) and ``root_condition_dropped`` (see
    :func:`drop_excluded_root_conditions`). The model is left as it was.
    """
    blocks = [sb for sb in vle_states(m) if (pyo.value(sb.flow_mol, exception=False) or 0.0) > 0.0]
    largest = max((pyo.value(sb.flow_mol) for sb in blocks), default=0.0)
    out: dict = {"checked": 0, "false_equilibrium": [], "unknown": [],
                 "root_condition_dropped": [sb.name.replace("fs.", "", 1) for sb in blocks
                                            if root_conditions_dropped(sb)]}
    saturated = _specified_saturation(m)
    for sb in blocks:
        if pyo.value(sb.flow_mol) <= NEGLIGIBLE_FLOW * largest:
            continue
        try:
            row = _check_block(sb, tol, t_tol, saturated.get(id(sb)))
        except Exception as err:        # a check must never cost the user the solution
            out["unknown"].append({"block": sb.name.replace("fs.", "", 1),
                                   "reason": str(err)[:120] or type(err).__name__})
            continue
        out["checked"] += 1
        if row.pop("false"):
            out["false_equilibrium"].append(row)
    return out


def describe_false_state(r: dict) -> str:
    """One line for a row of ``false_equilibrium``."""
    vf = r["flash_vapor_fraction"]              # None after a round trip through JSON
    where = r["block"] + (f" (stream {r['stream']})" if r.get("stream") else "")
    if r.get("not_saturated"):
        return (f"NOT A {r['not_saturated'].upper()} POINT: the specification of {where} uses "
                f"{r['saturation_temperature']:.2f} K, where a flash finds none")
    line = f"NOT AN EQUILIBRIUM: {where} at {r['temperature']:.2f} K has vapour fraction {r['vapor_fraction']:.4f}, "
    if vf is None or not math.isfinite(vf):
        return line + "a flash gives a single fluid phase"
    line += f"a flash gives {vf:.4f}"
    if r.get("compound"):
        line += (f"; {100.0 * r['compound_in_vapor']:.1f} % of {r['compound']} is in the vapour, "
                 f"{100.0 * r['flash_compound_in_vapor']:.1f} % in the flash")
    return line


def format_equilibrium(check: dict) -> List[str]:
    """Lines for a text report; empty if nothing was checked."""
    if not check or not (check["checked"] or check["unknown"]):
        return []
    false, unknown = check["false_equilibrium"], check["unknown"]
    lines = [f"flash check: {check['checked'] - len(false)} of {check['checked']} vapour-liquid states "
             "confirmed" + (f", {len(unknown)} not checked" if unknown else "")]
    lines += ["  " + describe_false_state(r) for r in false]
    for r in unknown:
        lines.append(f"  not checked: {r['block']} ({r['reason']})")
    if check.get("root_condition_dropped"):
        lines.append("  the cubic root condition of IDAES excludes the split of "
                     + ", ".join(check["root_condition_dropped"]) + " and was dropped there")
    return lines

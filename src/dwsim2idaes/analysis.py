"""Equation-oriented analysis, sensitivity, parametric sweeps, and optimization.

Once a DWSIM flowsheet is converted to an IDAES/Pyomo model, the full equation
system is exposed to IPOPT.  This module provides high-level helpers for the
core equation-oriented engineering workflows:

1. :func:`parametric_sweep` and :func:`grid_sweep` for one or more design variables.
2. :func:`sensitivity_analysis` — local physical sensitivity Jacobian
   ``d(output)/d(input)`` and dimensionless elasticity ``(u/y)(dy/du)``.
3. :func:`optimize_flowsheet` — simultaneous nonlinear optimization with
   decision-variable bounds and process/product constraints.
"""
from __future__ import annotations

import csv
import itertools
import math
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple, Union

import pyomo.environ as pyo

from . import purefluid
from . import runtime as rt


# one step of a dotted path: a name with an optional index. Dots inside the
# brackets belong to the index: Pyomo prints the time index as [0.0].
_PATH_PART = re.compile(r"[^.\[\]]+(?:\[[^\]]*\])?")


def _resolve_target(m, target: Union[str, Any]):
    """Resolve a Pyomo component/expression or dotted path relative to ``m.fs``."""
    if not isinstance(target, str):
        return target
    parts = _PATH_PART.findall(target)
    if ".".join(parts) != target:
        raise ValueError(f"cannot read the variable path {target!r}")
    obj = m.fs
    for part in parts:
        match = re.fullmatch(r"([^\[]+)\[(.+)\]", part)
        if match:
            obj = getattr(obj, match.group(1))
            raw_idx = match.group(2).strip()
            idx_parts = [p.strip() for p in raw_idx.split(",")]
            parsed = []
            for p in idx_parts:
                if (p.startswith("'") and p.endswith("'")) or (p.startswith('"') and p.endswith('"')):
                    parsed.append(p[1:-1])
                else:
                    try:
                        parsed.append(int(p) if "." not in p else float(p))
                    except ValueError:
                        parsed.append(p)
            key = parsed[0] if len(parsed) == 1 else tuple(parsed)
            obj = obj[key]
        else:
            obj = getattr(obj, part)
    if getattr(obj, "is_indexed", lambda: False)():
        t0 = m.fs.time.first()
        if t0 in obj:
            return obj[t0]
    return obj


def _fixed_variable(m, target: Union[str, Any], name: str):
    """The scalar variable behind ``target``, which must be a fixed specification.

    Fixing a variable the model computes would over-specify the model: every
    solve then fails, or, in an optimisation, nothing is left to optimise.
    """
    var = _resolve_target(m, target)
    if not getattr(var, "is_variable_type", lambda: False)() or not var.fixed:
        raise ValueError(f"{name} must refer to a fixed scalar variable")
    unit = var.parent_block()
    while unit is not None and not getattr(unit, "held", False):
        unit = unit.parent_block()
    if unit is not None and not any(var.parent_block() is state for state, _, _ in unit._products.values()):
        raise ValueError(f"{name} has no effect: column {unit.local_name} did not solve and is held at its DWSIM products")
    return var


def _eval_output(m, spec: Union[str, Callable, Any]) -> float:
    if callable(spec) and not hasattr(spec, "is_numeric_type"):
        val = spec(m)
    else:
        val = _resolve_target(m, spec)
    try:
        return float(pyo.value(val))
    except Exception:
        return float("nan")


def _outcome(m, res) -> Tuple[bool, str]:
    """(usable, status) of a solve.

    Two kinds of converged points count as failures. In one, the flash check contradicts a
    state, whatever the solver says: the duty of a stream that should have condensed is
    wrong by a heat of vaporisation. In the other, a pure fluid has left the phase it was
    modelled in.
    """
    status = str(res.solver.termination_condition)
    if not rt._ok(res):
        return False, status
    false = getattr(res, "dwsim2idaes_equilibrium", {}).get("false_equilibrium")
    if false:
        return False, "no phase equilibrium in " + ", ".join(r["block"] for r in false)
    invalid = purefluid.invalid_states(m)
    return not invalid, "; ".join(invalid) or status


@dataclass
class SweepResult:
    """Outcome of a warm-started parametric continuation sweep."""
    input_name: str
    output_names: List[str]
    rows: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def n_optimal(self) -> int:
        return sum(1 for r in self.rows if r["optimal"])

    def format(self) -> str:
        cols = [self.input_name, "status"] + self.output_names
        head = "".join(f"{c[:15]:>16}" for c in cols)
        lines = [head, "-" * len(head)]
        for r in self.rows:
            vals = [f"{r['input']:>16.6g}", f"{r['status'][:15]:>16}"]
            for name in self.output_names:
                v = r["outputs"].get(name, float("nan"))
                vals.append(f"{v:>16.6g}" if math.isfinite(v) else f"{'nan':>16}")
            lines.append("".join(vals))
        return "\n".join(lines)


def parametric_sweep(
    m,
    var: Union[str, Any],
    values: Iterable[float],
    outputs: Dict[str, Union[str, Callable, Any]],
    *,
    input_name: Optional[str] = None,
    restore: bool = True,
    solve_kwargs: Optional[dict] = None,
) -> SweepResult:
    """Run a warm-started continuation sweep over ``values`` of a fixed variable.

    Each point warm-starts from the preceding converged solution.  When
    ``restore=True`` (default), the model is restored to its exact pre-sweep
    state upon return.  Raises ``ValueError`` if ``var`` is not a fixed variable.
    """
    name = input_name or (var if isinstance(var, str) else getattr(var, "name", "var"))
    v = _fixed_variable(m, var, name)
    rows = _sweep_points(m, {name: v}, ((float(x),) for x in values), outputs, restore, solve_kwargs)
    for row in rows:
        row["input"] = row.pop("inputs")[name]
    return SweepResult(input_name=name, output_names=list(outputs), rows=rows)


def _sweep_points(m, variables, points, outputs, restore, solve_kwargs):
    initial = rt._snapshot(m) if restore else None
    good = None                 # the last solved point, once the model has left it
    rows = []
    try:
        for point in points:
            before = rt._snapshot(m)
            good = good or before
            start = time.perf_counter()
            for v, value in zip(variables.values(), point):
                v.fix(value)
            try:
                res = rt.solve(m, **(solve_kwargs or {}))
                converged = rt._ok(res)
                ok, status = _outcome(m, res)
            except Exception as err:
                ok, converged, status = False, False, f"error: {str(err)[:120]}"
            if ok:
                good = None
            elif not converged:
                rt._restore(before)     # a converged false equilibrium is still the better start
            values = {k: _eval_output(m, spec) if ok else float("nan") for k, spec in outputs.items()}
            rows.append(dict(inputs=dict(zip(variables, point)), optimal=ok, status=status,
                             seconds=time.perf_counter() - start, outputs=values))
    finally:
        if initial is not None:
            rt._restore(initial)
        elif good is not None:
            rt._restore(good)
    return rows


@dataclass
class GridResult:
    """Cartesian design points in input order, including unsuccessful solves."""
    input_names: List[str]
    output_names: List[str]
    rows: List[dict]

    @property
    def n_optimal(self):
        return sum(row["optimal"] for row in self.rows)

    def to_html(self):
        """Offline heatmap of the last two axes with selectors for additional axes."""
        import json
        from importlib.resources import files
        from string import Template
        from . import __version__

        data = {"input_names": self.input_names, "output_names": self.output_names, "rows": []}
        for row in self.rows:
            outputs = {k: v if math.isfinite(v) else None for k, v in row["outputs"].items()}
            data["rows"].append(dict(row, outputs=outputs))
        template = Template(files("dwsim2idaes").joinpath("grid.html").read_text(encoding="utf-8"))
        payload = json.dumps(data, allow_nan=False).replace("<", "\\u003c")
        return template.substitute(version=__version__, study=payload)

    def to_csv(self, path):
        """One row per attempted point. Failed outputs are empty."""
        with open(path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(self.input_names + self.output_names + ["optimal", "status", "seconds"])
            for row in self.rows:
                values = [*row["inputs"].values(), *row["outputs"].values()]
                writer.writerow([x if math.isfinite(x) else "" for x in values] +
                                [row["optimal"], row["status"], row["seconds"]])


def grid_sweep(m, axes, outputs, *, restore=True, solve_kwargs=None):
    """Sweep a Cartesian grid of fixed specifications with the last axis varying fastest.

    Each axis maps a label to (variable or flowsheet path, finite values).
    The caller supplies a solved model. Failed points never seed later solves.
    """
    if not axes or not outputs:
        raise ValueError("specify at least one axis and one output")
    names = [*axes, *outputs, "optimal", "status", "seconds"]
    if len(set(names)) != len(names) or any(not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", n) for n in names):
        raise ValueError("use distinct identifier labels excluding optimal, status and seconds")
    variables, ranges = {}, []
    for name, (target, values) in axes.items():
        var = _fixed_variable(m, target, name)
        if any(var is v for v in variables.values()):
            raise ValueError(f"duplicate variable for {name}")
        if isinstance(values, (str, bytes)):
            raise ValueError(f"{name} needs a sequence of numbers")
        points = tuple(float(x) for x in values)
        if len(set(points)) != len(points):
            raise ValueError(f"{name} values must be unique")
        if not points or not all(math.isfinite(x) and x in var.domain
                                 and (var.lb is None or x >= var.lb)
                                 and (var.ub is None or x <= var.ub) for x in points):
            raise ValueError(f"{name} needs nonempty, finite values inside variable bounds")
        variables[name] = var
        ranges.append(points)
    for target in outputs.values():
        if isinstance(target, str):
            obj = _resolve_target(m, target)
            if not getattr(obj, "is_numeric_type", lambda: False)():
                raise ValueError(f"{target} must resolve to a scalar numeric output")
    rows = _sweep_points(m, variables, itertools.product(*ranges), outputs, restore, solve_kwargs)
    return GridResult(list(axes), list(outputs), rows)


@dataclass
class SensitivityResult:
    """Local physical sensitivity Jacobian ``dy/du`` and dimensionless elasticity."""
    base_inputs: Dict[str, float]
    base_outputs: Dict[str, float]
    jacobian: Dict[str, Dict[str, float]]      # output -> input -> dy/du
    elasticity: Dict[str, Dict[str, float]]    # output -> input -> (u/y) * dy/du

    def format(self) -> str:
        ins = list(self.base_inputs.keys())
        lines = ["Physical sensitivity Jacobian (dy / du):"]
        head = f"{'output':<22}" + "".join(f"{k[:14]:>15}" for k in ins)
        lines += [head, "-" * len(head)]
        for o in self.base_outputs:
            row = f"{o[:21]:<22}"
            for i in ins:
                v = self.jacobian[o][i]
                row += f"{v:>15.5g}" if math.isfinite(v) else f"{'nan':>15}"
            lines.append(row)
        lines += ["", "Dimensionless elasticity ((u / y) * dy / du):"]
        lines += [head, "-" * len(head)]
        for o in self.base_outputs:
            row = f"{o[:21]:<22}"
            for i in ins:
                v = self.elasticity[o][i]
                row += f"{v:>15.4f}" if math.isfinite(v) else f"{'nan':>15}"
            lines.append(row)
        return "\n".join(lines)


def sensitivity_analysis(
    m,
    inputs: Dict[str, Union[str, Any]],
    outputs: Dict[str, Union[str, Callable, Any]],
    *,
    rel_step: float = 1e-4,
    abs_step: float = 1e-6,
    solve_kwargs: Optional[dict] = None,
) -> SensitivityResult:
    """Compute central-difference sensitivities ``dy_i / du_j`` around the converged EO solution.

    Raises ``ValueError`` if an input is not a fixed variable.
    """
    for name, spec in inputs.items():
        _fixed_variable(m, spec, name)
    snapshot = rt._snapshot(m)
    base_in = {k: float(pyo.value(_resolve_target(m, spec))) for k, spec in inputs.items()}
    base_out = {k: _eval_output(m, spec) for k, spec in outputs.items()}
    jac: Dict[str, Dict[str, float]] = {o: {} for o in outputs}
    ela: Dict[str, Dict[str, float]] = {o: {} for o in outputs}
    kw = dict(solve_kwargs or {})

    try:
        for in_name, in_spec in inputs.items():
            v = _resolve_target(m, in_spec)
            u0 = base_in[in_name]
            h = max(abs(u0) * rel_step, abs_step)
            vals_pm = {}
            for sign in (+1.0, -1.0):
                rt._restore(snapshot)
                v.fix(u0 + sign * h)
                try:
                    res = rt.solve(m, **kw)
                    if _outcome(m, res)[0]:
                        vals_pm[sign] = {o: _eval_output(m, ospec) for o, ospec in outputs.items()}
                except Exception:
                    pass
            for o in outputs:
                if +1.0 in vals_pm and -1.0 in vals_pm:
                    dy_du = (vals_pm[+1.0][o] - vals_pm[-1.0][o]) / (2.0 * h)
                elif +1.0 in vals_pm:
                    dy_du = (vals_pm[+1.0][o] - base_out[o]) / h
                elif -1.0 in vals_pm:
                    dy_du = (base_out[o] - vals_pm[-1.0][o]) / h
                else:
                    dy_du = float("nan")
                jac[o][in_name] = dy_du
                y0 = base_out[o]
                ela[o][in_name] = (u0 / y0) * dy_du if (math.isfinite(dy_du) and abs(y0) > 1e-30) else float("nan")
    finally:
        rt._restore(snapshot)

    return SensitivityResult(
        base_inputs=base_in,
        base_outputs=base_out,
        jacobian=jac,
        elasticity=ela,
    )


@dataclass
class OptimizationResult:
    """Outcome of a simultaneous EO optimization solve."""
    optimal: bool
    status: str
    seconds: float
    sense: str
    degrees_of_freedom: int
    baseline_objective: float
    optimal_objective: float
    baseline_decisions: Dict[str, float]
    optimal_decisions: Dict[str, float]
    model: Optional[object] = None

    @property
    def improvement_pct(self) -> float:
        if not (math.isfinite(self.baseline_objective) and math.isfinite(self.optimal_objective)):
            return float("nan")
        if abs(self.baseline_objective) < 1e-30:
            return 0.0
        delta = (self.baseline_objective - self.optimal_objective) if self.sense == "minimize" else (
            self.optimal_objective - self.baseline_objective
        )
        return 100.0 * delta / abs(self.baseline_objective)

    def format(self) -> str:
        lines = [
            f"EO optimization ({self.sense}): {self.status} ({self.seconds:.2f} s, DOF={self.degrees_of_freedom})",
            f"  objective: {self.baseline_objective:.6g} -> {self.optimal_objective:.6g} "
            f"({self.improvement_pct:+.2f}% improvement)",
            "  decision variables:",
        ]
        for k in self.baseline_decisions:
            lines.append(f"    {k:<24} {self.baseline_decisions[k]:>14.6g} -> {self.optimal_decisions[k]:>14.6g}")
        return "\n".join(lines)


def optimize_flowsheet(
    m,
    objective: Union[Callable, Any],
    decision_vars: Dict[str, Tuple[Union[str, Any], Optional[float], Optional[float]]],
    *,
    constraints: Optional[Dict[str, Union[Callable, Any]]] = None,
    sense: str = "minimize",
    tee: bool = False,
    solver: Optional[str] = None,
    options: Optional[dict] = None,
    smoothing: Optional[float] = 1e-4,
    keep_model: bool = True,
) -> OptimizationResult:
    """Run simultaneous equation-oriented nonlinear optimization on a converted IDAES model.

    Parameters
    ----------
    m:
        Converged Pyomo/IDAES model (from ``build_model()`` + ``set_specifications()`` + ``initialize()``).
    objective:
        Pyomo scalar expression or callable ``m -> expr``.
    decision_vars:
        Mapping ``name -> (var_or_path, lower_bound, upper_bound)``.  Each
        variable is unfixed and bounded; DOF must equal ``len(decision_vars)``.
    constraints:
        Optional mapping ``name -> expr`` (or callable ``m -> expr``) added to
        the dedicated ``m.fs.dwsim2idaes_opt`` block.
    sense:
        ``"minimize"`` (default) or ``"maximize"``.

    Raises ``ValueError``, with all specifications unchanged, if freeing the decision
    variables does not give one degree of freedom each.  If the solve fails, or ends in
    a state that is no phase equilibrium, the optimal objective and decisions are NaN.
    """
    if sense not in ("minimize", "maximize"):
        raise ValueError("sense must be 'minimize' or 'maximize'")
    pyo_sense = pyo.minimize if sense == "minimize" else pyo.maximize
    if not decision_vars:
        raise ValueError("specify at least one decision variable")

    resolved_dec = {name: _resolve_target(m, target) for name, (target, _, _) in decision_vars.items()}
    for name, v in resolved_dec.items():
        if not getattr(v, "is_variable_type", lambda: False)():
            raise ValueError(f"{name} must refer to a scalar variable")
    # Count before the user's own constraints are added: an equality among those may
    # take up a degree of freedom, but a decision variable that the model computes
    # (a duty behind a fixed temperature) never adds one.
    freed = [v for v in resolved_dec.values() if v.fixed]
    computed = [name for name, v in resolved_dec.items() if not v.fixed]
    if hasattr(m.fs, "dwsim2idaes_opt"):      # left by an earlier call
        m.fs.del_component("dwsim2idaes_opt")
    for v in freed:
        v.unfix()
    free = rt.dof(m)
    if not free == len(resolved_dec) == len({id(v) for v in resolved_dec.values()}):
        for v in freed:
            v.fix()
        raise ValueError(
            f"{len(resolved_dec)} decision variable(s) but {free} degree(s) of freedom"
            + (f"; not a fixed specification: {', '.join(computed)}" if computed else ""))

    opt_blk = pyo.Block()
    m.fs.dwsim2idaes_opt = opt_blk

    obj_expr = objective(m) if callable(objective) and not hasattr(objective, "is_numeric_type") else objective
    baseline_obj = float(pyo.value(obj_expr))
    base_dec: Dict[str, float] = {name: float(pyo.value(v)) for name, v in resolved_dec.items()}
    for name, (_, lb, ub) in decision_vars.items():
        if lb is not None:
            resolved_dec[name].setlb(float(lb))
        if ub is not None:
            resolved_dec[name].setub(float(ub))

    opt_blk.obj = pyo.Objective(expr=obj_expr, sense=pyo_sense)
    for cname, cspec in (constraints or {}).items():
        cexpr = cspec(m) if callable(cspec) and not hasattr(cspec, "is_expression_type") else cspec
        setattr(opt_blk, cname, pyo.Constraint(expr=cexpr))

    dof = rt.dof(m)
    t0 = time.time()
    res = rt.solve(m, tee=tee, solver=solver, options=options, smoothing=smoothing)
    ok, status = _outcome(m, res)
    opt_obj = float(pyo.value(obj_expr)) if ok else float("nan")
    # a failed run leaves the last iterate in the model; it is not a result
    opt_dec = {k: float(pyo.value(v)) if ok else float("nan") for k, v in resolved_dec.items()}
    return OptimizationResult(
        optimal=ok,
        status=status,
        seconds=time.time() - t0,
        sense=sense,
        degrees_of_freedom=dof,
        baseline_objective=baseline_obj,
        optimal_objective=opt_obj,
        baseline_decisions=base_dec,
        optimal_decisions=opt_dec,
        model=m if keep_model else None,
    )

"""Equation-oriented analysis, sensitivity, parametric sweeps, and optimization.

Once a DWSIM flowsheet is converted to an IDAES/Pyomo model, the full equation
system is exposed to IPOPT.  This module provides high-level helpers for the
three core equation-oriented engineering workflows:

1. :func:`parametric_sweep` — warm-started continuation sweep across an
   operating or design variable.
2. :func:`sensitivity_analysis` — local physical sensitivity Jacobian
   ``d(output)/d(input)`` and dimensionless elasticity ``(u/y)(dy/du)``.
3. :func:`optimize_flowsheet` — simultaneous nonlinear optimization with
   decision-variable bounds and process/product constraints.
"""
from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple, Union

import pyomo.environ as pyo

from . import runtime as rt


def _resolve_target(m, target: Union[str, Any]):
    """Resolve a Pyomo component/expression or dotted path relative to ``m.fs``."""
    if not isinstance(target, str):
        return target
    obj = m.fs
    for part in target.split("."):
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


def _eval_output(m, spec: Union[str, Callable, Any]) -> float:
    if callable(spec):
        val = spec(m)
    else:
        val = _resolve_target(m, spec)
    try:
        return float(pyo.value(val))
    except Exception:
        return float("nan")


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
    state upon return.
    """
    v = _resolve_target(m, var)
    name = input_name or (var if isinstance(var, str) else v.name)
    snapshot = rt._snapshot(m) if restore else None
    out_names = list(outputs.keys())
    rows: List[Dict[str, Any]] = []
    kw = dict(solve_kwargs or {})
    try:
        for val in values:
            t0 = time.time()
            v.fix(float(val))
            last_snap = rt._snapshot(m)
            try:
                res = rt.solve(m, **kw)
                ok = rt._ok(res)
                status = str(res.solver.termination_condition)
            except Exception as err:
                ok = False
                status = f"error: {str(err)[:60]}"
            if ok:
                outs = {k: _eval_output(m, spec) for k, spec in outputs.items()}
            else:
                rt._restore(last_snap)
                outs = {k: float("nan") for k in out_names}
            rows.append({
                "input": float(val),
                "optimal": ok,
                "status": status,
                "seconds": time.time() - t0,
                "outputs": outs,
            })
    finally:
        if restore and snapshot is not None:
            rt._restore(snapshot)
    return SweepResult(input_name=name, output_names=out_names, rows=rows)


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
    """Compute central-difference sensitivities ``dy_i / du_j`` around the converged EO solution."""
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
                    if rt._ok(res):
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
    """
    if sense not in ("minimize", "maximize"):
        raise ValueError("sense must be 'minimize' or 'maximize'")
    pyo_sense = pyo.minimize if sense == "minimize" else pyo.maximize

    if hasattr(m.fs, "dwsim2idaes_opt"):
        m.fs.del_component("dwsim2idaes_opt")
    opt_blk = pyo.Block()
    m.fs.dwsim2idaes_opt = opt_blk

    obj_expr = objective(m) if callable(objective) else objective
    baseline_obj = float(pyo.value(obj_expr))
    base_dec: Dict[str, float] = {}
    resolved_dec: Dict[str, Any] = {}
    for name, (target, lb, ub) in decision_vars.items():
        v = _resolve_target(m, target)
        base_dec[name] = float(pyo.value(v))
        if v.fixed:
            v.unfix()
        if lb is not None:
            v.setlb(float(lb))
        if ub is not None:
            v.setub(float(ub))
        resolved_dec[name] = v

    opt_blk.obj = pyo.Objective(expr=obj_expr, sense=pyo_sense)
    for cname, cspec in (constraints or {}).items():
        cexpr = cspec(m) if callable(cspec) else cspec
        setattr(opt_blk, cname, pyo.Constraint(expr=cexpr))

    dof = rt.dof(m)
    t0 = time.time()
    res = rt.solve(m, tee=tee, solver=solver, options=options, smoothing=smoothing)
    ok = rt._ok(res)
    status = str(res.solver.termination_condition)
    opt_obj = float(pyo.value(obj_expr)) if ok else float("nan")
    opt_dec = {k: float(pyo.value(v)) for k, v in resolved_dec.items()}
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

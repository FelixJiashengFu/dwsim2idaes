"""High-level entry points: convert a DWSIM file, run and validate the result."""
from __future__ import annotations

import logging
import time
import types
from dataclasses import dataclass, field
from typing import List, Optional

from .codegen import Conversion, convert
from .reader import read_flowsheet


def convert_file(path: str, cut_unsupported: bool = False, phases: str = "auto",
                 translate_controllers: bool = False, columns: bool = True) -> Conversion:
    """Read a ``.dwxmz``/``.dwxml`` file and convert it (see :func:`codegen.convert`)."""
    return convert(
        read_flowsheet(path),
        cut_unsupported=cut_unsupported,
        phases=phases,
        translate_controllers=translate_controllers,
        columns=columns,
    )


def load_module(code: str, name: str = "dwsim2idaes_generated") -> types.ModuleType:
    """Execute generated model code and return it as a module object."""
    mod = types.ModuleType(name)
    mod.__file__ = f"<{name}>"
    exec(compile(code, mod.__file__, "exec"), mod.__dict__)
    return mod


@dataclass
class Validation:
    """Outcome of building, initialising and solving a converted flowsheet."""
    status: str
    optimal: bool
    degrees_of_freedom: int
    init_failed: List[str]
    seconds: float
    streams: List[dict] = field(default_factory=list)
    duties: List[dict] = field(default_factory=list)
    summary: dict = field(default_factory=dict)
    model: Optional[object] = None
    columns: List[dict] = field(default_factory=list)       # stage profiles against the stored ones

    def assess(self, **limits) -> dict:
        """Check absolute deviations. Relative pressure and peak-normalized flow use fractions."""
        from .quality import assess
        return assess(self, limits)

    def report(self) -> str:
        from . import runtime as rt
        lines = [f"solver status: {self.status} ({self.seconds:.1f} s)"]
        if self.init_failed:
            lines.append("units that kept the DWSIM values as their starting point: "
                         + ", ".join(self.init_failed))
        if not self.optimal:
            lines.append("No converged solution. Stream and duty deviations are unavailable.")
            return "\n".join(lines)
        lines += ["", rt.format_comparison(self.streams)]
        if self.duties:
            lines += ["", rt.format_duties(self.duties)]
        if self.columns:
            from .column import format_profile_deviations
            lines += ["", format_profile_deviations(self.columns)]
        return "\n".join(lines)

    def to_html(self, conversion: Conversion, **limits) -> str:
        from .batch import case_record
        from .dashboard import render
        return render([case_record(conversion.flowsheet.source_file, conversion, self, limits)])


def validate(conversion: Conversion, tee: bool = False, keep_model: bool = False,
             outlvl=logging.ERROR) -> Validation:
    """Build, initialise and solve the converted model; compare it with DWSIM."""
    from . import runtime as rt
    mod = load_module(conversion.code)
    columns = getattr(mod, "COLUMNS", None)
    t0 = time.time()

    def attempt(feed_vf: bool):
        m = mod.build_model()
        mod.set_specifications(m)
        if not feed_vf:
            rt.fix_two_phase_feeds_by_temperature(m)
        dof = rt.dof(m)
        failed = mod.initialize(m, outlvl=outlvl)
        try:
            results = mod.solve_with_columns(m, columns, tee=tee) if columns else rt.solve(m, tee=tee)
            status, optimal = str(results.solver.termination_condition), rt._ok(results)
        except Exception as err:            # e.g. IPOPT terminated by a signal
            status, optimal = f"solver failed: {str(err)[:120]}", False
        return m, dof, failed, status, optimal

    m, dof, failed, status, optimal = attempt(True)
    if not optimal and "vapor_fraction=" in conversion.code:
        # rt.solve() already retried from the same start with temperature specs;
        # this starts over, initialising every unit at the DWSIM feed temperatures
        m, dof, failed, status, optimal = attempt(False)
    rows = rt.compare(m, mod.STREAMS) if optimal else []
    if columns and optimal:
        rows = mod.mark_held_streams(rows, m, columns, mod.STREAMS)
    return Validation(
        status=status,
        optimal=optimal,
        degrees_of_freedom=dof,
        init_failed=list(failed),
        seconds=time.time() - t0,
        streams=rows,
        duties=rt.unit_duties(m, mod.DUTIES) if optimal else [],
        summary=rt.summarize(rows) if optimal else {},
        model=m if keep_model else None,
        columns=mod.profile_deviations(m, columns) if columns and optimal else [],
    )

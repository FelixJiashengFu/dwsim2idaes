"""Reduce a checked series of CFD runs to a differentiable IDAES pressure law."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, replace

from ..ir import Unit
from .model import CFDError, positive, study_from_flowsheet
from .results import Results


@dataclass(frozen=True)
class LossCurve:
    drop_pa: float
    exponent: float
    lower: float
    upper: float
    max_error: float
    mass_flow_kg_s: float
    density_kg_m3: float
    viscosity_pa_s: float
    diameter_m: float
    length_m: float

    def model_lines(self, key, molar_flow):
        """The extra bounded variable prevents extrapolation, even for fixed feeds.

        A Pyomo constraint on a fixed feed alone can disappear on NL export.
        https://pyomo.readthedocs.io/en/6.11.0/explanation/modeling/math_programming/constraints.html
        """
        return [
            f"u = m.fs.{key}",
            "# OpenFOAM smooth pipe. Frozen density, viscosity and composition.",
            f"u.cfd_ratio = pyo.Var(initialize=1, bounds=({self.lower!r}, {self.upper!r}))",
            "u.cfd_flow = pyo.Constraint(expr=u.inlet.flow_mol[0] ==",
            f"    u.cfd_ratio * {molar_flow!r} * pyo.units.mol / pyo.units.s)",
            "u.cfd_loss = pyo.Constraint(expr=u.deltaP[0] ==",
            f"    -{self.drop_pa!r} * pyo.units.Pa * u.cfd_ratio**{self.exponent!r})",
            "u.cfd_mass_flow = pyo.Expression(expr=",
            f"    u.cfd_ratio * {self.mass_flow_kg_s!r} * pyo.units.kg / pyo.units.s)",
            "u.cfd_pressure_loss = pyo.Expression(expr=-u.deltaP[0])",
            "u.cfd_hydraulic_power = pyo.Expression(expr=",
            f"    -u.deltaP[0] * u.cfd_mass_flow / ({self.density_kg_m3!r} * pyo.units.kg / pyo.units.m**3))",
        ]


def fit_curve(result: Results) -> LossCurve:
    """Power law anchored at the observed base point, valid only inside the sampled range."""
    if not result.passed:
        raise CFDError("one or more CFD points failed the numerical checks")
    factors = result.study.factors
    if not factors[0] < 1 < factors[-1]:
        raise CFDError("feedback needs points below and above nominal flow, e.g. --factors 0.8 1 1.2")
    if len({r["regime"] for r in result.rows}) != 1:
        raise CFDError("a single pressure curve cannot span laminar and turbulent flows")
    drops = [r["drop_pa"] for r in result.rows]
    if len(drops) != len(factors) or any(a >= b for a, b in itertools.pairwise(drops)):
        raise CFDError("pressure loss must increase strictly with flow")
    base = drops[factors.index(1)]
    exponent = 1.0
    if result.rows[0]["regime"] != "laminar":
        x = [math.log(f) for f in factors]
        exponent = sum(t * math.log(dp / base) for t, dp in zip(x, drops)) / sum(t * t for t in x)
    error = max(abs(base * f**exponent / dp - 1) for f, dp in zip(factors, drops))
    if not (1 <= exponent <= 2 and error <= 0.02):
        raise CFDError("CFD points do not fit a physical power law within 2%, narrow the study range")
    s = result.study
    return LossCurve(
        base,
        exponent,
        factors[0],
        factors[-1],
        error,
        s.mass_flow_kg_s,
        s.density_kg_m3,
        s.viscosity_pa_s,
        s.diameter_m,
        s.length_m,
    )


def _overrides(study):
    return {
        "factors": study.factors,
        "cells": study.cells,
        "smooth_wall": study.smooth_wall_override,
        "density": study.density_kg_m3 if study.density_source == "override" else None,
        "viscosity": study.viscosity_pa_s if study.viscosity_source == "override" else None,
    }


def pipe_curves(fs, results) -> dict[str, LossCurve]:
    """Match the full saved boundary and geometry before applying the pressure law."""
    curves = {}
    for result in results:
        study = result.study
        uid = study.pipe_id
        if uid is None:
            raise CFDError("a --stream design study cannot replace a Pipe specification")
        if uid not in fs.units or uid in curves:
            raise CFDError(f"unknown or duplicate CFD pipe {study.pipe_tag!r}")
        u = fs.units[uid]
        current = study_from_flowsheet(fs, pipe=u.key, **_overrides(study))
        if current != study:
            raise CFDError(f"CFD inputs no longer match Pipe {u.tag!r}, re-export the study")
        curves[uid] = fit_curve(result)
    return curves


def add_feed_pipes(fs, results):
    """Insert an explicitly requested adiabatic feed line on a private topology copy.

    The original feed stays a feed. The new outlet is a warm-start guess only,
    never a DWSIM observation in the stream comparison.
    """
    fs = replace(fs, units=dict(fs.units), streams=dict(fs.streams), notes=list(fs.notes))
    used = {v for o in (*fs.units.values(), *fs.streams.values()) for v in (o.id, o.key, o.tag)}
    curves, outlets = {}, set()
    selected = set()
    for result in results:
        study = result.study
        s = fs.streams.get(study.stream_id)
        if study.pipe_id is not None or not s or s.source is not None or s.sink not in fs.units:
            raise CFDError("--feed-pipe needs a --stream study on a connected external feed")
        if s.id in selected:
            raise CFDError(f"duplicate feed pipe on {s.tag!r}")
        selected.add(s.id)
        positive(s.flow_mol, "feed molar flow [mol/s]")
        current = study_from_flowsheet(
            fs, stream=s.key, diameter=study.diameter_m, length=study.length_m, **_overrides(study)
        )
        if current != study:
            raise CFDError(f"CFD inputs no longer match feed {s.tag!r}, re-export the study")
        curve = fit_curve(result)
        sink = fs.units[s.sink]
        if sink.inlets.get(s.sink_port) != s.id:
            raise CFDError(f"ambiguous connection at feed {s.tag!r}")
        key = f"u_pipe_{s.key}"
        while key in used or key + "_out" in used:
            key += "_x"
        oid = key + "_out"
        used.update((key, oid))
        pipe = Unit(
            key,
            f"CFD · {s.tag}",
            key,
            "Pipe",
            inlets={0: s.id},
            outlets={0: oid},
            package_id=s.package_id or sink.package_id,
        )
        fs.units[key] = pipe
        fs.units[sink.id] = replace(sink, inlets={**sink.inlets, s.sink_port: oid})
        fs.streams[s.id] = replace(s, sink=key, sink_port=0)
        fs.streams[oid] = replace(
            s,
            id=oid,
            key=oid,
            tag=oid,
            source=key,
            source_port=0,
            pressure=s.pressure - curve.drop_pa,
            spec_type="Temperature_and_Pressure",
        )
        curves[key] = curve
        outlets.add(oid)
        fs.notes.append(
            f"design change: inserted adiabatic {key} on feed {s.tag!r} before {sink.tag!r} "
            f"(D={study.diameter_m:g} m, L={study.length_m:g} m). Only original streams are "
            "compared with DWSIM. Downstream deviations include this design change."
        )
    return fs, curves, outlets

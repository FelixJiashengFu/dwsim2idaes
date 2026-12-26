"""DWSIM boundary data and independent straight-pipe reference calculations (SI)."""

from __future__ import annotations

import math
from dataclasses import dataclass

from ..ir import Flowsheet, Stream, Unit


class CFDError(ValueError):
    """An unsuitable boundary state, unsupported geometry or unusable solver result."""


def positive(value, name):
    if type(value) not in (int, float) or not 0 < value < math.inf:
        raise CFDError(f"{name} must be finite and positive")
    return value


def _one(items, tag, kind):
    hits = [obj for obj in items if tag in (obj.tag, obj.key)]
    if not hits:
        raise CFDError(f"no {kind} named {tag!r}")
    if len(hits) > 1:
        raise CFDError(f"ambiguous {kind} {tag!r}, use a unique key: {', '.join(o.key for o in hits)}")
    return hits[0]


def check_liquid(s: Stream):
    if not s.calculated:
        raise CFDError(f"{s.tag!r} is not marked calculated")
    if not (
        abs(s.liquid.fraction - 1) <= 1e-6
        and abs(s.vapor_fraction) <= 1e-6
        and abs(s.liquid2_fraction) <= 1e-6
        and abs(s.liquid3_fraction) <= 1e-6
        and abs(s.aqueous_fraction) <= 1e-6
        and abs(s.solid_fraction) <= 1e-6
    ):
        raise CFDError(f"{s.tag!r} needs a single liquid phase (no vapour, second liquid or solids)")
    positive(s.flow_mass, "mass flow [kg/s]")
    positive(s.pressure, "absolute pressure [Pa]")
    positive(s.temperature, "temperature [K]")


def geometry(u: Unit) -> tuple[float, float]:
    """Return bore and total length. Never turn an elbow or a reducer into a tube."""
    if u.kind != "Pipe" or set(u.inlets) != {0} or set(u.outlets) != {0}:
        raise CFDError(f"{u.tag!r} must be a Pipe with one inlet and one outlet")
    sections = u.params.get("PipeSections")
    if not sections:
        raise CFDError(f"{u.tag!r} has no native pipe profile, use --stream for a design study")
    diameter, length = None, 0.0
    for section in sections:
        if section["kind"] not in (
            "Straight Tube Section",
            "Straight Tube",
            "Tubulaosimples",
            "Tubulação Simples",
            "",
        ):
            raise CFDError(f"only straight tube sections are supported, got {section['kind']!r}")
        if section["rise_m"] != 0:
            raise CFDError("only horizontal sections with zero elevation change are supported")
        count = positive(section["count"], "section count")
        if not float(count).is_integer():
            raise CFDError("section count must be an integer")
        d = positive(section["diameter_m"], "inside diameter [m]")
        if diameter is not None and not math.isclose(diameter, d):
            raise CFDError("all sections must have the same inside diameter")
        diameter = d
        length += count * positive(section["length_m"], "length [m]")
    return diameter, length


def friction_factor(re: float) -> float:
    """Darcy f. Hagen–Poiseuille or the smooth-wall limit of Colebrook."""
    positive(re, "Reynolds number")
    if re < 2300:
        return 64 / re
    if re < 4000:
        raise CFDError(f"Re={re:g} is in the excluded transition range [2300, 4000)")
    inv_sqrt_f = 6.0
    for _ in range(16):
        inv_sqrt_f = -2 * math.log10(2.51 * inv_sqrt_f / re)
    return 1 / inv_sqrt_f**2


@dataclass(frozen=True)
class PipeFlow:
    """One operating condition. All pressures are in Pa, losses are positive."""

    diameter_m: float
    length_m: float
    density_kg_m3: float
    viscosity_pa_s: float
    mass_flow_kg_s: float

    def __post_init__(self):
        for name, value in vars(self).items():
            positive(value, name)
        try:
            positive(self.nu, "kinematic viscosity [m2/s]")
            positive(self.velocity, "bulk velocity [m/s]")
            positive(self.reference_pa, "reference pressure drop [Pa]")
        except ArithmeticError as exc:
            raise CFDError("pipe inputs are outside the numerical range") from exc

    @property
    def nu(self):
        return self.viscosity_pa_s / self.density_kg_m3

    @property
    def velocity(self):
        return self.mass_flow_kg_s / (self.density_kg_m3 * math.pi * self.diameter_m**2 / 4)

    @property
    def reynolds(self):
        return self.velocity * self.diameter_m / self.nu

    @property
    def laminar(self):
        return self.reynolds < 2300

    @property
    def reference_pa(self):
        return (
            friction_factor(self.reynolds)
            * self.length_m
            / self.diameter_m
            * (0.5 * self.density_kg_m3 * self.velocity**2)
        )

    def summary(self):
        return {
            "mass_flow_kg_s": self.mass_flow_kg_s,
            "velocity_m_s": self.velocity,
            "reynolds": self.reynolds,
            "regime": "laminar" if self.laminar else "kOmegaSST",
            "reference_pa": self.reference_pa,
            "reference": "Poiseuille" if self.laminar else "Colebrook",
        }


@dataclass(frozen=True)
class Study:
    """Portable record of the selected stream, inputs, overrides and requested mesh."""

    stream_id: str
    stream_tag: str
    pipe_id: str | None
    pipe_tag: str | None
    temperature_k: float
    pressure_pa: float
    molar_flow_mol_s: float | None
    composition: dict[str, float]
    dwsim_drop_pa: float | None
    diameter_m: float
    length_m: float
    density_kg_m3: float
    viscosity_pa_s: float
    mass_flow_kg_s: float
    density_source: str
    viscosity_source: str
    factors: tuple[float, ...]
    cells: int
    smooth_wall_override: bool = False

    def __post_init__(self):
        if not isinstance(self.stream_id, str) or not isinstance(self.stream_tag, str):
            raise CFDError("missing stream identity")
        if (self.pipe_id is not None and not isinstance(self.pipe_id, str)) or (
            self.pipe_tag is not None and not isinstance(self.pipe_tag, str)
        ):
            raise CFDError("invalid pipe identity")
        if not isinstance(self.composition, dict) or not all(
            type(x) in (float, int) and math.isfinite(x) for x in self.composition.values()
        ):
            raise CFDError("expected finite mole fractions")
        if self.density_source not in ("override", "overall", "liquid") or self.viscosity_source not in (
            "override",
            "liquid",
        ):
            raise CFDError("invalid transport data source")
        if type(self.smooth_wall_override) is not bool:
            raise CFDError("invalid smooth wall option")
        positive(self.temperature_k, "temperature [K]")
        positive(self.pressure_pa, "pressure [Pa]")
        if self.pipe_id is not None:
            positive(self.molar_flow_mol_s, "molar flow [mol/s]")
            if type(self.dwsim_drop_pa) not in (int, float) or not math.isfinite(self.dwsim_drop_pa):
                raise CFDError("expected a finite DWSIM pressure difference")
        elif self.dwsim_drop_pa is not None:
            raise CFDError("a stream without a pipe has no observed pressure difference")
        elif self.molar_flow_mol_s is not None:
            positive(self.molar_flow_mol_s, "molar flow [mol/s]")
        positive(self.mass_flow_kg_s, "mass flow [kg/s]")
        if type(self.cells) is not int or not 16 <= self.cells <= 256:
            raise CFDError("use 16 to 256 radial cells")
        if not 1 <= len(self.factors) <= 41:
            raise CFDError("use 1 to 41 flow factors")
        for f in self.factors:
            positive(f, "flow factor")
        if tuple(sorted(set(self.factors))) != self.factors or 1.0 not in self.factors:
            raise CFDError("flow factors must be distinct and include 1")
        for point in self.points:
            if point.reference_pa >= self.pressure_pa:
                raise CFDError("reference loss exceeds available inlet pressure, check bore and units")
            if not point.laminar and self.cells < 48:
                raise CFDError("use at least 48 radial cells for turbulent flow")

    @property
    def points(self) -> list[PipeFlow]:
        return [
            PipeFlow(
                self.diameter_m,
                self.length_m,
                self.density_kg_m3,
                self.viscosity_pa_s,
                self.mass_flow_kg_s * f,
            )
            for f in self.factors
        ]


def study_from_flowsheet(
    fs: Flowsheet,
    *,
    stream: str | None = None,
    pipe: str | None = None,
    diameter: float | None = None,
    length: float | None = None,
    density: float | None = None,
    viscosity: float | None = None,
    factors=(1.0,),
    cells=64,
    smooth_wall=False,
) -> Study:
    """Use a saved, single-liquid stream or a complete horizontal Pipe. Inputs are SI."""
    if (stream is None) == (pipe is None):
        raise CFDError("choose exactly one stream or pipe")
    u = None
    loss = None
    if pipe is not None:
        u = _one(fs.units.values(), pipe, "unit")
        if diameter is not None or length is not None:
            raise CFDError("--pipe uses native geometry, use --stream to change diameter or length")
        diameter, length = geometry(u)
        s, out = fs.streams[u.inlets[0]], fs.streams[u.outlets[0]]
        check_liquid(s)
        check_liquid(out)
        if not u.calculated or not math.isclose(s.flow_mass, out.flow_mass, rel_tol=1e-5):
            raise CFDError("a calculated pipe with balanced inlet and outlet mass flows is required")
        loss = s.pressure - out.pressure
    else:
        s = _one(fs.streams.values(), stream, "stream")
        check_liquid(s)
        positive(diameter, "inside diameter [m] (--diameter)")
        positive(length, "length [m] (--length)")
    rho, source = s.liquid_density, "liquid"
    if not (math.isfinite(rho) and rho > 0):
        rho, source = s.density, "overall"
    if density is not None:
        rho, source = density, "override"
    positive(rho, "density [kg/m3] (--density)")
    mu = viscosity if viscosity is not None else s.liquid_viscosity
    positive(mu, "dynamic viscosity [Pa s] (--viscosity)")
    study = Study(
        stream_id=s.id,
        stream_tag=s.tag,
        pipe_id=u.id if u else None,
        pipe_tag=u.tag if u else None,
        temperature_k=s.temperature,
        pressure_pa=s.pressure,
        molar_flow_mol_s=s.flow_mol if math.isfinite(s.flow_mol) else None,
        composition=dict(s.z),
        dwsim_drop_pa=loss,
        diameter_m=diameter,
        length_m=length,
        density_kg_m3=rho,
        viscosity_pa_s=mu,
        mass_flow_kg_s=s.flow_mass,
        density_source=source,
        viscosity_source="override" if viscosity is not None else "liquid",
        factors=tuple(sorted(factors)),
        cells=cells,
        smooth_wall_override=smooth_wall,
    )
    # DWSIM's GetRugosity can supply nonzero roughness from wall material
    # even when PipeWallRugosity is zero. SST here resolves a smooth wall only.
    if u and not smooth_wall and any(not p.laminar for p in study.points):
        for sec in u.params["PipeSections"]:
            if sec["roughness_m"] != 0 or sec["material"].casefold() not in ("", "glass", "smooth"):
                raise CFDError(
                    "turbulent pipe has unknown or nonzero wall roughness. "
                    "Use --smooth-wall only to study an ideal smooth pipe"
                )
    return study

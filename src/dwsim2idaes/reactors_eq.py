"""DWSIM's equilibrium and Gibbs reactors with a vapour outlet.

Both become an IDAES ``StoichiometricReactor`` whose reaction extents are free and are
closed by one mass-action equation per independent reaction at the outlet::

    sum_i nu_i ln(f_i / P0) = ln K(T),    P0 = 101325 Pa

* ``Reactor_Equilibrium`` brings its reactions along. ln K is either stored or
  follows from the ideal-gas enthalpies and Gibbs energies of formation and the
  heat capacities in the file, ``ln K = -sum_i nu_i g_i(T) / (R T)``.
* ``Reactor_Gibbs`` has no reactions. At the minimum of the Gibbs energy the
  element balances leave ``compounds - rank(elements)`` independent reactions, each
  of them at equilibrium, so the same equations hold for a set of reactions that
  is derived here from the element composition of the compounds.

Reactors with a liquid or two-phase outlet, an expression for K, or another basis than
fugacity or mole fraction are refused: no DWSIM sample confirms how those are evaluated.
"""
from __future__ import annotations

import math
import re
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pyomo.environ as pyo

from . import correlations as corr
from .ir import sanitize

if TYPE_CHECKING:                                  # codegen imports this module
    from .codegen import UnitPlan, _Ctx
    from .ir import Reaction, Stream, Unit

# reference state of the formation data and of the fugacities (one atmosphere, not one bar:
# the saved outlets of all DWSIM samples with a change in moles agree with this pressure)
T_REF = 298.15
P_REF = 101325.0

# DWSIM's names of the supported bases -> name in the generated model
_BASES = {"Fugacity": "fugacity", "MolarFrac": "mole_fraction"}
# ln K of DWSIM's own outlet may miss its own formation data by this much without a note:
# 0.04 occurs in the samples from the flash tolerance and the fugacity coefficients
LN_K_TOL = 0.1
# mole fractions below this are not compared with an equilibrium (they are 0 or noise in a file)
MIN_FRAC = 1e-10


# ---------------------------------------------------------------------------
# reaction equilibrium on plain numbers or Pyomo expressions
# ---------------------------------------------------------------------------
def element_counts(formula: str) -> Dict[str, float]:
    """Atoms per molecule from a formula as DWSIM writes it: ``C3H8``, ``OCO``, ``(CH3)2CO``."""
    tokens = re.findall(r"[A-Z][a-z]?|\d+(?:\.\d+)?|[()\[\]]", formula)
    if not tokens or "".join(tokens) != re.sub(r"[\s\-=]", "", formula):
        raise ValueError(f"formula '{formula}' cannot be read")
    stack: List[Dict[str, float]] = [{}]
    group: Dict[str, float] = {}                   # what a following number multiplies
    for tok in tokens:
        if tok in "([":
            stack.append({})
            group = {}
        elif tok in ")]":
            if len(stack) < 2:
                raise ValueError(f"formula '{formula}' cannot be read")
            group = stack.pop()
            for e, n in group.items():
                stack[-1][e] = stack[-1].get(e, 0.0) + n
        elif tok[0].isdigit():
            for e, n in group.items():             # one copy is counted already
                stack[-1][e] = stack[-1].get(e, 0.0) + n * (float(tok) - 1.0)
            group = {}
        else:
            stack[-1][tok] = stack[-1].get(tok, 0.0) + 1.0
            group = {tok: 1.0}
    if len(stack) != 1:
        raise ValueError(f"formula '{formula}' cannot be read")
    return stack[0]


def independent_reactions(elements: Dict[str, Dict[str, float]], order: Sequence[str]) -> List[Dict[str, float]]:
    """A complete set of independent reactions between compounds, from their elements.

    ``order`` lists the compounds by falling amount. The first ones that are linearly
    independent become the basis and every other compound gets one reaction that forms
    one mole of it from the basis; with an abundant basis the extents are small numbers
    of the scarce compounds and not differences of large ones.
    """
    names = sorted({e for c in order for e in elements[c]})
    column = {c: np.array([elements[c].get(e, 0.0) for e in names]) for c in order}
    basis: List[str] = []
    for c in order:
        if np.linalg.matrix_rank(np.array([column[b] for b in basis + [c]])) > len(basis):
            basis.append(c)
    matrix = np.array([column[b] for b in basis]).T
    out = []
    for c in order:
        if c in basis:
            continue
        x = np.linalg.lstsq(matrix, column[c], rcond=None)[0]
        nu = {b: -float(round(v, 9)) for b, v in zip(basis, x) if abs(v) > 1e-9}
        nu[c] = 1.0
        out.append(nu)
    return out


def ln_k_gibbs(stoichiometry: Dict[str, float], formation: Dict[str, Tuple[float, float]],
               cp_ig: Dict[str, dict], T):
    """ln K(T) from the ideal-gas data at 298.15 K; ``T`` in K, a number or an expression.

    ``formation`` holds (enthalpy, Gibbs energy) of formation in J/mol, ``cp_ig`` the
    heat-capacity descriptions of :func:`dwsim2idaes.correlations.cp_ig_spec`.
    """
    dg = 0.0
    for j, nu in stoichiometry.items():
        hf, gf = formation[j]
        s0 = (hf - gf) / T_REF
        dg = dg + nu * (hf + corr.enth_ig_value(cp_ig[j], T, T_REF)
                        - T * (s0 + corr.entr_ig_value(cp_ig[j], T, T_REF)))
    return -dg / (corr.R_GAS * T)


def ln_quotient(stoichiometry: Dict[str, float], y: Dict[str, float], pressure: float,
                basis: str) -> Tuple[float, float]:
    """sum nu ln(activity) of an ideal gas on the given basis, as the range a saved result allows.

    A mole fraction below ``MIN_FRAC`` (DWSIM saves 0 for a compound that is used up) only
    says that the compound is scarce, so one end of the range is infinite then.
    """
    p = pressure / P_REF if basis == "fugacity" else 1.0
    total = sum(nu * math.log(max(y.get(j, 0.0), MIN_FRAC) * p) for j, nu in stoichiometry.items())
    scarce = [nu for j, nu in stoichiometry.items() if y.get(j, 0.0) < MIN_FRAC]
    return (-math.inf if any(nu > 0.0 for nu in scarce) else total,
            math.inf if any(nu < 0.0 for nu in scarce) else total)


# ---------------------------------------------------------------------------
# runtime: called by the generated script
# ---------------------------------------------------------------------------
def fix_equilibrium(unit, reaction_spec: dict, extents: Optional[Dict[str, float]] = None):
    """Close the free extents of a StoichiometricReactor by its equilibrium equations.

    ``reaction_spec`` is the reactor's entry of ``REACTIONS`` in the generated script.
    ``extents`` (mol/s) are start values. Adds ``equilibrium[t, reaction]`` to the unit
    and ``log_equilibrium_constant[t, reaction]`` as an expression to look at.
    """
    from .thermo import _dw

    reactions = reaction_spec["reactions"]
    keys = list(reactions)
    time = unit.flowsheet().time
    out = unit.control_volume.properties_out
    formation = {j: tuple(v) for j, v in reaction_spec.get("formation", {}).items()}

    def ln_k(b, t, r):
        spec = reactions[r]["equilibrium"]
        if spec["k"] == "constant":
            return math.log(spec["value"])
        nu = reactions[r]["stoichiometry"]
        T = out[t].temperature / pyo.units.K + spec.get("approach", 0.0)
        return ln_k_gibbs(nu, formation, {j: _dw(out[t].params.get_component(j))["cp_ig"] for j in nu}, T)

    def mass_action(b, t, r):
        sb, phase, rec = out[t], reactions[r]["phase"], reactions[r]

        def ln_a(j):
            if rec["equilibrium"]["basis"] == "mole_fraction":
                return pyo.log(sb.mole_frac_phase_comp[phase, j])
            return pyo.log(sb.fug_phase_comp[phase, j] / (P_REF * pyo.units.Pa))
        return sum(nu * ln_a(j) for j, nu in rec["stoichiometry"].items()) == b.log_equilibrium_constant[t, r]

    unit.log_equilibrium_constant = pyo.Expression(time, keys, rule=ln_k)
    unit.equilibrium = pyo.Constraint(time, keys, rule=mass_action)
    for r, x in (extents or {}).items():
        for t in time:
            unit.rate_reaction_extent[t, r].set_value(x)


# ---------------------------------------------------------------------------
# conversion
# ---------------------------------------------------------------------------
def _amounts(ctx: "_Ctx", streams: Sequence["Stream"]) -> Dict[str, float]:
    """Moles per second of every modelled compound over several streams."""
    return {n: sum(s.flow_mol * s.z.get(n, 0.0) for s in streams if ctx.label(s)) for n in ctx.key_of}


def _stated_reactions(ctx: "_Ctx", u: "Unit", fail) -> List["Reaction"]:
    rs = ctx.fs.reaction_sets.get(ctx.s(u, "ReactionSetID"))
    ids = [e["reaction_id"] for e in rs.reactions if e.get("active", True)] if rs else []
    rxns = [ctx.fs.reaction_defs[i] for i in ids if i in ctx.fs.reaction_defs]
    rxns = [r for r in rxns if r.reaction_type == "Equilibrium"]
    if not rxns:
        fail("its reaction set holds no active equilibrium reaction")
    for r in rxns:
        name = r.name or r.id
        missing = [c for c in r.stoichiometry if c not in ctx.key_of]
        if missing:
            fail(f"reaction '{name}' needs {', '.join(missing)}, which no converted stream contains")
        if not r.phase.lower().startswith(("vap", "mix")):     # a mixture is all vapour here
            fail(f"reaction '{name}' runs in the {r.phase.lower()}; only vapour-phase equilibria are supported")
        if r.k_type not in ("Gibbs", "Constant"):
            fail(f"reaction '{name}' gives its equilibrium constant as '{r.k_type or 'unknown'}' "
                 f"({r.expression or 'no expression'}); supported are Gibbs and Constant")
        if r.k_basis not in _BASES:
            fail(f"reaction '{name}' uses the basis '{r.k_basis}'; supported are {' and '.join(_BASES)}")
        if r.k_type == "Constant" and not r.k_value > 0.0:
            fail(f"reaction '{name}' has an equilibrium constant of {r.k_value:g}")
    return rxns


def _derived_reactions(ctx: "_Ctx", u: "Unit", made: Dict[str, float], fail) -> List[Dict[str, float]]:
    """Independent reactions between the compounds a Gibbs reactor may convert."""
    names: List[str] = []
    for field in ("ComponentIDs", "Compounds"):    # DWSIM 8 and older versions
        raw = u.params.get(field)
        if isinstance(raw, list) and raw:
            names = [str(c.get("ID") if isinstance(c, dict) else c).strip() for c in raw]
            break
    if not names:
        fail("no reactive compounds are selected")
    absent = [n for n in names if n not in ctx.key_of]
    if absent:
        ctx.note(f"Gibbs reactor '{u.tag}': no converted stream contains {', '.join(absent)}, so the reactor does "
                 "not form these compounds")
        names = [n for n in names if n in ctx.key_of]
    try:
        elements = {n: element_counts(ctx.fs.compounds[n].formula) for n in names}
    except ValueError as err:
        fail(f"the element balance is not known ({err})")
    rxns = independent_reactions(elements, sorted(names, key=lambda n: -made[n]))
    if not rxns:
        fail("the selected compounds cannot react with each other")
    for nu in rxns:
        # shorthand such as OOO for triolein reads as a formula too, but not with its molar mass
        mass = [v * ctx.fs.compounds[n].mw for n, v in nu.items()]
        if abs(sum(mass)) > 0.01 * max(map(abs, mass)):
            fail("the element balance is not known (the formulas "
                 + ", ".join(f"{ctx.fs.compounds[n].formula} of {n}" for n in nu) + " contradict the molar masses)")
    return rxns


def equilibrium_reactor(ctx: "_Ctx", u: "Unit") -> "UnitPlan":
    """``Reactor_Equilibrium`` and ``Reactor_Gibbs``."""
    from .codegen import ConversionError, UnitPlan, _mixer_build, _num

    gibbs = u.kind == "Reactor_Gibbs"
    what = "Gibbs reactor" if gibbs else "equilibrium reactor"

    def fail(msg):
        raise ConversionError([f"{u.kind} '{u.tag}': {msg}"])

    if not u.inlets or not u.outlets:
        fail("an inlet and an outlet must be connected")
    inl_idxs = sorted(u.inlets)
    ins = [ctx.stream(u.inlets[i]) for i in inl_idxs]
    outs = [(i, ctx.stream(u.outlets[i])) for i in sorted(u.outlets)]
    active = [(i, s) for i, s in outs if ctx.label(s)]
    if len(active) != 1 or ctx.label(active[0][1]) != "V":
        fail("its products are not a single vapour stream; reaction equilibrium in a liquid or in two "
             "phases is not supported")
    mode = ctx.s(u, "ReactorOperationMode", "Adiabatic")
    if mode not in ("Adiabatic", "Isothermic", "OutletTemperature"):
        fail(f"operation mode '{mode}' is not supported")
    out_idx, out = active[0]
    fed, made = _amounts(ctx, ins), _amounts(ctx, [out])
    total = sum(made.values())
    key, compounds = ctx.key_of, ctx.fs.compounds

    # ---- reactions ---------------------------------------------------------
    # each: name, stoichiometry (DWSIM names), equilibrium record, heat of reaction or None
    rows: List[Tuple[str, Dict[str, float], dict, Optional[float]]] = []
    if gibbs:
        for nu in _derived_reactions(ctx, u, made, fail):
            formed = next(c for c in reversed(nu))
            rows.append((f"form_{key[formed]}", nu, {"k": "gibbs", "basis": "fugacity"}, None))
    else:
        for r in _stated_reactions(ctx, u, fail):
            eq = {"k": r.k_type.lower(), "basis": _BASES[r.k_basis]}
            if r.k_type == "Constant":
                eq["value"] = r.k_value
            elif r.k_approach:
                eq["approach"] = r.k_approach
                ctx.note(f"{what} '{u.tag}': K of reaction '{r.name}' is taken at {r.k_approach:g} K above the outlet "
                         "temperature (DWSIM's approach); no DWSIM sample with an approach was available to check this")
            base = abs(r.stoichiometry.get(r.base_reactant, 0.0))
            heat = r.reaction_heat * base if base and r.reaction_heat else None
            rows.append((sanitize(r.name or r.id), dict(r.stoichiometry), eq, heat))
    matrix = np.array([[nu.get(n, 0.0) for _, nu, _, _ in rows] for n in key])
    if np.linalg.matrix_rank(matrix) < len(rows):
        fail("its reactions are not independent of each other, so their extents are not determined")

    # ---- formation data ----------------------------------------------------
    used = list(dict.fromkeys(n for _, nu, _, _ in rows for n in nu))
    # DWSIM saves 0 for a missing value; only elements have true zeros
    no_hf, no_gf = ({n for n in used if getattr(compounds[n], a) == 0.0 and not _is_element(compounds[n].formula)}
                    for a in ("ig_hf", "ig_gf"))
    unknown = [n for n in used if n in no_hf | no_gf]
    if unknown and any(eq["k"] == "gibbs" for _, _, eq, _ in rows):
        fail(f"the file has no enthalpy or no Gibbs energy of formation for {', '.join(unknown)}")
    formation = {n: (compounds[n].ig_hf, compounds[n].ig_gf) for n in used}
    cp = {n: corr.cp_ig_spec(compounds[n].db, compounds[n].cp_ig.eq, compounds[n].cp_ig.coeffs, mw=compounds[n].mw)
          for n in used}

    # ---- the saved DWSIM result: start values and checks ---------------------
    change = np.array([made[n] - fed[n] for n in key])
    extents = np.linalg.lstsq(matrix, change, rcond=None)[0]
    rest = float(np.max(np.abs(matrix @ extents - change)))
    if rest > 1e-3 * total:
        ctx.note(f"{what} '{u.tag}': the saved outlet cannot be reached from the saved inlet by these reactions "
                 f"(largest gap {rest / total:.2%} of the outlet flow), so deviations there measure the reference")
    y = {n: v / total for n, v in made.items()}
    entries: Dict[str, dict] = {}
    q_reaction = 0.0
    for (name, nu, eq, heat), x in zip(rows, extents):
        rkey = name
        while rkey in entries:
            rkey += "_2"
        dh = sum(v * compounds[n].ig_hf for n, v in nu.items())
        if heat is not None:
            if not no_hf and abs(heat - dh) > max(100.0, 0.01 * abs(dh)):
                ctx.note(f"{what} '{u.tag}': the heat of reaction '{name}' in the file ({heat:.6g} J/mol) differs from "
                         f"the one of its compounds' formation data ({dh:.6g} J/mol); the duty uses the former, as DWSIM")
            dh = heat
        q_reaction += dh * float(x)
        entries[rkey] = {"phase": "Vap", "stoichiometry": {key[n]: float(v) for n, v in nu.items()},
                         "dh_rxn_ref": dh, "equilibrium": eq}
        lnk = math.log(eq["value"]) if eq["k"] == "constant" else \
            float(ln_k_gibbs(nu, formation, cp, out.temperature + eq.get("approach", 0.0)))
        lo, hi = ln_quotient(nu, y, out.pressure, eq["basis"])
        if not lo - LN_K_TOL <= lnk <= hi + LN_K_TOL:
            lnq = f"{lo:.3f}" if lo == hi else f"above {lo:.3f}" if hi == math.inf else f"below {hi:.3f}"
            ctx.note(f"{what} '{u.tag}': DWSIM's saved outlet is not at the equilibrium of reaction '{name}' "
                     f"(ln of the ideal-gas reaction quotient {lnq}, ln K {lnk:.3f} at {out.temperature:.2f} K); the "
                     "converted model satisfies the equilibrium")

    # ---- unit ---------------------------------------------------------------
    props = ctx.unit_props(u)
    pkg = u.key + "_rxn_pkg"
    ctx.reactions[pkg] = {"property_package": props, "reactions": entries}
    if any(eq["k"] == "gibbs" for _, _, eq, _ in rows):
        # J/mol of the ideal gas at 298.15 K: (enthalpy, Gibbs energy)
        ctx.reactions[pkg]["formation"] = {key[n]: v for n, v in formation.items()}
    ctx.imports.update({"StoichiometricReactor", "GenericReactionParameterBlock", "fix_equilibrium"})
    p = UnitPlan(u.key, u.tag, u.kind, idaes="StoichiometricReactor (chemical equilibrium)")
    p.build.append(f"m.fs.{pkg} = GenericReactionParameterBlock(\n"
                   f"        property_package={props}, **build_reaction_config(REACTIONS[{pkg!r}]))")
    if len(ins) > 1:
        mk = u.key + "_mix"
        build, specs, names = _mixer_build(ctx, mk, len(ins), "Minimum", props)
        p.build += build
        p.specs += specs
        p.in_ports = {i: f"{mk}.{n}" for i, n in zip(inl_idxs, names)}
        p.internal_arcs.append((u.key + "_feed", f"{mk}.outlet", f"{u.key}.inlet"))
        p.init.append(mk)
    else:
        p.in_ports = {inl_idxs[0]: f"{u.key}.inlet"}
    p.build.append(f"m.fs.{u.key} = StoichiometricReactor(property_package={props},\n"
                   f"        reaction_package=m.fs.{pkg}, has_heat_of_reaction=True,\n"
                   f"        has_heat_transfer=True, has_pressure_change=True)")
    p.init.append(u.key)
    p.out_ports = {out_idx: f"{u.key}.outlet"}

    dp = ctx.f(u, "DeltaP", 0.0)
    p_out = min(s.pressure for s in ins) - dp
    if abs(p_out - out.pressure) > 1e-3 * out.pressure:
        p.specs.append(f"u.outlet.pressure.fix({_num(out.pressure)})  # Pa, DWSIM result")
        ctx.note(f"{what} '{u.tag}': the saved outlet pressure ({out.pressure:.6g} Pa) is not the inlet pressure minus "
                 f"the pressure drop ({p_out:.6g} Pa); it is fixed at the DWSIM result")
    else:
        p.specs.append(f"u.deltaP.fix({_num(-dp)})  # Pa")
    guess = {r: float(f"{float(x):.6g}") for r, x in zip(entries, extents)}
    p.specs.append(f"fix_equilibrium(u, REACTIONS[{pkg!r}], extents={guess!r})")
    if mode == "Adiabatic":
        p.specs.append("u.heat_duty.fix(0.0)  # adiabatic")
    elif mode == "Isothermic":
        p.specs.append("rt.fix_temperature_change(u, 0.0)  # isothermal")
    else:
        p.specs.append(f"u.outlet.temperature.fix({_num(ctx.f(u, 'OutletTemperature', out.temperature))})  # K")
    dq = ctx.f(u, "DeltaQ") * 1000.0
    if math.isfinite(dq) and mode != "Adiabatic":
        p.duty = {"unit": u.key, "var": "heat_duty", "dwsim": dq}
        # DWSIM's own balance: change of the stream enthalpies plus heat of reaction
        change_h = out.flow_mass * out.enth_mass - sum(s.flow_mass * s.enth_mass for s in ins if ctx.label(s))
        own = change_h + q_reaction
        if math.isfinite(own) and abs(own - dq) > max(1.0, 0.01 * abs(own)):
            msg = (f"{what} '{u.tag}': DWSIM saved a duty of {dq / 1000:.6g} kW, but its own streams and extents need "
                   f"{own / 1000:.6g} kW (stream enthalpies plus heat of reaction)")
            if abs(change_h - dq) <= 0.01 * abs(own):
                # versions that saved zero extents left the heat of reaction out
                p.duty["dwsim"] = own
                msg += "; the saved value leaves out the heat of reaction, so the duty is compared with the latter"
            ctx.note(msg)
    return p


def _is_element(formula: str) -> bool:
    try:
        return len(element_counts(formula)) == 1
    except ValueError:
        return False

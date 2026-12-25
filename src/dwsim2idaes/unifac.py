"""UNIFAC and modified UNIFAC (Dortmund) group-contribution activity coefficients.

DWSIM stores the group counts of every compound in the flowsheet file but not
the group parameters. Those come from the published tables in ``data/`` (taken
from the MIT-licensed ``thermo`` package). :func:`unifac_spec` resolves both
into a small JSON-friendly dict that a generated model script carries itself;
:func:`unifac_ln_gamma` and :func:`unifac_excess_gh` evaluate it for floats or
Pyomo expressions.

Fredenslund, Jones, Prausnitz, AIChE J. 21 (1975) 1086;
Weidlich, Gmehling, Ind. Eng. Chem. Res. 26 (1987) 1372.
"""
from __future__ import annotations

from functools import lru_cache
from importlib import resources
from typing import Dict, FrozenSet, List, NamedTuple, Optional, Tuple

from pyomo.environ import exp, log

from .correlations import R_GAS
from .ir import Flowsheet

# exponent of r in the combinatorial part
GROUP_MODELS = {"UNIFAC": 1.0, "MODFAC": 0.75}


class UnifacError(Exception):
    pass


class Subgroup(NamedTuple):
    name: str
    main: int
    main_name: str
    R: float
    Q: float


# ---------------------------------------------------------------------------
# parameter tables
# ---------------------------------------------------------------------------
def _rows(filename: str) -> List[List[str]]:
    text = (resources.files(__package__) / "data" / filename).read_text(encoding="ascii")
    lines = [line for line in text.splitlines() if line and not line.startswith("#")]
    return [line.split("\t") for line in lines[1:]]        # lines[0] holds the column names


@lru_cache(maxsize=None)
def subgroup_table(model: str) -> Dict[int, Subgroup]:
    """Published subgroup id -> :class:`Subgroup`."""
    return {int(k): Subgroup(name, int(main), main_name, float(R), float(Q))
            for k, name, main, main_name, R, Q in _rows(f"{model.lower()}_subgroups.tsv")}


@lru_cache(maxsize=None)
def interaction_table(model: str) -> Dict[Tuple[int, int], Tuple[float, float, float]]:
    """Main-group pair ``(m, n)`` -> ``(a, b, c)`` with
    ``psi_mn = exp(-(a + b*T + c*T^2) / T)``, T in K."""
    out = {}
    for m, n, *abc in _rows(f"{model.lower()}_interactions.tsv"):
        a, b, c = (float(v) for v in (abc + ["0", "0"])[:3])
        out[int(m), int(n)] = (a, b, c)
    return out


# DWSIM's own UNIFAC table holds other values than the published one for some
# main-group pairs. For these two, flash results that DWSIM stored prove which
# value it uses: a fit to the activity coefficients in the two-phase streams of
# Production_of_Ethanolamines.dwxmz gives 83.02 and -330.48, the entries of
# DWSIM's table, and lowers the largest deviation in ln(gamma) from 0.13 to 7e-5.
_FITTED_TO_DWSIM = {"UNIFAC": {(5, 14): 83.02, (14, 7): -330.48}, "MODFAC": {}}


def _pairs(lower_ids: Dict[int, Tuple[int, ...]]) -> FrozenSet[Tuple[int, int]]:
    return frozenset((m, n) for n, ms in lower_ids.items() for m in ms)


# All other pairs that differ, listed under the higher main-group id. No stored
# result shows DWSIM's value at work, so they keep the published value and the
# conversion says so. Both tables were compared completely (DWSIM of July 2026;
# its interaction tables have not changed since 2016). Most UNIFAC entries come from
# the groups 38 (ACF) and 42-47 (silanes, NMP, CFCs, amides, glycol ethers):
# there DWSIM's table lists each pair twice with contradicting numbers, and the
# second entry, which is the one it uses, is shifted by one row.
_DIFFERS_IN_DWSIM = {
    "UNIFAC": _pairs({
        17: (7, 8), 25: (24,), 37: (30,), 38: (1, 2, 3, 4, 5, 6, 13, 15, 16, 18, 24), 41: (12, 25),
        42: (1, 3, 4, 5, 7, 9, 13, 14, 15, 20), 43: (1, 3, 4, 5, 14, 15, 20, 24, 42),
        44: (1, 2, 3, 4, 5, 7, 8, 23, 25, 29, 31, 37, 38), 45: (1, 3, 5, 6, 26, 40), 46: (1, 2, 5, 7, 20),
        47: (1, 2, 3, 4, 5, 7, 9, 11, 19, 22, 24, 25, 31, 41),
    }),
    "MODFAC": _pairs({
        42: (16, 23), 43: (14,), 56: (2, 11, 13, 14, 15, 16, 19, 21, 22, 23, 33, 45, 53, 55), 61: (1,),
    }),
}

# DWSIM's surface area Q of a subgroup where it is not the published one (CH2Cl2, published 1.988)
_AREA_IN_DWSIM = {"UNIFAC": {47: 1.998}, "MODFAC": {}}


def published_subgroup(model: str, stored: int) -> Optional[int]:
    """Published subgroup id for the id that DWSIM stores, or None if the open
    table has no such group.

    ``MODFACGroups`` uses the published ids. ``UNIFACGroups`` does not: DWSIM
    lists C=C (published 70) as number 9, which moves the published groups 9-69
    up by one, and it numbers its own groups from 109 on, where 109 and 110 are
    the sulfolane groups 118 and 119 and 111-119 (oxides, anhydride, aromatic
    nitrile and bromide) are not in the published table. Without this step
    water, stored as 17, would be read as ACOH.
    """
    if model == "UNIFAC":
        if stored == 9:
            stored = 70
        elif 10 <= stored <= 70:
            stored -= 1
        elif stored in (109, 110):
            stored += 9
        elif stored > 108:
            return None
    return stored if stored in subgroup_table(model) else None


# ---------------------------------------------------------------------------
# Flowsheet data -> spec
# ---------------------------------------------------------------------------
def unifac_spec(model: str, groups: Dict[str, Optional[Dict[int, int]]],
                names: Dict[str, str]) -> Tuple[dict, List[str]]:
    """Resolve stored group counts into the numbers the model needs.

    ``groups`` maps a compound key to its stored ``{DWSIM subgroup id: count}``;
    an empty dict means that DWSIM knows no groups for the compound, None that
    the file has no such list. Returns ``(spec, notes)``, where ``spec`` has

    ``r``       volume parameter of every compound that has groups,
    ``q``       its surface area, split by main group,
    ``abc``     ``"m|n"`` -> interaction parameters of main groups m and n,
    ``groups``  the group counts by name, for reading only,
    ``r_power`` exponent of r in the combinatorial part.
    """
    table, pairs = subgroup_table(model), interaction_table(model)
    fitted, differs = _FITTED_TO_DWSIM[model], _DIFFERS_IN_DWSIM[model]
    r: Dict[str, float] = {}
    q: Dict[str, Dict[str, float]] = {}
    shown: Dict[str, Dict[str, int]] = {}
    mains: Dict[int, str] = {}
    for key, stored in groups.items():
        if stored is None:
            raise UnifacError(f"compound '{names[key]}' has no {model} group list in the file")
        if not stored:
            continue
        counts: Dict[int, int] = {}
        for sid, n in stored.items():
            if sid < 0:                                 # reader._groups marks unreadable entries like this
                raise UnifacError(f"compound '{names[key]}' has an unreadable entry in its {model} group list")
            pid = published_subgroup(model, sid)
            if pid is None:
                raise UnifacError(
                    f"compound '{names[key]}' contains DWSIM's {model} subgroup {sid}, which is not in the "
                    "published parameter table")
            if n <= 0:
                raise UnifacError(f"compound '{names[key]}' has an invalid count ({n}) for {model} subgroup {sid}")
            counts[pid] = counts.get(pid, 0) + n
        r[key] = sum(n * table[g].R for g, n in counts.items())
        area: Dict[int, float] = {}
        for g, n in counts.items():
            area[table[g].main] = area.get(table[g].main, 0.0) + n * table[g].Q
            mains[table[g].main] = table[g].main_name
        # a main group without surface area (only C or cy-C) takes no part in the residual term
        q[key] = {str(m): a for m, a in sorted(area.items()) if a > 0}
        if not q[key]:
            raise UnifacError(f"the {model} groups of compound '{names[key]}' have no surface area")
        shown[key] = {table[g].name: n for g, n in sorted(counts.items())}

    notes: List[str] = []
    abc: Dict[str, List[float]] = {}
    missing, other, fits = [], [], []
    ids = sorted({int(m) for by_main in q.values() for m in by_main})
    for m in ids:
        for n in ids:
            if m == n:
                continue
            label = f"{mains[m]}/{mains[n]}"
            if (m, n) in fitted:
                fits.append(f"{label} {fitted[m, n]:g} K instead of {pairs[m, n][0]:g} K")
                abc[f"{m}|{n}"] = [fitted[m, n], 0.0, 0.0]
            elif (m, n) in pairs:
                abc[f"{m}|{n}"] = list(pairs[m, n])
            elif m < n and (m, n) not in differs:
                missing.append(label)
            if m < n and (m, n) in differs:
                other.append(label if (m, n) in pairs else f"{label} (none published, psi = 1)")
    if missing:
        notes.append(
            f"{model}: the published table has no interaction parameters for the main groups {', '.join(missing)}; "
            "they are taken as non-interacting (psi = 1), as DWSIM does when it ignores missing parameters")
    if fits:
        notes.append(
            f"{model}: DWSIM uses interaction parameters that differ from the published table; values fitted to "
            f"stored DWSIM flash results are used for {', '.join(fits)}")
    if other:
        notes.append(
            f"{model}: DWSIM's interaction parameters for {', '.join(other)} differ from the published table; the "
            "published ones are used, so activity coefficients can deviate from DWSIM where these groups meet")
    for g, area_dwsim in _AREA_IN_DWSIM[model].items():
        if any(table[g].name in by_name for by_name in shown.values()):
            notes.append(
                f"{model}: DWSIM has the surface area {area_dwsim:g} for the subgroup {table[g].name}; the published "
                f"value {table[g].Q:g} is used, which can change activity coefficients by about 1 %")
    spec = {"r_power": GROUP_MODELS[model], "groups": shown, "r": r, "q": q, "abc": abc}
    return spec, notes


def group_contribution_spec(fs: Flowsheet, model: str, names) -> Tuple[dict, List[str]]:
    """:func:`unifac_spec` for the compounds ``names`` of a flowsheet, plus ``wilson_k``:
    the compounds without groups that get Wilson's K-value.

    DWSIM's activity coefficient of a compound without groups is not a number,
    and its flash then falls back on Wilson's correlation. The stored results
    show it: K / K_Wilson is 1.000000 for ammonia, nitric and sulfuric acid in
    10 two-phase streams of the samples. Above the critical temperature DWSIM
    asks for no activity coefficient, so nothing is replaced there.
    """
    key = {n: fs.compounds[n].key for n in names}
    stored = {key[n]: getattr(fs.compounds[n], f"{model.lower()}_groups") for n in names}
    spec, notes = unifac_spec(model, stored, {k: n for n, k in key.items()})
    cold, hot, crossing = [], [], []
    for n in names:
        if key[n] in spec["r"]:
            continue
        seen = [s for s in fs.streams.values() if s.z.get(n, 0.0) > 1e-12 and s.temperature > 0]
        # the K-value matters where both phases exist, so those streams decide if there are any
        seen = [s for s in seen if 1e-4 < s.vapor_fraction < 1.0 - 1e-4] or seen
        supercritical = [s.temperature >= 0.98 * fs.compounds[n].tc for s in seen]
        (hot if any(supercritical) else cold).append(n)
        if any(supercritical) and not all(supercritical):
            crossing.append(n)
    spec["wilson_k"] = [key[n] for n in cold]
    if cold:
        notes.append(
            f"{model}: DWSIM has no groups for {', '.join(cold)}. As in DWSIM, their K-values come from Wilson's "
            "correlation (Tc, Pc, acentric factor) and they are left out of the group sums")
    if hot:
        notes.append(
            f"{model}: DWSIM has no groups for {', '.join(hot)}. As they occur above their critical temperature, "
            "they get no activity coefficient, and as in DWSIM they are left out of the group sums")
    if crossing:
        notes.append(
            f"{model}: {', '.join(crossing)} also occurs below the critical temperature. DWSIM takes Wilson's K-value "
            "there; the model uses the vapour pressure without activity coefficient, a few percent apart")
    return spec, notes


# ---------------------------------------------------------------------------
# activity coefficients
# ---------------------------------------------------------------------------
def _psi(u: dict, mains, T):
    """Return ``(psi, dpsi_dT)`` keyed by main-group pair. Pairs without
    parameters are left at psi = 1; :func:`unifac_spec` has reported them."""
    psi, dpsi = {}, {}
    for m in mains:
        for n in mains:
            a, b, c = u["abc"].get(f"{m}|{n}", (0.0, 0.0, 0.0))
            if m == n or a == b == c == 0.0:
                psi[m, n], dpsi[m, n] = 1.0, 0.0
                continue
            v = exp(-a / T - b - c * T) if c else exp(-a / T - b)
            psi[m, n] = v
            dpsi[m, n] = v * (a / T**2 - c)
    return psi, dpsi


def _residual(theta: dict, psi: dict) -> dict:
    """``ln S_m + sum_n theta_n psi_mn / S_n`` per main group, ``S_n = sum_m theta_m psi_mn``.

    Its difference between a pure compound and the mixture is ln(Gamma_k)/Q_k,
    the same for all subgroups k of main group m.
    """
    S = {n: sum(theta[m] * psi[m, n] for m in theta) for n in theta}
    return {m: log(S[m]) + sum(theta[n] * psi[m, n] / S[n] for n in theta) for m in theta}


def _residual_dT(theta: dict, psi: dict, dpsi: dict) -> dict:
    """Temperature derivative of :func:`_residual`."""
    S = {n: sum(theta[m] * psi[m, n] for m in theta) for n in theta}
    dS = {n: sum(theta[m] * dpsi[m, n] for m in theta) for n in theta}
    return {m: dS[m] / S[m] + sum(theta[n] * (dpsi[m, n] - psi[m, n] * dS[n] / S[n]) / S[n] for n in theta)
            for m in theta}


def _surface(u: dict, x: dict):
    """Compounds with groups, their area, area of each main group in the
    mixture, and the total area.

    DWSIM does not renormalise the mole fractions when some compounds have no
    groups: they add nothing to the sums over r and q.
    """
    q = u["q"]
    solved = [i for i in x if i in q]
    qi = {i: sum(q[i].values()) for i in solved}
    mains = sorted({m for i in solved for m in q[i]}, key=int)
    area = {m: sum(x[i] * q[i][m] for i in solved if m in q[i]) for m in mains}
    return solved, qi, area, sum(x[i] * qi[i] for i in solved)


def _ln_gamma_comb(u: dict, x: dict, solved, qi, q_mix) -> dict:
    r, power = u["r"], u["r_power"]
    r_mix = sum(x[i] * r[i] for i in solved)
    rp_mix = r_mix if power == 1.0 else sum(x[i] * r[i] ** power for i in solved)
    out = {}
    for i in solved:
        phi_over_theta = (r[i] / qi[i]) * q_mix / r_mix
        v = r[i] ** power / rp_mix
        out[i] = 1.0 - v + log(v) - 5.0 * qi[i] * (1.0 - phi_over_theta + log(phi_over_theta))
    return out


def _residual_ln_gamma(u: dict, solved, qi, area, q_mix, per_group) -> dict:
    """``sum_m q_im * (f_m(pure i) - f_m(mixture))`` with ``f = per_group(theta)``."""
    mix = per_group({m: a / q_mix for m, a in area.items()})
    out = {}
    for i in solved:
        q = u["q"][i]
        pure = per_group({m: a / qi[i] for m, a in q.items()})
        out[i] = sum(a * (pure[m] - mix[m]) for m, a in q.items())
    return out


def unifac_ln_gamma(comps, u: dict, x: dict, T) -> dict:
    """``ln(gamma_i)`` for every component; 0 for a compound without groups.

    The subgroups of one main group share all interactions, so the sums of the
    residual term run over main groups instead of subgroups; the result is the
    same and the expressions are much shorter.
    """
    out = {i: 0.0 for i in comps}
    solved, qi, area, q_mix = _surface(u, {i: x[i] for i in comps})
    if not solved:
        return out
    out.update(_ln_gamma_comb(u, x, solved, qi, q_mix))
    if len(area) > 1:                                   # one main group has no residual term
        psi, _ = _psi(u, area, T)
        res = _residual_ln_gamma(u, solved, qi, area, q_mix, lambda theta: _residual(theta, psi))
        out.update({i: out[i] + res[i] for i in solved})
    return out


def unifac_dln_gamma_dT(comps, u: dict, x: dict, T) -> dict:
    """``d ln(gamma_i)/dT`` in 1/K; the combinatorial part does not depend on T."""
    out = {i: 0.0 for i in comps}
    solved, qi, area, q_mix = _surface(u, {i: x[i] for i in comps})
    if len(area) > 1:
        psi, dpsi = _psi(u, area, T)
        out.update(_residual_ln_gamma(u, solved, qi, area, q_mix, lambda theta: _residual_dT(theta, psi, dpsi)))
    return out


def unifac_excess_gh(comps, u: dict, x: dict, T):
    """Exact analytical ``(g^E, h^E)`` in J/mol (Gibbs-Helmholtz)."""
    solved, qi, area, q_mix = _surface(u, {i: x[i] for i in comps})
    if not solved:
        return 0.0, 0.0
    comb = _ln_gamma_comb(u, x, solved, qi, q_mix)
    gE_RT = sum(x[i] * comb[i] for i in solved)
    hE_RT2 = 0.0
    if len(area) > 1:
        psi, dpsi = _psi(u, area, T)

        def terms(theta):
            S = {n: sum(theta[m] * psi[m, n] for m in theta) for n in theta}
            return S, {n: sum(theta[m] * dpsi[m, n] for m in theta) for n in theta}

        S, dS = terms({m: a / q_mix for m, a in area.items()})
        for m, a in area.items():
            gE_RT = gE_RT - a * log(S[m])
            hE_RT2 = hE_RT2 + a * dS[m] / S[m]
        for i in solved:
            q = u["q"][i]
            if len(q) > 1:
                S0, dS0 = terms({m: a / qi[i] for m, a in q.items()})
                gE_RT = gE_RT + x[i] * sum(a * log(S0[m]) for m, a in q.items())
                hE_RT2 = hE_RT2 - x[i] * sum(a * dS0[m] / S0[m] for m, a in q.items())
    return R_GAS * T * gE_RT, R_GAS * T**2 * hE_RT2


def ln_wilson_fugacity(tc: float, pc: float, omega: float, T):
    """``ln(K*P)`` in Pa of Wilson's K-value correlation."""
    return log(pc) + 5.373 * (1.0 + omega) * (1.0 - tc / T)

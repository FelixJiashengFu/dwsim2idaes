"""Acceptance criteria for comparing solved cases to their DWSIM references."""

from __future__ import annotations

import math

# (field in runtime.compare/unit_duties, display unit)
METRICS = {
    "temperature": ("dT", "K"),
    "pressure": ("dP_rel", "fraction"),
    "flow": ("dF_rel", "fraction of peak flow"),
    "vapor": ("dvf", "fraction"),
    "composition": ("dx_max", "mole fraction"),
    "duty": ("delta_W", "W"),
}


# same tolerance as equilibrium.check_equilibrium, which needs IDAES to import
VF_TOL = 0.01


def _split_error(row):
    if row.get("not_saturated"):
        return 1.0                              # the split fits a temperature that was not asked for
    if row.get("compound"):
        return abs(row["compound_in_vapor"] - row["flash_compound_in_vapor"])
    error = abs(row["vapor_fraction"] - row["flash_vapor_fraction"])
    return error if math.isfinite(error) else 1.0  # two phases where a flash finds one fluid


def check_limits(limits):
    for name, value in limits.items():
        if name not in METRICS:
            raise ValueError(f"unknown metric {name!r}, choose from {', '.join(METRICS)}")
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} limit must be finite and nonnegative")


def assess(validation, limits):
    """Return each metric's worst measured error and every failing stream/unit.

    Missing observations fail an explicit limit. Without limits, retain the
    original solver-only exit criterion. Never score an unconverged iterate.

    A state that an independent flash contradicts fails the case with or without
    limits: it does not solve the property model, whatever the solver reports.
    """
    check_limits(limits)
    passed = validation.optimal
    checks = {}
    if passed:
        calculated = [r for r in validation.streams if not r["is_feed"]]
        for metric, limit in limits.items():
            field, unit = METRICS[metric]
            if metric == "duty":
                values = [(r["unit"], r["idaes_W"] - r["dwsim_W"]) for r in validation.duties]
            else:
                # A large spurious flow on a nominally empty outlet still matters.
                values = [
                    (r["stream"], r[field])
                    # the phase split of a feed is computed, unlike its T, P, F and x
                    for r in (validation.streams if metric == "vapor" else calculated)
                    if metric == "flow" or not r["negligible_flow"]
                ]
            errors = [(name, abs(v)) for name, v in values if math.isfinite(v)]
            worst, maximum = max(errors, key=lambda x: x[1], default=(None, None))
            missing = [name for name, v in values if not math.isfinite(v)]
            failed = [name for name, v in errors if v > limit]
            ok = bool(errors) and not missing and not failed
            checks[metric] = dict(
                limit=limit,
                unit=unit,
                maximum=maximum,
                worst=worst,
                missing=missing,
                failed=failed,
                count=len(errors),
                passed=ok,
            )
            passed = passed and ok
        false = validation.equilibrium.get("false_equilibrium", [])
        if false:
            errors = [(r["block"], _split_error(r)) for r in false]
            worst, maximum = max(errors, key=lambda x: x[1])
            checks["equilibrium"] = dict(
                limit=VF_TOL,
                unit="vapour fraction from a flash",
                maximum=maximum,
                worst=worst,
                missing=[],
                failed=[name for name, _ in errors],
                count=validation.equilibrium["checked"],
                passed=False,
            )
            passed = False
    return {"passed": passed, "limits": dict(limits), "checks": checks}


def describe_checks(assessment):
    for key, check in assessment["checks"].items():
        value = check["maximum"]
        worst = f"{value:.5g} at {check['worst']}" if value is not None else "no data"
        missing = ", ".join(check["missing"])
        yield (
            f"{'PASS' if check['passed'] else 'FAIL'} {key} · {worst} "
            f"(limit {check['limit']:g} {check['unit']})" + (f" · missing {missing}" if missing else "")
        )

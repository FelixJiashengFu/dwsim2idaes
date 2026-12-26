"""Use the bundled OpenFOAM study to maximize throughput. Requires IDAES and IPOPT.

Run with: python examples/optimize_water_pipe.py
The pressure limit is a design example. Recheck a proposed operating point with CFD.
"""

from pathlib import Path

import pyomo.environ as pyo

from dwsim2idaes import convert_file, optimize_flowsheet, validate
from dwsim2idaes.openfoam import read_results

EXAMPLES = Path(__file__).resolve().parent


def optimize(budget_pa):
    conversion = convert_file(
        EXAMPLES / "water_pipe.dwxml", openfoam_cases=[EXAMPLES / "water_pipe_openfoam.zip"]
    )
    baseline = validate(conversion, keep_model=True)
    if not baseline.optimal or baseline.false_equilibrium:
        raise RuntimeError(baseline.report())
    model = baseline.model
    pipe = model.fs.u_P_101
    flow = pipe.inlet.flow_mol[0]
    f0 = flow.value
    lo, hi = pipe.cfd_ratio.bounds
    result = optimize_flowsheet(
        model,
        objective=flow,
        decision_vars={"feed": (flow, lo * f0, hi * f0)},
        constraints={"pressure_budget": pipe.cfd_pressure_loss <= budget_pa * pyo.units.Pa},
        sense="maximize",
    )
    if not result.optimal:
        raise RuntimeError(result.status)
    return pipe.cfd_ratio.value, flow.value, pipe.cfd_pressure_loss()


def main():
    # These separate OpenFOAM runs were not used to fit the pressure curve.
    checks = read_results(EXAMPLES / "water_pipe_recheck.zip")
    if not checks.passed:
        raise RuntimeError("OpenFOAM check failed")
    limit = 1700.0
    print("Flow (mol/s)   Fitted (Pa)   OpenFOAM (Pa)   Within 1700 Pa")
    for budget in (limit, 0.99 * limit):
        factor, flow, prediction = optimize(budget)
        row = min(checks.rows, key=lambda r: abs(r["factor"] - factor))
        if abs(row["factor"] - factor) > 1e-6:
            raise RuntimeError(f"Missing direct check. Run OpenFOAM with --factors 1 {factor:.12g}")
        direct = row["drop_pa"]
        print(f"{flow:12.6f}   {prediction:11.3f}   {direct:13.3f}   {direct <= limit}")


if __name__ == "__main__":
    main()

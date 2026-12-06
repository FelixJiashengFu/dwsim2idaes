"""Equation-oriented optimization & sensitivity study on a converted DWSIM flowsheet.

Demonstrates the workflow enabled by ``dwsim2idaes``:
  1. Convert ``examples/cooler_flash.dwxmz`` directly into a live IDAES/Pyomo model.
  2. Solve the base case and verify agreement with DWSIM.
  3. Run a warm-started parametric continuation sweep over cooler outlet temperature.
  4. Compute the local sensitivity Jacobian & dimensionless elasticity matrix.
  5. Optimize cooler temperature & flash pressure simultaneously with IPOPT to
     minimize total refrigeration duty subject to a vapour methane purity constraint.
"""
from __future__ import annotations

from pathlib import Path

import pyomo.environ as pyo

from dwsim2idaes import (
    convert_file,
    optimize_flowsheet,
    parametric_sweep,
    sensitivity_analysis,
    validate,
)

HERE = Path(__file__).resolve().parent


def main() -> None:
    conv = convert_file(str(HERE / "cooler_flash.dwxmz"))
    val = validate(conv, keep_model=True)
    assert val.optimal, f"base case did not solve: {val.status}"
    m = val.model

    print("=== 1. Base Case (DWSIM -> IDAES) ===")
    print(f"T_cool = {pyo.value(m.fs.u_COOLER.outlet.temperature[0]):.2f} K, "
          f"Q_cool = {pyo.value(m.fs.u_COOLER.heat_duty[0]) / 1e3:.2f} kW, "
          f"y_CH4 = {pyo.value(m.fs.u_FLASH.vap_outlet.mole_frac_comp[0, 'Methane']):.4f}\n")

    print("=== 2. Warm-Started Parametric Sweep (210 K -> 255 K) ===")
    sweep = parametric_sweep(
        m,
        "u_COOLER.outlet.temperature",
        [210.0, 220.0, 230.0, 240.0, 250.0, 255.0],
        outputs={
            "Q_cool_kW": lambda mod: -mod.fs.u_COOLER.heat_duty[0] / 1e3,
            "y_CH4": "u_FLASH.vap_outlet.mole_frac_comp[0, 'Methane']",
            "x_C3H8": "u_FLASH.liq_outlet.mole_frac_comp[0, 'Propane']",
            "C3_rec_%": lambda mod: 100.0
            * mod.fs.u_FLASH.liq_outlet.flow_mol[0]
            * mod.fs.u_FLASH.liq_outlet.mole_frac_comp[0, "Propane"]
            / (10.0 * 0.4),
        },
        input_name="T_cool [K]",
    )
    print(sweep.format(), "\n")

    print("=== 3. Local Sensitivity Jacobian & Elasticity at Base Case ===")
    sens = sensitivity_analysis(
        m,
        inputs={"T_cool [K]": "u_COOLER.outlet.temperature"},
        outputs={
            "Q_cool [kW]": lambda mod: -mod.fs.u_COOLER.heat_duty[0] / 1e3,
            "y_CH4 [-]": "u_FLASH.vap_outlet.mole_frac_comp[0, 'Methane']",
            "F_liq [mol/s]": "u_FLASH.liq_outlet.flow_mol",
        },
    )
    print(sens.format(), "\n")

    print("=== 4. Simultaneous IPOPT Optimization (min |Q_cool| s.t. y_CH4 >= 0.95) ===")
    opt = optimize_flowsheet(
        m,
        objective=lambda mod: -mod.fs.u_COOLER.heat_duty[0] / 1e3,
        decision_vars={"T_cool [K]": ("u_COOLER.outlet.temperature", 195.0, 260.0)},
        constraints={
            "methane_purity": lambda mod: mod.fs.u_FLASH.vap_outlet.mole_frac_comp[0, "Methane"] >= 0.95,
        },
        sense="minimize",
    )
    print(opt.format())
    print(f"  achieved y_CH4 = {pyo.value(m.fs.u_FLASH.vap_outlet.mole_frac_comp[0, 'Methane']):.6f}")


if __name__ == "__main__":
    main()

# dwsim2idaes

Convert a DWSIM `.dwxmz` or `.dwxml` flowsheet into an editable, equation-oriented IDAES/Pyomo model. Inspect the flowsheet, generate Python, compare solved streams with the saved DWSIM results, or scan operating conditions. DWSIM itself is optional.

[English guide](https://github.com/FelixJiashengFu/dwsim2idaes#readme) · [中文说明](https://github.com/FelixJiashengFu/dwsim2idaes/blob/main/README.zh-CN.md) · [Study configuration](https://github.com/FelixJiashengFu/dwsim2idaes/blob/main/docs/STUDIES.md) · [Validation data](https://github.com/FelixJiashengFu/dwsim2idaes/blob/main/docs/validation-v0.3.1.md)

## Install

Requires Python 3.10 or newer. Install IPOPT and IDAES compiled libraries on a supported platform for model solves.

```bash
python -m pip install dwsim2idaes
dwsim2idaes --version
idaes get-extensions
```

## Convert and validate

Start with your own solved DWSIM file or download the [cooler and flash example](https://raw.githubusercontent.com/FelixJiashengFu/dwsim2idaes/v0.3.1/examples/cooler_flash.dwxmz).

```bash
dwsim2idaes inspect cooler_flash.dwxmz
dwsim2idaes convert cooler_flash.dwxmz -o model.py
dwsim2idaes validate cooler_flash.dwxmz --limit temperature=1 --limit flow=0.01 --html report.html
```

The last command checks temperature within 1 K and flow deviations within 1% of the largest reference flow. Without limits, success means solver convergence. Review conversion notes before interpreting a model with cut units.

## Study operating conditions

Use the [sample grid](https://raw.githubusercontent.com/FelixJiashengFu/dwsim2idaes/v0.3.1/examples/cooler_grid.json) to explore feed pressure and cooler outlet temperature.

```bash
dwsim2idaes sweep cooler_flash.dwxmz cooler_grid.json --html map.html --csv points.csv
dwsim2idaes batch ./cases --jobs 2 --timeout 300 --html cases.html --csv cases.csv
```

Select a cell in the offline heatmap to inspect methane purity, liquid flow and heat duty. The Python API also supports sensitivity analysis and simultaneous constrained optimization.

## What changed in 0.3.1

Accuracy fixes found by tracing the largest deviations in the 175-file DWSIM audit: DWSIM's reaction heat is read in its real unit (kJ/kmol per mole of base reactant), two-phase feeds keep DWSIM's vapour fraction, and the VLE smoothing parameters are actually applied. On the same machine, optimal results rose from 63 to 67 and files with a duty deviation above 100 % fell from 8 to 0. See the [changelog](https://github.com/FelixJiashengFu/dwsim2idaes/blob/main/CHANGELOG.md).

## Coverage

The converter maps 15 unit operation types and seven property models including Peng–Robinson, SRK, NRTL, UNIQUAC and Wilson. Unsupported operations can be excluded with `--cut-unsupported`. Their outlets become fixed feeds. Rigorous distillation columns, solids and some phase transitions require additional modeling.

Released under the BSD 3-Clause license.

# dwsim2idaes

Convert a DWSIM `.dwxmz` or `.dwxml` flowsheet into an editable, equation-oriented IDAES/Pyomo model. Inspect the flowsheet, generate Python, compare solved streams with the saved DWSIM results, or scan operating conditions. DWSIM itself is optional.

[English guide](https://github.com/FelixJiashengFu/dwsim2idaes#readme) · [中文说明](https://github.com/FelixJiashengFu/dwsim2idaes/blob/main/README.zh-CN.md) · [Study configuration](https://github.com/FelixJiashengFu/dwsim2idaes/blob/main/docs/STUDIES.md) · [Validation data](https://github.com/FelixJiashengFu/dwsim2idaes/blob/main/docs/validation-v0.4.0.md)

## Install

Requires Python 3.10 or newer. Install IPOPT and IDAES compiled libraries on a supported platform for model solves.

```bash
python -m pip install --upgrade dwsim2idaes
dwsim2idaes --version
idaes get-extensions
```

## Convert and validate

Start with your own solved DWSIM file or download the [cooler and flash example](https://raw.githubusercontent.com/FelixJiashengFu/dwsim2idaes/v0.5.0/examples/cooler_flash.dwxmz).

```bash
dwsim2idaes inspect cooler_flash.dwxmz
dwsim2idaes convert cooler_flash.dwxmz -o model.py
dwsim2idaes validate cooler_flash.dwxmz --limit temperature=1 --limit flow=0.01 --html report.html
dwsim2idaes audit cooler_flash.dwxmz      # compare the file with the property model, no solver needed
```

The validation command checks temperature within 1 K and flow deviations within 1% of the largest reference flow. Without limits, success means solver convergence. Review conversion notes before interpreting a model with cut units.

## New in 0.5.0 · OpenFOAM pipe studies

Use `dwsim2idaes cfd list plant.dwxmz` to find liquid streams and straight pipes. The
[OpenFOAM guide](https://github.com/FelixJiashengFu/dwsim2idaes/blob/main/docs/OPENFOAM.md)
includes solver records, a bilingual offline report and an optimization with a separate CFD check.
Use `--openfoam` to apply a checked pressure curve to a Pipe, or `--feed-pipe` to add an adiabatic line to a liquid feed. Default conversions retain the saved pressure change.

Download the [five-point study](https://raw.githubusercontent.com/FelixJiashengFu/dwsim2idaes/v0.5.0/examples/water_pipe_openfoam.zip) and [water pipe input](https://raw.githubusercontent.com/FelixJiashengFu/dwsim2idaes/v0.5.0/examples/water_pipe.dwxml) into the same folder. Run these commands there without installing OpenFOAM.

```bash
dwsim2idaes cfd report water_pipe_openfoam.zip --html pipe.html
dwsim2idaes convert water_pipe.dwxml --openfoam water_pipe_openfoam.zip -o pipe.py
```

New flow simulations require an external OpenCFD `simpleFoam` installation. The model covers fully developed single-liquid flow in smooth horizontal straight pipes at constant properties.

## Study operating conditions

Use the [sample grid](https://raw.githubusercontent.com/FelixJiashengFu/dwsim2idaes/v0.5.0/examples/cooler_grid.json) to explore feed pressure and cooler outlet temperature.

```bash
dwsim2idaes sweep cooler_flash.dwxmz cooler_grid.json --html map.html --csv points.csv
dwsim2idaes batch ./cases --jobs 2 --timeout 300 --html cases.html --csv cases.csv
```

Select a cell in the offline heatmap to inspect methane purity, liquid flow and heat duty. The Python API also supports sensitivity analysis and simultaneous constrained optimization.

## What changed in 0.4.0

- **More of the plant is converted**: DWSIM and ChemSep distillation columns, shortcut columns, plug-flow, stirred-tank, equilibrium and Gibbs reactors, UNIFAC and modified UNIFAC, boiling pure fluids and steam tables.
- **Results follow the file more closely**: compressor efficiencies of older files, vessel duties, ranked reactions, binary parameters, Poynting factor, Henry's law and Lee-Kesler enthalpies.
- **More checks**: every solved vapour-liquid state is flashed again independently, and `dwsim2idaes audit plant.dwxmz` compares a file with the property model without solving.

Of the 175 DWSIM sample files, 131 give a model (98 with 0.3.1), 80 of them without cutting anything (12), 120 converge (67) and 93 agree within 1 K and 1 % of flow (51). Results of existing models can change; see the [changelog](https://github.com/FelixJiashengFu/dwsim2idaes/blob/main/CHANGELOG.md).

## Coverage

The converter maps 23 DWSIM unit types and ten property packages. Unsupported operations can be excluded with `--cut-unsupported`; their outlets become fixed feeds. Liquid-liquid extractors, three-phase vessels, columns with reactions and solids are not converted. "Optimal" means that the solver converged: compare with the stored results and read the conversion notes.

Released under the BSD 3-Clause license. The bundled UNIFAC tables come from the `thermo` package (MIT).

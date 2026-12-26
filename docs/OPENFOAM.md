# Pipe pressure loss with OpenFOAM

[中文指南](OPENFOAM.zh-CN.md) · [Project overview](../README.md) · [Operating studies](STUDIES.md)

A DWSIM `Pipe` normally converts to a heater with the pressure change saved in the file. That is useful for reproducing the original case. During a throughput study that pressure change stays fixed. This optional workflow solves a range of flows with OpenFOAM, checks the fields and embeds a bounded pressure law in the IDAES model. IPOPT can then vary flow without launching a CFD process at each iteration.

The scope is **fully developed, steady flow of one incompressible Newtonian liquid in a smooth, horizontal circular pipe**. Density, dynamic viscosity and composition are frozen at the inlet. The model excludes fittings, elevation, entrance losses, rough-wall effects, compressible flow, cavitation, phase change and heat transfer in the CFD calculation. Check that the liquid remains single-phase throughout the proposed operating range. A positive outlet pressure alone cannot establish this.

![Five flow conditions with a pressure curve and the selected axial velocity profile](assets/water-pipe.png)

## Try the saved runs first

Use a checkout containing this feature. From its root, install with `python -m pip install -e .`. OpenFOAM is optional for reading archives, creating reports and generating IDAES scripts.

```bash
dwsim2idaes cfd list examples/water_pipe.dwxml
dwsim2idaes cfd report examples/water_pipe_openfoam.zip --html pipe.html --csv pipe.csv
dwsim2idaes convert examples/water_pipe.dwxml --openfoam examples/water_pipe_openfoam.zip -o plant.py
```

Open `pipe.html` locally. Select a flow to see the velocity profile, friction factor, wall shear, bulk-flow error and convergence diagnostics. Switch languages or download JSON including every radial sample. Open `plant.py` to inspect the generated constraints.

Install the [IDAES binary extensions](https://idaes-pse.readthedocs.io/en/latest/reference_guides/commands/get_extensions.html) for the local solve, sweep and optimization.

```bash
idaes get-extensions
dwsim2idaes validate examples/water_pipe.dwxml --openfoam examples/water_pipe_openfoam.zip --json
dwsim2idaes sweep examples/water_pipe.dwxml examples/water_pipe_sweep.json --openfoam examples/water_pipe_openfoam.zip --csv sweep.csv --html map.html
python examples/optimize_water_pipe.py
```

### Recheck a tight constraint

The [water fixture](../examples/water_pipe.dwxml) is synthetic. Its 1,358 Pa saved loss is a rounded Colebrook estimate. The [five runs](../examples/water_pipe_openfoam.zip) use a 25.4 mm bore, 10 m length, 997 kg/m³, 0.00089 Pa·s and nominal flow of 0.25 kg/s. The nominal CFD loss is 1,327.790 Pa. The fit exponent is 1.70614. The largest relative fit error at those five points is 0.523%.

The [optimizer](../examples/optimize_water_pipe.py) maximizes throughput under a 1,700 Pa example limit. It checks each proposed flow against [separate OpenFOAM runs](../examples/water_pipe_recheck.zip). Neither proposed flow was used in the fit.

| Fitted loss target | Molar flow | Recomputed CFD loss | Within 1,700 Pa |
|---:|---:|---:|:---|
| 1,700 Pa | 16.039877 mol/s | 1,702.648 Pa | No |
| 1,683 Pa | 15.945668 mol/s | 1,685.478 Pa | Yes |

The first point exceeds the limit by 2.648 Pa. The 1% reduction illustrates one adjustment for this case. It provides no general safety margin. Check new designs directly.

## Generate and solve new cases

The tested solver is **OpenCFD OpenFOAM v2512**, serial `simpleFoam`. Use a sourced OpenCFD shell with `blockMesh`, `checkMesh` and `simpleFoam` on `PATH`. Foundation releases using `foamRun` have different dictionaries and have not been verified.

```bash
dwsim2idaes cfd export examples/water_pipe.dwxml --pipe P-101 --factors 0.6 0.8 1 1.2 1.4 -o water --run --html water.html --archive water.zip
dwsim2idaes cfd export examples/water_pipe.dwxml --pipe P-101 --factors 1 1.14906271860899 1.15585146994913 -o recheck --run --archive recheck.zip
```

For a split Windows/WSL workflow, omit `--run`, `--html`, `--csv` and `--archive` when exporting. In a sourced Linux shell, change into the new study directory and run `sh Allrun`. From its parent on either platform, run `dwsim2idaes cfd report water --html water.html --csv water.csv --archive water.zip`. The empty `pipe.foam` in each point directory opens the solved fields in ParaView. Use a fresh directory each time. The `--run` option runs only a newly exported case.

| Option | Meaning |
|---|---|
| `--pipe TAG` | Existing pipe. Read the connected inlet, outlet and straight sections. The [native DWSIM code](https://github.com/DanWBR/dwsim/blob/1abf72d1b6b41d3e9a8cc770d3cc4e8fc76e5766/DWSIM.UnitOperations/UnitOperations/Pipe.vb#L508-L516) multiplies `DI` by 0.0254. Length and rise are already metres. Repeated sections must have the same bore and zero rise. |
| `--stream TAG --diameter D --length L` | Design study on a saved liquid stream, both dimensions in metres. No Pipe or full flowsheet conversion required. Use a unique key from `cfd list` for duplicate tags. |
| `--density RHO --viscosity MU` | Optional explicit overrides in kg/m³ and Pa·s. Default to [overall liquid phase 1](https://github.com/DanWBR/dwsim/blob/1abf72d1b6b41d3e9a8cc770d3cc4e8fc76e5766/DWSIM.Thermodynamics/MaterialStream/MaterialStream.vb#L372-L379). Only density may fall back to the whole stream. Dynamic viscosity is required. |
| `--smooth-wall` | Explicitly idealize an unknown or rough pipe wall for a turbulent study. The model has no roughness correction. |
| `--factors` | Distinct positive multiples of saved flow, including 1. Default `0.8 1 1.2` for pipes or `1` for streams. Up to 41 points. |
| `--cells` | Radial cells, default 64. Range 16–256, at least 48 for turbulence. Refine for large Reynolds numbers and check grid dependence. |

A preview shows the **reference** loss only. The report reads actual solver output. Its exit code is 0 for passed numerical checks, 1 for a failed numerical check and 2 for unusable input, missing files or an incomplete run. A single checked point is useful for inspection. Fitting requires additional points on both sides of nominal.

## Put a line on a feed with no existing Pipe

This example uses **illustrative overrides** because the small test fixture omits transport data. Supply properties for your fluid and temperature.

```bash
dwsim2idaes cfd export examples/ethanol_water_nrtl.dwxmz --stream FEED --diameter 0.02 --length 10 --density 920 --viscosity 0.0015 --factors 0.8 1 1.2 -o feed --run
dwsim2idaes validate examples/ethanol_water_nrtl.dwxmz --feed-pipe feed --json
```

`--feed-pipe` inserts an adiabatic pipe before the original consumer of a connected external feed on a copy of the flowsheet. The new outlet has no measured reference. It is used for initialization and excluded from DWSIM comparisons. The original file stays unchanged. Downstream changes in pressure, phase split or duty include the design modification. The `hydraulics` array reports solved losses and hydraulic power.

`--openfoam` replaces only the fixed pressure change of an existing matching `Pipe` and retains its thermal specification. Both options accept a solved directory or archive and can be repeated on `convert`, `validate` and `sweep`. Source mismatches, duplicates and missing downstream units are errors.

```python
from dwsim2idaes import convert_file, read_flowsheet, validate
from dwsim2idaes.openfoam import export_study, read_results, study_from_flowsheet

fs = read_flowsheet("examples/water_pipe.dwxml")
study = study_from_flowsheet(fs, pipe="P-101", factors=(0.8, 1.0, 1.2))
export_study(study, "new-water")  # add run=True inside a configured OpenCFD shell
saved = "examples/water_pipe_openfoam.zip"
print(read_results(saved).to_dict()["curve"])
model = convert_file("examples/water_pipe.dwxml", openfoam_cases=[saved])
print(validate(model).hydraulics)
```

## What is checked

- The solver uses a [single-layer wedge](https://doc.openfoam.com/2306/tools/processing/boundary-conditions/rtm/constraint/wedge/) with [cyclic axial faces](https://doc.openfoam.com/2212/tools/processing/boundary-conditions/rtm/derived/coupled/cyclic/). [meanVelocityForce](https://doc.openfoam.com/2212/tools/processing/numerics/fvoptions/sources/rtm/meanVelocityForce/) drives the section to the bulk speed. The repeated computational length is half a diameter. The pressure field is periodic. Integrate the [kinematic driving gradient](https://api.openfoam.com/2512/meanVelocityForce_8C_source.html) as `loss = density × gradient × physical length`.
- Below Re 2,300 the model is laminar. From 4,000 it uses smooth-wall [k–ω SST](https://doc.openfoam.com/2606/tools/processing/models/turbulence/ras/linear-evm/rtm/kOmegaSST/). Intermediate points are rejected. These are workflow cutoffs. Transition also depends on disturbances and geometry.
- Check saved dictionaries, mesh success, final iteration and agreement of the log and final gradient. Compare the last two written fields and recent gradient samples. Allow ≤0.1% gradient and velocity drift, ≤0.05% area-weighted mean-flow error, ≤0.01% transverse velocity, ≤0.1% axial variation and ≤5% difference between near-wall and momentum-balance shear. Velocity errors use the bulk speed. Reject flow reversal or nonpositive outlet pressure.
- Compare Darcy–Weisbach loss with `f = 64/Re` in laminar flow or smooth Colebrook in turbulent flow. Accept up to 1% and 15% difference respectively. Laminar velocity must follow a parabola within 2% of bulk speed. SST requires first-cell `y+ ≤ 1.5`. These numerical gates detect gross inconsistencies. Neither comparison measures predictive uncertainty.
- Fitting requires passed checks, a single regime, strictly increasing losses and points bracketing nominal flow. With frozen composition, the mass and molar flow ratios coincide. Fit `loss = loss₀ × (F/F₀)ⁿ` in log space through the nominal point, with `n = 1` for laminar flow. Reject exponents outside [1, 2] and any fit error above 2%. The [IDAES heater](https://idaes-pse.readthedocs.io/en/stable/reference_guides/model_libraries/generic/unit_models/heater.html) uses `deltaP = −loss`. A bounded Pyomo flow-ratio variable prevents extrapolation. Use `cfd_pressure_loss`, `cfd_mass_flow` and `cfd_hydraulic_power` in sweeps. Hydraulic power equals volume flow times loss, before pump efficiency.
- The ZIP retains the study, generated dictionaries, last two velocity and gradient fields and relevant log excerpts. It excludes the full mesh, unrelated logs and run scripts. The reader recalculates the checks directly without extracting or executing files. Keep original directories for restarts and independent analysis.

## Additional checks on DWSIM inputs

These use [DWSIM sample revision 1abf72d](https://github.com/DanWBR/dwsim/tree/1abf72d1b6b41d3e9a8cc770d3cc4e8fc76e5766/PlatformFiles/Common). The stream properties come from DWSIM. Each added line is a 10 m design assumption with 64 radial cells. Reference losses use the same fixed properties.

| File and stream | Bore | Re | CFD loss | Reference loss |
|---|---:|---:|---:|---:|
| `Water Electrolyzer.dwxmz` · Water Feed | 25.4 mm | 558 | 8.821 Pa | 8.819 Pa |
| `Extractive Distillation.dwxmz` · Methanol | 50 mm | 1,199 | 0.4738 Pa | 0.4737 Pa |
| `Natural Gas Water Saturator.dwxmz` · Sat Water | 50 mm | 10,312 | 83.33 Pa | 84.27 Pa |
| `Methanol Synthesis by CO2 Hydrogenation.dwxmz` · CW1 | 50 mm | 35,301 | 565.47 Pa | 590.42 Pa |

For Water Feed, 32/64/96 radial cells gave 8.8173/8.8205/8.8211 Pa. For the synthetic turbulent pipe, 48/64/96 cells gave 1,325.58/1,327.79/1,329.73 Pa. At two extra flow factors, 0.7 and 1.3, the five-point fit differed from direct CFD by 0.121% and 0.360%. These checks use the same solver and assumptions. Experimental validation remains open.

With `--feed-pipe` and factors `0.8 1 1.2`, the `DWSIMGlucose.dwxmz` feed `S-03 - Glucose 20%` and the `diethylether.dwxmz` feed `ETHANOL FEED` gave nominal losses of 68.50 and 537.30 Pa at 50 mm bore. Both full IDAES designs solved with zero degrees of freedom. The multiphase `PIPE-001` in `Liquid Phase Viscosity Override Script.dwxmz` is intentionally excluded from this single-liquid workflow.

# Operating studies and acceptance checks

For a flow-dependent pipe loss, see [OpenFOAM pipe studies](OPENFOAM.md) and the
[water pipe sweep](../examples/water_pipe_sweep.json). The CFD curve is optional.

[English overview](../README.md) · [中文概览](../README.zh-CN.md) · [Study JSON](../examples/cooler_grid.json) · [Results CSV](../examples/cooler_grid.csv)

## Reproduce the methane–propane flash study

From a checkout with IPOPT and the IDAES compiled libraries installed, run

```bash
dwsim2idaes sweep examples/cooler_flash.dwxmz examples/cooler_grid.json \
  --html operating-map.html --csv points.csv --json > points.json
```

Open the HTML locally. Choose an output and select a cell to see all three responses at that condition. The final two axes set the rows and columns. Additional axes get slice selectors. The color range follows the visible slice. Check the numeric values when comparing slices.

The [checked-in map](../examples/cooler_grid.html) uses five feed pressures from 1.5 to 2.5 MPa and nine cooler temperatures from 210 to 250 K. The feed is upstream of the 50 kPa pressure drop. A negative heat duty means heat leaves the fluid. The liquid output is a total molar flow, not a component recovery fraction.

### Specify another study

Use `convert -o model.py` to find the unit names and `set_specifications()` to see which variables are fixed. The model also has fixed feed variables. Supply paths relative to `m.fs`. An omitted time index selects the first time point. Use explicit indices for components such as `u_FLASH.vap_outlet.mole_frac_comp[0, 'Methane']`.

* Each axis needs a distinct fixed scalar variable and a nonempty array of unique, finite values inside its bounds. Values use the model's units. JSON paths identify model objects and do not evaluate Python expressions.
* Each output names a scalar variable or expression. Axis and output labels are unique identifiers using ASCII letters, digits and underscores. The names `optimal`, `status` and `seconds` are reserved.
* The number of solves grows as the product of the axis lengths, plus the base case. The last axis varies fastest. Every point starts from the most recent converged solution. A failed point has an explicit status, empty output cells in CSV and `null` outputs in JSON. A point that the [flash check](#independent-flash-check) contradicts has failed, even if the solver calls it optimal.
* For a study likely to cross phase boundaries, inspect the phase choices in the generated model. The default `auto` retains the phase sets inferred from the original case throughout the scan. Consider `--phases vle` where supported. A converged point alone does not validate extrapolated properties.

### Python API

```python
from dwsim2idaes import convert_file, grid_sweep, validate

case = convert_file("examples/cooler_flash.dwxmz")
base = validate(case, keep_model=True)
if not base.optimal:
    raise RuntimeError(base.status)

print(base.assess(temperature=1, flow=0.01))
grid = grid_sweep(
    base.model,
    axes={
        "P_Pa": ("u_COOLER.inlet.pressure", [1.5e6, 2e6, 2.5e6]),
        "T_K": ("u_COOLER.outlet.temperature", [220, 225, 230]),
    },
    outputs={
        "purity": "u_FLASH.vap_outlet.mole_frac_comp[0, 'Methane']",
        "cooling_kW": lambda m: -m.fs.u_COOLER.heat_duty[0] / 1000,
    },
)
grid.to_csv("study.csv")
print(grid.n_optimal, len(grid.rows))
```

By default the scan restores variable values, fixing status, block and constraint activity, and VLE smoothing parameters. With `restore=False`, it leaves the last successful operating point. The original one-axis `parametric_sweep` API still returns rows keyed by `input`. Grid rows use `inputs`, a mapping of axis labels to values.

## Decide whether a solution agrees with the reference

```bash
dwsim2idaes validate examples/cooler_flash.dwxmz \
  --limit temperature=1 --limit pressure=0.005 --limit flow=0.01 \
  --limit vapor=0.001 --limit composition=0.001 --html flash.html
```

Only requested limits are checked. Without limits a case passes if the solver converged and the flash check below finds no contradiction. Each check uses an inclusive upper bound on the absolute deviation.

| Limit | Definition |
|---|---|
| `temperature` | Temperature difference in K |
| `pressure` | Pressure difference divided by the stream's reference pressure |
| `flow` | Molar flow difference divided by the largest absolute reference molar flow among mapped streams |
| `vapor` | Vapour mole fraction difference, feeds included. It counts as zero above the critical point if both results have a single phase, because "vapour" and "liquid" are only names there |
| `composition` | Largest individual component mole fraction difference |
| `duty` | Difference in W across recorded thermal duties and mechanical powers, including a zero reference |

Use `0.01` for a 1% relative tolerance or one percentage point of fraction. Feed streams are fixed, including outlets of cut units. They are excluded, except from `vapor`: the phase split of a feed is a result of the property model. A feed whose vapour fraction differs by more than 0.01 also gets a warning, because the units it enters start from another enthalpy. The summary excludes reference flows at or below one millionth of peak flow. An explicit flow limit checks even these outlets to catch spurious production. Requesting a metric without comparable data fails that check. The JSON assessment lists the worst stream or unit, failures and missing values. A failed solve has no comparison rows.

### Independent flash check

`optimal` means that IPOPT satisfied the equations. The smooth phase-equilibrium equations also have solutions that are no equilibrium, such as an all-vapour stream that should have condensed in part. After every solve, each vapour-liquid state is flashed again at its temperature, pressure and composition by a stability test and successive substitution, with the fugacities of the same property package. If the part of the stream, or of any compound above a mole fraction of 0.001, that is in the vapour differs by more than 0.01, and still does 0.1 K away, the state is wrong. A temperature specified as a bubble or dew point must also be one: the two-phase region has to end within 0.1 K of it, because the bubble and dew equations of a cubic equation of state hold at other temperatures too, with a second phase that is the feed itself. Where a state is wrong, the units around the state are started again from the flash and the flowsheet is solved once more. A contradiction that remains is listed as `false_equilibrium` in the text, HTML, JSON and CSV reports and fails the assessment.

A state near a critical point, where the flash does not converge, is reported as not checked. So is a nearly pure fluid at its boiling point, where 0.1 K separate all liquid from all vapour and any split would pass. The check covers vapour-liquid equilibrium with one liquid; it does not look for a second liquid or a solid.

## Check the reference without solving

```bash
dwsim2idaes audit examples/cooler_flash.dwxmz
dwsim2idaes audit --json --limit enthalpy=50 flowsheet.dwxmz > audit.json
```

`audit` evaluates the converted property packages at the temperatures, pressures and compositions saved in the file, and compares the saved unit specifications with the saved streams around each unit. No equation is solved, so it takes a second or two per file and also works for flowsheets with unsupported units. It answers whether a deviation in `validate` comes from the conversion or from the reference. Each finding has an origin:

| Origin | Check | Limit |
|---|---|---|
| `model` | `k_value`: largest \|ln(K model / K file)\| of a two-phase stream at the saved phase compositions, for compounds above 1e-5 in both phases | 0.05 |
| `model` | `phase`: vapour fraction from a flash at the saved T, P and composition (same 0.1 K allowance as above). A pure fluid whose K-value is within the `k_value` limit of 1 is at its boiling point, where T and P do not fix the split: listed as not checked | 0.01 |
| `model` | `enthalpy`: molar enthalpy with the saved phase split | 100 J/mol |
| `model` | `duty`: enthalpy change across a unit, model against saved stream enthalpies | 5 % or the enthalpy limit |
| `file` | `balance`: saved duty against the saved stream enthalpies, with the heat of reaction for conversion, equilibrium and stirred-tank reactors | 1 % or 5 J/mol, plus the enthalpy of a mass gap below 0.1 % |
| `file` | mass balances (0.1 %), outlet temperatures, pressures, vapour fractions and split ratios against the specification, and recycle blocks that did not converge (1 %) | fixed |

`--limit METRIC=VALUE` changes the first five. `--verbose` lists every comparison. The report also names correlations and binary parameters the file lacks, and everything that was not checked with the reason: streams with a second liquid or a solid, unsupported property packages, and units whose streams use different packages. Streams written by a CAPE-OPEN or custom unit may carry the phase split of another property model; the report says so where it applies.

| Exit | Meaning |
|---|---|
| 0 | The converted property model reproduces the stored results |
| 1 | The converted property model deviates by more than a limit |
| 2 | Invalid arguments, an unreadable file, or no stored stream with a convertible property package |
| 3 | The property model agrees, but numbers inside the file contradict each other |

In Python, `audit_file(path, limits)` returns an `Audit` with `streams`, `units`, `findings`, `exit_code` and `report()`. `validate` runs the K-value comparison for the converted two-phase streams as well and reports it as `reference_vle`.

## Validate a collection

```bash
dwsim2idaes batch examples --jobs 2 --timeout 300 --limit temperature=1 \
  --limit flow=0.01 --html cases.html --csv cases.csv --json > cases.json
```

The [example report](../examples/validation.html) includes a deliberate review case. Check the H stream in the gas network. A threshold violation leaves `optimal` true and sets `assessment.passed` to false. You can filter the report by outcome and search for a unit tag or stream.

Each file runs in a separate worker. The timeout includes interpreter startup, conversion, initialization and solution. On POSIX the worker and its solver process group are stopped together on timeout. On Windows the timeout directly terminates the worker only. Start with the default single worker for large flowsheets. Use `--cut-unsupported` only when a calculation on supported sections is appropriate. The result records which units were cut.

| Exit | Meaning |
|---|---|
| 0 | All requested checks or grid solves succeeded |
| 1 | At least one case or point failed, timed out or exceeded a requested limit |
| 2 | Invalid arguments or configuration, missing input, or an unreadable/unconvertible single file |

A batch continues past unreadable files found during discovery and records them as errors. Use `survey` to check conversion without solving. Reports may contain local paths, model data and process conditions. Review them before sharing.

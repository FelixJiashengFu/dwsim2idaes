# Operating studies and acceptance checks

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
* The number of solves grows as the product of the axis lengths, plus the base case. The last axis varies fastest. Every point starts from the most recent successful solution. A failed point has an explicit status, empty output cells in CSV and `null` outputs in JSON.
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

Only requested limits are checked. The default criterion is solver convergence. Each check uses an inclusive upper bound on the absolute deviation.

| Limit | Definition |
|---|---|
| `temperature` | Temperature difference in K |
| `pressure` | Pressure difference divided by the stream's reference pressure |
| `flow` | Molar flow difference divided by the largest absolute reference molar flow among mapped streams |
| `vapor` | Vapour mole fraction difference, using the converter's supercritical phase-label convention |
| `composition` | Largest individual component mole fraction difference |
| `duty` | Difference in W across recorded thermal duties and mechanical powers, including a zero reference |

Use `0.01` for a 1% relative tolerance or one percentage point of fraction. Feed streams are fixed, including outlets of cut units. They are excluded. The summary excludes reference flows at or below one millionth of peak flow. An explicit flow limit checks even these outlets to catch spurious production. Requesting a metric without comparable data fails that check. The JSON assessment lists the worst stream or unit, failures and missing values. A failed solve has no comparison rows.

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

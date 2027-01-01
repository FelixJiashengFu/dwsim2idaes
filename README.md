<div align="center">

<img src="docs/assets/logo.svg" width="96" alt="dwsim2idaes logo">

<h1>dwsim2idaes</h1>

<b>v0.5.0</b> · OpenFOAM pipe studies · Flow-dependent pressure loss · Bilingual offline reports · IPOPT design checks

<p><b>Convert DWSIM flowsheets (<code>.dwxmz</code> / <code>.dwxml</code>) into equation-oriented IDAES / Pyomo models</b><br>
23 DWSIM unit types · 10 property packages · Multi-package flowsheets · Tear-free IPOPT warm-start · Simultaneous EO sensitivity &amp; optimization</p>

<p>
  <a href="#supported-units--property-packages"><img alt="units 23 types" src="https://img.shields.io/badge/unit%20types-23-0284c7?style=flat-square"></a>
  <a href="#supported-units--property-packages"><img alt="property packages 10" src="https://img.shields.io/badge/property%20packages-10%20(PR%20%C2%B7%20SRK%20%C2%B7%20NRTL%20%C2%B7%20UNIFAC)-ea580c?style=flat-square"></a>
  <a href="#validation-175-dwsim-samples"><img alt="samples 175 read" src="https://img.shields.io/badge/DWSIM%20samples-175%20audited-0d9488?style=flat-square"></a>
  <a href="#testing-verification--license"><img alt="pytest live solver tests" src="https://img.shields.io/badge/pytest%20%2B%20IPOPT-live%20solves-15803d?style=flat-square"></a>
  <a href="scripts/verify_math.py"><img alt="math verified 23 of 23" src="https://img.shields.io/badge/math%20verified-23%20%2F%2023-7c3aed?style=flat-square"></a>
  <img alt="python 3.10+ idaes 2.8+" src="https://img.shields.io/badge/python-3.10%2B%20%C2%B7%20IDAES%202.8%2B-2563eb?style=flat-square">
  <a href=".github/workflows/ci.yml"><img alt="CI pytest math lint" src="https://img.shields.io/badge/CI-IPOPT%20%2B%20math%20%2B%20lint-0f766e?style=flat-square"></a>
  <a href="LICENSE"><img alt="License BSD-3-Clause" src="https://img.shields.io/badge/license-BSD--3--Clause-3c7a1e?style=flat-square"></a>
</p>

<p align="center"><a href="https://github.com/FelixJiashengFu/dwsim2idaes#start-of-content" title="打开仓库后，点击右上角的 Star"><img src=".github/star-zh.svg" width="182" height="36" alt="在 GitHub 点星 · dwsim2idaes"></a></p>

<p><b>English</b> · <a href="README.zh-CN.md">简体中文</a></p>

<p>
  <a href="#what-this-is">What This Is</a> ·
  <a href="#quick-start--usage">Quick Start</a> ·
  <a href="docs/OPENFOAM.md">OpenFOAM pipe studies</a> ·
  <a href="#equation-oriented-analysis--optimization">EO Optimization</a> ·
  <a href="#validation-175-dwsim-samples">Validation (175)</a> ·
  <a href="#mathematical--physical-foundations">Math &amp; Physics</a> ·
  <a href="#numerical-hardening--upstream-audit">Upstream Audit</a> ·
  <a href="#architecture--repository-layout">Architecture</a> ·
  <a href="#supported-units--property-packages">Coverage</a> ·
  <a href="#testing-verification--license">Testing &amp; License</a>
</p>

<a href="examples/cooler_grid.html"><img src="docs/assets/operating-map.png" width="920" alt="Flash vapour methane mole fraction at five feed pressures and nine cooler temperatures"></a>

**All 45 points converged. 16 met the 95 mol% methane target in the vapour.** Download the [interactive map](examples/cooler_grid.html) and open it locally to switch between purity, liquid flow and heat duty. Get the [study configuration](examples/cooler_grid.json) and [raw CSV](examples/cooler_grid.csv).

<details><summary>Earlier validation and optimization examples</summary>

<img src="docs/assets/hero-preview.svg" width="900" alt="dwsim2idaes overview: flagship DWSIM validation parity bars, CLI and Python EO optimization entry points, and first-principles math and upstream hardening cards">

<sub>Left: flagship parity results from <a href="docs/validation.jsonl"><code>docs/validation.jsonl</code></a> and v0.2.0 live IPOPT solves. Right: one-command validation, simultaneous Pyomo/IPOPT optimization, and first-principles derivations verified in <a href="scripts/verify_math.py"><code>scripts/verify_math.py</code></a>.</sub>

</details>

</div>

---

## What This Is

[DWSIM](https://dwsim.org) is a popular open-source **sequential-modular** process simulator: it evaluates one unit operation at a time and iterates around tear streams (`Recycle` / `Adjust` blocks). [IDAES](https://idaes.org) formulates the same plant as one sparse, differentiable **equation-oriented (EO)** nonlinear system in [Pyomo](https://www.pyomo.org), solved simultaneously by interior-point Newton methods (IPOPT)—the exact representation required for process optimization, parameter estimation, implicit-function sensitivity analysis, and high-DOF design studies.

**`dwsim2idaes`** bridges both ecosystems automatically without requiring DWSIM to be installed. It parses supported `.dwxmz` or `.dwxml` file, generates a clean, editable Python/IDAES script carrying the exact compound correlations, binary interaction parameters, converged stream initial guesses, and degrees of freedom, solves it with IPOPT, compares every stream and duty against DWSIM, and provides built-in EO sweeps, sensitivities, nonlinear optimization, and Mermaid/DOT/HTML topology exports.

<table>
  <tr>
    <td align="center" width="25%"><h3>23 units · 10 packages</h3><sub>PR · PR-78 · SRK · Ideal · Steam<br>NRTL · UNIQUAC · Wilson · UNIFAC</sub></td>
    <td align="center" width="25%"><h3>131 models generated</h3><sub>175 upstream files<br>80 complete · 51 partial</sub></td>
    <td align="center" width="25%"><h3>1.15 × 10⁻¹⁶</h3><sub>10-pt Gauss–Legendre Entropy<br><code>u = ln(T/Tref)</code> vs <code>scipy.quad</code></sub></td>
    <td align="center" width="25%"><h3>0 SIGSEGV (SRK)</h3><sub>Root-Caused &amp; Fixed Upstream<br>IDAES/ASL Cubic Hessian Crash</sub></td>
  </tr>
</table>

| What you want to do | Entry point | What it gives you |
|---|---|---|
| **Convert &amp; validate a DWSIM flowsheet** | `dwsim2idaes validate plant.dwxmz --html report.html` | IPOPT solve + stream/duty parity + standalone HTML report |
| **Study pressure loss as throughput changes** | [`dwsim2idaes cfd`](docs/OPENFOAM.md) | Check OpenFOAM fields and supply a bounded pressure law to IDAES |
| **Convert partial plants around unsupported units** | `dwsim2idaes convert plant.dwxmz --cut-unsupported` | Cuts unsupported blocks cleanly; their outlets become fixed feeds at DWSIM states |
| **Run EO sweeps, sensitivities &amp; optimization** | `parametric_sweep`, `sensitivity_analysis`, `optimize_flowsheet` | Warm-started continuations, physical/elasticity Jacobians &amp; IPOPT NLP optimization |
| **Inspect, diff, or diagram any flowsheet** | `dwsim2idaes inspect` / `graph` / `ir` / `diff` / `survey` | Mermaid &amp; Graphviz DOT PFDs, SI JSON IR, stream diffs, batch folder surveys |
| **Study the 8-chapter math &amp; physics monograph** | [`docs/MATH_AND_PHYSICS.md`](docs/MATH_AND_PHYSICS.md) · [`scripts/verify_math.py`](scripts/verify_math.py) | First-principles derivations from Gibbs–Helmholtz to SRK ASL proof + 23 checks |

Three strict engineering principles:

1. **Zero silent approximations**: Every correlation equation (`ChemSep`/`DIPPR` 1–208, `DWSIM`, `CheResources`, `ChEDL Thermo`, `CoolProp`, `Biodiesel`) and every unit specification preserves DWSIM's exact math and reference state (`298.15 K` ideal gas, no formation enthalpy). Unsupported physics (e.g., pure-fluid phase change in $`(T, P)`$ variables, dense-phase supercritical expansion into VLE, three-phase liquid–liquid–vapor vessels, custom Python scripts) is flagged explicitly or cut cleanly—never silently faked.
2. **Upstream numerical hardening**: Version 0.2.0 root-causes and fixes the upstream IDAES/ASL **SRK exact-Hessian segmentation fault**, upgrades SRK to `CubicComplementarityVLE`, replaces finite-difference $`dP^{\mathrm{sat}}/dT`$ with exact analytic derivatives + direct log-space $`\ln P^{\mathrm{sat}}`$, and implements closed-form analytical Gibbs–Helmholtz excess enthalpies for `NRTL`, `UNIQUAC`, and `Wilson`.
3. **Human-editable generated code**: Every generated script embeds `THERMO` (or `THERMO_PACKAGES`), `STREAMS`, `DUTIES`, and short, modular `build_model()`, `set_specifications()`, and `initialize()` functions ready for custom Pyomo constraints and objectives.

---

## Quick Start & Usage

Requires **Python ≥ 3.10** and **IDAES ≥ 2.8** (tested with IDAES 2.14 and Pyomo 6.11). DWSIM itself is **not** required.

```bash
git clone https://github.com/FelixJiashengFu/dwsim2idaes.git
cd dwsim2idaes
python -m pip install -e .
idaes get-extensions              # installs IPOPT and IDAES compiled libraries
```

### CLI Workflow

```bash
dwsim2idaes inspect  examples/cooler_flash.dwxmz                     # inspect compounds, packages & units
dwsim2idaes convert  examples/cooler_flash.dwxmz -o plant.py         # generate editable IDAES/Pyomo model
python plant.py                                                      # build, warm-init, solve & compare
dwsim2idaes validate examples/ethanol_water_nrtl.dwxmz --html out.html  # convert + IPOPT solve + HTML report
dwsim2idaes convert  plant.dwxmz --cut-unsupported --translate-controllers  # cut columns & translate Adjust/Spec
dwsim2idaes graph    examples/gas_network.dwxmz --format mermaid     # export Mermaid or Graphviz DOT PFD
dwsim2idaes ir       examples/cooler_flash.dwxmz -o flowsheet.json   # dump SI intermediate representation
dwsim2idaes diff     case_a.dwxmz case_b.dwxmz                       # stream-by-stream flowsheet diff
dwsim2idaes survey   dwsim_samples/ --cut-unsupported                # batch convertibility audit
```

```text
$ dwsim2idaes validate examples/cooler_flash.dwxmz --limit temperature=1
2 unit operations, 4 material streams, 2 compounds, property model PR
...
PASS temperature · 1.1369e-13 at VAP (limit 1 K)
```

---

## OpenFOAM pipe studies

**New in v0.5.0.** A pipe can now respond to changes in feed flow during a sweep or optimization. Keep the original fixed pressure change by default, or opt into a checked CFD pressure curve. Use `--openfoam` on an existing Pipe or `--feed-pipe` to add a line on a liquid feed. The source file stays unchanged.

[![OpenFOAM pipe loss, five flow points and a radial velocity profile](docs/assets/water-pipe.png)](docs/OPENFOAM.md)

The included OpenCFD v2512 fields let you try the report without installing OpenFOAM. The optimizer also needs IPOPT.

```bash
dwsim2idaes cfd report examples/water_pipe_openfoam.zip --html pipe.html
python examples/optimize_water_pipe.py
```

The [worked example](docs/OPENFOAM.md) checks two proposed flow rates against fresh CFD solutions. One misses a 1,700 Pa pressure limit by 2.65 Pa. The model covers fully developed, single-liquid flow in a smooth horizontal straight pipe at fixed inlet properties.

## Operating maps and batch validation

Run from the repository root. The first command evaluates every temperature and pressure combination in the [JSON study](examples/cooler_grid.json). The second solves each file independently and writes a searchable offline report, a summary CSV and stream-level JSON.

```bash
dwsim2idaes sweep examples/cooler_flash.dwxmz examples/cooler_grid.json \
  --html map.html --csv points.csv

dwsim2idaes batch examples --jobs 2 --timeout 300 \
  --limit temperature=1 --limit flow=0.01 \
  --html report.html --csv cases.csv --json > cases.json
```

**Reading the study**　Among the 16 sampled points with at least 95 mol% methane in the vapour, the smallest cooling demand was 106.33 kW at 2.25 MPa feed pressure and 225 K cooler outlet temperature. This comparison excludes compression work and unsampled points.

The second command intentionally exits with `1`. All three models converge. Stream H in `gas_network` reaches 292.11 K, 37.89 K below the stored 330 K. The [fixture](tests/fixture.py) uses rough guesses to test balances and specifications. The [offline report](examples/validation.html) flags this difference. Omit `--limit` for a convergence-only check.

![Batch validation showing three converged cases and two within limits](docs/assets/batch-validation.png)

Both `validate` and `batch` accept repeated `--limit` options. Check temperature in K, duty in W, pressure relative to the local reference, flow relative to peak reference flow, or absolute differences in vapour and component mole fractions. Missing requested data fails the check. Feed streams are excluded. Trace outlets are included in flow checks.

Use `validation.assess(temperature=1, flow=0.01)` or `grid_sweep` from Python. The [study guide](docs/STUDIES.md) covers fixed inputs, model restoration, failure handling and exit codes.

---

## Equation-Oriented Analysis & Optimization

Once converted, the entire plant lives as a native Pyomo `ConcreteModel` ready for warm-started sweeps, local sensitivity Jacobians, and simultaneous IPOPT optimization (see [`examples/optimize_cooler_flash.py`](examples/optimize_cooler_flash.py)):

```python
from dwsim2idaes import (
    convert_file, validate,
    parametric_sweep, sensitivity_analysis, optimize_flowsheet,
)

# 1. Convert & verify the DWSIM base case in one call
m = validate(convert_file("examples/cooler_flash.dwxmz"), keep_model=True).model

# 2. Warm-started continuation sweep over cooler outlet temperature (210 K -> 255 K)
sweep = parametric_sweep(
    m, "u_COOLER.outlet.temperature", [210, 220, 230, 240, 250, 255],
    outputs={"Q_kW": lambda mod: -mod.fs.u_COOLER.heat_duty[0] / 1e3,
             "y_CH4": "u_FLASH.vap_outlet.mole_frac_comp[0, 'Methane']"},
)

# 3. Local physical sensitivity Jacobian (dy/du) & dimensionless elasticity ((u/y) dy/du)
sens = sensitivity_analysis(
    m, inputs={"T_cool": "u_COOLER.outlet.temperature"},
    outputs={"Q_kW": lambda mod: -mod.fs.u_COOLER.heat_duty[0] / 1e3,
             "F_liq": "u_FLASH.liq_outlet.flow_mol"},
)

# 4. Simultaneous IPOPT NLP: minimize cooling duty subject to vapour methane purity >= 95%
opt = optimize_flowsheet(
    m,
    objective=lambda mod: -mod.fs.u_COOLER.heat_duty[0] / 1e3,
    decision_vars={"T_cool": ("u_COOLER.outlet.temperature", 195.0, 260.0)},
    constraints={"purity": lambda mod: mod.fs.u_FLASH.vap_outlet.mole_frac_comp[0, "Methane"] >= 0.95},
)
print(opt.format())
# EO optimization (minimize): optimal (0.05 s, DOF=1)
#   T_cool: 230 -> 223.679 K   |   achieved y_CH4 = 0.950000
```

---

## Validation (175 DWSIM Samples)

**v0.4.0** on GitHub's Linux runners, 120 s per file, against the published 0.3.1 results:

| | 0.3.1 | 0.4.0 |
|---|---:|---:|
| Models generated (without cutting anything) | 98 (12) | **131** (80) |
| Optimal solver termination (without cuts) | 67 (7) | **120** (76) |
| ... of which within 1 K and 1 % of the largest flow | 51 | 93 |
| Worst duty deviation within 1 % | 26 of 56 | 65 of 109 |
| ... within 10 % | 38 of 56 | 91 of 109 |
| ... above 100 % | 0 | 4 |
| Time limit of 120 s reached | 10 | 7 |

"Optimal" means that the solver converged, not that the result is right. The [report](docs/validation-v0.4.0.md) lists every file, those that stay far from the stored results with the cause where it is known, and the ones that still fail. After each solve every vapour-liquid state is flashed again independently; none was contradicted. 0.3.1 cut out all columns and froze their products at the DWSIM values, while 0.4.0 solves them. [Raw records](docs/validation-v0.4.0.jsonl)

<details><summary>Earlier audits (0.3.0 and 0.3.1)</summary>

**v0.3.1 A/B audit**　v0.3.0 and v0.3.1 were run back to back on the same machine (Linux x86_64, 2 workers, 120 s per file). Optimal terminations rose from 63 to **67** and none of the 63 was lost. Files whose worst unit duty deviates from DWSIM by more than 100 % fell from 8 to **0**; files within 10 % rose from 32 of 54 to 38 of 56. The causes were a unit error in the reaction heat of conversion reactors (`esterification` reactor 3,345 % → 4.3 %), two-phase feeds fixed by temperature (`ED_Flowsheet` cooler 521 % → 0.01 %) and VLE smoothing parameters that were never actually set. See the [changelog](CHANGELOG.md), [A/B report](docs/validation-v0.3.1.md) and [raw records](docs/validation-v0.3.1.jsonl).

**v0.3.0 audit**　Of 175 upstream files, 98 produced models. 12 needed no cuts and 86 retained supported sections. 62 converged (7 without cuts, 55 with cuts), including 48 within 1 K and 1% peak-normalized flow on non-trace calculated streams. 9 hit the 120 s time limit. [Per-file results](docs/validation-v0.3.md) · [Raw records](docs/validation-v0.3.jsonl)

Cavett’s Problem timed out in the batch and reached the iteration limit in a separate 300 s run. Its optimal result below comes from the historical log.

</details>

### Historical baseline and earlier examples


<div align="center">
<img src="docs/assets/validation-panorama.svg" width="920" alt="Validation panorama across 175 DWSIM sample flowsheets: baseline triage highlighting 51 samples targeted by v0.2.0 and |dT| vs |dF| scatter across all 41 solved samples">
</div>

Every one of the **175 sample flowsheets** in the DWSIM repository was read without error in the v0.1.0 baseline audit ([`docs/validation.md`](docs/validation.md), raw log [`docs/validation.jsonl`](docs/validation.jsonl), reproducible via [`validation/run_samples.py`](validation/run_samples.py)). With `--cut-unsupported`, **60** samples contained convertible sections (**6** strictly with zero cuts) and **41** solved to `optimal`—of which **22** agreed with DWSIM within `1 K`, `1%` flow, and `1%` duty across every single stream and unit.

Version 0.2.0 directly targets **51 additional samples** from the baseline audit by adding **NRTL** (`17` files), **UNIQUAC** (`11` files), **multi-property-package flowsheets** (`20` files), and fixing the **SRK IPOPT crash** (`3` files), plus adding `Wilson`, `PengRobinson1978`, `ChEDL Thermo`/`CoolProp` Cp, Pitzer `Hvap`, and 5 new unit models.

| Sample Flowsheet | Mode | Units / Cut | Model | Status | max $`\lvert\Delta T\rvert`$ (K) | max $`\lvert\Delta F\rvert`$ | max $`\lvert\Delta \beta\rvert`$ | max Duty Dev. |
|---|---|---:|---|---|---:|---:|---:|---:|
| **Cavett's Problem** *(nested recycles)* | strict | `12 / 0` | PR | `optimal` | `0.966` | `0.01%` | `0.006` | `0.04%` |
| **Humid Air** *(dew point)* | strict | `1 / 0` | PR | `optimal` | `2.67e-6` | `0.00%` | `0` | `0.10%` |
| **Compression &amp; Expansion** | cut | `6 / 2` | PR | `optimal` | `0.147` | `0.00%` | `0` | `0.20%` |
| **Benzene–Cyclohexane** | cut | `2 / 2` | PR | `optimal` | `6.59e-8` | `0.00%` | `0` | `0.00%` |
| **Ethylene Glycol** | cut | `2 / 2` | Ideal | `optimal` | `4.17e-6` | `0.00%` | `2.1e-9` | `0.00%` |
| **Collins Helium Liquefier** | cut | `20 / 2` | Ideal | `optimal` | `1.77` | `2.87%` | `0` | `3.03%` |
| **Ethanol–Water Flash** *(v0.2 example)* | strict | `2 / 0` | NRTL | `optimal` | `0.00` | `0.00%` | `2.0e-6` | — |
| **Methane–Propane Flash** *(v0.2 fixed)* | strict | `2 / 0` | SRK | `optimal` | `0.00` | `0.00%` | `0.00` | — |

<sub>Notes: In Cavett's Problem, all 18 other streams agree within `0.02 K`; the single `0.966 K` outlier is a flash liquid whose DWSIM-stored outlet temperature is `1 K` below the vessel temperature DWSIM itself reports. Some DWSIM sample files were saved with loose recycle tolerances (mass balance closed only to `~0.3%`) or two liquid phases.</sub>

---

## Mathematical & Physical Foundations

> **Full 8-Chapter Monograph**: [**`docs/MATH_AND_PHYSICS.md`**](docs/MATH_AND_PHYSICS.md) ([简体中文](docs/MATH_AND_PHYSICS.zh-CN.md)) develops every equation from first principles—backed by **23 automated numerical checks** in [`scripts/verify_math.py`](scripts/verify_math.py) and zero-error MathJax linting in [`scripts/check_math.mjs`](scripts/check_math.mjs).

<div align="center">
<img src="docs/assets/thermo-eo-plots.svg" width="920" alt="Computed validation plots: (a) Ethanol-Water 1 atm NRTL vs Ideal Raoult T-x-y azeotrope, (b) Gauss-Legendre convergence on ChemSep Eq 16 methane enthalpy and log-transformed entropy, and (c) Cooler-Flash EO Pareto trade-off and IPOPT optimal point">
</div>

### 1. Log-Transformed 10-Point Gauss–Legendre Quadrature (`correlations.py`)

Non-polynomial ideal-gas heat capacities (such as ChemSep Eq. 16 $`C_p(T) = A + \exp(B/T + C + DT + ET^2)`$) have no elementary antiderivatives. Substituting $`u = \ln(\tau / T_{\mathrm{ref}})`$ removes the $`1/\tau`$ pole from the entropy integral, allowing 10-point Gauss–Legendre quadrature to reach **`1.15 × 10⁻¹⁶` relative error** against `scipy.integrate.quad` over $`298.15 \to 1000\;\mathrm{K}`$ while preserving exact analytic Hessians for IPOPT:

```math
\begin{aligned}
h_i^{\mathrm{ig}}(T) &\approx (T - T_{\mathrm{ref}})\sum_{k=1}^{10} w_k C_{p,i}^{\mathrm{ig}}\!\bigl(T_{\mathrm{ref}} + x_k(T - T_{\mathrm{ref}})\bigr), \\
s_i^{\mathrm{ig}}(T, P_{\mathrm{ref}}) &\approx \ln\!\frac{T}{T_{\mathrm{ref}}}\sum_{k=1}^{10} w_k C_{p,i}^{\mathrm{ig}}\!\Bigl(T_{\mathrm{ref}} e^{x_k \ln(T/T_{\mathrm{ref}})}\Bigr).
\end{aligned}
```

### 2. Unified Cubic EOS (PR / PR-78 / SRK) & Upstream SRK Hessian Fix (`thermo.py`)

Both Peng–Robinson ($`u=2, w=-1`$), PR-1978 (with heavy-acentric $`\omega > 0.491`$ cubic $`\kappa(\omega)`$), and Soave–Redlich–Kwong ($`u=1, w=0`$) solve the monic compressibility cubic $`Z^3 + c_2 Z^2 + c_1 Z + c_0 = 0`$. Replacing IDAES's unsimplified SRK expression $`c_2 = -(1 + B - 1\cdot B)`$ with the exact constant $`c_2 = -1.0`$ eliminates the AMPL/ASL Hessian segfault completely and unlocks `CubicComplementarityVLE` for SRK (`0.48 s` vs `1.59 s` on `SmoothVLE`).

### 3. Non-Ideal Liquid Activity Models & Analytical Gibbs–Helmholtz (`thermo.py`)

`DwsimNRTL`, `DwsimUNIQUAC`, and `DwsimWilson` couple DWSIM's exact $`R_{\mathrm{cal}} = 1.98721`$ interaction tables with modified Raoult log-fugacity VLE (`LogBubbleDew` + `SmoothVLE`) and **closed-form analytical excess enthalpy and entropy** (eliminating DWSIM's finite-difference `DLNGAMMA_DT` noise):

```math
\begin{aligned}
\ln\hat{f}_i^L &= \ln x_i + \ln\gamma_i(T,\mathbf{x}) + \ln P_i^{\mathrm{sat}}(T) = \ln y_i + \ln P, \\
h^E &= -R T^2 \frac{\partial (g^E/RT)}{\partial T}, \qquad
s^E = \frac{h^E - g^E}{T}.
\end{aligned}
```

Verified to satisfy Gibbs–Duhem ($`\sum_i x_i d\ln\gamma_i \approx 3\times 10^{-11}`$), Euler homogeneity (`~1e-16`), Gibbs–Helmholtz (`< 1e-9`), and reproduce the atmospheric Ethanol–Water minimum-boiling azeotrope (`x_az = 0.914`).

### 4. Tear-Free Initialization, Closed-Loop Closure & EO Sensitivity (`runtime.py`, `analysis.py`)

Because every unit's inlet state is already known from DWSIM, `rt.initialize()` initializes each unit independently without tear streams, closes feedless refrigerant loops automatically by fixing circulating mass/composition on a single arc while keeping $`(T, P)`$ coupled, and warm-starts IPOPT with `bound_push = 1e-8`, `mu_init = 1e-6`, and flow-scaled VLE smoothing $`\varepsilon_k = \max(10^{-4} F_k, 10^{-8})`$ (applied since 0.3.1). A feed that DWSIM reports as two-phase is fixed by its vapour fraction instead of its temperature, and its temperature is solved before the units are initialised.

---

## Numerical Hardening & Upstream Audit

| Component | Documented Upstream / Earlier-Version Issue | `dwsim2idaes` Resolution (version) |
|---|---|---|
| **IDAES `ceos_common` (SRK)** | Unsimplified Pyomo tree `b = -(1 + B - 1*B)` passed to AMPL external function `cubic_root_l/h` triggers `SIGSEGV`/`SIGBUS (-10)` during IPOPT exact Hessian assembly | `patch_idaes_srk_cubic_roots()` supplies exact algebraic constants `b = -1.0`, `d = -A*B` — zero crashes and enables `CubicComplementarityVLE` for SRK |
| **IDAES `pressure_sat_comp`** | v0.1.0 used `h = 1e-2 K` finite difference for `dT=True`; missing `return_log_expression` caused warnings & potential `exp` overflow in `LogBubbleDew` | Exact closed-form `dpsat_dT_value()` (`5.9e-9` vs FD) across all 25 equations + direct log-space `return_log_expression()` |
| **IDAES `degrees_of_freedom`** | Walks every constraint independently, re-expanding shared cubic-EoS named expressions (tens of seconds per call on 15-component flowsheets) | `fast_statistics()` shares one `named_expression_cache` across the walk — identical result in milliseconds |
| **IDAES VLE smoothing (`eps`)** | Complementarity VLE uses a fixed flow-unit `eps` that blurs phase boundaries on small streams. **v0.2.0–0.3.0 never actually rescaled it**: IDAES declares `eps` as a *default*-valued `Param`, which Pyomo stores sparsely, so the loop over `component_data_objects` changed nothing | **0.3.1**: `set_vle_smoothing(m, rel=1e-4)` finds the parameters through `component_objects` and sets $`\varepsilon_k = \max(10^{-4} F_k, 10^{-8})`$ per state block; the fallback restores IDAES' declared defaults |
| **IDAES `SmoothVLE` temperature smoothing** | `eps_1 = 0.01 K` puts $`T_{\mathrm{eq}}`$ 5 mK inside the two-phase window at the bubble point; for close-boiling or nearly pure streams that is most of the window, so a saturated liquid shows a large vapour fraction | **0.3.1**: `eps_1 = 1e-4 K`, `eps_2 = 5e-6 K` (IDAES' ratio kept) for Ideal, NRTL, UNIQUAC and Wilson |
| **DWSIM `ReactionHeat`** | v0.2.0–0.3.0 read it as kJ/kg and multiplied by the base reactant's molar mass | **0.3.1**: kJ/kmol per mole of base reactant (as `Reactor_Conversion.vb` uses it), times $`\lvert\nu_{\mathrm{base}}\rvert`$ for IDAES' per-extent `dh_rxn_ref`; checked against all 157 sample reactions |
| **DWSIM `DLNGAMMA_DT`** | DWSIM computes excess enthalpy via forward finite difference `epsilon = 1e-3 K` on activity coefficients | Exact $`O(N_c^2)`$ analytical Gibbs–Helmholtz expressions for `NRTL`, `UNIQUAC`, and `Wilson` with exact second derivatives |

---

## Architecture & Repository Layout

<div align="center">
<img src="docs/assets/architecture-pipeline.svg" width="920" alt="dwsim2idaes 0.4.0 6-stage compiler and equation-oriented engineering architecture">
</div>

```mermaid
flowchart LR
    DW[".dwxmz / .dwxml<br/>DWSIM Flowsheet"] --> RD["reader.py &amp; ir.py<br/>SI IR · 25 Corr · BIPs · Rxns"]
    RD --> TH["thermo.py &amp; correlations.py<br/>PR · SRK · Ideal · NRTL · UNIQUAC · Wilson · UNIFAC · Steam"]
    TH --> CG["codegen.py<br/>23 Unit Types · Phase Pruning · Multi-Pkg · Adjust/Spec"]
    CG --> PY["Editable IDAES Script<br/>THERMO · STREAMS · DUTIES · build_model()"]
    PY --> RT["runtime.py &amp; api.py<br/>Tear-Free Init · WARM_START · IPOPT Solve"]
    RT --> AN["analysis.py &amp; graph.py<br/>Sweeps · Sensitivity · NLP Opt · Mermaid / HTML"]
```

| Path | Role &amp; Contents |
|---|---|
| [`src/dwsim2idaes/reader.py`](src/dwsim2idaes/reader.py) · [`ir.py`](src/dwsim2idaes/ir.py) | Safe XML/ZIP parser &amp; SI intermediate representation (compounds, 7 package BIPs, streams, reactions, units) |
| [`src/dwsim2idaes/correlations.py`](src/dwsim2idaes/correlations.py) | 25 DWSIM/ChemSep equations, 10-pt Gauss–Legendre $`h^{\mathrm{ig}}/s^{\mathrm{ig}}`$, analytic `dpsat_dT`, Pitzer $`\Delta H_{\mathrm{vap}}`$, Rackett |
| [`src/dwsim2idaes/thermo.py`](src/dwsim2idaes/thermo.py) | `DwsimPure`, `DwsimCubicPR78`, `patch_idaes_srk_cubic_roots`, `DwsimNRTL`, `DwsimUNIQUAC`, `DwsimWilson`, `build_reaction_config` |
| [`src/dwsim2idaes/codegen.py`](src/dwsim2idaes/codegen.py) | Unit handlers, per-unit phase pruning, multi-package emitter, closed-loop closure, `Adjust`/`Spec` translator |
| `column.py` · `chemsep.py` · `shortcut.py` · `kinetics.py` · `reactors_eq.py` · `purefluid.py` · `steam.py` · `unifac.py` | Columns, reactors, pure fluids, steam tables and UNIFAC (0.4.0) |
| `equilibrium.py` · `audit.py` | Independent flash check after a solve; comparison of a file with the property model without solving (0.4.0) |
| [`src/dwsim2idaes/runtime.py`](src/dwsim2idaes/runtime.py) · [`api.py`](src/dwsim2idaes/api.py) | Tear-free decoupled unit initializer, `WARM_START` IPOPT driver, fast DOF counter, DWSIM parity comparator |
| [`src/dwsim2idaes/analysis.py`](src/dwsim2idaes/analysis.py) · [`graph.py`](src/dwsim2idaes/graph.py) · [`cli.py`](src/dwsim2idaes/cli.py) | `parametric_sweep`, `sensitivity_analysis`, `optimize_flowsheet`, Mermaid/DOT/HTML reports, 9 CLI subcommands |
| [`examples/`](examples/) | `cooler_flash`, `gas_network`, `ethanol_water_nrtl`, and [`optimize_cooler_flash.py`](examples/optimize_cooler_flash.py) |
| [`docs/`](docs/) · [`scripts/`](scripts/) · [`validation/`](validation/) | Bilingual [`MATH_AND_PHYSICS.md`](docs/MATH_AND_PHYSICS.md), 175-sample [`validation.md`](docs/validation.md), `gen_charts.py`, `verify_math.py`, `check_math.mjs` |

---

## Supported Units & Property Packages

### Unit Operations (23 DWSIM Types + Recycles &amp; Controllers)

| DWSIM Unit | IDAES Target Model | Supported Calculation Modes &amp; Options |
|---|---|---|
| `Heater`, `Cooler` | `Heater` | Outlet $`T`$, heat added/removed, energy stream, $`\Delta T`$, outlet vapour fraction (dew/bubble for saturated outlets); efficiency, $`\Delta P`$ |
| `Valve`, `OrificePlate` | `PressureChanger` (adiabatic) | Outlet pressure, $`\Delta P`$ (Kv/Cv and ISO-5167 orifice modes use converged DWSIM $`P_{\mathrm{out}}`$/$`\Delta P`$) |
| `Pump` | `Pump` | $`\Delta P`$, outlet pressure, efficiency (pump curves use DWSIM outlet pressure) |
| `Compressor`, `Expander` | `PressureChanger` (isentropic) | Outlet pressure, $`\Delta P`$, power, energy stream; adiabatic/equivalent isentropic efficiency |
| `Mixer` | `Mixer` | Outlet pressure = minimum, average, or smooth maximum of inlets |
| `Splitter` | `Separator` (`totalFlow`) | Split ratios, mass flow, or molar flow specifications |
| `ComponentSeparator` *(new)* | `Separator` (`componentFlow`) | Per-component % molar/mass recovery, component molar or mass flows (`equal_temperature`) |
| `Vessel` | `Flash` (+ `Mixer`) | Adiabatic or with its energy stream, fixed flash $`T`$ and/or $`P`$, DWSIM's calculation modes |
| `HeatExchanger` | `HeatExchanger` (0D, Underwood) | Hot/cold outlet $`T`$, duty, $`U`$ &amp; $`A`$, area; countercurrent/cocurrent; heat loss; both-side $`\Delta P`$; cross-package sides |
| `Pipe`, `Tank` *(new)* | `Heater` (+ `Mixer`) | Steady-state holdup / hydraulic segment preserving DWSIM converged $`\Delta P`$ and duty/$`T_{\mathrm{out}}`$ |
| `Reactor_Conversion` *(new)* | `StoichiometricReactor` (+ `Flash`) | Single or multi-reaction sets with fractional conversion, stoichiometry, `constant_dh_rxn`, adiabatic/isothermal/fixed-$`T`$ |
| `DistillationColumn`, `AbsorptionColumn`, ChemSep (`CapeOpenUO`) *(0.4.0)* | `MeshColumn` (equilibrium stages) | Total, partial or no condenser and reboiler, side draws, several feeds, Murphree efficiency; ratio, duty, temperature, product flow, purity and recovery specifications; warm-started from the stored profile |
| `ShortcutColumn` *(0.4.0)* | `ShortcutColumn` | Fenske line through both keys, Underwood, Gilliland; total or partial condenser |
| `Reactor_PFR`, `Reactor_CSTR` *(0.4.0)* | `PFR`, `CSTR` with the saved rate laws | Arrhenius and heterogeneous catalytic rates; isothermal, adiabatic (PFR), outlet temperature; converted only if DWSIM's result is reproduced within 1 % |
| `Reactor_Equilibrium`, `Reactor_Gibbs` *(0.4.0)* | `StoichiometricReactor` + mass action | Vapour outlet; $`K(T)`$ from the file; adiabatic, isothermal, outlet temperature |
| `Recycle` | *(vanishes → plain `Arc`)* | Seamless simultaneous loop closure; feedless cycles auto-closed via `close_loop()` |
| `Adjust`, `Spec` *(new opt.)* | Native Pyomo `Constraint` | Ignored by default; pass `--translate-controllers` to turn into simultaneous EO equality constraints |

### Property Packages (10 + Multi-Package Flowsheets)

| DWSIM Package | IDAES Formulation | VLE &amp; Bubble/Dew Method | Notes |
|---|---|---|---|
| **Peng–Robinson** (`PR`) | `Cubic` (`CubicType.PR`) | `CubicComplementarityVLE` + `LogBubbleDew` | Full $`k_{ij}`$; supercritical-safe |
| **Peng–Robinson 1978** (`PR78`) *(new)* | `DwsimCubicPR78` | `CubicComplementarityVLE` + `LogBubbleDew` | Exact 1978 heavy-compound $`\omega > 0.491`$ branch |
| **Soave–Redlich–Kwong** (`SRK`) *(hardened)* | `Cubic` (`CubicType.SRK`) | `CubicComplementarityVLE` + `LogBubbleDew` | Upstream ASL Hessian crash fixed (`c₂ = -1.0`) |
| **Raoult's Law** (`Ideal`) | `Ideal` + `DwsimPure` | `SmoothVLE` + `IdealBubbleDew` | Exact $`P^{\mathrm{sat}}`$ &amp; $`\Delta H_{\mathrm{vap}}`$ (Pitzer fallback) |
| **NRTL** *(new)* | `DwsimNRTL` (Liq) + `Ideal` (Vap) | `SmoothVLE` + `LogBubbleDew` | Exact DWSIM $`A, B, C, \alpha`$ + analytic Gibbs–Helmholtz $`h^E, s^E`$ |
| **UNIQUAC** *(new)* | `DwsimUNIQUAC` (Liq) + `Ideal` (Vap) | `SmoothVLE` + `LogBubbleDew` | Exact $`r_i, q_i`$ combinatorial + residual + analytic $`h^E, s^E`$ |
| **Wilson** *(new)* | `DwsimWilson` (Liq) + `Ideal` (Vap) | `SmoothVLE` + `LogBubbleDew` | CAS/name BIP resolution + analytic $`h^E, s^E`$ |
| **UNIFAC**, **modified UNIFAC (Dortmund)** *(0.4.0)* | `DwsimUNIFAC`, `DwsimMODFAC` (Liq) + `Ideal` (Vap) | `SmoothVLE` + `LogBubbleDew` | Group counts from the file, open parameter tables of the `thermo` package |
| **Steam tables** *(0.4.0)* | IDAES Helmholtz (IAPWS-95) | built in | Flow, pressure and enthalpy as state variables |

### Current Limitations &amp; Roadmap

* **Not converted**: liquid–liquid extractors and three-phase vessels, columns with reactions, liquid-phase equilibrium reactors, solids and petroleum pseudo-components. Use `--cut-unsupported` to convert the plant around them.
* **Remaining property packages**: Chao–Seader, Grayson–Streed, Lee–Kesler–Plöcker, NIST-modified UNIFAC, PRSV2 and `CoolProp` fluid packages.
* **ChemSep columns**: ChemSep's vapour-pressure constants are not in the file, so the K-values of most of these columns are calibrated to the stored profile. In the base case such a column does not test the K-values; the conversion notes say where this applies. A column that does not solve is held at the DWSIM products, and the reports say so.
* **Boiling pure fluids** keep the phase DWSIM found (liquid, two-phase or vapour). A sweep reports the points where a state would change its phase.
* **"Optimal" is not "right"**: compare with the stored results, the flash check and the notes. Files that solve but stay far from DWSIM are listed in the [validation report](docs/validation-v0.4.0.md).

---

## Testing, Verification & License

```bash
pip install -e ".[dev]" scipy
idaes get-extensions
pytest -v                              # unit & live IPOPT solve tests
python scripts/verify_math.py          # 23 first-principles math & physics checks
python scripts/gen_charts.py           # regenerate deterministic EN/ZH SVG figures
node scripts/check_math.mjs README.md README.zh-CN.md docs/MATH_AND_PHYSICS.md docs/MATH_AND_PHYSICS.zh-CN.md
```

**License**: **BSD 3-Clause** — see [`LICENSE`](LICENSE). DWSIM is a trademark of its authors and is distributed under the GPL; `dwsim2idaes` contains no DWSIM source code and reads its documented XML file format only. Compound constants in tests and examples are ChemSep / DIPPR literature values as distributed with DWSIM.

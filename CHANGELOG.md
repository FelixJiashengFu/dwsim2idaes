# Changelog

## 0.5.0 · 2026-12-26

- Added optional [OpenFOAM pipe studies](docs/OPENFOAM.md) for single-liquid, smooth horizontal pipes.
  Read saved viscosity and native tube geometry, run serial OpenCFD `simpleFoam` cases and inspect the
  velocity fields, pressure losses and numerical checks in an offline bilingual report.
- Convert, validate and sweep with an opt-in, bounded pressure curve on a Pipe or a new adiabatic feed
  line. Existing conversions keep their fixed pressure specifications. The worked example includes
  solver records for fitting and for an independent check of the proposed flows.

## 0.4.0 · 2026-12-25

Distillation columns, UNIFAC, kinetic and equilibrium reactors, boiling pure fluids and steam tables are converted
instead of cut out, and the model follows DWSIM's property methods and unit specifications in many places where 0.3.1
did not. Every fix and feature has regression tests (`tests/test_v040_*.py`).

### Validation

The 175 DWSIM sample files on GitHub's Linux runners, 120 s per file, against the published 0.3.1 results
([report](docs/validation-v0.4.0.md), [raw records](docs/validation-v0.4.0.jsonl)):

| | 0.3.1 | 0.4.0 |
|---|---:|---:|
| Models generated (without cutting anything) | 98 (12) | **131** (80) |
| Optimal solver termination (without cuts) | 67 (7) | **120** (76) |
| ... of which within 1 K and 1 % of the largest flow | 51 | 93 |
| Worst duty deviation within 1 % | 26 of 56 | 65 of 109 |
| ... within 10 % | 38 of 56 | 91 of 109 |
| ... above 100 % | 0 | 4 |
| Time limit of 120 s reached | 10 | 7 |

One file, `ASGP_CoW2k18_160020109_modified.dwxmz`, converged with 0.3.1 (124 K off) and now exceeds the time limit on these runners;
with more time it converges within 0.03 K.

"Optimal" means that the solver converged, not that the result is right. Files that solve but stay far from the stored
results are listed in the report with the cause where it is known.

### Added

- **Distillation and absorption columns.** DWSIM's `DistillationColumn` and `AbsorptionColumn` and the ChemSep columns it
  stores as `CapeOpenUO` become equilibrium-stage models solved from their specifications, warm-started from the stored
  profile. `dwsim2idaes.column.MeshColumn` is a normal IDAES unit and also works without DWSIM. The reports compare every
  column with its stored stage profile. `convert(..., columns=False)` keeps columns cut, as before.
- **Shortcut columns** (`ShortcutColumn`): Fenske, Underwood and Gilliland as equations, with both duties.
- **Kinetic reactors** (`Reactor_PFR`, `Reactor_CSTR`) with the rate laws saved in the file. A reactor is converted only if
  the converter can reproduce DWSIM's own result within 1 %; otherwise it stays cut and the note says why.
- **Equilibrium and Gibbs reactors** with a vapour outlet.
- **UNIFAC and modified UNIFAC (Dortmund)** property packages, with the open parameter tables of the `thermo` package.
- **Pure fluids that boil or condense** in heaters, coolers, valves, vessels, exchangers and other units, and DWSIM's
  **SteamTables** package on IAPWS-95.
- **Flash check after every solve.** Each vapour-liquid state is flashed again, independently of the solver, and a state
  that is no phase equilibrium fails the assessment.
- **`dwsim2idaes audit FILE`** compares the stored K-values, enthalpies and duties of a DWSIM file with the converted
  property model without solving anything, and says whether a difference comes from the model or from the file.

### Fixed: results that were wrong

- **Compressor and expander efficiency** of older files was not read; 75 % was used without a note (47 of the 75 sample
  compressors, 6 of the 17 expanders).
- **Vessels** ignored their energy stream, and a vessel with only the pressure specified was adiabatic instead of a flash at
  the inlet temperature.
- **Binary interaction parameters** of cubic packages were used the wrong way round where DWSIM stores two values for a pair,
  for example CO2 and water.
- **Activity-coefficient packages**: Poynting factor, Henry's law above the critical temperature, Lee-Kesler enthalpies and
  the excess-enthalpy setting now follow the file.
- **Conversion reactors**: ranked reactions run one after another, conversions are read in percent, and a reaction limited by
  another reactant stops where DWSIM stopped.
- **Splitters** use the specified ratios, component separators convert flow units, and pumps use the liquid density DWSIM saved.
- **False phase equilibria**: the cubic equations of IDAES also hold in points that are no equilibrium, and such points were
  reported as optimal.
- **Property package of a unit.** Valves, mixers, pumps, separators and heaters are converted with the package their product
  streams were calculated with, where it differs from the one the unit names; a note says so.
- `--translate-controllers` used wrong DWSIM property codes.
- Quotes and HTML in stream names no longer break Mermaid and DOT diagrams.
- An empty outlet or a second unit with the same name no longer stops a conversion or hides a duty.

### Fixed: models that did not solve

- Bubble, dew and equilibrium temperatures are no longer limited to the temperature range of the streams.
- Units and feeds start from a flash where the IDAES routines fail, and the solve attempts run in a better order.

### Changed: please check when you upgrade

- **Results change.** Duties, temperatures and phase splits of activity-coefficient, vessel, compressor, pump and reactor
  models can differ from 0.3.1, because they now follow the file.
- `validate` returns exit code 1 if a solved state is no phase equilibrium, with or without `--limit`.
- Columns are part of the model. To compare with 0.3.1, use `columns=False`.
- `optimize_flowsheet` raises a `ValueError` if the free variables do not match the decision variables.

### Limits

- The K-values of most ChemSep columns are calibrated to the stored profile, because the file does not hold ChemSep's
  vapour-pressure constants. In the base case such a column is no test of the K-values; the conversion notes say where.
- A column that does not solve is held at the DWSIM products, as if it had been cut, and the reports say so.
- Pure-fluid models are valid only as long as no state changes its phase; a sweep reports the points where that happens.
- Not converted: liquid-liquid extractors, columns with reactions, liquid-phase equilibrium reactors, Chao-Seader,
  Grayson-Streed and NIST-modified UNIFAC packages.

### Data

- UNIFAC tables: `thermo` by Caleb Bell and contributors, MIT licence (`dwsim2idaes/data/LICENSE-thermo.txt`).
- Henry's constants: R. Sander, *Compilation of Henry's law constants*, CC BY 4.0, <https://henrys-law.org>.

## 0.3.1 · 2026-12-17

Accuracy fixes found by tracing the largest deviations in the 175-file DWSIM audit
back to their cause. Every fix has a regression test in `tests/test_v031_accuracy.py`.

### Fixed

- **Heat of reaction of conversion reactors.** DWSIM saves `ReactionHeat` in kJ/kmol
  (= J/mol) per mole of *base reactant*: its reaction editor stores
  $`\sum_i \nu_i\,\Delta h_{f,i}\,M_i / |\nu_\mathrm{base}|`$ and `Reactor_Conversion`
  adds `ReactionHeat · |ΔN_base| / 1000` kW. The reader treated the value as kJ/kg and
  multiplied it by the base reactant's molar mass, so reactor duties were too large
  by that factor (×60 for acetic acid, ×28 for ethylene). The value is now used as
  stored. `dh_rxn_ref` for IDAES is ReactionHeat × |ν_base|, because IDAES counts per
  unit of reaction extent; v0.3.0 also missed this factor when |ν_base| ≠ 1, as in
  22 conversion reactions of the DWSIM samples. All 157 sample reactions satisfy
  ReactionHeat = Σν·Δh_f·M / |ν_base| exactly. Without a stored value it falls back to the
  formation enthalpies. Examples: `esterification` reactor duty deviation 3345 % → −4.3 %,
  `ECflowsheet` reactor 2667 % → −1.4 %.
- **Two-phase feeds keep DWSIM's phase split.** A feed (including a cut unit's outlet
  that becomes a feed) with a DWSIM vapour fraction strictly between 0 and 1 is now
  fixed by that vapour fraction instead of its temperature. Near a bubble or dew point
  the phase split is far more sensitive to T than the bubble-point offset between two
  property implementations. `rt.fix_feed(vapor_fraction=...)` existed since 0.1.0 but
  was never generated. Its bubble/dew window bounds are removed. With smoothing, a
  vapour fraction just above 0 needs T slightly below the sharp bubble point, so those
  bounds made such feeds infeasible. The feed temperature is solved before the units
  are initialised. If that temperature lies more than 2 K from DWSIM's, the two models
  disagree about the phase state itself and the DWSIM temperature is kept (44 such feeds
  in the samples: 38 move less than 0.6 K, 2 move 1.0–1.6 K and
  4 move 5.7–412 K). If a model with
  two-phase feeds does not converge, `rt.solve()` and `validate()` retry with those feeds
  fixed at the DWSIM temperature. Examples: `ED_Flowsheet` cooler 521 % → −0.01 %,
  `ThermodynamicModels` cooler 440 % → 2.4 %.
- **VLE smoothing is actually applied.** IDAES declares its smoothing parameters as
  Params with a *default* value, which Pyomo stores sparsely, so
  `set_vle_smoothing()` changed none of them in v0.3.0. The documented flow-scaled
  $`\varepsilon = \max(10^{-4}F, 10^{-8})`$ for the complementarity formulation (cubic
  EoS) now takes effect, and the fallback attempt really restores IDAES' declared
  defaults.
- **Sharper SmoothVLE.** The temperature smoothing of the smooth VLE formulation
  (Ideal, NRTL, UNIQUAC, Wilson) goes from IDAES' 0.01 K / 0.0005 K to
  10⁻⁴ K / 5·10⁻⁶ K. At the bubble point the default puts the equilibrium temperature
  5 mK inside the two-phase window, which for a close-boiling or nearly pure stream is
  most of the window.

### Validation

Same machine, same settings, v0.3.0 then v0.3.1 over the 175 DWSIM sample files
([report](docs/validation-v0.3.1.md)): optimal terminations 63 → 67 with none lost;
files whose worst unit duty deviates by more than 100 % 8 → 0; files within 10 %
32 / 54 → 38 / 56; files within 1 K and 1 % flow 49 → 51.

### Added

- **Reference self-check.** `Conversion.reference_imbalance` lists converted units whose
  saved DWSIM streams do not close the mass balance (above 0.1 %; the two sides of a
  heat exchanger are checked separately). These are dynamic-simulation snapshots or
  unconverged recycles. The conversion notes say so, because deviations around such
  units measure the reference file, not the conversion. Example: the 110 K "deviation"
  in `Dynamic Simulation - Heat Exchanger` comes from a hot side whose saved outlet
  carries 5.6 % more mass than its inlet.
- A note when a heater brings a pure fluid to saturation: with (F, T, P, x) state
  variables its phase split is not determined, so the duty can differ from DWSIM.
- PyPI classifiers for Python 3.10–3.13.

## 0.3.0 · 2026-12-16

Operating maps (`sweep`, `grid_sweep`), isolated batch validation with acceptance
limits and HTML/CSV/JSON reports, and separate property packages for same-family
packages with different binary parameters. See the
[release notes](https://github.com/FelixJiashengFu/dwsim2idaes/releases/tag/v0.3.0).

## 0.2.0 · 2026-12-06

NRTL, UNIQUAC, Wilson and PR78; SRK crash fix in IDAES' cubic-root external
functions; multi-package flowsheets; ComponentSeparator, OrificePlate, Tank, Pipe and
Reactor_Conversion; optional Adjust/Spec translation; EO sensitivity and optimization.

## 0.1.0 · 2026-11-27

First release: read `.dwxmz`/`.dwxml`, convert Peng–Robinson, SRK and Raoult's-law
flowsheets into IDAES models, initialise without tearing, solve with IPOPT and compare
with the saved DWSIM results.

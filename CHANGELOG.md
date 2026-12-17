# Changelog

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

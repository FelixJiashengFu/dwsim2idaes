# Validation against the DWSIM sample flowsheets

## v0.3.1 · 2026-12-17

Same input set as [v0.3.0](validation-v0.3.md): 43 samples and 132 tests from
[DWSIM revision 1abf72d](https://github.com/DanWBR/dwsim/tree/1abf72d1b6b41d3e9a8cc770d3cc4e8fc76e5766/PlatformFiles/Common).
v0.3.0 and v0.3.1 were run one after the other on the same machine with the same settings,
so the two columns below differ only in the code.

[Full v0.3.1 results in JSON Lines](validation-v0.3.1.jsonl) · [v0.3.0 rerun on the same machine](validation-v0.3.0-rerun.jsonl) · [Runner](../validation/run_samples.py)

| | v0.3.0 | v0.3.1 |
|---|---:|---:|
| Models generated (without cuts) | 98 (12) | 98 (12) |
| Optimal solver termination (without cuts) | 63 (7) | **67** (7) |
| … of which ≤ 1 K and ≤ 1 % peak-normalized flow | 49 | 51 |
| Optimal files with a reported duty: worst duty deviation ≤ 1 % | 23 / 54 | 26 / 56 |
| … ≤ 10 % | 32 / 54 | 38 / 56 |
| … > 100 % | 8 | **0** |
| Iteration limit / infeasible / internal error / timeout | 19 / 10 / 1 / 5 | 15 / 5 / 1 / 10 |

Every file that reached an optimal point with v0.3.0 also does with v0.3.1 (0 lost). 4 more converge: `5.dwxmz`, `ACETONEPRODUCTION.dwxmz`, `ASGP_CoW2k18_160020109_modified.dwxmz`, `Natural Gas Processing Unit.dwxmz`. More files reach the time limit because a model with two-phase feeds that fails is solved a second time with those feeds fixed at their DWSIM temperature; these files did not converge in v0.3.0 either.

The duty deviation is the worst relative deviation over unit duties above 1 W. The temperature and flow
summary does not check duty, composition or trace outlets.

### Changes in files that converge with both versions

Files whose worst duty deviation changed by more than one percentage point or whose worst temperature
deviation changed by more than 0.05 K.

| file | worst duty dev. v0.3.0 | v0.3.1 | worst dT (K) v0.3.0 | v0.3.1 | cause |
|---|---:|---:|---:|---:|---|
| 104.dwxmz | 19.5% | 34.4% | 0.0076 | 0.00796 | saturated pure fluid, see below |
| DME1.dwxmz | 1,411% | 12.9% | 0.0822 | 0.0822 | reaction heat |
| ECflowsheet.dwxml | 2,667% | 39.5% | 11.7 | 11.7 | reaction heat |
| ED_Flowsheet.dwxmz | 521% | 0.00994% | 2.95e-10 | 2.95e-10 | two-phase feed |
| Flowsheet.dwxmz | 2,751% | 0.00166% | 15.6 | 7.08 | reaction heat; two-phase feed |
| Flowsheet2_ProductionOf10TPDOfAnilineFromNitrobenzeneAndHydrogen.dwxmz | 11,967% | 0.00467% | 0 | 0 | reaction heat |
| Flowsheet_VinylChlorideProductionComplete2.dwxmz | 73.9% | 1.67% | 0.000428 | 0.00104 | reaction heat |
| PSDflowsheet.dwxmz |  |  | 0.153 | 0.00016 | two-phase feed |
| Production_Of_N_Octane_From_Ethylene_And_I_Butane.dwxmz | 1,102% | 1.22% | 0.15 | 0.15 | reaction heat |
| ThermodynamicModels.dwxmz | 440% | 10.1% | 0 | 0 | two-phase feed |
| esterification.dwxmz | 3,345% | 4.27% | 0.313 | 0.313 | reaction heat |

`104.dwxmz` cools pure propane to its dew point. With temperature, pressure, flow and composition as state
variables the phase split of a saturated pure fluid is not determined, so the condenser duty depends on where
IPOPT stops; the converter now says so in its notes. An enthalpy-based state definition is on the roadmap.
`ECflowsheet.dwxml` keeps a 39 % deviation in the expander and heater around a recycle whose flash vapour
fraction differs between DWSIM's and IDAES' NRTL vapour-liquid equilibrium; the reactor itself is within 1.4 %.

### Saved results that do not close the mass balance

The converter now reports converted units whose saved DWSIM streams carry more than 0.1 % more or less mass
out than in (each side of a heat exchanger separately). Deviations around those units measure the reference file.

| file | units (relative mass gap) |
|---|---|
| Dynamic Simulation - Heat Exchanger.dwxmz | HE-012 (+5.55%) |
| EDFlowsheet.dwxmz | MIXER (-0.95%) |
| ED_Flowsheet.dwxmz | MIX-010 (-0.96%) |
| Extractive_Distillation_THF_Water.dwxmz | Cooler (-0.12%) |
| Flowsheet_VinylChlorideProductionComplete2.dwxmz | MIX-01 (-0.98%) |
| Gas_Processing_Plant.dwxmz | MIX-3 (-35.29%), Mix 2 (-3.28%) |
| Linde_Liquified_Natural_Gas_Production_Process.dwxmz | MIX-01 (+0.65%) |
| Methanol Synthesis by CO2 Hydrogenation.dwxmz | SPLT-057 (+0.90%) |
| Methanol_Synthesis_by_CO2_Hydrogenation.dwxmz | SPLT-057 (-0.17%) |
| PSD.dwxml | HE-01 (+0.29%) |
| PSD.dwxmz | VALV-012 (-3.55%) |
| Production_Of_N_Octane_From_Ethylene_And_I_Butane.dwxmz | Splitter (-10.00%), Expander (-0.25%) |
| THF_03.dwxmz | VALV-023 (+0.25%), HE-012 (+0.24%) |
| VARC_Cascade_direct.dwxmz | COMP-02 (-0.73%), MIX-01 (+0.73%) |
| collins_helium_liquefier.dwxmz | HE-01 (-0.95%), HE-05 (-0.85%), HE-03 (-0.52%), MIX-01 (+0.27%) |
| cs2.dwxmz | MIX-036 (-0.39%) |

### Reproduction

Linux x86_64, 2 workers, 120 s per file, Python 3.13.18, IDAES 2.14.0, Pyomo 6.11.0,
IDAES extensions 3.4.2 and IPOPT 3.13.2. The v0.3.0 published run used macOS arm64 with 4 workers,
which is why its counts (62 optimal, 9 timeouts) differ from the v0.3.0 column above.

```bash
python validation/run_samples.py /path/to/dwsim/PlatformFiles/Common --jobs 2 --timeout 120 --out rerun.md
```

### Per-file results (v0.3.1)

Columns: units converted / cut; worst absolute temperature deviation (K), worst relative
flow deviation (normalized by peak reference flow), worst vapour-fraction deviation over calculated streams, worst relative
deviation of duties above 1 W in magnitude. Only optimal solutions show deviations.

| file | mode | units / cut | model | status | max dT (K) | max dF | max dvf | max duty dev |
|---|---|---|---|---|---|---|---|---|
| 104.dwxmz | strict | 6 / 0 | Ideal | optimal | 0.00796 | 0.00% | 0.999 | 34.37% |
| Dynamic Simulation - Heat Exchanger.dwxmz | strict | 5 / 0 | PR | optimal | 110 | 0.53% | 0 | 30.78% |
| ECflowsheet.dwxml | strict | 8 / 0 | NRTL | optimal | 11.7 | 1.59% | 0.0289 | 39.47% |
| esterification.dwxmz | strict | 3 / 0 | NRTL | optimal | 0.313 | 0.00% | 0 | 4.27% |
| heating and cooling.dwxmz | strict | 4 / 0 | PR | optimal | 0.0319 | 0.00% | 0.23 | 21.12% |
| heating and cooling_backup.dwxmz | strict | 4 / 0 | PR | optimal | 1.32 | 0.00% | 0.231 | 20.30% |
| Humid Air.dwxml | strict | 1 / 0 | PR | optimal | 7.41e-08 | 0.00% | 0 | 0.00% |
| 1.dwxmz | cut | 2 / 2 | PR | optimal | 1.86e-07 | 0.01% | 0 | 0.01% |
| 5.dwxmz | cut | 1 / 2 | PR | optimal | 1.45e-06 | 0.04% | 1.75e-06 |  |
| 99.dwxmz | cut | 3 / 2 | Ideal | optimal | 0.00364 | 0.00% | 0.433 | 20.13% |
| ACETONEPRODUCTION.dwxmz | cut | 2 / 4 | PR | optimal | 0.211 | 0.00% | 1.9e-06 |  |
| ASGP_CoW2k18_160020109_modified.dwxmz | cut | 14 / 5 | PR | optimal | 124 | 39.29% | 0 | 84.12% |
| Benzene_Cyclohexane.dwxmz | cut | 2 / 2 | PR | optimal | 6.59e-08 | 0.00% | 0 | 0.00% |
| braytonflowsheet.dwxmz | cut | 12 / 1 | Ideal | optimal | 2.65 | 0.00% | 0 | 6.41% |
| collins_helium_liquefier.dwxmz | cut | 20 / 2 | Ideal | optimal | 1.77 | 2.87% | 0 | 3.03% |
| compression and expansion.dwxmz | cut | 6 / 2 | PR | optimal | 0.147 | 0.00% | 0 | 0.20% |
| Dioxane_v3_24_04_2018.dwxmz | cut | 1 / 3 | Ideal | optimal | 0.0792 | 0.00% | 0 |  |
| DMC_Methanol_Phenol_backup.dwxmz | cut | 2 / 2 | SRK | optimal | 4.95e-05 | 0.00% | 0 | 0.00% |
| DMC_Production.dwxmz | cut | 3 / 2 | UNIQUAC | optimal | 22.1 | 0.00% | 0.023 | 4.06% |
| DME1.dwxmz | cut | 7 / 2 | PR | optimal | 0.0822 | 0.01% | 0.000221 | 12.94% |
| dme_chandravidhan.dwxmz | cut | 9 / 4 | Ideal | optimal | 0.824 | 0.00% | 0.185 | 34.02% |
| DWSIM_flowsheet.dwxmz | cut | 8 / 5 | PR | optimal | 26.4 | 0.00% | 7.74e-07 | 17.38% |
| Dynamic Simulation - PFR.dwxmz | cut | 2 / 1 | Ideal | optimal | 2.7e-05 | 0.00% | 2.6e-08 |  |
| ED_Flowsheet.dwxmz | cut | 2 / 2 | Ideal | optimal | 2.95e-10 | 0.97% | 0 | 0.01% |
| EDFlowsheet.dwxmz | cut | 2 / 2 | Ideal | optimal | 0.000104 | 0.97% | 0 | 0.00% |
| EL_FINAL_Paritosh.dwxmz | cut | 1 / 2 | Ideal | optimal | 0.00544 | 0.04% | 0 |  |
| Energy_Efficient_Hybrid_Separation_Process.dwxmz | cut | 4 / 4 | UNIQUAC | optimal | 0.00669 | 0.00% | 0.0129 | 19.05% |
| ETFO_ethanol_sheet.dwxmz | cut | 2 / 2 | UNIQUAC | optimal | 5.12e-07 | 0.00% | 0 | 0.00% |
| EthanolFinal.dwxmz | cut | 4 / 2 | NRTL | optimal | 0.468 | 0.00% | 0.000253 | 0.00% |
| Ethyleneglycol.dwxmz | cut | 2 / 2 | Ideal | optimal | 4.17e-06 | 0.00% | 2.1e-09 | 0.00% |
| Extractive Distillation.dwxmz | cut | 1 / 2 | NRTL | optimal | 0.000244 | 0.00% | 0 | 0.11% |
| Extractive_Distillation_benzene_Ethanol.dwxmz | cut | 2 / 2 | UNIQUAC | optimal | 1.78e-05 | 0.00% | 0 | 0.01% |
| Extractive_Distillation_Ethanol_THF.dwxmz | cut | 1 / 2 | UNIQUAC | optimal | 0 | 0.00% | 0 | 1.68% |
| Extractive_Distillation_of_N_butane_and_1_butene.dwxmz | cut | 5 / 2 | UNIQUAC | optimal | 0.0214 | 0.00% | 1.2e-09 | 20.39% |
| Extractive_Distillation_THF_Water.dwxmz | cut | 2 / 2 | NRTL | optimal | 2.05e-07 | 0.12% | 0 | 0.12% |
| Flowsheet.dwxmz | cut | 6 / 3 | PR | optimal | 7.08 | 0.02% | 2.16e-10 | 0.00% |
| Flowsheet2_ProductionOf10TPDOfAnilineFromNitrobenzeneAndHydrogen.dwxmz | cut | 2 / 1 | PR | optimal | 0 | 0.00% | 1.09e-07 | 0.00% |
| Flowsheet_DryMethaneReformingProcess.dwxmz | cut | 3 / 1 | Ideal | optimal | 0 | 0.00% | 0 | 0.00% |
| Flowsheet_EffectOfDistillationColumnSequenceOnSeparationOfCompounds.dwxmz | cut | 1 / 4 | Ideal | optimal | 0 | 0.00% | 0 |  |
| Flowsheet_PSD.dwxmz | cut | 2 / 2 | NRTL | optimal | 0.025 | 0.00% | 4.34e-11 | 1.41% |
| Flowsheet_PSD_Water_Cyclohexane.dwxmz | cut | 3 / 2 | Ideal | optimal | 0.00837 | 0.00% | 5.82e-14 | 0.01% |
| Flowsheet_VinylChlorideProductionComplete2.dwxmz | cut | 2 / 1 | Ideal | optimal | 0.00104 | 0.99% | 0.000237 | 1.67% |
| GLYCOL.dwxmz | cut | 9 / 3 | NRTL | optimal | 1.19 | 0.10% | 0.00813 | 0.00% |
| IPA1.dwxmz | cut | 4 / 3 | PR | optimal | 0.00193 | 0.00% | 1.11e-05 | 0.00% |
| ISOBUTANOLFINAL.dwxmz | cut | 4 / 4 | NRTL | optimal | 0.599 | 0.00% | 0.00104 |  |
| Linde_Liquified_Natural_Gas_Production_Process.dwxmz | cut | 4 / 3 | SRK | optimal | 0.138 | 0.65% | 0 | 0.61% |
| MethanolDistillation.dwxmz | cut | 2 / 1 | Ideal | optimal | 0 | 0.00% | 0 | 0.12% |
| MMA_Water_Separation.dwxmz | cut | 2 / 3 | UNIQUAC | optimal | 0.0851 | 0.00% | 0.000452 | 0.00% |
| N.dwxmz | cut | 3 / 2 | Ideal | optimal | 17.2 | 0.00% | 0 | 0.01% |
| Natural Gas Processing Unit.dwxmz | cut | 10 / 3 | PR | optimal | 23.3 | 4.19% | 0.0159 | 28.65% |
| Neat_Operation_Methanol_Water.dwxmz | cut | 1 / 2 | UNIQUAC | optimal | 0 | 0.00% | 0 |  |
| p.dwxmz | cut | 1 / 2 | Ideal | optimal | 0.0124 | 0.08% | 0 |  |
| Pervaporation.dwxmz | cut | 1 / 2 | UNIQUAC | optimal | 0 | 0.00% | 0 | 5.05% |
| Pressure_Swing_Distillation_of_ACN_Water_System.dwxmz | cut | 3 / 2 | Ideal | optimal | 0.0847 | 0.00% | 0.000262 | 14.61% |
| Production_Of_N_Octane_From_Ethylene_And_I_Butane.dwxmz | cut | 7 / 1 | PR | optimal | 0.15 | 0.04% | 0.000132 | 1.22% |
| propene_simulation.dwxmz | cut | 2 / 3 | SRK | optimal | 0.00945 | 0.00% | 0 | 10.17% |
| PSD.dwxmz | cut | 2 / 2 | NRTL | optimal | 0.304 | 3.50% | 0.00224 | 1.06% |
| PSDflowsheet.dwxmz | cut | 1 / 2 | PR | optimal | 0.00016 | 0.00% | 1.88e-10 |  |
| PSDOfEthanolwaterMixture.dwxmz | cut | 3 / 2 | Ideal | optimal | 0.0402 | 0.00% | 1.18e-06 | 0.02% |
| psdvrvikram.dwxmz | cut | 11 / 2 | Ideal | optimal | 20.1 | 0.00% | 0.593 | 2.48% |
| PW_PSD.dwxmz | cut | 1 / 2 | NRTL | optimal | 2.3e-10 | 0.00% | 0 |  |
| PyridineandWater_Separation.dwxmz | cut | 4 / 2 | UNIQUAC | optimal | 0.161 | 0.00% | 1.69e-11 | 1.04% |
| SulphurTrioxideProduction.dwxmz | cut | 4 / 2 | Ideal | optimal | 0 | 0.00% | 0 | 0.13% |
| TEG.dwxmz | cut | 5 / 2 | PR | optimal | 2.25 | 0.00% | 0.00171 | 25.10% |
| ThermodynamicModels.dwxmz | cut | 4 / 2 | Ideal | optimal | 0 | 0.00% | 6.5e-11 | 10.11% |
| VARC_Cascade_direct.dwxmz | cut | 3 / 5 | PR | optimal | 14.7 | 0.73% | 0 | 37.88% |
| xylenerigorous.dwxmz | cut | 5 / 4 | NRTL | optimal | 5.61e-05 | 0.00% | 0.166 | 0.93% |
| Allyl_chloride_process.dwxmz | strict | 7 / 0 | Ideal | maxIterations |  |  |  |  |
| Carbon Combustion.dwxml | strict | 2 / 0 | Ideal | internalSolverError |  |  |  |  |
| Cavett's Problem.dwxmz | strict | 12 / 0 | PR | timeout after 120 s |  |  |  |  |
| cs2.dwxmz | strict | 11 / 0 | SRK | maxIterations |  |  |  |  |
| Liquid Phase Viscosity Override Script.dwxmz | strict | 1 / 0 | PR | infeasible |  |  |  |  |
| acetaldehyde12.dwxmz | cut | 13 / 4 | NRTL | maxIterations |  |  |  |  |
| AceticAcidProduction.dwxmz | cut | 11 / 2 | Ideal | infeasible |  |  |  |  |
| Alkylation.dwxmz | cut | 12 / 5 | Ideal | maxIterations |  |  |  |  |
| Biodiesel Production.dwxmz | cut | 12 / 3 | NRTL | maxIterations |  |  |  |  |
| C3MR.dwxmz | cut | 35 / 10 | PR | timeout after 120 s |  |  |  |  |
| chlorobenzene01.dwxmz | cut | 4 / 2 | NRTL | maxIterations |  |  |  |  |
| Cooling_Benzene_Heating_Methane.dwxmz | cut | 3 / 2 | Ideal | infeasible |  |  |  |  |
| DWSIMGlucose.dwxmz | cut | 7 / 2 | NRTL | maxIterations |  |  |  |  |
| Dynamic Simulation - CSTR.dwxmz | cut | 2 / 1 | UNIQUAC | infeasible |  |  |  |  |
| Electrolysis Cell with ExcelUO.dwxmz | cut | 1 / 1 | Ideal | infeasible |  |  |  |  |
| Gas_Processing_Plant.dwxmz | cut | 29 / 6 | PR | timeout after 120 s |  |  |  |  |
| Methanol Synthesis by CO2 Hydrogenation.dwxmz | cut | 18 / 5 | PR | timeout after 120 s |  |  |  |  |
| Methanol_Synthesis_by_CO2_Hydrogenation.dwxmz | cut | 20 / 3 | PR | timeout after 120 s |  |  |  |  |
| Methanolsynthesis.dwxmz | cut | 16 / 1 | PR | maxIterations |  |  |  |  |
| Natural Gas Processing Unit with Turbo-Expansion (Classic UI - Windows only).dwxmz | cut | 32 / 5 | PR | timeout after 120 s |  |  |  |  |
| Natural_Gas_Dehydration_using_Triethylene_Glycol.dwxmz | cut | 13 / 2 | PR | timeout after 120 s |  |  |  |  |
| NaturalGasProcessing.dwxmz | cut | 14 / 4 | PR | timeout after 120 s |  |  |  |  |
| NG_SWEETENING.dwxmz | cut | 22 / 8 | PR | timeout after 120 s |  |  |  |  |
| Preparation_of_Acetic_Acid_by_oxidation_of_Acetaldehyde.dwxmz | cut | 7 / 3 | PR | maxIterations |  |  |  |  |
| ProductionOfVinylChloride.dwxmz | cut | 5 / 2 | SRK | maxIterations |  |  |  |  |
| PSD.dwxml | cut | 4 / 3 | NRTL | maxIterations |  |  |  |  |
| StyreneProduction.dwxmz | cut | 10 / 5 | PR | maxIterations |  |  |  |  |
| TEALARCPLANT1.dwxmz | cut | 40 / 5 | PR | maxIterations |  |  |  |  |
| THF_03.dwxmz | cut | 4 / 2 | PR | maxIterations |  |  |  |  |
| Turton_Design_For_Production_Of_Acetone.dwxmz | cut | 7 / 3 | UNIQUAC | maxIterations |  |  |  |  |
| Urea_Snamprogetti.dwxmz | cut | 41 / 4 | PR | timeout after 120 s |  |  |  |  |

## Files that could not be converted

| reason | files |
|---|---|
| the flowsheet contains no supported unit operation | 30 |
| property package 'UNIFAC' is not supported yet | 12 |
| property package 'ChaoSeader' is not supported yet | 5 |
| property package 'SteamTables' is not supported yet | 3 |
| compound 'Carbon' | 2 |
| property package 'MODFAC' is not supported yet | 2 |
| property package 'PRSV2' is not supported yet | 2 |
| stream '5' has no calculated state in the file | 1 |
| property package 'CoolPropIncompressibleMixture' is not supported yet | 1 |
| compound 'PSE_3165_2' is a petroleum fraction / hypothetical; not supported yet | 1 |
| no unit operation is left to convert | 1 |
| Vessel 'Gas-Liquid Searator' | 1 |
| stream 'MSTR-3' has no calculated state in the file | 1 |
| compound 'Sodium Chloride' | 1 |
| compound 'Lithium Bromide' | 1 |
| stream 'Dummy stream' has no calculated state in the file | 1 |
| stream 'Reactor Output 2' has no calculated state in the file | 1 |
| property package 'CoolProp' is not supported yet | 1 |
| stream 'MSTR-007' has no calculated state in the file | 1 |
| stream 'MSTR-017' has no calculated state in the file | 1 |
| property package 'GraysonStreed' is not supported yet | 1 |
| stream 'No Outlet' has no calculated state in the file | 1 |
| property package 'PRSV2VL' is not supported yet | 1 |
| property package 'LKP' is not supported yet | 1 |
| stream 'MSTR-030' has no calculated state in the file | 1 |
| compound 'Sodium Hydroxide' | 1 |
| compound 'dibutyl phthalate' | 1 |
| stream 'S-15' has no calculated state in the file | 1 |

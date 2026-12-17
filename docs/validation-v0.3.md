# Validation against the DWSIM sample flowsheets

## v0.3.0 · 2026-12-16

The input set comprises 43 samples and 132 tests from
[DWSIM revision 1abf72d](https://github.com/DanWBR/dwsim/tree/1abf72d1b6b41d3e9a8cc770d3cc4e8fc76e5766/PlatformFiles/Common).
Each download matched its Git blob hash. The 175 filenames also match the
[historical log](validation.jsonl). Differences between runs may include
changes to inputs, hardware, dependencies and time budgets.

[Full results in JSON Lines](validation-v0.3.jsonl) · [Runner](../validation/run_samples.py)

| Step | Without cuts | With cuts | Total |
|---|---:|---:|---:|
| Model generated and Python syntax checked | 12 | 86 | 98 |
| Optimal solver termination | 7 | 55 | 62 |

All 175 files parsed. The remaining 77 had no convertible model under the requested settings.
Of the 98 models, 19 reached the iteration limit, 9 timed out, 6 were reported
infeasible and 2 returned an internal solver error. A cut turns the removed
unit's outlets into fixed feeds and restricts the comparison to the retained sections.

48 of the 62 optimal results had a maximum temperature deviation at most 1 K
and a maximum peak-normalized flow deviation at most 1% over non-negligible
calculated streams. This two-metric summary does not check duty, composition
or trace outlets. The CLI flow limit also checks trace outlets.

### Reproduction

The run used macOS arm64, Python 3.12.16, IDAES 2.14.0, Pyomo 6.11.0,
IDAES extensions 3.4.2 and IPOPT 3.13.2. Run from a checkout with the
dependencies installed, using the DWSIM revision linked above.

```bash
python validation/run_samples.py /path/to/dwsim/PlatformFiles/Common --jobs 4 --timeout 120 --out rerun.md
```

Each worker tried strict conversion first, then allowed cuts if necessary.
The timeout covers startup, conversion, initialization and the solve.
A separate conversion-only pass compiled all generated scripts. For the
nine timed-out workers, the conversion metadata comes from that pass.
Their solver status remains timeout. Deviations compare the solved model
with values saved in each file. DWSIM itself was not rerun.

### Cavett follow-up

The historical log includes an optimal result for Cavett's Problem. In this run the case timed out. With a 300 s limit in isolation, all 12 units initialized but IPOPT reached its iteration limit after 128.2 s. A separate 150-iteration trial with an adaptive barrier also hit its limit. The generated equations for this file match v0.2.0. The earlier result has not been reproduced here. The tables retain the original batch outcome.

### Recorded outcomes

- input files: 175
- per-file timeout: 120 s (9 timeouts), 4 workers
- convertible: 98 (12 without cutting anything)
- solved to an optimal point: 62 of 98

Columns: units converted / cut; worst absolute temperature deviation (K), worst relative
flow deviation (normalized by peak reference flow), worst vapour-fraction deviation over calculated streams, worst relative
deviation of duties above 1 W in magnitude. Only optimal solutions show deviations.

| file | mode | units / cut | model | status | max dT (K) | max dF | max dvf | max duty dev |
|---|---|---|---|---|---|---|---|---|
| 104.dwxmz | strict | 6 / 0 | Ideal | optimal | 0.0076 | 0.00% | 0.61 | 20.34% |
| Dynamic Simulation - Heat Exchanger.dwxmz | strict | 5 / 0 | PR | optimal | 110 | 0.53% | 0 | 30.78% |
| ECflowsheet.dwxml | strict | 8 / 0 | NRTL | optimal | 11.7 | 1.59% | 0.0289 | 2667.14% |
| esterification.dwxmz | strict | 3 / 0 | NRTL | optimal | 0.313 | 0.00% | 0 | 3344.88% |
| heating and cooling.dwxmz | strict | 4 / 0 | PR | optimal | 0.0319 | 0.00% | 0.23 | 21.12% |
| heating and cooling_backup.dwxmz | strict | 4 / 0 | PR | optimal | 1.32 | 0.00% | 0.231 | 20.30% |
| Humid Air.dwxml | strict | 1 / 0 | PR | optimal | 4.6e-08 | 0.00% | 0 | 0.10% |
| 1.dwxmz | cut | 2 / 2 | PR | optimal | 1.86e-07 | 0.01% | 0 | 0.01% |
| 5.dwxmz | cut | 1 / 2 | PR | optimal | 6.33e-05 | 0.04% | 0.0237 |  |
| 99.dwxmz | cut | 3 / 2 | Ideal | optimal | 0.00364 | 0.00% | 0.528 | 23.56% |
| Benzene_Cyclohexane.dwxmz | cut | 2 / 2 | PR | optimal | 6.72e-08 | 0.00% | 0 | 0.00% |
| braytonflowsheet.dwxmz | cut | 12 / 1 | Ideal | optimal | 2.65 | 0.00% | 0 | 6.41% |
| collins_helium_liquefier.dwxmz | cut | 20 / 2 | Ideal | optimal | 1.77 | 2.87% | 0 | 3.03% |
| compression and expansion.dwxmz | cut | 6 / 2 | PR | optimal | 0.147 | 0.00% | 0 | 0.20% |
| Dioxane_v3_24_04_2018.dwxmz | cut | 1 / 3 | Ideal | optimal | 0.0792 | 0.00% | 0 |  |
| DMC_Methanol_Phenol_backup.dwxmz | cut | 2 / 2 | SRK | optimal | 4.95e-05 | 0.00% | 0 | 0.00% |
| DMC_Production.dwxmz | cut | 3 / 2 | UNIQUAC | optimal | 22.1 | 0.00% | 0.0234 | 4.06% |
| DME1.dwxmz | cut | 7 / 2 | PR | optimal | 0.0822 | 0.01% | 0.000221 | 1411.21% |
| dme_chandravidhan.dwxmz | cut | 9 / 4 | Ideal | optimal | 0.824 | 0.00% | 0.185 | 34.02% |
| DWSIM_flowsheet.dwxmz | cut | 8 / 5 | PR | optimal | 26.4 | 0.00% | 7.81e-07 | 17.38% |
| Dynamic Simulation - PFR.dwxmz | cut | 2 / 1 | Ideal | optimal | 2.81e-06 | 0.00% | 4.8e-07 |  |
| ED_Flowsheet.dwxmz | cut | 2 / 2 | Ideal | optimal | 2.95e-10 | 0.97% | 2.48e-07 | 520.55% |
| EDFlowsheet.dwxmz | cut | 2 / 2 | Ideal | optimal | 0.000104 | 0.97% | 0 | 0.00% |
| EL_FINAL_Paritosh.dwxmz | cut | 1 / 2 | Ideal | optimal | 0.00544 | 0.04% | 0 |  |
| Energy_Efficient_Hybrid_Separation_Process.dwxmz | cut | 4 / 4 | UNIQUAC | optimal | 0.00669 | 0.00% | 0.0129 | 19.05% |
| ETFO_ethanol_sheet.dwxmz | cut | 2 / 2 | UNIQUAC | optimal | 5.12e-07 | 0.00% | 0 | 0.00% |
| EthanolFinal.dwxmz | cut | 4 / 2 | NRTL | optimal | 0.468 | 0.00% | 0.000254 | 0.00% |
| Ethyleneglycol.dwxmz | cut | 2 / 2 | Ideal | optimal | 4.17e-06 | 0.00% | 2.1e-09 | 0.00% |
| Extractive Distillation.dwxmz | cut | 1 / 2 | NRTL | optimal | 0.000244 | 0.00% | 0 | 0.11% |
| Extractive_Distillation_benzene_Ethanol.dwxmz | cut | 2 / 2 | UNIQUAC | optimal | 1.78e-05 | 0.00% | 0 | 0.01% |
| Extractive_Distillation_Ethanol_THF.dwxmz | cut | 1 / 2 | UNIQUAC | optimal | 0 | 0.00% | 0 | 1.68% |
| Extractive_Distillation_of_N_butane_and_1_butene.dwxmz | cut | 5 / 2 | UNIQUAC | optimal | 0.0214 | 0.00% | 1.2e-09 | 20.39% |
| Extractive_Distillation_THF_Water.dwxmz | cut | 2 / 2 | NRTL | optimal | 2.05e-07 | 0.12% | 0 | 0.12% |
| Flowsheet.dwxmz | cut | 6 / 3 | PR | optimal | 15.6 | 0.02% | 1.95e-07 | 2751.32% |
| Flowsheet2_ProductionOf10TPDOfAnilineFromNitrobenzeneAndHydrogen.dwxmz | cut | 2 / 1 | PR | optimal | 0 | 0.00% | 1.09e-07 | 11966.84% |
| Flowsheet_DryMethaneReformingProcess.dwxmz | cut | 3 / 1 | Ideal | optimal | 0 | 0.00% | 0 | 0.00% |
| Flowsheet_EffectOfDistillationColumnSequenceOnSeparationOfCompounds.dwxmz | cut | 1 / 4 | Ideal | optimal | 0 | 0.00% | 0 |  |
| Flowsheet_PSD.dwxmz | cut | 2 / 2 | NRTL | optimal | 0.025 | 0.00% | 4.35e-07 | 1.41% |
| Flowsheet_PSD_Water_Cyclohexane.dwxmz | cut | 3 / 2 | Ideal | optimal | 0.00837 | 0.00% | 2.65e-10 | 0.12% |
| Flowsheet_VinylChlorideProductionComplete2.dwxmz | cut | 2 / 1 | Ideal | optimal | 0.000428 | 0.99% | 0.0472 | 73.91% |
| GLYCOL.dwxmz | cut | 9 / 3 | NRTL | optimal | 1.19 | 0.31% | 0.00811 | 0.01% |
| IPA1.dwxmz | cut | 4 / 3 | PR | optimal | 0.00193 | 0.00% | 1.11e-05 | 0.00% |
| ISOBUTANOLFINAL.dwxmz | cut | 4 / 4 | NRTL | optimal | 0.599 | 0.00% | 0.00104 |  |
| Linde_Liquified_Natural_Gas_Production_Process.dwxmz | cut | 4 / 3 | SRK | optimal | 0.138 | 0.65% | 0 | 0.61% |
| MethanolDistillation.dwxmz | cut | 2 / 1 | Ideal | optimal | 0 | 0.00% | 0 | 0.12% |
| MMA_Water_Separation.dwxmz | cut | 2 / 3 | UNIQUAC | optimal | 0.0852 | 0.00% | 0.000451 | 0.00% |
| N.dwxmz | cut | 3 / 2 | Ideal | optimal | 17.2 | 0.00% | 0 | 0.01% |
| Neat_Operation_Methanol_Water.dwxmz | cut | 1 / 2 | UNIQUAC | optimal | 0 | 0.00% | 0 |  |
| p.dwxmz | cut | 1 / 2 | Ideal | optimal | 0.0124 | 0.08% | 0 |  |
| Pervaporation.dwxmz | cut | 1 / 2 | UNIQUAC | optimal | 0 | 0.00% | 0 | 5.05% |
| Pressure_Swing_Distillation_of_ACN_Water_System.dwxmz | cut | 3 / 2 | Ideal | optimal | 0.0847 | 0.00% | 0.000264 | 14.61% |
| propene_simulation.dwxmz | cut | 2 / 3 | SRK | optimal | 0.00945 | 0.00% | 0 | 10.17% |
| PSD.dwxmz | cut | 2 / 2 | NRTL | optimal | 0.304 | 3.50% | 0.0048 | 1.06% |
| PSDflowsheet.dwxmz | cut | 1 / 2 | PR | optimal | 0.153 | 0.00% | 1.87e-10 |  |
| PSDOfEthanolwaterMixture.dwxmz | cut | 3 / 2 | Ideal | optimal | 0.0402 | 0.00% | 1.18e-06 | 0.02% |
| psdvrvikram.dwxmz | cut | 11 / 2 | Ideal | optimal | 20.1 | 0.00% | 0.616 | 2.48% |
| PW_PSD.dwxmz | cut | 1 / 2 | NRTL | optimal | 2.3e-10 | 0.00% | 0 |  |
| PyridineandWater_Separation.dwxmz | cut | 4 / 2 | UNIQUAC | optimal | 0.161 | 0.00% | 1.67e-07 | 1.04% |
| SulphurTrioxideProduction.dwxmz | cut | 4 / 2 | Ideal | optimal | 0 | 0.00% | 0 | 0.13% |
| TEG.dwxmz | cut | 5 / 2 | PR | optimal | 2.25 | 0.00% | 0.00171 | 25.10% |
| ThermodynamicModels.dwxmz | cut | 4 / 2 | Ideal | optimal | 0 | 0.00% | 6.5e-11 | 439.99% |
| VARC_Cascade_direct.dwxmz | cut | 3 / 5 | PR | optimal | 14.7 | 0.73% | 0 | 37.88% |
| Allyl_chloride_process.dwxmz | strict | 7 / 0 | Ideal | maxIterations |  |  |  |  |
| Carbon Combustion.dwxml | strict | 2 / 0 | Ideal | internalSolverError |  |  |  |  |
| Cavett's Problem.dwxmz | strict | 12 / 0 | PR | timeout after 120 s |  |  |  |  |
| cs2.dwxmz | strict | 11 / 0 | SRK | maxIterations |  |  |  |  |
| Liquid Phase Viscosity Override Script.dwxmz | strict | 1 / 0 | PR | infeasible |  |  |  |  |
| acetaldehyde12.dwxmz | cut | 13 / 4 | NRTL | maxIterations |  |  |  |  |
| AceticAcidProduction.dwxmz | cut | 11 / 2 | Ideal | infeasible |  |  |  |  |
| ACETONEPRODUCTION.dwxmz | cut | 2 / 4 | PR | infeasible |  |  |  |  |
| Alkylation.dwxmz | cut | 12 / 5 | Ideal | maxIterations |  |  |  |  |
| ASGP_CoW2k18_160020109_modified.dwxmz | cut | 14 / 5 | PR | maxIterations |  |  |  |  |
| Biodiesel Production.dwxmz | cut | 12 / 3 | NRTL | timeout after 120 s |  |  |  |  |
| C3MR.dwxmz | cut | 35 / 10 | PR | maxIterations |  |  |  |  |
| chlorobenzene01.dwxmz | cut | 4 / 2 | NRTL | maxIterations |  |  |  |  |
| Cooling_Benzene_Heating_Methane.dwxmz | cut | 3 / 2 | Ideal | maxIterations |  |  |  |  |
| DWSIMGlucose.dwxmz | cut | 7 / 2 | NRTL | maxIterations |  |  |  |  |
| Dynamic Simulation - CSTR.dwxmz | cut | 2 / 1 | UNIQUAC | infeasible |  |  |  |  |
| Electrolysis Cell with ExcelUO.dwxmz | cut | 1 / 1 | Ideal | infeasible |  |  |  |  |
| Gas_Processing_Plant.dwxmz | cut | 29 / 6 | PR | timeout after 120 s |  |  |  |  |
| Methanol Synthesis by CO2 Hydrogenation.dwxmz | cut | 18 / 5 | PR | timeout after 120 s |  |  |  |  |
| Methanol_Synthesis_by_CO2_Hydrogenation.dwxmz | cut | 20 / 3 | PR | timeout after 120 s |  |  |  |  |
| Methanolsynthesis.dwxmz | cut | 16 / 1 | PR | maxIterations |  |  |  |  |
| Natural Gas Processing Unit with Turbo-Expansion (Classic UI - Windows only).dwxmz | cut | 32 / 5 | PR | timeout after 120 s |  |  |  |  |
| Natural Gas Processing Unit.dwxmz | cut | 10 / 3 | PR | infeasible |  |  |  |  |
| Natural_Gas_Dehydration_using_Triethylene_Glycol.dwxmz | cut | 13 / 2 | PR | timeout after 120 s |  |  |  |  |
| NaturalGasProcessing.dwxmz | cut | 14 / 4 | PR | internalSolverError |  |  |  |  |
| NG_SWEETENING.dwxmz | cut | 22 / 8 | PR | timeout after 120 s |  |  |  |  |
| Preparation_of_Acetic_Acid_by_oxidation_of_Acetaldehyde.dwxmz | cut | 7 / 3 | PR | maxIterations |  |  |  |  |
| Production_Of_N_Octane_From_Ethylene_And_I_Butane.dwxmz | cut | 7 / 1 | PR | maxIterations |  |  |  |  |
| ProductionOfVinylChloride.dwxmz | cut | 5 / 2 | SRK | maxIterations |  |  |  |  |
| PSD.dwxml | cut | 4 / 3 | NRTL | maxIterations |  |  |  |  |
| StyreneProduction.dwxmz | cut | 10 / 5 | PR | maxIterations |  |  |  |  |
| TEALARCPLANT1.dwxmz | cut | 40 / 5 | PR | maxIterations |  |  |  |  |
| THF_03.dwxmz | cut | 4 / 2 | PR | maxIterations |  |  |  |  |
| Turton_Design_For_Production_Of_Acetone.dwxmz | cut | 7 / 3 | UNIQUAC | maxIterations |  |  |  |  |
| Urea_Snamprogetti.dwxmz | cut | 41 / 4 | PR | timeout after 120 s |  |  |  |  |
| xylenerigorous.dwxmz | cut | 5 / 4 | NRTL | maxIterations |  |  |  |  |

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

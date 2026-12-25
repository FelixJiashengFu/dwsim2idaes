# Validation against the DWSIM sample flowsheets

## v0.4.0 · 2026-12-25

The same 175 files as before (43 samples and 132 tests from
[DWSIM revision 1abf72d](https://github.com/DanWBR/dwsim/tree/1abf72d1b6b41d3e9a8cc770d3cc4e8fc76e5766/PlatformFiles/Common)), converted
strictly if possible and otherwise with `--cut-unsupported`, with 120 s per file. 0.4.0 ran on GitHub's `ubuntu-24.04` runners
([run](https://github.com/FelixJiashengFu/dwsim2idaes/actions/runs/51774565783)); 0.3.1 stands for its [published results](validation-v0.3.1.md). A repeat of 0.3.1 on these
runners converged the same 67 files with the same deviations; three files that had reached the time limit reached the iteration limit instead.

[Full results in JSON Lines](validation-v0.4.0.jsonl) · [Runner](../validation/run_samples.py) · [Workflow](../.github/workflows/validation.yml)

| | 0.3.1 | 0.4.0 |
|---|---:|---:|
| Models generated (without cutting anything) | 98 (12) | **131** (80) |
| Optimal solver termination (without cuts) | 67 (7) | **120** (76) |
| ... of which within 1 K and 1 % of the largest flow | 51 | 93 |
| Worst duty deviation within 1 % | 26 of 56 | 65 of 109 |
| ... within 10 % | 38 of 56 | 91 of 109 |
| ... above 100 % | 0 | 4 |
| Time limit of 120 s reached | 10 | 7 |

Lost against 0.3.1: `ASGP_CoW2k18_160020109_modified.dwxmz` (optimal in 118 s, 0.0273 K when the limit is 400 s).

A second run of the same code with 400 s per file ([run](https://github.com/FelixJiashengFu/dwsim2idaes/actions/runs/51774568188)) also converged 120 files. The two runs agree on every file but two:
`ASGP_CoW2k18_160020109_modified.dwxmz` needs more than 120 s, and `Turton_Design_For_Production_Of_Acetone.dwxmz` converged in the first
run and ended with a solver error in the second. Whether Turton converges depends on the machine; 0.3.1 did not solve it.

**How to read this.** "Optimal" means that the solver converged. The deviations compare the solution with the results DWSIM saved in the
file; they also contain errors of the file, for example recycles saved before they converged. 0.3.1 cut out every column and froze its
products at the DWSIM values, which compares nothing; 0.4.0 solves the columns, so some deviations became visible that were hidden before.
Most ChemSep columns have K-values calibrated to their stored profile, so their stage compositions agree by construction; the duties do not.

After every solve each vapour-liquid state is flashed again independently of the solver: 545 states were checked
and none was contradicted.

### Solved, but far from the stored results

Files with more than 5 K, 5 % of the largest flow or 10 % of a duty (above 1 W).

| file | max dT (K) | max dF | worst duty | dT in 0.3.1 (K) | cause |
|---|---:|---:|---:|---:|---|
| Alkylation.dwxmz | 4.43 | 0.00% | 18.08% | - | several solutions; the temperature of two distillates depends on a hydrogen trace of 4e-6 that the column model leaves out |
| BTX.dwxmz | 4 | 3.47% | 146.73% | - | coupled columns end in another internal state than the stored profile |
| Carbon Combustion.dwxml | 0.0103 | 0.75% | 97.79% | - | not analysed |
| collins_helium_liquefier.dwxmz | 3.51 | 5.47% | 6.02% | 1.77 | a Recycle block was saved before it converged; the saved flows do not close |
| Cooling_Benzene_Heating_Methane.dwxmz | 11.1 | 0.00% | 1,757% | - | saved Recycle block 11.1 K apart; the cooler duty is the saved -59.9 W minus that jump |
| Dioxane_v3_24_04_2018.dwxmz | 0.0101 | 0.01% | 236.72% | 0.0792 | the saved duties do not belong to the saved stage profile (factor 1.4 to 3.4) |
| DWSIM_flowsheet.dwxmz | 26.4 | 0.04% | 17.39% | 26.4 | not analysed; same as in 0.3.1 |
| Dynamic Simulation - Heat Exchanger.dwxmz | 110 | 0.53% | 30.78% | 110 | snapshot of a dynamic simulation, no steady state; same as in 0.3.1 |
| ECflowsheet.dwxml | 6.64 | 0.00% | 7.18% | 11.7 | expander and heater around a recycle; better than in 0.3.1 |
| Energy_Efficient_Hybrid_Separation_Process.dwxmz | 0.00142 | 0.00% | 18.39% | 0.00669 | not analysed; worst duty 19 % in 0.3.1 |
| Flowsheet_VinylChlorideProductionComplete2.dwxmz | 0.00827 | 1.19% | 26.92% | 0.00104 | vapour reaction: the saved duty contains only 97 % of the heat of reaction |
| HDA.dwxmz | 7.48 | 1.30% | 28.32% | - | not resolved; newly converted |
| heating and cooling.dwxmz | 0.0319 | 0.00% | 21.12% | 0.0319 | not analysed; same as in 0.3.1 |
| heating and cooling_backup.dwxmz | 1.32 | 0.00% | 20.30% | 1.32 | not analysed; same as in 0.3.1 |
| ISOBUTANOLFINAL.dwxmz | 0.00926 | 0.17% | 21.55% | 0.599 | ChemSep flashed a feed differently; the profile misses 18 % of the internal heat flow |
| Linde_Liquified_Natural_Gas_Production_Process.dwxmz | 2.81 | 10.39% | 10.39% | 0.138 | the saved product flow is larger than the feed (1.406e5 against 1.26e5 mol/s) |
| Methanolsynthesis.dwxmz | 6.5 | 2.50% | 5.81% | - | a column specification was changed after the last run in DWSIM |
| N.dwxmz | 17.2 | 0.00% | 0.78% | 17.2 | not analysed; same as in 0.3.1 |
| Natural Gas Processing Unit.dwxmz | 1.21 | 0.22% | 28.64% | 23.3 | not analysed; 23 K and 4.2 % of flow in 0.3.1 |
| Preparation_of_Acetic_Acid_by_oxidation_of_Acetaldehyde.dwxmz | 4.17 | 0.01% | 95.74% | - | not analysed; newly converged |
| Production_of_Ethanolamines.dwxmz | 5.84 | 0.03% | 0.65% | - | a compressor names another property package than its streams use |
| Production_Of_N_Octane_From_Ethylene_And_I_Butane.dwxmz | 5.13 | 0.34% | 2.10% | 0.15 | the saved column bottoms has a vapour fraction of 0.001 instead of 0; the column was cut in 0.3.1 |
| PSDflowsheet.dwxmz | 0.233 | 0.39% | 13.84% | 0.00016 | ChemSep flashed a feed differently; the profile misses 21 % of the internal heat flow |
| StyreneProduction.dwxmz | 27.2 | 0.01% | 3.65% | - | not analysed; newly converged |
| Turton_Design_For_Production_Of_Acetone.dwxmz | 48.4 | 1.16% | 145.51% | - | the two sides of its Recycle block are 70 K apart in the file (319 K and 389 K); converged in one of two runs |

### Converted, but not solved within 120 s

| file | result | units / cut | 0.3.1 | with 400 s | cause |
|---|---|---:|---|---|---|
| Allyl_chloride_process.dwxmz | internalSolverError | 7 / 0 | maxIterations | internalSolverError | the stored vapour-pressure curve of 2-chloropropene falls with temperature, so there is no dew point |
| ASGP_CoW2k18_160020109_modified.dwxmz | timeout | 19 / 0 | optimal | optimal in 118 s, 0.0273 K | converges, but needs more than 120 s on these runners (0.3.1 finished 124 K off) |
| Biodiesel Production.dwxmz | infeasible | 13 / 2 | maxIterations | infeasible | the saved flows of the ethanol feed and its mixers contradict each other |
| cs2.dwxmz | internalSolverError | 11 / 0 | maxIterations | internalSolverError | sulphur leaves the separator at 290 K in the file and at feed temperature in the model |
| Gas_Processing_Plant.dwxmz | timeout | 33 / 2 | timeout | timeout | size |
| Methanol Synthesis by CO2 Hydrogenation.dwxmz | timeout | 21 / 2 | timeout | maxIterations | the shortcut column and a compressor give other temperatures than the file |
| Methanol_Synthesis_by_CO2_Hydrogenation.dwxmz | timeout | 22 / 1 | timeout | maxIterations | the shortcut column and a compressor give other temperatures than the file |
| Natural Gas Processing Unit with Turbo-Expansion (Classic UI - Windows only).dwxmz | timeout | 33 / 4 | timeout | timeout | size (23 compounds, 31 units) |
| NG_SWEETENING.dwxmz | timeout | 26 / 4 | timeout | timeout | size (two rigorous columns with 16 compounds) |
| ProductionOfVinylChloride.dwxmz | infeasible | 7 / 0 | maxIterations | infeasible | the phase split behind a reactor differs from the file |
| Urea_Snamprogetti.dwxmz | timeout | 43 / 2 | timeout | timeout | size (52 units) |

### Reproduction

```bash
python validation/run_samples.py /path/to/dwsim/PlatformFiles/Common --jobs 2 --timeout 120 --out rerun.md
```

Python 3.12, IDAES 2.14.0, IPOPT 3.13.2 from the IDAES extensions, two files at a time. Which of IPOPT's attempts succeeds can depend
on the platform, so single files may differ on other systems.

### Per-file results (v0.4.0)

Columns: units converted / cut; worst absolute temperature deviation (K), worst relative flow deviation (normalized by peak reference
flow), worst vapour-fraction deviation over calculated streams, worst relative deviation of duties above 1 W. Only optimal solutions
show deviations.

| file | mode | units / cut | model | status | max dT (K) | max dF | max dvf | max duty dev |
|---|---|---|---|---|---|---|---|---|
| 1.dwxmz | strict | 4 / 0 | PR | optimal | 0.005 | 0.01% | 0.000466 | 2.69% |
| 104.dwxmz | strict | 6 / 0 | Ideal | optimal | 0.00763 | 0.00% | 4.61e-08 | 0.00% |
| 5.dwxmz | strict | 3 / 0 | PR | optimal | 0.00501 | 0.03% | 0.0419 | 0.72% |
| 99.dwxmz | strict | 5 / 0 | Ideal | optimal | 0.00553 | 0.00% | 4.61e-08 | 0.00% |
| ACECHLRO.dwxmz | strict | 3 / 0 | UNIFAC | optimal | 0.0291 | 0.00% | 0 | 0.86% |
| acetaldehyde12.dwxmz | strict | 17 / 0 | NRTL | optimal | 0.0218 | 0.01% | 0.0066 | 0.16% |
| AceticAcidProduction.dwxmz | strict | 13 / 0 | Ideal | optimal | 0.117 | 0.00% | 8.99e-05 | 1.47% |
| Acetonitrile.dwxmz | strict | 4 / 0 | UNIFAC | optimal | 0.016 | 0.00% | 0.00158 | 0.11% |
| Alkylation.dwxmz | strict | 17 / 0 | Ideal | optimal | 4.43 | 0.00% | 0.0115 | 18.08% |
| basic distillation.dwxmz | strict | 1 / 0 | MODFAC | optimal | 0.00438 | 0.00% | 0 | 0.01% |
| Benzene_Cyclohexane.dwxmz | strict | 4 / 0 | PR | optimal | 0.005 | 0.00% | 5.88e-07 | 0.45% |
| BTX.dwxmz | strict | 2 / 0 | PR | optimal | 4 | 3.47% | 1.31e-05 | 146.73% |
| camere.dwxmz | strict | 11 / 0 | Ideal | optimal | 0.352 | 1.14% | 0.000158 | 2.21% |
| Carbon Combustion.dwxml | strict | 2 / 0 | Ideal | optimal | 0.0103 | 0.75% | 0.0114 | 97.79% |
| Cavett's Problem.dwxmz | strict | 12 / 0 | PR | optimal | 0.966 | 0.01% | 0.00597 | 0.92% |
| chlorobenzene01.dwxmz | strict | 6 / 0 | NRTL | optimal | 1.12 | 0.62% | 0.00597 | 9.32% |
| collins_helium_liquefier.dwxmz | strict | 22 / 0 | Ideal | optimal | 3.51 | 5.47% | 0 | 6.02% |
| Cooling_Benzene_Heating_Methane.dwxmz | strict | 5 / 0 | Ideal | optimal | 11.1 | 0.00% | 0.0553 | 1756.55% |
| diethylether.dwxmz | strict | 4 / 0 | UNIFAC | optimal | 0.0847 | 0.02% | 0.000117 | 0.16% |
| Dioxane_v3_24_04_2018.dwxmz | strict | 4 / 0 | MODFAC | optimal | 0.0101 | 0.01% | 0 | 236.72% |
| DMC_Methanol_Phenol_backup.dwxmz | strict | 4 / 0 | SRK | optimal | 0.00502 | 0.00% | 0.024 | 0.04% |
| DWSIMGlucose.dwxmz | strict | 9 / 0 | NRTL | optimal | 5.77e-08 | 0.00% | 1.59e-06 | 0.01% |
| Dynamic Simulation - Heat Exchanger.dwxmz | strict | 5 / 0 | PR | optimal | 110 | 0.53% | 0 | 30.78% |
| Dynamic Simulation - Water Tank Level Control.dwxmz | strict | 3 / 0 | IAPWS95 | optimal | 0.00367 | 0.02% | 0 |  |
| Dynamic Simulation - Water Tank Level with Custom Controller.dwxmz | strict | 3 / 0 | IAPWS95 | optimal | 0.00369 | 0.00% | 0 |  |
| ECflowsheet.dwxml | strict | 8 / 0 | NRTL | optimal | 6.64 | 0.00% | 0.00773 | 7.18% |
| ED_Flowsheet.dwxmz | strict | 4 / 0 | Ideal | optimal | 0.00519 | 0.97% | 0.00206 | 0.96% |
| EDFlowsheet.dwxmz | strict | 4 / 0 | Ideal | optimal | 0.00959 | 0.96% | 9.78e-06 | 0.96% |
| esterification.dwxmz | strict | 3 / 0 | NRTL | optimal | 0.00023 | 0.00% | 0 | 0.03% |
| EtAc_Hexane_Final.dwxmz | strict | 5 / 0 | MODFAC | optimal | 0.0472 | 0.02% | 0.00223 | 0.70% |
| EthanolFinal.dwxmz | strict | 6 / 0 | NRTL | optimal | 0.00666 | 0.00% | 0.000467 | 0.32% |
| ethnoltoluene.dwxmz | strict | 2 / 0 | NRTL | optimal | 0.00504 | 0.00% | 2.53e-05 | 0.00% |
| Ethyleneglycol.dwxmz | strict | 4 / 0 | Ideal | optimal | 0.0122 | 0.00% | 2.08e-13 | 0.01% |
| Extract_Distill_Ethanol_EthylAcetate.dwxmz | strict | 5 / 0 | UNIFAC | optimal | 0.00509 | 0.00% | 0.00157 | 0.75% |
| Extractive_Distillation_benzene_Ethanol.dwxmz | strict | 4 / 0 | UNIQUAC | optimal | 0.64 | 0.22% | 0.412 | 1.10% |
| Extractive_Distillation_Ethanol_THF.dwxmz | strict | 3 / 0 | UNIQUAC | optimal | 0.274 | 0.19% | 0.000229 | 1.55% |
| Extractive_Distillation_of_N_butane_and_1_butene.dwxmz | strict | 7 / 0 | UNIQUAC | optimal | 0.142 | 0.00% | 0.000129 | 0.22% |
| Extractive_Distillation_THF_Water.dwxmz | strict | 4 / 0 | NRTL | optimal | 0.155 | 0.10% | 7.62e-12 | 0.88% |
| Flowsheet.dwxmz | strict | 9 / 0 | PR | optimal | 0.00607 | 0.02% | 7.13e-08 | 0.00% |
| Flowsheet_DryMethaneReformingProcess.dwxmz | strict | 4 / 0 | Ideal | optimal | 0 | 0.05% | 0 | 0.10% |
| Flowsheet_EffectOfDistillationColumnSequenceOnSeparationOfCompounds.dwxmz | strict | 5 / 0 | Ideal | optimal | 0.00726 | 0.00% | 0 | 0.02% |
| Flowsheet_PSD.dwxmz | strict | 4 / 0 | NRTL | optimal | 0.0185 | 0.00% | 4.47e-11 | 0.21% |
| Flowsheet_VinylChlorideProductionComplete2.dwxmz | strict | 3 / 0 | Ideal | optimal | 0.00827 | 1.19% | 0.000238 | 26.92% |
| Gibbs and Equilibrium Reactors.dwxml | strict | 2 / 0 | PR | optimal | 0 | 0.00% | 0 | 0.01% |
| HDA.dwxmz | strict | 12 / 0 | UNIFAC | optimal | 7.48 | 1.30% | 0.0475 | 28.32% |
| Heat Exchanger Sizing and Design.dwxml | strict | 1 / 0 | PR78 | optimal | 0.00372 | 0.00% | 0 | 0.01% |
| heating and cooling.dwxmz | strict | 4 / 0 | PR | optimal | 0.0319 | 0.00% | 0.23 | 21.12% |
| heating and cooling_backup.dwxmz | strict | 4 / 0 | PR | optimal | 1.32 | 0.00% | 0.231 | 20.30% |
| Humid Air.dwxml | strict | 1 / 0 | PR | optimal | 6.9e-08 | 0.00% | 0 | 0.10% |
| Hydrogen production through Methane Catalytic Steam Reforming.dwxml | strict | 1 / 0 | PR | optimal | 0 | 0.29% | 0 | 0.73% |
| IPA1.dwxmz | strict | 7 / 0 | PR | optimal | 0.005 | 0.00% | 6.88e-06 | 0.55% |
| ISOBUTANOLFINAL.dwxmz | strict | 8 / 0 | NRTL | optimal | 0.00926 | 0.17% | 0.75 | 21.55% |
| Linde_Liquified_Natural_Gas_Production_Process.dwxmz | strict | 7 / 0 | SRK | optimal | 2.81 | 10.39% | 1.27e-05 | 10.39% |
| Liquid Phase Viscosity Override Script.dwxmz | strict | 1 / 0 | PR | optimal | 3.29e-10 | 0.00% | 0.323 |  |
| Methanol_Chloroform_Separation.dwxmz | strict | 2 / 0 | NRTL | optimal | 0.0202 | 0.09% | 1 |  |
| MethanolandToluenedistillation.dwxmz | strict | 5 / 0 | UNIFAC | optimal | 0.0312 | 0.42% | 0.000547 | 0.71% |
| MethanolDistillation.dwxmz | strict | 3 / 0 | Ideal | optimal | 0.00416 | 0.00% | 0 | 0.12% |
| Methanolsynthesis.dwxmz | strict | 17 / 0 | PR | optimal | 6.5 | 2.50% | 0.00628 | 5.81% |
| methylal.dwxmz | strict | 2 / 0 | PR | optimal | 0.00505 | 0.00% | 0.000102 | 0.10% |
| methylal_methanol_sep.dwxmz | strict | 4 / 0 | UNIFAC | optimal | 0.0146 | 0.00% | 8.86e-05 | 0.00% |
| p.dwxmz | strict | 3 / 0 | Ideal | optimal | 0.0249 | 0.18% | 5.06e-06 | 0.19% |
| Pressure_Swing_Distillation_of_ACN_Water_System.dwxmz | strict | 5 / 0 | Ideal | optimal | 0.00717 | 0.01% | 3.57e-05 | 4.69% |
| Production_Of_N_Octane_From_Ethylene_And_I_Butane.dwxmz | strict | 8 / 0 | PR | optimal | 5.13 | 0.34% | 0.001 | 2.10% |
| PSDflowsheet.dwxmz | strict | 3 / 0 | PR | optimal | 0.233 | 0.39% | 0.00101 | 13.84% |
| PSDOfEthanolwaterMixture.dwxmz | strict | 5 / 0 | Ideal | optimal | 0.0403 | 0.71% | 0.00016 | 3.13% |
| psdvrvikram.dwxmz | strict | 13 / 0 | Ideal | optimal | 4.25 | 0.00% | 0.0454 | 5.49% |
| PyridineandWater_Separation.dwxmz | strict | 6 / 0 | UNIQUAC | optimal | 0.0233 | 0.00% | 1.65e-11 | 0.01% |
| Refrigerated.dwxmz | strict | 2 / 0 | PR | optimal | 0.0241 | 0.03% | 0.00021 | 0.18% |
| Simple Absorber Sample.dwxmz | strict | 1 / 0 | PR | optimal | 0.00493 | 0.00% | 1.2e-09 |  |
| SulphurTrioxideProduction.dwxmz | strict | 6 / 0 | Ideal | optimal | 0.005 | 0.00% | 0 | 3.81% |
| ThermodynamicModels.dwxmz | strict | 6 / 0 | Ideal | optimal | 0.466 | 0.02% | 0.00508 | 4.61% |
| THF_03.dwxmz | strict | 6 / 0 | PR | optimal | 0.058 | 0.09% | 2.26e-05 | 0.59% |
| thfmethanol.dwxmz | strict | 2 / 0 | NRTL | optimal | 0.0231 | 0.00% | 0.0152 | 0.13% |
| TriplePSWDC.dwxmz | strict | 3 / 0 | MODFAC | optimal | 0.00697 | 0.09% | 9.29e-05 |  |
| VARC_Cascade_direct.dwxmz | strict | 8 / 0 | PR | optimal | 0.023 | 0.73% | 9.97e-06 | 0.75% |
| xylenerigorous.dwxmz | strict | 9 / 0 | NRTL | optimal | 0.0212 | 0.03% | 1.12e-06 | 0.05% |
| ACETONEPRODUCTION.dwxmz | cut | 5 / 1 | PR | optimal | 0.211 | 0.04% | 0.0116 | 0.28% |
| braytonflowsheet.dwxmz | cut | 12 / 1 | Ideal | optimal | 2.65 | 0.00% | 0 | 6.41% |
| ButylAcetateProduction.dwxmz | cut | 6 / 1 | MODFAC | optimal | 0.254 | 0.20% | 0.0179 | 0.56% |
| C3MR.dwxmz | cut | 41 / 4 | PR | optimal | 0.939 | 0.00% | 2.26e-05 | 2.63% |
| Cantera Interop.dwxmz | cut | 1 / 1 | PR | optimal | 0 | 0.01% | 0 | 0.02% |
| compression and expansion.dwxmz | cut | 6 / 2 | PR | optimal | 0.147 | 0.00% | 0 | 0.20% |
| DMC_Production.dwxmz | cut | 4 / 1 | UNIQUAC | optimal | 0.00455 | 0.00% | 1.29e-05 | 0.22% |
| DME1.dwxmz | cut | 7 / 2 | PR | optimal | 0.0018 | 0.01% | 2.47e-06 | 0.02% |
| dme_chandravidhan.dwxmz | cut | 11 / 2 | Ideal | optimal | 0.0105 | 0.00% | 1.24e-05 | 0.12% |
| DNT_Modified.dwxmz | cut | 7 / 1 | UNIFAC | optimal | 0.00531 | 0.00% | 1.3e-06 | 0.07% |
| DWSIM_flowsheet.dwxmz | cut | 12 / 1 | PR | optimal | 26.4 | 0.04% | 0.000216 | 17.39% |
| Dynamic Simulation - CSTR.dwxmz | cut | 2 / 1 | UNIQUAC | optimal | 0.925 | 0.00% | 0.000564 |  |
| Dynamic Simulation - PFR.dwxmz | cut | 2 / 1 | Ideal | optimal | 2.61e-05 | 0.00% | 1.29e-08 |  |
| EL_FINAL_Paritosh.dwxmz | cut | 2 / 1 | Ideal | optimal | 0.00702 | 0.04% | 0 | 0.03% |
| Electrolysis Cell with ExcelUO.dwxmz | cut | 1 / 1 | Ideal | optimal | 0.0191 | 0.01% | 0 |  |
| Energy_Efficient_Hybrid_Separation_Process.dwxmz | cut | 6 / 2 | UNIQUAC | optimal | 0.00142 | 0.00% | 0.0129 | 18.39% |
| ETBE.dwxmz | cut | 8 / 3 | PR | optimal | 0.507 | 0.45% | 1.46e-09 | 6.89% |
| ETFO_ethanol_sheet.dwxmz | cut | 3 / 1 | UNIQUAC | optimal | 0.023 | 0.00% | 1.43e-08 | 0.53% |
| Extractive Distillation.dwxmz | cut | 2 / 1 | NRTL | optimal | 0.0057 | 1.16% | 2.32e-05 | 0.11% |
| Flowsheet2_ProductionOf10TPDOfAnilineFromNitrobenzeneAndHydrogen.dwxmz | cut | 2 / 1 | PR | optimal | 0 | 0.00% | 1.09e-07 | 0.00% |
| Flowsheet_EthylAcetate.dwxmz | cut | 6 / 1 | NRTL | optimal | 0.0106 | 0.00% | 4.51e-07 | 3.09% |
| Flowsheet_PSD_Water_Cyclohexane.dwxmz | cut | 3 / 2 | Ideal | optimal | 0.00837 | 0.00% | 4.75e-14 | 0.00% |
| GLYCOL.dwxmz | cut | 11 / 1 | NRTL | optimal | 0.0137 | 0.00% | 0.000246 | 0.03% |
| MMA_Water_Separation.dwxmz | cut | 4 / 1 | UNIQUAC | optimal | 0.107 | 0.00% | 0.000511 | 1.38% |
| N.dwxmz | cut | 4 / 1 | Ideal | optimal | 17.2 | 0.00% | 0 | 0.78% |
| Natural Gas Processing Unit.dwxmz | cut | 12 / 1 | PR | optimal | 1.21 | 0.22% | 0.00332 | 28.64% |
| Natural_Gas_Dehydration_using_Triethylene_Glycol.dwxmz | cut | 14 / 1 | PR | optimal | 0.0123 | 1.00% | 0.000183 | 1.13% |
| NaturalGasProcessing.dwxmz | cut | 17 / 1 | PR | optimal | 0.85 | 0.00% | 0.00014 | 5.02% |
| Neat_Operation_Methanol_Water.dwxmz | cut | 1 / 2 | UNIQUAC | optimal | 0 | 0.00% | 0 |  |
| Pervaporation.dwxmz | cut | 1 / 2 | UNIQUAC | optimal | 0 | 0.00% | 0 | 5.06% |
| Preparation_of_Acetic_Acid_by_oxidation_of_Acetaldehyde.dwxmz | cut | 8 / 2 | PR | optimal | 4.17 | 0.01% | 0.0195 | 95.74% |
| Production_of_Ethanolamines.dwxmz | cut | 10 / 3 | PR | optimal | 5.84 | 0.03% | 0.727 | 0.65% |
| propene_simulation.dwxmz | cut | 4 / 1 | SRK | optimal | 0.0112 | 0.58% | 0.000454 | 0.53% |
| PSD.dwxml | cut | 6 / 1 | NRTL | optimal | 0.034 | 0.01% | 0.000139 | 0.02% |
| PSD.dwxmz | cut | 3 / 1 | NRTL | optimal | 0.00997 | 3.50% | 0.000307 | 3.49% |
| PSDforMethanolRecovery.dwxmz | cut | 9 / 1 | UNIFAC | optimal | 0.00283 | 0.00% | 5.25e-05 | 0.01% |
| PW_PSD.dwxmz | cut | 1 / 2 | NRTL | optimal | 2.3e-10 | 0.00% | 0 |  |
| reactive.dwxmz | cut | 1 / 1 | NRTL | optimal | 0.005 | 0.00% | 0.00466 | 0.00% |
| StyreneProduction.dwxmz | cut | 12 / 3 | PR | optimal | 27.2 | 0.01% | 0.0571 | 3.65% |
| TEALARCPLANT1.dwxmz | cut | 40 / 5 | PR | optimal | 1.82 | 0.00% | 4.88e-05 | 8.90% |
| TEG.dwxmz | cut | 6 / 1 | PR | optimal | 0.329 | 0.01% | 0.00049 | 0.13% |
| Transesterification.dwxmz | cut | 3 / 1 | UNIFAC | optimal | 0.279 | 0.55% | 0.00118 | 0.02% |
| Turton_Design_For_Production_Of_Acetone.dwxmz | cut | 7 / 3 | UNIQUAC | optimal | 48.4 | 1.16% | 0.0872 | 145.51% |
| Vinyl_Cholride_Production.dwxmz | cut | 13 / 1 | UNIQUAC | optimal | 0.00512 | 0.00% | 1.45e-06 | 0.21% |
| Allyl_chloride_process.dwxmz | strict | 7 / 0 | Ideal | internalSolverError |  |  |  |  |
| ASGP_CoW2k18_160020109_modified.dwxmz | strict | 19 / 0 | PR | timeout after 120 s |  |  |  |  |
| cs2.dwxmz | strict | 11 / 0 | SRK | internalSolverError |  |  |  |  |
| ProductionOfVinylChloride.dwxmz | strict | 7 / 0 | SRK | infeasible |  |  |  |  |
| Biodiesel Production.dwxmz | cut | 13 / 2 | NRTL | infeasible |  |  |  |  |
| Gas_Processing_Plant.dwxmz | cut | 33 / 2 | PR | timeout after 120 s |  |  |  |  |
| Methanol Synthesis by CO2 Hydrogenation.dwxmz | cut | 21 / 2 | PR | timeout after 120 s |  |  |  |  |
| Methanol_Synthesis_by_CO2_Hydrogenation.dwxmz | cut | 22 / 1 | PR | timeout after 120 s |  |  |  |  |
| Natural Gas Processing Unit with Turbo-Expansion (Classic UI - Windows only).dwxmz | cut | 33 / 4 | PR | timeout after 120 s |  |  |  |  |
| NG_SWEETENING.dwxmz | cut | 26 / 4 | PR | timeout after 120 s |  |  |  |  |
| Urea_Snamprogetti.dwxmz | cut | 43 / 2 | PR | timeout after 120 s |  |  |  |  |

## Files that could not be converted

| reason | files |
|---|---|
| the flowsheet contains no supported unit operation | 17 |
| property package 'ChaoSeader' is not supported yet | 8 |
| property package 'PRSV2' is not supported yet | 3 |
| compound 'Carbon' | 2 |
| property package 'LKP' is not supported yet | 2 |
| stream '5' has no calculated state in the file | 1 |
| compound 'Sodium Chloride' | 1 |
| compound 'Lithium Bromide' | 1 |
| compound 'Sodium Hydroxide' | 1 |
| property package 'GraysonStreed' is not supported yet | 1 |
| property package 'CoolPropIncompressibleMixture' is not supported yet | 1 |
| compound 'dibutyl phthalate' | 1 |
| property package 'CoolProp' is not supported yet | 1 |
| compound 'PSE_3165_2' is a petroleum fraction / hypothetical; not supported yet | 1 |
| stream 'MSTR-007 | 1 |
| no unit operation is left to convert | 1 |
| property package 'PRSV2VL' is not supported yet | 1 |

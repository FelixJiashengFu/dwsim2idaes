# Mathematical and Physical Foundations of `dwsim2idaes`

**English** · [简体中文](MATH_AND_PHYSICS.zh-CN.md) · [← Back to README](../README.md)

Every module in `dwsim2idaes` translates the sequential-modular thermodynamics, unit operations, and flowsheet topology stored in a DWSIM `.dwxmz`/`.dwxml` file into an exact, differentiable equation-oriented (EO) algebraic system in IDAES/Pyomo—preserving DWSIM's reference state, correlation equations, binary interaction parameters, and degrees of freedom so that IPOPT reproduces DWSIM's converged state and immediately unlocks simultaneous sensitivity analysis and nonlinear optimization.

All derivations and numerical hardening claims below match the exact implementations in [`src/dwsim2idaes/`](../src/dwsim2idaes/) and are independently verified by **23 automated numerical checks** in [`scripts/verify_math.py`](../scripts/verify_math.py), with every TeX expression checked by MathJax via [`scripts/check_math.mjs`](../scripts/check_math.mjs).

---

## Contents

1. [Sequential-Modular vs. Equation-Oriented Flowsheeting & Degrees of Freedom](#1-sequential-modular-vs-equation-oriented-flowsheeting--degrees-of-freedom)
2. [Thermophysical Correlations, Gauss–Legendre Quadrature & Analytic Derivatives](#2-thermophysical-correlations-gausslegendre-quadrature--analytic-derivatives)
3. [Cubic Equations of State (PR, PR-78, SRK) & Upstream IDAES/ASL SRK Crash Proof](#3-cubic-equations-of-state-pr-pr-78-srk--upstream-idaesasl-srk-crash-proof)
4. [Non-Ideal Activity Models (NRTL, UNIQUAC, Wilson) & Gibbs–Helmholtz Excess Thermo](#4-non-ideal-activity-models-nrtl-uniquac-wilson--gibbshelmholtz-excess-thermo)
5. [Complementarity & Smooth VLE, Phase Pruning & Single-Component Degeneracy](#5-complementarity--smooth-vle-phase-pruning--single-component-degeneracy)
6. [Unit Operation Conservation Laws & Specification Equivalence](#6-unit-operation-conservation-laws--specification-equivalence)
7. [Tear-Free Warm-Start Initialization, IPOPT Barrier Tuning & EO Optimization](#7-tear-free-warm-start-initialization-ipopt-barrier-tuning--eo-optimization)
8. [175-Sample DWSIM Benchmark Audit & Theory ↔ Code ↔ Verification Map](#8-175-sample-dwsim-benchmark-audit--theory--code--verification-map)

---

## 1. Sequential-Modular vs. Equation-Oriented Flowsheeting & Degrees of Freedom

### 1.1 Directed Flowsheet Graphs, Recycles, and Simultaneous Newton Systems

A steady-state chemical process flowsheet is a directed multigraph $`G = (\mathcal{U}, \mathcal{S})`$ whose vertices $`u \in \mathcal{U}`$ are unit operations and whose edges $`s \in \mathcal{S}`$ are material streams carrying the intensive-extensive state vector $`\mathbf{w}_s = (F_s, T_s, P_s, \mathbf{z}_s) \in \mathbb{R}_+ \times \mathbb{R}_+ \times \mathbb{R}_+ \times \Delta^{N_c - 1}`$.

* **Sequential-Modular (SM, DWSIM)**: Each unit $`u`$ acts as a black-box map $`\mathbf{w}_{\mathrm{out}} = \Phi_u(\mathbf{w}_{\mathrm{in}}, \mathbf{p}_u)`$. Any directed cycle requires inserting a **tear stream** (`Recycle` block) and iterating a fixed-point acceleration scheme (Wegstein or dominant-eigenvalue Broyden) $`\mathbf{w}^{(k+1)} = \mathcal{F}(\mathbf{w}^{(k)})`$. Outer design specifications (`Adjust` blocks) nest a second derivative-free secant/Brent loop around the recycle loop.
* **Equation-Oriented (EO, IDAES/Pyomo)**: Every material balance, energy balance, phase-equilibrium condition, unit specification, and stream-connection (`Arc`) equality is assembled simultaneously into one sparse nonlinear system:

```math
\mathbf{F}(\mathbf{x}, \mathbf{u}) = \mathbf{0},
\qquad
\mathbf{x} \in \mathbb{R}^{n_x}, \quad \mathbf{u} \in \mathbb{R}^{n_u},
```

where $`\mathbf{x}`$ are the dependent state and internal unit variables and $`\mathbf{u}`$ are the fixed specifications (feeds, duties, outlet temperatures/pressures, split ratios, conversions). In EO form, every `Recycle` block vanishes identically—it becomes a plain equality `Arc` linking source and destination ports:

```math
F_{\mathrm{dst}} = F_{\mathrm{src}}, \quad
T_{\mathrm{dst}} = T_{\mathrm{src}}, \quad
P_{\mathrm{dst}} = P_{\mathrm{src}}, \quad
z_{i,\mathrm{dst}} = z_{i,\mathrm{src}}
\quad (i = 1, \dots, N_c).
```

### 1.2 Degrees-of-Freedom Accounting and Closed-Loop Rank Deficiency

For a well-posed square simulation problem, the structural degrees of freedom must vanish:

```math
\mathrm{DOF} \;=\; n_{\mathrm{var,free}} - n_{\mathrm{eq,active}} \;=\; 0.
```

In [`src/dwsim2idaes/runtime.py`](../src/dwsim2idaes/runtime.py), `fast_statistics()` caches named-expression traversals during `degrees_of_freedom(m)`, reducing DOF verification on multi-component cubic-EoS flowsheets from tens of seconds to milliseconds while computing the exact same active variable set.

**Closed-loop theorem (refrigeration and closed Brayton cycles)**: Suppose a connected subgraph $`\mathcal{U}_c \subseteq \mathcal{U}`$ has **no entering feed stream** (all streams entering units in $`\mathcal{U}_c`$ originate from units inside $`\mathcal{U}_c`$). Summing the steady-state component mole balances over all $`u \in \mathcal{U}_c`$ gives an algebraic tautology:

```math
\sum_{u \in \mathcal{U}_c} \left(\sum_{s \in \mathrm{out}(u)} F_s z_{i,s} - \sum_{s \in \mathrm{in}(u)} F_s z_{i,s}\right)
\equiv 0
\qquad (i = 1, \dots, N_c),
```

leaving the circulating total flow $`F`$ and $`N_c - 1`$ independent mole fractions structurally undetermined (Jacobian nullity $`\ge N_c`$). [`_close_loops()`](../src/dwsim2idaes/codegen.py) detects every feed-unreachable component by BFS from feed ports and calls `rt.close_loop(arc, flow_mol, mole_frac)`, which deactivates the redundant `flow_mol_equality` and `mole_frac_comp_equality` on one arc while keeping $`T`$ and $`P`$ coupled across the loop—restoring full column rank without breaking thermal/hydraulic closure.

---

## 2. Thermophysical Correlations, Gauss–Legendre Quadrature & Analytic Derivatives

### 2.1 DWSIM / ChemSep Temperature Equations and Database Unit Conventions

[`src/dwsim2idaes/correlations.py`](../src/dwsim2idaes/correlations.py) mirrors DWSIM's `PropertyPackage.CalcCSTDepProp` across all 25 numbered equations (`1–6`, `10–17`, `100–106`, `115`, `119`, `207–208`) using Pyomo-polymorphic `exp`/`log` so the exact same Python function evaluates both scalar floats and symbolic Pyomo expression trees.

Because DWSIM ships compound records from multiple databases with distinct unit conventions, `cp_ig_spec` normalizes every source cleanly to $`\mathrm{J/(mol\cdot K)}`$:

| DWSIM `OriginalDB` | Raw equation units | Scaling to $`\mathrm{J/(mol\cdot K)}`$ | Implementation |
|---|---|---|---|
| `DWSIM`, `""` | $`\mathrm{kJ/(kmol\cdot K)}`$ (poly) | $`\times 1`$ | Analytical polynomial |
| `CheResources` | $`\mathrm{cal/(mol\cdot K)}`$ (cubic) | $`\times 4.1868`$ | Analytical polynomial |
| `ChemSep`, `User` | $`\mathrm{J/(kmol\cdot K)}`$ (eq. $`n`$) | $`\times 10^{-3}`$ | Poly (`1–5, 100`) or Gauss–Legendre |
| `ChEDL Thermo`, `CoolProp`, `Biodiesel` | $`\mathrm{kJ/(kg\cdot K)}`$ (eq. $`n`$) | $`\times M_w\;[\mathrm{g/mol}]`$ | Poly (`1–5, 100`) or Gauss–Legendre |

### 2.2 Reference State and 10-Point Gauss–Legendre Enthalpy & Entropy Integrals

DWSIM adopts the **zero-formation ideal-gas reference state** at $`T_{\mathrm{ref}} = 298.15\;\mathrm{K}`$ and $`P_{\mathrm{ref}} = 101325\;\mathrm{Pa}`$:

```math
h_i^{\mathrm{ig}}(T) = \int_{T_{\mathrm{ref}}}^{T} C_{p,i}^{\mathrm{ig}}(\tau)\,d\tau,
\qquad
s_i^{\mathrm{ig}}(T, P_{\mathrm{ref}}) = \int_{T_{\mathrm{ref}}}^{T} \frac{C_{p,i}^{\mathrm{ig}}(\tau)}{\tau}\,d\tau.
```

Polynomial forms are integrated analytically. Non-polynomial ChemSep forms—most notably **Equation 16** $`C_p(T) = A + \exp(B/T + C + DT + ET^2)`$—lack elementary antiderivatives. Mapping $`[T_{\mathrm{ref}}, T]`$ onto $`[0, 1]`$ via 10-point Gauss–Legendre nodes and weights $`\{(x_k, w_k)\}_{k=1}^{10}`$ (exact for polynomials up to degree $`2n - 1 = 19`$) gives:

```math
h_i^{\mathrm{ig}}(T) \approx (T - T_{\mathrm{ref}})\sum_{k=1}^{10} w_k\,C_{p,i}^{\mathrm{ig}}\!\bigl(T_{\mathrm{ref}} + x_k(T - T_{\mathrm{ref}})\bigr).
```

For the entropy integral, the $`1/\tau`$ pole near $`\tau = 0`$ slows polynomial convergence on wide cryogenic intervals. Applying the exact logarithmic substitution $`u = \ln(\tau / T_{\mathrm{ref}}) \implies d\tau / \tau = du`$ transforms the integrand to the smooth function $`C_{p,i}^{\mathrm{ig}}(T_{\mathrm{ref}} e^u)`$:

```math
s_i^{\mathrm{ig}}(T, P_{\mathrm{ref}})
= \int_{0}^{\ln(T/T_{\mathrm{ref}})} C_{p,i}^{\mathrm{ig}}\!\bigl(T_{\mathrm{ref}} e^{u}\bigr)\,du
\approx \ln\!\left(\frac{T}{T_{\mathrm{ref}}}\right)
\sum_{k=1}^{10} w_k\,C_{p,i}^{\mathrm{ig}}\!\Bigl(T_{\mathrm{ref}} \exp\!\bigl(x_k \ln(T/T_{\mathrm{ref}})\bigr)\Bigr).
```

Over $`298.15\;\mathrm{K} \to 1000\;\mathrm{K}`$ on ChemSep Eq. 16 methane, 10-point Gauss–Legendre matches `scipy.integrate.quad` (`1e-14` tolerance) to **`< 10⁻¹³` relative error** while remaining a compact, infinitely differentiable Pyomo expression with exact analytic Hessian.

### 2.3 Exact Analytic Vapor-Pressure Derivative and Property Fallbacks

In v0.1.0, `DwsimPure.pressure_sat_comp(..., dT=True)` used a `h = 0.01 K` central difference. Version 0.2.0 implements exact closed-form differentiation `dpsat_dT_value` across every equation form—for example, DIPPR Equation 101 $`P^{\mathrm{sat}} = \exp(A + B/T + C\ln T + D T^E)`$ and Lee–Kesler:

```math
\frac{d P^{\mathrm{sat}}_{101}}{dT}
= P^{\mathrm{sat}}_{101}(T)\left(-\frac{B}{T^2} + \frac{C}{T} + D E T^{E-1}\right),
\qquad
\frac{d P^{\mathrm{sat}}_{\mathrm{LK}}}{dT}
= \frac{P^{\mathrm{sat}}_{\mathrm{LK}}(T)}{T_c}\bigl(f_0'(T_r) + \omega f_1'(T_r)\bigr),
```

alongside direct log-space `return_log_expression` ($`\ln P^{\mathrm{sat}}`$ without intermediate `exp` overflow) for `LogBubbleDew`. When a compound record lacks a `hvap` correlation (common in `User`, `ChEDL Thermo`, and `CoolProp` databases), `hvap_spec(..., allow_pitzer=True)` falls back cleanly to **Pitzer's acentric-factor correlation** capped smoothly below $`T_c`$ via $`T_e = \mathrm{smin}_\varepsilon(T, 0.9999 T_c)`$:

```math
\Delta H_{\mathrm{vap}}(T)
= R T_c \Bigl[7.08\,(1 - T_r)^{0.354} + 10.95\,\omega\,(1 - T_r)^{0.456}\Bigr],
\qquad T_r = \frac{T_e}{T_c}.
```

For liquid molar enthalpy and entropy in non-cubic (Ideal / activity-coefficient) packages, DWSIM's pure-component liquid baseline enforces Clausius–Clapeyron consistency:

```math
\begin{aligned}
h_{i,\mathrm{liq}}^{\mathrm{pure}}(T) &= h_i^{\mathrm{ig}}(T) - \Delta H_{\mathrm{vap},i}(T), \\
s_{i,\mathrm{liq}}^{\mathrm{pure}}(T) &= s_i^{\mathrm{ig}}(T, P_{\mathrm{ref}}) - \frac{\Delta H_{\mathrm{vap},i}(T)}{T} - R\ln\!\frac{P_i^{\mathrm{sat}}(T)}{P_{\mathrm{ref}}}.
\end{aligned}
```

---

## 3. Cubic Equations of State (PR, PR-78, SRK) & Upstream IDAES/ASL SRK Crash Proof

### 3.1 Unified Two-Parameter Cubic Template and Robinson–Peng (1978) Branch

Peng–Robinson (`PR`, `PR78`) and Soave–Redlich–Kwong (`SRK`) share the unified two-parameter cubic form with parameters $`(u, w)`$:

```math
\begin{aligned}
P &= \frac{RT}{v - b_m} - \frac{a_m(T)}{v^2 + u b_m v + w b_m^2}, \\
(u, w, \Omega_a, \Omega_b) &= \begin{cases}
(2,\; -1,\; 0.45724,\; 0.07780), & \text{PR / PR-78}, \\
(1,\; 0,\; 0.42748,\; 0.08664), & \text{SRK}.
\end{cases}
\end{aligned}
```

With van der Waals one-fluid mixing rules $`a_m = \sum_{i,j} x_i x_j (1 - k_{ij})\sqrt{a_i(T)a_j(T)}`$ and $`b_m = \sum_i x_i b_i`$, the Soave alpha function is $`\alpha_i(T) = [1 + \kappa(\omega_i)(1 - \sqrt{T/T_{c,i}})]^2`$. **Peng–Robinson 1978 (`DwsimCubicPR78`)** refines $`\kappa(\omega)`$ for heavy/polar compounds with $`\omega > 0.491`$:

```math
\kappa_{\mathrm{PR78}}(\omega) = \begin{cases}
0.37464 + 1.54226\,\omega - 0.26992\,\omega^2, & \omega \le 0.491, \\
0.379642 + 1.48503\,\omega - 0.164423\,\omega^2 + 0.016666\,\omega^3, & \omega > 0.491.
\end{cases}
```

Writing $`A = a_m P / (RT)^2`$, $`B = b_m P / (RT)`$, and $`\Delta = \sqrt{u^2 - 4w}`$, the compressibility factor $`Z = Pv/(RT)`$ satisfies the monic cubic

```math
Z^3 + c_2 Z^2 + c_1 Z + c_0 = 0,
\qquad
\begin{cases}
c_2 = -(1 + B - u B), \\
c_1 = A - u B - (u - w)B^2, \\
c_0 = -(A B + w B^2 + w B^3),
\end{cases}
```

and the exact residual enthalpy, entropy, and component log-fugacity coefficient follow by integrating $`P(T, v)`$ along an isotherm from $`v \to \infty`$:

```math
\begin{aligned}
h^r &= RT(Z - 1) + \frac{T (da_m/dT) - a_m}{b_m \Delta}
\ln\!\left(\frac{2Z + B(u + \Delta)}{2Z + B(u - \Delta)}\right), \\
s^r &= R\ln(Z - B) + \frac{da_m/dT}{b_m \Delta}
\ln\!\left(\frac{2Z + B(u + \Delta)}{2Z + B(u - \Delta)}\right), \\
\ln\hat{\phi}_i &= \frac{b_i}{b_m}(Z - 1) - \ln(Z - B)
+ \frac{A}{B\Delta}\!\left(\frac{b_i}{b_m} - \frac{2\sum_j x_j a_{ij}}{a_m}\right)
\ln\!\left(\frac{2Z + B(u + \Delta)}{2Z + B(u - \Delta)}\right).
\end{aligned}
```

### 3.2 Root-Cause Diagnosis and Fix of the Upstream IDAES/ASL SRK Crash

In `dwsim2idaes 0.1.0`, IPOPT terminated abnormally (`SIGSEGV` on Linux x86-64, `SIGBUS` / signal `-10` on macOS ARM64) on 3 of 4 converted SRK validation flowsheets while the identical flowsheets solved cleanly under Peng–Robinson.

Bisecting the minimal 2-unit SRK flash model (`u_COOLER` + `u_FLASH`) isolated three decisive facts:
1. Solving `u_FLASH` with **exact Hessians** (`ma27` or `mumps`) crashed at iteration 0 (`signal -10`), whereas switching to `hessian_approximation = limited-memory` (skipping second derivatives of AMPL external functions) converged to `optimal` with zero crashes.
2. Deactivating `enthalpy_balances` (where `Z = cubic_root_l/h(c_2, c_1, c_0)` couples with $`B`$ in `enth_mol_phase`) eliminated the crash.
3. Inspecting IDAES `ceos_common.CubicThermoExpressions.z_liq` / `z_vap` revealed the exact algebraic degeneracy:

```math
c_2 = -(1 + B - u B) = \begin{cases}
B - 1 & (\text{PR: } u = 2, \text{ depends nontrivially on } B), \\
-(1 + B - 1 \cdot B) \equiv -1 & (\text{SRK: } u = 1, w = 0, \text{ identically constant!}).
\end{cases}
```

Because Pyomo constructs an unsimplified expression tree `-(1.0 + B - 1*B)` rather than cancelling `B - B`, the NL writer emits a variable-dependent argument 0 whose symbolic derivative w.r.t. $`B`$ cancels to zero inside the AMPL external function call `cubic_root_l/h(c_2, c_1, c_0)`. During ASL exact Hessian accumulation over `enthalpy_balances`, this degenerate argument triggers out-of-bounds memory access inside IPOPT/ASL.

**Resolution (`patch_idaes_srk_cubic_roots` in [`src/dwsim2idaes/thermo.py`](../src/dwsim2idaes/thermo.py))**: For `CubicType.SRK`, substituting the exact algebraic identities $`c_2 = -1.0`$, $`c_1 = A - B - B^2`$, $`c_0 = -AB`$ into `z_liq`, `z_vap`, and `calculate_equilibrium_cubic_coefficients` eliminates the crash completely **without any numerical approximation** and unlocks `CubicComplementarityVLE` for SRK (`0.48 s` vs `1.59 s` on `SmoothVLE`, zero failed initializations).

---

## 4. Non-Ideal Activity Models (NRTL, UNIQUAC, Wilson) & Gibbs–Helmholtz Excess Thermo

Activity-coefficient packages (`NRTL`, `UNIQUAC`, `Wilson`) accounted for **28 of the unconverted DWSIM samples** in v0.1.0. Version 0.2.0 implements them as native IDAES modular liquid-phase EoS classes (`DwsimNRTL`, `DwsimUNIQUAC`, `DwsimWilson`) paired with an ideal-gas vapor phase, modified Raoult $`\gamma\text{–}\phi`$ log-fugacity equilibrium, `SmoothVLE`, and `LogBubbleDew`:

```math
\ln \hat{f}_i^{L}(T, \mathbf{x}) = \ln x_i + \ln\gamma_i(T, \mathbf{x}) + \ln P_i^{\mathrm{sat}}(T)
\;=\;
\ln y_i + \ln P = \ln \hat{f}_i^{V}(T, P, \mathbf{y}).
```

Every model follows DWSIM's exact parameterisation with $`R_{\mathrm{cal}} = 1.98721\;\mathrm{cal/(mol\cdot K)}`$, satisfies the **Gibbs–Duhem differential identity** $`\sum_i x_i\,d\ln\gamma_i = 0`$, and computes exact closed-form analytical **Gibbs–Helmholtz excess enthalpy and entropy**—avoiding DWSIM's finite-difference `DLNGAMMA_DT` step noise and giving IPOPT exact second derivatives:

```math
h^E = -R T^2 \left(\frac{\partial (g^E / RT)}{\partial T}\right)_{P, \mathbf{x}},
\qquad
s^E = \frac{h^E - g^E}{T}.
```

### 4.0 Reference Fugacity and Enthalpy as DWSIM Defines Them (v0.4.0)

The equations above are the textbook form. DWSIM multiplies the liquid fugacity of its activity-coefficient packages by a Poynting factor with the *absolute* pressure difference, unless the file switches it off, and replaces the vapour pressure by Henry's constant $`H_i`$ above the critical temperature (Raoult's law does the latter only):

```math
\ln\frac{\hat{f}_i^{L}}{x_i} =
\begin{cases}
\ln\gamma_i + \ln P_i^{\mathrm{sat}}(T) + \dfrac{V_i^{L}(T)\,\sqrt{(P - P_i^{\mathrm{sat}})^2 + \varepsilon^2}}{RT}, & T < 0.98\,T_{c,i}, \\[2ex]
\ln H_i(T), \quad H_i = \dfrac{\rho_w/M_w}{H_i^{cp}\exp\!\left[C_i\left(\frac{1}{T} - \frac{1}{298.15\,\mathrm{K}}\right)\right]}, & T > 1.02\,T_{c,i},
\end{cases}
```

with $`\rho_w/M_w = 996/18\ \mathrm{kmol/m^3}`$, a linear blend of the two fugacities in between (Raoult's law has no such interval and switches at $`T_c`$), and $`\varepsilon = 100\ \mathrm{Pa}`$ to round the corner for IPOPT. $`H^{cp}`$ and $`C`$ come from Sander's compilation (Atmos. Chem. Phys. 23, 10901, 2023); DWSIM 8.4.5 and later have constants for 168 compounds and extrapolate the vapour pressure of the others; earlier versions had 18 and used nitrogen's values for the rest. The choice is checked against the two-phase streams stored in the file and reported in the conversion notes. Well below the coldest stream (the note names the temperature) $`H_i`$ is bent down, so that the bubble point that the smooth VLE formulation solves for stays inside the temperature bounds.

The file also names the enthalpy method:

| Setting | Liquid enthalpy of the model |
|---|---|
| Ideal | $`h^{ig} - \Delta h^{vap} + P V^L`$; without $`P V^L`$ in files of older builds (activity packages before 5.2.6800, Raoult's law before 5.6) |
| Excess (default from 6.7 to 8.6.1) | the same $`+\,h^E`$, or $`-\,h^E`$ in files of DWSIM before 8.6.5, which subtracts it, with DWSIM's $`h^E = -RT^2\sum_i x_i\,\partial\gamma_i/\partial T`$ (each term of the Gibbs–Helmholtz sum weighted with $`\gamma_i`$) |
| Lee–Kesler (default from 5.8 to 6.6 and since 8.7) | $`h^{ig}`$ + departure of the Lee–Kesler (1975) equation of state, for the vapour as well |

The Lee–Kesler departure needs the reduced densities $`y`$ of the simple fluid and of n-octane at $`T_r`$, $`P_r`$: $`P_r/T_r = y\,Z(T_r, y)`$. They are variables of the state block, with that equation as constraint. $`T_r`$ and $`P_r/T_r`$ are limited to the branch of the phase (saturated or metastable), because an absent phase has no root of its own.

### 4.1 NRTL (Renon & Prausnitz, 1968)

With DWSIM's quadratic interaction energy $`\tau_{ij}(T) = \frac{A_{ij} + B_{ij}T + C_{ij}T^2}{R_{\mathrm{cal}} T}`$, $`\tau_{ij}' = \frac{-A_{ij}/T^2 + C_{ij}}{R_{\mathrm{cal}}}`$, $`G_{ij} = \exp(-\alpha_{ij}\tau_{ij})`$, and auxiliary sums $`S_i = \sum_j x_j G_{ji}`$, $`C_i = \sum_j x_j G_{ji}\tau_{ji}`$:

```math
\ln\gamma_i = \frac{C_i}{S_i} + \sum_{j=1}^{N_c} \frac{x_j G_{ij}}{S_j}\left(\tau_{ij} - \frac{C_j}{S_j}\right),
\qquad
\frac{g^E}{RT} = \sum_{i=1}^{N_c} x_i \frac{C_i}{S_i}.
```

Differentiating $`g^E/(RT)`$ analytically yields the exact $`O(N_c^2)`$ excess enthalpy implemented in `nrtl_excess_gh`:

```math
h^E = -R T^2 \sum_{i=1}^{N_c} x_i \frac{C_i' S_i - C_i S_i'}{S_i^2},
\qquad
\begin{cases}
S_i' = -\sum_j x_j \alpha_{ji} G_{ji}\tau_{ji}', \\
C_i' = \sum_j x_j G_{ji}\tau_{ji}'(1 - \alpha_{ji}\tau_{ji}).
\end{cases}
```

### 4.2 UNIQUAC (Abrams & Prausnitz, 1975)

Given pure-component structural parameters $`(r_i, q_i)`$, coordination number $`z = 10`$, volume and area ratios $`\bar{r} = \sum_k x_k r_k`$, $`\bar{q} = \sum_k x_k q_k`$, $`\theta_i = x_i q_i / \bar{q}`$, and DWSIM's interaction factor $`\tau_{ij}(T) = \exp\!\bigl((-A_{ij} + B_{ij}T + C_{ij}T^2)/(R_{\mathrm{cal}} T)\bigr)`$ with $`\tau_{ij}' = \tau_{ij}(A_{ij}/T^2 + C_{ij})/R_{\mathrm{cal}}`$:

```math
\begin{aligned}
\ln\gamma_i^C &= 1 - \frac{r_i}{\bar{r}} + \ln\!\frac{r_i}{\bar{r}}
  - \frac{z}{2}q_i\!\left(1 - \frac{r_i/\bar{r}}{q_i/\bar{q}} + \ln\!\frac{r_i/\bar{r}}{q_i/\bar{q}}\right), \\
\ln\gamma_i^R &= q_i\!\left(1 - \ln S_i - \sum_{j=1}^{N_c}\frac{\theta_j \tau_{ij}}{S_j}\right),
\qquad S_i = \sum_{j=1}^{N_c}\theta_j\tau_{ji}.
\end{aligned}
```

Because the combinatorial excess Gibbs energy $`g^{E,C}/(RT)`$ is strictly temperature-independent, only the residual term contributes to $`h^E`$:

```math
h^E = R T^2 \sum_{i=1}^{N_c} q_i x_i \frac{\sum_j \theta_j \tau_{ji}'}{S_i}.
```

### 4.3 Wilson (1964)

With reference liquid molar volume ratios $`\Lambda_{ij}(T) = \frac{V_j^L}{V_i^L}\exp\!\left(-\frac{A_{ij}}{R_{\mathrm{cal}} T}\right)`$, $`\Lambda_{ij}' = \Lambda_{ij}\frac{A_{ij}}{R_{\mathrm{cal}} T^2}`$, and $`S_i = \sum_j x_j \Lambda_{ij}`$:

```math
\ln\gamma_i = 1 - \ln S_i - \sum_{k=1}^{N_c}\frac{x_k \Lambda_{ki}}{S_k},
\qquad
\frac{g^E}{RT} = -\sum_{i=1}^{N_c} x_i \ln S_i,
\qquad
h^E = R T^2 \sum_{i=1}^{N_c} x_i \frac{\sum_j x_j \Lambda_{ij}'}{S_i}.
```

### 4.4 UNIFAC and Modified UNIFAC (Dortmund)

Group-contribution models need no binary parameters per compound pair. DWSIM stores the group counts $`\nu_{ki}`$ of every compound in the file; the group volumes $`R_k`$, surface areas $`Q_k`$ and main-group interactions come from the open tables of the MIT-licensed [`thermo`](https://github.com/CalebBell/thermo) package (`src/dwsim2idaes/data`). DWSIM's `UNIFACGroups` ids are not the published subgroup ids (water is stored as 17, published as 16), so [`unifac.py`](../src/dwsim2idaes/unifac.py) translates them first. With $`r_i = \sum_k \nu_{ki} R_k`$, $`q_i = \sum_k \nu_{ki} Q_k`$ and the area $`a_{im}`$ of main group $`m`$ in compound $`i`$:

```math
\begin{aligned}
\ln\gamma_i^C &= 1 - V_i' + \ln V_i' - 5 q_i\left(1 - \frac{V_i}{F_i} + \ln\frac{V_i}{F_i}\right), \\
V_i &= \frac{r_i}{\sum_j x_j r_j},\quad F_i = \frac{q_i}{\sum_j x_j q_j},\quad
V_i' = \frac{r_i^{\,p}}{\sum_j x_j r_j^{\,p}},
\end{aligned}
```

where $`p = 1`$ for UNIFAC and $`p = 3/4`$ for the Dortmund model. The subgroups of one main group share all interactions, so the residual part is summed over main groups; $`\theta_m`$ is the area fraction in the mixture and $`\theta_m^{(i)}`$ the one in pure compound $`i`$:

```math
\begin{aligned}
\ln\gamma_i^R &= \sum_m a_{im}\left[f_m(\theta^{(i)}) - f_m(\theta)\right], \\
f_m(\theta) &= \ln S_m + \sum_n \frac{\theta_n \Psi_{mn}}{S_n},
\qquad
S_n = \sum_m \theta_m \Psi_{mn}, \\
\Psi_{mn} &= \exp\!\left(-\frac{a_{mn} + b_{mn}T + c_{mn}T^2}{T}\right).
\end{aligned}
```

UNIFAC has $`b = c = 0`$. The combinatorial part does not depend on temperature, and with $`A_m = \sum_i x_i a_{im}`$:

```math
h^E = R T^2\left[\sum_m A_m \frac{S_m'}{S_m} - \sum_i x_i \sum_m a_{im} \frac{S_m^{(i)\prime}}{S_m^{(i)}}\right].
```

A compound without groups (ammonia, sulfuric acid) gets Wilson's K-value as in DWSIM and is left out of the sums. An unknown group stops the conversion; a main-group pair without parameters is reported in the conversion notes. So is every pair whose value in DWSIM's own table is not the published one (74 pairs in UNIFAC, mostly with NMP, amides, glycol ethers, fluorinated and silicon groups); the published value is used there, and activity coefficients can then differ a lot from DWSIM.

---

## 5. Complementarity & Smooth VLE, Phase Pruning & Single-Component Degeneracy

### 5.1 Smooth Equilibrium Temperature vs. Complementarity VLE

In an EO solver, phase appearance and disappearance cannot be written as non-differentiable `if/else` branches. Two smooth reformulations are used:

1. **Smooth VLE (`Ideal`, `NRTL`, `UNIQUAC`, `Wilson`)**: Clamps an internal equilibrium temperature $`T_{\mathrm{eq}}`$ smoothly between bubble and dew temperatures via the hyperbolic smooth min/max operators:

```math
\mathrm{smin}_\varepsilon(a, b) = \frac{a + b - \sqrt{(a - b)^2 + \varepsilon}}{2},
\qquad
\mathrm{smax}_\varepsilon(a, b) = \frac{a + b + \sqrt{(a - b)^2 + \varepsilon}}{2},
```

which satisfy the tight uniform error bound $`0 \le \min(a, b) - \mathrm{smin}_\varepsilon(a, b) \le \frac{1}{2}\sqrt{\varepsilon}`$ everywhere (achieved at $`a = b`$).

2. **Cubic Complementarity VLE (`PR`, `PR78`, `SRK`)**: Replaces bubble/dew equations (which fail when light supercritical gases like $`\mathrm{CH}_4`$ or $`\mathrm{H}_2`$ are present) with smooth Fischer–Burmeister complementarity between each phase flow $`F_p \ge 0`$ and temperature/root slacks, scaled per stream by `set_vle_smoothing(m, rel=1e-4)` so $`\varepsilon_k = \max(10^{-4} F_k, 10^{-8})`$. This prevents IDAES's fixed default of `1e-4 mol/s` from smearing small streams across the phase boundary.

### 5.2 Per-Unit Phase Pruning and the Gibbs Phase-Rule Singularity

When a stream is strictly single-phase (e.g., superheated gas across a compressor or subcooled liquid across a pump), putting it in a two-phase VLE block forces the vanished phase's mole fractions onto a weakly conditioned complementarity manifold. With `phases="auto"`, `dwsim2idaes` inspects the DWSIM results on every stream touching unit $`u`$ and instantiates `m.fs.props_vap` (vapor-only) or `m.fs.props_liq` (liquid-only) whenever all attached streams share one phase. Because all three blocks expose identical `FTPx` state variables $`(F, T, P, \mathbf{z})`$, units on different phase sets (and even different property packages in multi-package flowsheets!) connect directly via standard Pyomo `Arc`s.

**Pure fluids that boil or condense (Gibbs phase rule)**: For $`N_c = 1`$ component in $`\Pi = 2`$ coexisting phases, the Gibbs phase rule leaves $`F_{\mathrm{Gibbs}} = N_c - \Pi + 2 = 1`$ intensive degree of freedom: pressure fixes temperature along $`P = P^{\mathrm{sat}}(T)`$, and the vapor fraction $`\beta \in [0, 1]`$ is **not determined** by $`(T, P)`$. Such units (and single sides of heat exchangers) therefore get a one-compound property package with both phases and *no* equilibrium condition ([`purefluid.py`](../src/dwsim2idaes/purefluid.py)). The phase regime DWSIM found closes each state:

| regime | closing equation | determined by the energy balance |
|---|---|---|
| liquid | $`\beta = 0`$ | $`T`$ |
| two-phase | $`\ln P^{\mathrm{sat}}(T) = \ln P`$ | $`\beta`$, from $`h = (1-\beta)\,h_L(T,P) + \beta\,h_V(T,P)`$ |
| vapour | $`\beta = 1`$ | $`T`$ |

* Two-phase streams hand over $`\beta`$ in addition to $`(F, T, P, \mathbf{z})`$; a splitter gives its outlets the $`\beta`$ of its inlet. Where such a stream enters a unit that also holds other compounds, the equilibrium equations of that one inlet state are left out: both phases have the composition of the stream, and $`T`$, $`P`$ and $`\beta`$ come from upstream.
* A specified outlet temperature of a two-phase state is replaced by the vapor fraction of the DWSIM result (with a conversion note).
* $`P^{\mathrm{sat}}(T)`$ is the vapour-pressure correlation of the compound, also with a cubic equation of state. That is DWSIM's own choice for a single compound: it reproduces the stored temperature of 16 of the 19 boiling pure streams in the DWSIM samples within 0.001 K (the other three leave a component separator or a distillation column), while equal fugacities of the two PR or SRK roots miss the same streams by 0.05 to 0.9 K.
* The regimes are inputs, not results. `purefluid.check_regimes(m)` compares every state with $`T^{\mathrm{sat}}(P)`$, and `rt.solve()` logs a warning if one has left its regime. Sweeps, sensitivities and optimizations count such a point as failed.

**Steam tables**: DWSIM's `SteamTables` package (IAPWS-IF97) is mapped to the IAPWS-95 Helmholtz package of IDAES with $`(F, P, h)`$ as state variables ([`steam.py`](../src/dwsim2idaes/steam.py)). Pressure and enthalpy define water in every phase, so no regime is assumed there. A temperature specification becomes the constraint $`T(h, P) = T_{\mathrm{spec}}`$, a vapor fraction $`h = (1-\beta)\,h_L^{\mathrm{sat}}(P) + \beta\,h_V^{\mathrm{sat}}(P)`$. Where a single-phase stream passes to a unit on another property package, temperature and pressure are carried over, as in DWSIM.

---

## 6. Unit Operation Conservation Laws & Specification Equivalence

Every one of the **15 supported DWSIM unit operations** maps to exact steady-state molar, energy, and momentum balances with a one-to-one specification map preserving $`\mathrm{DOF} = 0`$:

| DWSIM Unit | IDAES Model | Governing Equations & Specification Map |
|---|---|---|
| `Heater` / `Cooler` | `Heater` | $`h_{\mathrm{out}} - h_{\mathrm{in}} = Q / F`$, $`P_{\mathrm{out}} = P_{\mathrm{in}} - \Delta P`$; fixes $`T_{\mathrm{out}}`$, $`Q`$, $`\Delta T`$, or $`\beta_{\mathrm{out}}`$ (using $`T_{\mathrm{dew}}`$ / $`T_{\mathrm{bub}}`$ for saturated outlets $`\beta \in \{0, 1\}`$) |
| `Valve`, `OrificePlate` | `PressureChanger` (adiabatic) | Isenthalpic Joule–Thomson throttling: $`h(T_{\mathrm{out}}, P_{\mathrm{out}}) = h(T_{\mathrm{in}}, P_{\mathrm{in}})`$, $`P_{\mathrm{out}}`$ or $`\Delta P`$ fixed |
| `Pump` | `Pump` | Incompressible shaft work $`W_s = F \Delta P / (\rho_L \eta_p)`$, $`h_{\mathrm{out}} = h_{\mathrm{in}} + W_s / F`$ |
| `Compressor` / `Expander` | `PressureChanger` (isentropic) | Reference isentropic state $`s(T_s, P_{\mathrm{out}}) = s(T_{\mathrm{in}}, P_{\mathrm{in}})`$; compressor $`W_s = F(h_s - h_{\mathrm{in}})/\eta_s`$, expander $`W_s = \eta_s F(h_s - h_{\mathrm{in}})`$ (sign convention: $`W_{\mathrm{IDAES}} = -W_{\mathrm{DWSIM,exp}}`$) |
| `Mixer` | `Mixer` | $`F_{\mathrm{out}} z_{i,\mathrm{out}} = \sum_k F_k z_{i,k}`$, $`F_{\mathrm{out}} h_{\mathrm{out}} = \sum_k F_k h_k`$; outlet $`P`$ = smooth min, average, or smooth max (`set_mixer_pressure`) |
| `Splitter` | `Separator` (`totalFlow`) | $`F_k = \phi_k F_{\mathrm{in}}`$, $`\sum_k \phi_k = 1`$, $`T_k = T_{\mathrm{in}}`$, $`P_k = P_{\mathrm{in}}`$, $`\mathbf{z}_k = \mathbf{z}_{\mathrm{in}}`$ |
| `ComponentSeparator` | `Separator` (`componentFlow`) | Per-component split $`F_{k,i} = \phi_{k,i} F_{\mathrm{in},i}`$ with `equal_temperature` and equal pressure |
| `Vessel` | `Flash` (+ `Mixer`) | Adiabatic ($`Q = 0`$) or specified $`(T, P)`$ VLE separator: $`F_{\mathrm{in}} \mathbf{z} = F_V \mathbf{y} + F_L \mathbf{x}`$, $`\hat{f}_i^V = \hat{f}_i^L`$ |
| `HeatExchanger` | `HeatExchanger` (0D) | $`Q_h + Q_c + Q_{\mathrm{loss}} = 0`$, $`Q_c = U A\,\Delta T_{\mathrm{LMTD}}^{\mathrm{Underwood}}`$ where $`\Delta T_{\mathrm{U}} = \bigl[\frac{1}{2}(\Delta T_1^{1/3} + \Delta T_2^{1/3})\bigr]^3`$ |
| `Pipe`, `Tank` | `Heater` (+ `Mixer`) | Steady-state holdup/segment with DWSIM converged $`\Delta P`$ and thermal duty $`Q`$ or $`T_{\mathrm{out}}`$ |
| `Reactor_Conversion` | `StoichiometricReactor` | $`F_{\mathrm{out},i} = F_{\mathrm{in},i} + \sum_r \nu_{r,i}\xi_r`$, $`(-\nu_{r,b})\xi_r = X_r F_{\mathrm{in},b}`$, $`h_{\mathrm{out}} F_{\mathrm{out}} - h_{\mathrm{in}} F_{\mathrm{in}} = Q - \sum_r \xi_r \Delta H_{\mathrm{rxn},r}`$ |
| `Adjust`, `Spec` *(opt.)* | Native Pyomo `Constraint` | Unfixes manipulated variable and appends exact equality $`y_{\mathrm{ctrl}} = y_{\mathrm{set}}`$ or $`y_{\mathrm{dst}} = a y_{\mathrm{src}} + b`$ |

Notice the **Underwood (1970) LMTD approximation** used in `HeatExchanger`:

```math
\Delta T_{\mathrm{U}}(\Delta T_1, \Delta T_2)
= \left(\frac{\Delta T_1^{1/3} + \Delta T_2^{1/3}}{2}\right)^3.
```

Unlike the logarithmic mean $`(\Delta T_1 - \Delta T_2)/\ln(\Delta T_1/\Delta T_2)`$, $`\Delta T_{\mathrm{U}}`$ has **no $`0/0`$ removable singularity at $`\Delta T_1 = \Delta T_2`$**, equals $`\Delta T`$ identically when $`\Delta T_1 = \Delta T_2`$, is strictly monotonic, and matches exact LMTD within `0.15%` for $`\Delta T_1/\Delta T_2 \in [0.5, 2]`$.

### 6.1 Equilibrium-Stage Columns (`MeshColumn`)

DWSIM's own `DistillationColumn` / `AbsorptionColumn` and ChemSep columns (`CapeOpenUO`) become a [`MeshColumn`](../src/dwsim2idaes/column.py): one liquid and one vapour state block per stage from two single-phase packages, stages numbered from the top. With vapour $`V_j`$, liquid $`L_j`$, side draws $`W_j`$ (vapour) and $`U_j`$ (liquid, on stage 1 the distillate) and component feeds $`F_{j,i}`$:

```math
\begin{aligned}
V_{j+1} y_{j+1,i} + L_{j-1} x_{j-1,i} + F_{j,i} &= (V_j + W_j)\, y_{j,i} + (L_j + U_j)\, x_{j,i}, \\
\hat{f}_i^V(T_j, P_j, \mathbf{y}_j) &= \hat{f}_i^L(T_j, P_j, \mathbf{x}_j)\,
\exp\!\left[a_i + b_i\left(\frac{1}{T_j} - \frac{1}{T_m}\right) + \delta_{j,i}\right], \\
\sum_i y_{j,i} &= \sum_i x_{j,i}, \\
V_{j+1} h^V_{j+1} + L_{j-1} h^L_{j-1} + Q^F_j + Q_j + q_j &= (V_j + W_j)\, h^V_j + (L_j + U_j)\, h^L_j.
\end{aligned}
```

Both phases are known to exist on a stage, so no complementarity is needed, also with a cubic equation of state. $`Q_1`$ and $`Q_N`$ are the condenser and reboiler duties; the two specifications of the column (ratio, flow, duty, temperature, mole fraction, recovery, ...) close the system with zero degrees of freedom.

ChemSep's vapour-pressure constants are not in the file. $`a_i`$ and $`b_i`$ are therefore regressed on the stored stage K-values, and what then remains is kept as the constant offsets $`\delta_{j,i}`$ and $`q_j`$, so that the stored profile is the base case. The same is done for a package of DWSIM whose K-values miss the stored ones by more than $`10^{-3}`$. This matters because extractive and azeotropic columns multiply an error in $`K`$: in the extractive column of the sample `Acetonitrile.dwxmz` the calibrated $`K`$ are off by 0.12% in the median and 2.5% on the worst stage, which makes the reboiler duty 46% too low; with the offsets it is off by 0.1%. A conversion note reports every calibration, and `unit.anchor.set_value(0)` removes the offsets. A column whose calibrated model still misses the stage compositions by more than 0.01 in the median or 0.1 on any stage, or whose stored profile does not close its own balances, stays cut.

A solvent loop can look converged in DWSIM while its make-up and its losses differ (0.0023 mol/s in, 0.0001 mol/s out). The steady state of the closed loop is then far from the stored one, so such a recycle stays a specified stream, with a note.

---

## 7. Tear-Free Warm-Start Initialization, IPOPT Barrier Tuning & EO Optimization

### 7.1 Tear-Free Decoupled Unit Initialization

Conventional IDAES flowsheet initialization requires topological sorting, selecting tear streams, and running outer sequential substitution until the tear residuals shrink. Because DWSIM already converged the flowsheet, every stream's state $`\mathbf{w}_s^{\mathrm{DW}}`$ is embedded in `STREAMS`. [`rt.initialize()`](../src/dwsim2idaes/runtime.py) therefore loads $`\mathbf{w}_s^{\mathrm{DW}}`$ into every port and state block and initializes each unit **independently in arbitrary order**, falling back to `_direct_unit_init()` (fixing inlets at DWSIM values and solving the square unit block directly) if IDAES's generic initializer fails.

### 7.2 IPOPT Warm-Start Barrier Parameters

Default IPOPT cold-start settings (`bound_push = 0.01`, `mu_init = 0.1`) push variables away from their bounds to center the barrier trajectory. For a converged DWSIM state where vanished phases sit at $`F_p \approx 0`$, pushing away from bounds destroys the warm start. `WARM_START = {"bound_push": 1e-8, "bound_frac": 1e-8, "mu_init": 1e-6}` keeps IPOPT in the local quadratic-convergence basin of Newton's method, falling back automatically only if needed: first to the VLE smoothing that IDAES declares (a fixed $`10^{-4}`$ mol/s and 0.01 K, wider than the scaled one for small streams and narrower for large ones), from whose solution the model is solved again with the scaled smoothing where that is the narrower one, and last to cold-start defaults.

### 7.3 Implicit Function Theorem Sensitivities & Simultaneous EO Optimization

Around a converged square solution $`\mathbf{F}(\mathbf{x}^*(\mathbf{u}), \mathbf{u}) = \mathbf{0}`$ with nonsingular Jacobian $`\mathbf{F}_{\mathbf{x}} = \partial\mathbf{F}/\partial\mathbf{x}`$, the Implicit Function Theorem defines the exact sensitivity of any derived engineering output $`y(\mathbf{x}, \mathbf{u})`$ to a fixed specification $`u_j`$:

```math
\frac{d\mathbf{x}^*}{d\mathbf{u}} = -\mathbf{F}_{\mathbf{x}}^{-1}\mathbf{F}_{\mathbf{u}},
\qquad
S_{ij} = \frac{dy_i}{du_j} = \frac{\partial y_i}{\partial u_j} - \frac{\partial y_i}{\partial \mathbf{x}}\mathbf{F}_{\mathbf{x}}^{-1}\frac{\partial\mathbf{F}}{\partial u_j},
\qquad
E_{ij} = \frac{u_j}{y_i} S_{ij}.
```

[`sensitivity_analysis()`](../src/dwsim2idaes/analysis.py) evaluates both $`S_{ij}`$ and the dimensionless elasticity $`E_{ij}`$ via warm-started symmetric perturbations $`u_j \pm h_j`$ (each solving in milliseconds from the cached snapshot), while [`optimize_flowsheet()`](../src/dwsim2idaes/analysis.py) unfixes decision variables $`\mathbf{u}_{\mathrm{dec}} \in [\mathbf{u}_L, \mathbf{u}_U]`$ and solves the full nonlinear program simultaneously via IPOPT's primal-dual interior-point KKT system:

```math
\min_{\mathbf{x},\, \mathbf{u}_{\mathrm{dec}}} \; J(\mathbf{x}, \mathbf{u}_{\mathrm{dec}})
\qquad \text{subject to} \qquad
\mathbf{F}(\mathbf{x}, \mathbf{u}_{\mathrm{dec}}) = \mathbf{0}, \quad
\mathbf{g}(\mathbf{x}, \mathbf{u}_{\mathrm{dec}}) \le \mathbf{0}, \quad
\mathbf{u}_L \le \mathbf{u}_{\mathrm{dec}} \le \mathbf{u}_U.
```

---

## 8. 175-Sample DWSIM Benchmark Audit & Theory ↔ Code ↔ Verification Map

Baseline validation over all **175 sample flowsheets** in the DWSIM repository is logged in [`docs/validation.md`](validation.md) and [`docs/validation.jsonl`](validation.jsonl): `175/175` read without error, `60` convertible in v0.1.0 (`41` solved to `optimal`, `22` within `1 K`, `1%` flow, and `1%` duty everywhere). The three v0.1.0 blockers targeted by v0.2.0—**NRTL/UNIQUAC** (28 files), **multi-property-package flowsheets** (20 files), and the **SRK IPOPT crash** (3 files)—are directly addressed in the upgraded engine.

| Theoretical Topic | Implementation | Verification Check(s) |
|---|---|---|
| 10-pt Gauss–Legendre $`h^{\mathrm{ig}}`$ & $`u = \ln T`$ $`s^{\mathrm{ig}}`$ | [`correlations.py`](../src/dwsim2idaes/correlations.py) | `verify_math.py` Checks 1–3; `test_correlations.py` |
| Exact analytic $`dP^{\mathrm{sat}}/dT`$ & log-space $`\ln P^{\mathrm{sat}}`$ | [`correlations.py`](../src/dwsim2idaes/correlations.py), [`thermo.py`](../src/dwsim2idaes/thermo.py) | `verify_math.py` Checks 4–5; `test_v02_features.py` |
| Pitzer $`\Delta H_{\mathrm{vap}}`$, Rackett $`\rho_L`$, ChEDL/CoolProp $`C_p`$ | [`correlations.py`](../src/dwsim2idaes/correlations.py) | `verify_math.py` Checks 6–7; `test_v02_features.py` |
| PR, PR-78 $`\kappa(\omega)`$, SRK cubic & departure functions | [`thermo.py`](../src/dwsim2idaes/thermo.py) | `verify_math.py` Checks 8–10; `test_v02_features.py` |
| Upstream IDAES/ASL SRK `b = -1.0` Hessian fix | [`thermo.py`](../src/dwsim2idaes/thermo.py) | `verify_math.py` Check 11; `test_srk_and_pr78_*` |
| NRTL, UNIQUAC, Wilson Gibbs–Duhem & Gibbs–Helmholtz | [`thermo.py`](../src/dwsim2idaes/thermo.py) | `verify_math.py` Checks 12–15; `test_activity_*` |
| Poynting factor, Henry's law, enthalpy methods, Lee–Kesler | [`correlations.py`](../src/dwsim2idaes/correlations.py), [`thermo.py`](../src/dwsim2idaes/thermo.py), [`lee_kesler.py`](../src/dwsim2idaes/lee_kesler.py) | `test_v040_thermo.py` |
| Smooth min/max error bound & Underwood LMTD exactness | [`correlations.py`](../src/dwsim2idaes/correlations.py), [`runtime.py`](../src/dwsim2idaes/runtime.py) | `verify_math.py` Checks 16–17 |
| Isentropic compression, Joule–Thomson, stoichiometry & EO IFT | [`codegen.py`](../src/dwsim2idaes/codegen.py), [`analysis.py`](../src/dwsim2idaes/analysis.py) | `verify_math.py` Checks 18–21; `test_v02_features.py` |
| 175-sample `validation.jsonl` & README numeric parity | [`docs/validation.jsonl`](validation.jsonl) | `verify_math.py` Check 22 |

# `dwsim2idaes` 数学与物理第一性原理推导

[English](MATH_AND_PHYSICS.md) · **简体中文** · [← 返回 README](../README.zh-CN.md)

`dwsim2idaes` 的每一个模块都将 DWSIM `.dwxmz`/`.dwxml` 文件中存储的序贯模块法热力学、单元操作与流程拓扑，精确编译为 IDAES/Pyomo 中光滑可微的方程导向（Equation-Oriented, EO）代数系统——完整保留 DWSIM 的参考态、物性关联式方程、二元交互参数与自由度约束，使 IPOPT 既能复现 DWSIM 收敛解，又可立刻开展联立灵敏度分析与非线性优化。

下文全部公式与数值加固结论均与 [`src/dwsim2idaes/`](../src/dwsim2idaes/) 中的实际代码逐一对应，并由 [`scripts/verify_math.py`](../scripts/verify_math.py) 中的 **23 项独立自动化数值校验**实时验证，全部 TeX 公式均通过 [`scripts/check_math.mjs`](../scripts/check_math.mjs) 的 MathJax 语法与版面宽度校验。

---

## 目录

1. [序贯模块法与方程导向流程模拟及自由度理论](#1-序贯模块法与方程导向流程模拟及自由度理论)
2. [物性关联式、高斯–勒让德积分与解析导数](#2-物性关联式高斯勒让德积分与解析导数)
3. [立方型状态方程（PR / PR-78 / SRK）与上游 IDAES/ASL SRK 崩溃根因证明](#3-立方型状态方程pr--pr-78--srk与上游-idaesasl-srk-崩溃根因证明)
4. [非理想活度系数模型（NRTL / UNIQUAC / Wilson）与 Gibbs–Helmholtz 过剩热力学](#4-非理想活度系数模型nrtl--uniquac--wilson与-gibbshelmholtz-过剩热力学)
5. [互补与平滑气液平衡（VLE）、按单元相态裁剪与纯物质相变退化](#5-互补与平滑气液平衡vle按单元相态裁剪与纯物质相变退化)
6. [单元操作守恒律与规定量等价映射](#6-单元操作守恒律与规定量等价映射)
7. [免撕裂热启动初始化、IPOPT 障碍参数调优与 EO 灵敏度/优化](#7-免撕裂热启动初始化ipopt-障碍参数调优与-eo-灵敏度优化)
8. [175 组 DWSIM 官方样例核查与理论 ↔ 代码 ↔ 验证对照表](#8-175-组-dwsim-官方样例核查与理论--代码--验证对照表)

---

## 1. 序贯模块法与方程导向流程模拟及自由度理论

### 1.1 有向流程图、循环撕裂与联立牛顿系统

稳态化工流程可建模为有向多重图 $`G = (\mathcal{U}, \mathcal{S})`$：节点 $`u \in \mathcal{U}`$ 为单元操作，有向边 $`s \in \mathcal{S}`$ 为物流，携带状态向量 $`\mathbf{w}_s = (F_s, T_s, P_s, \mathbf{z}_s) \in \mathbb{R}_+ \times \mathbb{R}_+ \times \mathbb{R}_+ \times \Delta^{N_c - 1}`$。

* **序贯模块法（SM，DWSIM）**：每个单元 $`u`$ 是黑箱映射 $`\mathbf{w}_{\mathrm{out}} = \Phi_u(\mathbf{w}_{\mathrm{in}}, \mathbf{p}_u)`$。图中任意有向环都必须插入**撕裂物流**（`Recycle` 块）并用 Wegstein 或 Broyden 不动点迭代 $`\mathbf{w}^{(k+1)} = \mathcal{F}(\mathbf{w}^{(k)})`$ 逐轮收敛；外层设计规定（`Adjust` 块）还需再套一层无导数割线/Brent 循环。
* **方程导向法（EO，IDAES/Pyomo）**：全部物料衡算、能量衡算、相平衡条件、单元规定量及连接等式（`Arc`）一次性组装为大型稀疏非线性方程组：

```math
\mathbf{F}(\mathbf{x}, \mathbf{u}) = \mathbf{0},
\qquad
\mathbf{x} \in \mathbb{R}^{n_x}, \quad \mathbf{u} \in \mathbb{R}^{n_u},
```

其中 $`\mathbf{x}`$ 为待求流股与单元内部变量，$`\mathbf{u}`$ 为固定规定量（进料、热负荷、出口温压、分流比、转化率）。在方程导向形式中，所有 `Recycle` 块完全消失，退化为连接源端口与目标端口的普通等式 `Arc`：

```math
F_{\mathrm{dst}} = F_{\mathrm{src}}, \quad
T_{\mathrm{dst}} = T_{\mathrm{src}}, \quad
P_{\mathrm{dst}} = P_{\mathrm{src}}, \quad
z_{i,\mathrm{dst}} = z_{i,\mathrm{src}}
\quad (i = 1, \dots, N_c).
```

### 1.2 自由度守恒与无进料闭环秩亏定理

适定的稳态模拟方阵问题必须满足自由度严格为零：

```math
\mathrm{DOF} \;=\; n_{\mathrm{var,free}} - n_{\mathrm{eq,active}} \;=\; 0.
```

[`src/dwsim2idaes/runtime.py`](../src/dwsim2idaes/runtime.py) 中的 `fast_statistics()` 在遍历激活等式约束时共享命名表达式缓存，在不改变统计结果的前提下，将多组分立方状态方程流程的自由度检查从数十秒压缩至毫秒级。

**无进料闭环秩亏定理（制冷循环 / 闭式布雷顿循环）**：若连通子图 $`\mathcal{U}_c \subseteq \mathcal{U}`$ 没有任何外部进料物流进入，则将子图内所有单元的稳态组分摩尔衡算求和会得到恒等式：

```math
\sum_{u \in \mathcal{U}_c} \left(\sum_{s \in \mathrm{out}(u)} F_s z_{i,s} - \sum_{s \in \mathrm{in}(u)} F_s z_{i,s}\right)
\equiv 0
\qquad (i = 1, \dots, N_c),
```

致使循环总流量 $`F`$ 与 $`N_c - 1`$ 个独立组成在稳态衡算中无法唯一确定（雅可比零空间维数 $`\ge N_c`$）。[`_close_loops()`](../src/dwsim2idaes/codegen.py) 通过从进料端口出发的广度优先搜索识别出所有无进料闭环，并在每个闭环的一条弧上调用 `rt.close_loop(arc, flow_mol, mole_frac)`：仅停用该弧的流量与组成等式并按 DWSIM 充注量固定，同时**保持温度与压力等式闭合**，从而在维持能量与压降闭环的同时恢复满秩。

---

## 2. 物性关联式、高斯–勒让德积分与解析导数

### 2.1 DWSIM / ChemSep 温度方程与多数据库单位归一化

[`src/dwsim2idaes/correlations.py`](../src/dwsim2idaes/correlations.py) 完整复刻了 DWSIM `PropertyPackage.CalcCSTDepProp` 的全部 25 个编号方程（`1–6`, `10–17`, `100–106`, `115`, `119`, `207–208`），并统一使用 Pyomo 兼容的 `exp`/`log`，让同一套实现既能求值普通浮点数又能构造符号表达式树。

`cp_ig_spec` 将 DWSIM 各化合物数据库的不同单位约定统一归一化至 $`\mathrm{J/(mol\cdot K)}`$：

| DWSIM `OriginalDB` | 原始方程单位 | 换算至 $`\mathrm{J/(mol\cdot K)}`$ | 积分实现 |
|---|---|---|---|
| `DWSIM`、`""` | $`\mathrm{kJ/(kmol\cdot K)}`$（多项式） | $`\times 1`$ | 解析多项式积分 |
| `CheResources` | $`\mathrm{cal/(mol\cdot K)}`$（三次式） | $`\times 4.1868`$ | 解析多项式积分 |
| `ChemSep`、`User` | $`\mathrm{J/(kmol\cdot K)}`$（方程编号 $`n`$） | $`\times 10^{-3}`$ | 多项式解析或 10 点高斯–勒让德 |
| `ChEDL Thermo`、`CoolProp`、`Biodiesel` | $`\mathrm{kJ/(kg\cdot K)}`$（方程编号 $`n`$） | $`\times M_w\;[\mathrm{g/mol}]`$ | 多项式解析或 10 点高斯–勒让德 |

### 2.2 参考态与 10 点高斯–勒让德理想气体焓/熵积分

DWSIM 采用**无生成焓理想气体参考态**（$`T_{\mathrm{ref}} = 298.15\;\mathrm{K}`$、$`P_{\mathrm{ref}} = 101325\;\mathrm{Pa}`$）：

```math
h_i^{\mathrm{ig}}(T) = \int_{T_{\mathrm{ref}}}^{T} C_{p,i}^{\mathrm{ig}}(\tau)\,d\tau,
\qquad
s_i^{\mathrm{ig}}(T, P_{\mathrm{ref}}) = \int_{T_{\mathrm{ref}}}^{T} \frac{C_{p,i}^{\mathrm{ig}}(\tau)}{\tau}\,d\tau.
```

多项式直接解析积分；对无初等原函数的指数型 ChemSep 方程（如 **16 号方程** $`C_p(T) = A + \exp(B/T + C + DT + ET^2)`$），将 $`[T_{\mathrm{ref}}, T]`$ 仿射映射至 $`[0, 1]`$ 上的 10 点高斯–勒让德求积节点 $`\{(x_k, w_k)\}_{k=1}^{10}`$（代数精度达 $`2n - 1 = 19`$ 阶）：

```math
h_i^{\mathrm{ig}}(T) \approx (T - T_{\mathrm{ref}})\sum_{k=1}^{10} w_k\,C_{p,i}^{\mathrm{ig}}\!\bigl(T_{\mathrm{ref}} + x_k(T - T_{\mathrm{ref}})\bigr).
```

对于熵积分，$`1/\tau`$ 因子在深冷温区会降低多项式逼近速度。通过精确对数变量代换 $`u = \ln(\tau / T_{\mathrm{ref}}) \implies d\tau / \tau = du`$，被积函数化为极其光滑的 $`C_{p,i}^{\mathrm{ig}}(T_{\mathrm{ref}} e^u)`$：

```math
s_i^{\mathrm{ig}}(T, P_{\mathrm{ref}})
= \int_{0}^{\ln(T/T_{\mathrm{ref}})} C_{p,i}^{\mathrm{ig}}\!\bigl(T_{\mathrm{ref}} e^{u}\bigr)\,du
\approx \ln\!\left(\frac{T}{T_{\mathrm{ref}}}\right)
\sum_{k=1}^{10} w_k\,C_{p,i}^{\mathrm{ig}}\!\Bigl(T_{\mathrm{ref}} \exp\!\bigl(x_k \ln(T/T_{\mathrm{ref}})\bigr)\Bigr).
```

在甲烷 ChemSep 16 号方程 $`298.15\;\mathrm{K} \to 1000\;\mathrm{K}`$ 与深冷 $`100\;\mathrm{K}`$ 区间上，10 点求积对照 `scipy.integrate.quad` 均达到 **`< 10⁻¹²` 相对精度**，且向 IPOPT 提供精确解析二阶导。

### 2.3 饱和蒸气压解析导数、对数形式与 Pitzer 汽化热后备

v0.2.0 用精确解析导数 `dpsat_dT_value` 取代了 v0.1.0 中 `h = 0.01 K` 的数值中心差分（覆盖全部 25 个编号方程与 Lee–Kesler 关联式），并补充直接对数形式 `return_log_expression`（避免 `LogBubbleDew` 中 `log(exp(...))` 溢出）：

```math
\frac{d P^{\mathrm{sat}}_{101}}{dT}
= P^{\mathrm{sat}}_{101}(T)\left(-\frac{B}{T^2} + \frac{C}{T} + D E T^{E-1}\right),
\qquad
\frac{d P^{\mathrm{sat}}_{\mathrm{LK}}}{dT}
= \frac{P^{\mathrm{sat}}_{\mathrm{LK}}(T)}{T_c}\bigl(f_0'(T_r) + \omega f_1'(T_r)\bigr).
```

当 `User` / `ChEDL Thermo` / `CoolProp` 化合物缺少汽化热关联式时，`hvap_spec(..., allow_pitzer=True)` 自动回退至平滑截断在 $`T_e = \mathrm{smin}_\varepsilon(T, 0.9999 T_c)`$ 的 **Pitzer 偏心因子关联式**：

```math
\Delta H_{\mathrm{vap}}(T)
= R T_c \Bigl[7.08\,(1 - T_r)^{0.354} + 10.95\,\omega\,(1 - T_r)^{0.456}\Bigr],
\qquad T_r = \frac{T_e}{T_c}.
```

非立方型（理想 / 活度系数）物性包的纯组分液相基准焓与熵满足 Clausius–Clapeyron 热力学一致性：

```math
\begin{aligned}
h_{i,\mathrm{liq}}^{\mathrm{pure}}(T) &= h_i^{\mathrm{ig}}(T) - \Delta H_{\mathrm{vap},i}(T), \\
s_{i,\mathrm{liq}}^{\mathrm{pure}}(T) &= s_i^{\mathrm{ig}}(T, P_{\mathrm{ref}}) - \frac{\Delta H_{\mathrm{vap},i}(T)}{T} - R\ln\!\frac{P_i^{\mathrm{sat}}(T)}{P_{\mathrm{ref}}}.
\end{aligned}
```

---

## 3. 立方型状态方程（PR / PR-78 / SRK）与上游 IDAES/ASL SRK 崩溃根因证明

### 3.1 统一双参数立方模板与 Robinson–Peng (1978) 偏心因子支路

Peng–Robinson（`PR`、`PR78`）与 Soave–Redlich–Kwong（`SRK`）统一为双参数模板 $`(u, w)`$：

```math
\begin{aligned}
P &= \frac{RT}{v - b_m} - \frac{a_m(T)}{v^2 + u b_m v + w b_m^2}, \\
(u, w, \Omega_a, \Omega_b) &= \begin{cases}
(2,\; -1,\; 0.45724,\; 0.07780), & \text{PR / PR-78}, \\
(1,\; 0,\; 0.42748,\; 0.08664), & \text{SRK}.
\end{cases}
\end{aligned}
```

采用经典范德华单流体混合规则 $`a_m = \sum_{i,j} x_i x_j (1 - k_{ij})\sqrt{a_i(T)a_j(T)}`$ 与 $`b_m = \sum_i x_i b_i`$，其中 **PR-1978 (`DwsimCubicPR78`)** 对重质/极性组分（$`\omega > 0.491`$）使用精确三次修正支路：

```math
\kappa_{\mathrm{PR78}}(\omega) = \begin{cases}
0.37464 + 1.54226\,\omega - 0.26992\,\omega^2, & \omega \le 0.491, \\
0.379642 + 1.48503\,\omega - 0.164423\,\omega^2 + 0.016666\,\omega^3, & \omega > 0.491.
\end{cases}
```

令 $`A = a_m P / (RT)^2`$、$`B = b_m P / (RT)`$、$`\Delta = \sqrt{u^2 - 4w}`$，压缩因子 $`Z = Pv/(RT)`$ 满足首一三次方程：

```math
Z^3 + c_2 Z^2 + c_1 Z + c_0 = 0,
\qquad
\begin{cases}
c_2 = -(1 + B - u B), \\
c_1 = A - u B - (u - w)B^2, \\
c_0 = -(A B + w B^2 + w B^3),
\end{cases}
```

等温偏离焓、偏离熵与组分对数逸度系数为：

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

### 3.2 上游 IDAES/ASL SRK 段错误/总线错误根因与精确修复

在 `dwsim2idaes 0.1.0` 中，IPOPT 在 4 个 SRK 样例中的 3 个上发生段错误（Linux `SIGSEGV` / macOS ARM64 `SIGBUS -10`），而相同流程改用 PR 却能顺利求解。

通过对最小 2 单元 SRK 闪蒸算例（`u_COOLER` + `u_FLASH`）逐项二分排查，锁定三条决定性证据：
1. 开启精确 Hessian（无论 `ma27` 还是 `mumps`）均在第 0 次迭代以信号 `-10` 崩溃；改为 `hessian_approximation = limited-memory`（跳过外部函数二阶导）即零崩溃收敛。
2. 停用含 `enth_mol_phase` 的 `enthalpy_balances` 约束后立即最优收敛。
3. 核查上游 IDAES `ceos_common.CubicThermoExpressions.z_liq` / `z_vap` 发现精确代数退化：

```math
c_2 = -(1 + B - u B) = \begin{cases}
B - 1 & (\text{PR: } u = 2, \text{ 非平凡依赖于 } B), \\
-(1 + B - 1 \cdot B) \equiv -1 & (\text{SRK: } u = 1, w = 0, \text{ 恒等于常数 }-1!).
\end{cases}
```

由于 Pyomo 构建符号树时不会化简 `B - B`，NL 写入器把含自抵消项的表达式 `-(1.0 + B - 1*B)` 作为第 0 个参数传给 AMPL C 外部函数 `cubic_root_l/h(c_2, c_1, c_0)`；在 `enthalpy_balances` 的精确 Hessian 稀疏组装中触发 ASL 内存越界崩溃。

**修复方案（[`src/dwsim2idaes/thermo.py`](../src/dwsim2idaes/thermo.py) 中的 `patch_idaes_srk_cubic_roots`）**：对 `CubicType.SRK` 直接代入精确代数恒等式 $`c_2 = -1.0`$、$`c_1 = A - B - B^2`$、$`c_0 = -AB`$，**零近似**彻底根除段错误，并让 SRK 得以启用 `CubicComplementarityVLE`（求解时间从 `1.59 s` 降至 `0.48 s`，零初始化失败）。

---

## 4. 非理想活度系数模型（NRTL / UNIQUAC / Wilson）与 Gibbs–Helmholtz 过剩热力学

在 v0.1.0 的 175 个样例统计中，活度系数模型（NRTL 17 个 + UNIQUAC 11 个 = 28 个）是排名第一的物性包阻塞项。v0.2.0 将 **`DwsimNRTL`**、**`DwsimUNIQUAC`** 与 **`DwsimWilson`** 实现为原生 IDAES 模块化液相状态方程，配合理想气体汽相、修正 Raoult $`\gamma\text{–}\phi`$ 对数逸度相平衡、`SmoothVLE` 与 `LogBubbleDew`：

```math
\ln \hat{f}_i^{L}(T, \mathbf{x}) = \ln x_i + \ln\gamma_i(T, \mathbf{x}) + \ln P_i^{\mathrm{sat}}(T)
\;=\;
\ln y_i + \ln P = \ln \hat{f}_i^{V}(T, P, \mathbf{y}).
```

三者均严格沿用 DWSIM 的 $`R_{\mathrm{cal}} = 1.98721\;\mathrm{cal/(mol\cdot K)}`$ 参数化约定，满足 **Gibbs–Duhem 恒等式** $`\sum_i x_i\,d\ln\gamma_i = 0`$，并给出闭式解析 **Gibbs–Helmholtz 过剩焓与过剩熵**（彻底取代 DWSIM 内部带步长噪声的数值差分 `DLNGAMMA_DT`）：

```math
h^E = -R T^2 \left(\frac{\partial (g^E / RT)}{\partial T}\right)_{P, \mathbf{x}},
\qquad
s^E = \frac{h^E - g^E}{T}.
```

### 4.0 DWSIM 实际采用的参考逸度与焓（v0.4.0）

上式是教科书形式。DWSIM 在活度系数物性包中还给液相逸度乘上 Poynting 因子（取压差的*绝对值*，文件可以关闭），并在临界温度以上用亨利常数 $`H_i`$ 代替饱和蒸气压（Raoult 物性包只做后一项）：

```math
\ln\frac{\hat{f}_i^{L}}{x_i} =
\begin{cases}
\ln\gamma_i + \ln P_i^{\mathrm{sat}}(T) + \dfrac{V_i^{L}(T)\,\sqrt{(P - P_i^{\mathrm{sat}})^2 + \varepsilon^2}}{RT}, & T < 0.98\,T_{c,i}, \\[2ex]
\ln H_i(T), \quad H_i = \dfrac{\rho_w/M_w}{H_i^{cp}\exp\!\left[C_i\left(\frac{1}{T} - \frac{1}{298.15\,\mathrm{K}}\right)\right]}, & T > 1.02\,T_{c,i},
\end{cases}
```

其中 $`\rho_w/M_w = 996/18\ \mathrm{kmol/m^3}`$；两个温度之间对逸度作线性插值（Raoult 物性包没有这个区间，在 $`T_c`$ 处直接切换）；$`\varepsilon = 100\ \mathrm{Pa}`$ 用来磨圆绝对值的尖角，便于 IPOPT 求解。$`H^{cp}`$ 与 $`C`$ 取自 Sander 的汇编（Atmos. Chem. Phys. 23, 10901, 2023）；DWSIM 8.4.5 及以后的版本有 168 种组分的常数，其余组分外推蒸气压方程；更早的版本只有 18 种，其余组分使用氮气的数值。转换器会用文件中保存的两相物流核对所选数值，并写入转换说明。在明显低于最冷物流的温度（转换说明中给出具体数值），$`H_i`$ 被向下弯折，使光滑 VLE 公式求解的泡点留在温度上下界之内。

焓的算法也由文件指定：

| 设置 | 模型中的液相焓 |
|---|---|
| Ideal | $`h^{ig} - \Delta h^{vap} + P V^L`$；较旧版本的文件不含 $`P V^L`$（活度系数物性包 5.2.6800 之前，Raoult 物性包 5.6 之前） |
| Excess（6.7 至 8.6.1 的默认值） | 同上 $`+\,h^E`$；DWSIM 8.6.5 之前的版本是减去这一项，对应文件取 $`-\,h^E`$；其中 DWSIM 的 $`h^E = -RT^2\sum_i x_i\,\partial\gamma_i/\partial T`$（Gibbs–Helmholtz 求和的每一项乘以 $`\gamma_i`$） |
| Lee–Kesler（5.8 至 6.6 以及 8.7 起的默认值） | $`h^{ig}`$ + Lee–Kesler (1975) 状态方程的偏离焓，汽相同样处理 |

Lee–Kesler 偏离焓需要简单流体和正辛烷在 $`T_r`$、$`P_r`$ 下的对比密度 $`y`$：$`P_r/T_r = y\,Z(T_r, y)`$。它们是状态块中的变量，该方程是相应的约束。$`T_r`$ 与 $`P_r/T_r`$ 被限制在该相所在的分支内（饱和或亚稳态），因为不存在的那一相没有自己的根。

### 4.1 NRTL 模型（Renon & Prausnitz, 1968）

记 $`\tau_{ij}(T) = \frac{A_{ij} + B_{ij}T + C_{ij}T^2}{R_{\mathrm{cal}} T}`$、$`\tau_{ij}' = \frac{-A_{ij}/T^2 + C_{ij}}{R_{\mathrm{cal}}}`$、$`G_{ij} = \exp(-\alpha_{ij}\tau_{ij})`$，以及辅助和 $`S_i = \sum_j x_j G_{ji}`$、$`C_i = \sum_j x_j G_{ji}\tau_{ji}`$：

```math
\ln\gamma_i = \frac{C_i}{S_i} + \sum_{j=1}^{N_c} \frac{x_j G_{ij}}{S_j}\left(\tau_{ij} - \frac{C_j}{S_j}\right),
\qquad
\frac{g^E}{RT} = \sum_{i=1}^{N_c} x_i \frac{C_i}{S_i}.
```

对 $`g^E/(RT)`$ 直接解析求导即得 `nrtl_excess_gh` 中实现的 $`O(N_c^2)`$ 精确过剩焓：

```math
h^E = -R T^2 \sum_{i=1}^{N_c} x_i \frac{C_i' S_i - C_i S_i'}{S_i^2},
\qquad
\begin{cases}
S_i' = -\sum_j x_j \alpha_{ji} G_{ji}\tau_{ji}', \\
C_i' = \sum_j x_j G_{ji}\tau_{ji}'(1 - \alpha_{ji}\tau_{ji}).
\end{cases}
```

### 4.2 UNIQUAC 模型（Abrams & Prausnitz, 1975）

由纯组分体积与面积结构参数 $`(r_i, q_i)`$、配位数 $`z = 10`$、$`\bar{r} = \sum_k x_k r_k`$、$`\bar{q} = \sum_k x_k q_k`$、$`\theta_i = x_i q_i / \bar{q}`$ 及 DWSIM 能量项 $`\tau_{ij}(T) = \exp\!\bigl((-A_{ij} + B_{ij}T + C_{ij}T^2)/(R_{\mathrm{cal}} T)\bigr)`$（导数 $`\tau_{ij}' = \tau_{ij}(A_{ij}/T^2 + C_{ij})/R_{\mathrm{cal}}`$）：

```math
\begin{aligned}
\ln\gamma_i^C &= 1 - \frac{r_i}{\bar{r}} + \ln\!\frac{r_i}{\bar{r}}
  - \frac{z}{2}q_i\!\left(1 - \frac{r_i/\bar{r}}{q_i/\bar{q}} + \ln\!\frac{r_i/\bar{r}}{q_i/\bar{q}}\right), \\
\ln\gamma_i^R &= q_i\!\left(1 - \ln S_i - \sum_{j=1}^{N_c}\frac{\theta_j \tau_{ij}}{S_j}\right),
\qquad S_i = \sum_{j=1}^{N_c}\theta_j\tau_{ji}.
\end{aligned}
```

组合项 $`g^{E,C}/(RT)`$ 与温度无关，因此过剩焓仅由残余项给出：

```math
h^E = R T^2 \sum_{i=1}^{N_c} q_i x_i \frac{\sum_j \theta_j \tau_{ji}'}{S_i}.
```

### 4.3 Wilson 模型（1964）

记参考液相摩尔体积比 $`\Lambda_{ij}(T) = \frac{V_j^L}{V_i^L}\exp\!\left(-\frac{A_{ij}}{R_{\mathrm{cal}} T}\right)`$、$`\Lambda_{ij}' = \Lambda_{ij}\frac{A_{ij}}{R_{\mathrm{cal}} T^2}`$ 与 $`S_i = \sum_j x_j \Lambda_{ij}`$：

```math
\ln\gamma_i = 1 - \ln S_i - \sum_{k=1}^{N_c}\frac{x_k \Lambda_{ki}}{S_k},
\qquad
\frac{g^E}{RT} = -\sum_{i=1}^{N_c} x_i \ln S_i,
\qquad
h^E = R T^2 \sum_{i=1}^{N_c} x_i \frac{\sum_j x_j \Lambda_{ij}'}{S_i}.
```

### 4.4 UNIFAC 与修正 UNIFAC（Dortmund）

基团贡献模型不需要逐对化合物的二元参数。DWSIM 在文件中保存每个化合物的基团数 $`\nu_{ki}`$；基团体积 $`R_k`$、表面积 $`Q_k`$ 与主基团相互作用参数取自 MIT 许可的 [`thermo`](https://github.com/CalebBell/thermo) 包的公开参数表（`src/dwsim2idaes/data`）。DWSIM 的 `UNIFACGroups` 编号与文献中的子基团编号不同（水存为 17，文献编号为 16），因此 [`unifac.py`](../src/dwsim2idaes/unifac.py) 会先做编号换算。记 $`r_i = \sum_k \nu_{ki} R_k`$、$`q_i = \sum_k \nu_{ki} Q_k`$，$`a_{im}`$ 为化合物 $`i`$ 中主基团 $`m`$ 的面积：

```math
\begin{aligned}
\ln\gamma_i^C &= 1 - V_i' + \ln V_i' - 5 q_i\left(1 - \frac{V_i}{F_i} + \ln\frac{V_i}{F_i}\right), \\
V_i &= \frac{r_i}{\sum_j x_j r_j},\quad F_i = \frac{q_i}{\sum_j x_j q_j},\quad
V_i' = \frac{r_i^{\,p}}{\sum_j x_j r_j^{\,p}},
\end{aligned}
```

其中 UNIFAC 取 $`p = 1`$，Dortmund 模型取 $`p = 3/4`$。同一主基团的子基团具有相同的相互作用参数，因此残余项按主基团求和；$`\theta_m`$ 为混合物中的面积分数，$`\theta_m^{(i)}`$ 为纯化合物 $`i`$ 中的面积分数：

```math
\begin{aligned}
\ln\gamma_i^R &= \sum_m a_{im}\left[f_m(\theta^{(i)}) - f_m(\theta)\right], \\
f_m(\theta) &= \ln S_m + \sum_n \frac{\theta_n \Psi_{mn}}{S_n},
\qquad
S_n = \sum_m \theta_m \Psi_{mn}, \\
\Psi_{mn} &= \exp\!\left(-\frac{a_{mn} + b_{mn}T + c_{mn}T^2}{T}\right).
\end{aligned}
```

UNIFAC 中 $`b = c = 0`$。组合项与温度无关，记 $`A_m = \sum_i x_i a_{im}`$，则：

```math
h^E = R T^2\left[\sum_m A_m \frac{S_m'}{S_m} - \sum_i x_i \sum_m a_{im} \frac{S_m^{(i)\prime}}{S_m^{(i)}}\right].
```

没有基团数据的化合物（如氨、硫酸）与 DWSIM 一样采用 Wilson 关联式的 K 值，且不计入上述求和。遇到未知基团时转换会报错停止；缺少参数的主基团对会写入转换说明。DWSIM 自带参数表与文献值不一致的主基团对（UNIFAC 中有 74 对，主要涉及 NMP、酰胺、二醇醚、含氟和含硅基团）同样会写入说明；此时采用文献值，活度系数可能与 DWSIM 相差很大。

---

## 5. 互补与平滑气液平衡（VLE）、按单元相态裁剪与纯物质相变退化

### 5.1 平滑平衡温度法与立方互补 VLE

方程导向求解器禁止不可微的 `if/else` 相态切换，采用两套光滑代数构造：

1. **平滑 VLE（`Ideal`、`NRTL`、`UNIQUAC`、`Wilson`）**：通过双曲光滑最小/最大算子将内部平衡温度 $`T_{\mathrm{eq}}`$ 光滑夹在泡点与露点之间：

```math
\mathrm{smin}_\varepsilon(a, b) = \frac{a + b - \sqrt{(a - b)^2 + \varepsilon}}{2},
\qquad
\mathrm{smax}_\varepsilon(a, b) = \frac{a + b + \sqrt{(a - b)^2 + \varepsilon}}{2},
```

它在全域满足严格一致误差上界 $`0 \le \min(a, b) - \mathrm{smin}_\varepsilon(a, b) \le \frac{1}{2}\sqrt{\varepsilon}`$（在 $`a = b`$ 处取等）。

2. **立方互补 VLE（`PR`、`PR78`、`SRK`）**：以光滑 Fischer–Burmeister 互补约束替代泡露点方程（天然兼容含 $`\mathrm{CH}_4`$/$`\mathrm{H}_2`$ 等超临界轻组分的体系），并通过 `set_vle_smoothing(m, rel=1e-4)` 将每股物流的平滑参数按流量缩放为 $`\varepsilon_k = \max(10^{-4} F_k, 10^{-8})`$，避免 IDAES 固定的默认值 `1e-4 mol/s` 模糊小流量流股的相边界。

### 5.2 按单元相态裁剪与吉布斯相律奇异性

单相物流若放进两相 VLE 模型，消失相的组成位于病态互补流形上。`phases="auto"` 会根据 DWSIM 算出的周围物流相态，自动为纯气相或纯液相单元绑定 `m.fs.props_vap` 或 `m.fs.props_liq`。由于三者共用完全相同的 `FTPx` 状态变量 $`(F, T, P, \mathbf{z})`$，不同相态集合甚至**多物性包流程中的不同物性包**之间均可直接用标准 Pyomo `Arc` 相连。

**沸腾或冷凝的纯物质（吉布斯相律）**：当 $`N_c = 1`$ 且两相共存（$`\Pi = 2`$）时，$`F_{\mathrm{Gibbs}} = N_c - \Pi + 2 = 1`$，压力沿 $`P = P^{\mathrm{sat}}(T)`$ 唯一决定温度，汽化率 $`\beta \in [0, 1]`$ **无法**由 $`(T, P)`$ 确定。因此这类单元（以及换热器中发生相变的一侧）使用只含一种组分、两相并存且**不写相平衡条件**的物性包（[`purefluid.py`](../src/dwsim2idaes/purefluid.py)），每个状态由 DWSIM 结果中的相态来封闭：

| 相态 | 封闭方程 | 由能量衡算决定 |
|---|---|---|
| 液相 | $`\beta = 0`$ | $`T`$ |
| 两相 | $`\ln P^{\mathrm{sat}}(T) = \ln P`$ | $`\beta`$，来自 $`h = (1-\beta)\,h_L(T,P) + \beta\,h_V(T,P)`$ |
| 气相 | $`\beta = 1`$ | $`T`$ |

* 两相物流除 $`(F, T, P, \mathbf{z})`$ 外还传递 $`\beta`$；分流器各出口的 $`\beta`$ 等于入口值。进入含其他组分的单元时，去掉该入口状态的相平衡方程：两相组成都等于物流组成，$`T`$、$`P`$ 和 $`\beta`$ 取自上游。
* 若规定的是两相状态的出口温度，则改为固定 DWSIM 结果中的汽化率，并写入转换说明。
* 即使使用立方型状态方程，$`P^{\mathrm{sat}}(T)`$ 也取该组分的蒸气压关联式。DWSIM 对单一组分就是这样计算的：DWSIM 样例中 19 股沸腾纯物质物流有 16 股的温度偏差在 0.001 K 以内（另外 3 股来自组分分离器或精馏塔）；而令 PR 或 SRK 两个根的逸度相等，同样这些物流会偏离 0.05 到 0.9 K。
* 相态是输入，不是计算结果。`purefluid.check_regimes(m)` 会把每个状态与 $`T^{\mathrm{sat}}(P)`$ 比较；若有状态离开原相态，`rt.solve()` 会记录警告；参数扫描、灵敏度分析和优化会把这样的点计为失败。

**水蒸气表**：DWSIM 的 `SteamTables` 物性包（IAPWS-IF97）映射到 IDAES 的 IAPWS-95 Helmholtz 物性包，状态变量为 $`(F, P, h)`$（[`steam.py`](../src/dwsim2idaes/steam.py)）。压力和焓在任何相态下都能确定水的状态，因此不需要假设相态。温度规定写成约束 $`T(h, P) = T_{\mathrm{spec}}`$，汽化率规定写成 $`h = (1-\beta)\,h_L^{\mathrm{sat}}(P) + \beta\,h_V^{\mathrm{sat}}(P)`$。单相物流进入使用其他物性包的单元时，与 DWSIM 一样传递温度和压力。

---

## 6. 单元操作守恒律与规定量等价映射

全部 **15 种支持的 DWSIM 单元操作**均映射到严格稳态守恒方程与一对一自由度规定量：

| DWSIM 单元 | IDAES 模型 | 控制方程与规定量映射 |
|---|---|---|
| `Heater` / `Cooler` | `Heater` | $`h_{\mathrm{out}} - h_{\mathrm{in}} = Q / F`$，$`P_{\mathrm{out}} = P_{\mathrm{in}} - \Delta P`$；固定 $`T_{\mathrm{out}}`$、$`Q`$、$`\Delta T`$ 或 $`\beta_{\mathrm{out}}`$（饱和出口用露点/泡点约束） |
| `Valve`、`OrificePlate` | `PressureChanger`（绝热） | 等焓焦耳–汤姆逊节流：$`h(T_{\mathrm{out}}, P_{\mathrm{out}}) = h(T_{\mathrm{in}}, P_{\mathrm{in}})`$，固定 $`P_{\mathrm{out}}`$ 或 $`\Delta P`$ |
| `Pump` | `Pump` | 不可压液体轴功 $`W_s = F \Delta P / (\rho_L \eta_p)`$，$`h_{\mathrm{out}} = h_{\mathrm{in}} + W_s / F`$ |
| `Compressor` / `Expander` | `PressureChanger`（等熵） | 参考等熵态 $`s(T_s, P_{\mathrm{out}}) = s(T_{\mathrm{in}}, P_{\mathrm{in}})`$；压缩机 $`W_s = F(h_s - h_{\mathrm{in}})/\eta_s`$，膨胀机 $`W_s = \eta_s F(h_s - h_{\mathrm{in}})`$ |
| `Mixer` | `Mixer` | 组分摩尔与焓守恒；出口压力按最小、平均或光滑最大规则（`set_mixer_pressure`） |
| `Splitter` | `Separator`（`totalFlow`） | $`F_k = \phi_k F_{\mathrm{in}}`$，$`\sum_k \phi_k = 1`$，温压与组成不变 |
| `ComponentSeparator` | `Separator`（`componentFlow`） | 按组分收率/流量分流 $`F_{k,i} = \phi_{k,i} F_{\mathrm{in},i}`$，出口等温等压 |
| `Vessel` | `Flash`（+ `Mixer`） | 绝热（$`Q = 0`$）或指定 $`(T, P)`$ 气液闪蒸分离罐 |
| `HeatExchanger` | `HeatExchanger`（0D） | $`Q_h + Q_c + Q_{\mathrm{loss}} = 0`$，$`Q_c = U A\,\Delta T_{\mathrm{LMTD}}^{\mathrm{Underwood}}`$ |
| `Pipe`、`Tank` | `Heater`（+ `Mixer`） | 保留 DWSIM 稳态收敛压降 $`\Delta P`$ 与热负荷 $`Q`$ 或出口温度 |
| `Reactor_Conversion` | `StoichiometricReactor` | $`F_{\mathrm{out},i} = F_{\mathrm{in},i} + \sum_r \nu_{r,i}\xi_r`$，$`(-\nu_{r,b})\xi_r = X_r F_{\mathrm{in},b}`$，含反应热项 $`-\sum_r \xi_r \Delta H_{\mathrm{rxn},r}`$ |
| `Adjust`、`Spec` *（可选）* | 原生 Pyomo `Constraint` | 放开被调变量并追加联立等式 $`y_{\mathrm{ctrl}} = y_{\mathrm{set}}`$ 或 $`y_{\mathrm{dst}} = a y_{\mathrm{src}} + b`$ |

0D 换热器采用 **Underwood (1970) 对数平均温差近似**：

```math
\Delta T_{\mathrm{U}}(\Delta T_1, \Delta T_2)
= \left(\frac{\Delta T_1^{1/3} + \Delta T_2^{1/3}}{2}\right)^3.
```

它彻底消除了标准 LMTD 在 $`\Delta T_1 = \Delta T_2`$ 处的 $`0/0`$ 可去奇点，在 $`\Delta T_1 = \Delta T_2`$ 处严格精确，且在 $`\Delta T_1/\Delta T_2 \in [0.5, 2]`$ 区间内与精确对数平均温差偏差低于 `0.15%`。

### 6.1 平衡级塔（`MeshColumn`）

DWSIM 自带的 `DistillationColumn` / `AbsorptionColumn` 与 ChemSep 塔（`CapeOpenUO`）转换为 [`MeshColumn`](../src/dwsim2idaes/column.py)：每级各有一个液相和一个气相状态块，取自两个单相物性包，级号自塔顶起。记气相 $`V_j`$、液相 $`L_j`$、侧线采出 $`W_j`$（气）与 $`U_j`$（液，第 1 级为馏出液）、组分进料 $`F_{j,i}`$：

```math
\begin{aligned}
V_{j+1} y_{j+1,i} + L_{j-1} x_{j-1,i} + F_{j,i} &= (V_j + W_j)\, y_{j,i} + (L_j + U_j)\, x_{j,i}, \\
\hat{f}_i^V(T_j, P_j, \mathbf{y}_j) &= \hat{f}_i^L(T_j, P_j, \mathbf{x}_j)\,
\exp\!\left[a_i + b_i\left(\frac{1}{T_j} - \frac{1}{T_m}\right) + \delta_{j,i}\right], \\
\sum_i y_{j,i} &= \sum_i x_{j,i}, \\
V_{j+1} h^V_{j+1} + L_{j-1} h^L_{j-1} + Q^F_j + Q_j + q_j &= (V_j + W_j)\, h^V_j + (L_j + U_j)\, h^L_j.
\end{aligned}
```

每一级上气液两相必然共存，因此即使采用立方型状态方程也无需互补条件。$`Q_1`$ 与 $`Q_N`$ 为冷凝器和再沸器热负荷；塔的两个规定量（回流比、流量、热负荷、温度、摩尔分数、回收率等）使方程组自由度为零。

文件中没有 ChemSep 的蒸气压常数，因此 $`a_i`$、$`b_i`$ 由保存的各级 K 值回归得到，剩余偏差作为常数 $`\delta_{j,i}`$ 与 $`q_j`$ 保留，使保存的塔内分布成为基准工况的精确解。DWSIM 物性包的 K 值若与保存值相差超过 $`10^{-3}`$，也作同样处理。这样做是因为萃取精馏塔和共沸塔会放大 $`K`$ 的误差：在样例 `Acetonitrile.dwxmz` 的萃取精馏塔中，校正后 $`K`$ 的误差中位数为 0.12%，最差一级为 2.5%，再沸器热负荷却因此偏低 46%；加上偏移量后偏差只有 0.1%。每次校正都会写入转换说明；`unit.anchor.set_value(0)` 可去掉这些偏移量。若校正后级组成误差的中位数仍大于 0.01、或任一级大于 0.1，或保存的分布本身不满足衡算，则该塔保持切除。

DWSIM 中看似收敛的溶剂循环，其补充量与损失量可能并不相等（例如进 0.0023 mol/s、出 0.0001 mol/s）。闭合后的稳态会远离保存的结果，所以这类循环保留为给定物流，并写入说明。

---

## 7. 免撕裂热启动初始化、IPOPT 障碍参数调优与 EO 灵敏度/优化

### 7.1 免撕裂解耦初始化

由于 DWSIM 已将全流程收敛，每股物流的收敛状态 $`\mathbf{w}_s^{\mathrm{DW}}`$ 都已嵌入 `STREAMS`。[`rt.initialize()`](../src/dwsim2idaes/runtime.py) 直接把 $`\mathbf{w}_s^{\mathrm{DW}}`$ 灌入每个端口和状态块，以任意顺序**独立初始化各单元**（无需拓扑排序与撕裂流股）；若 IDAES 默认初始化失败，`_direct_unit_init()` 将进口固定在 DWSIM 状态直接求解该单元方阵。

### 7.2 IPOPT 热启动障碍参数

默认冷启动参数（`bound_push = 0.01`, `mu_init = 0.1`）会把贴近下界的消失相流量 $`F_p \approx 0`$ 强行推离边界从而破坏初值。`WARM_START = {"bound_push": 1e-8, "bound_frac": 1e-8, "mu_init": 1e-6}` 使 IPOPT 停留在牛顿法局部二次收敛域内，仅在必要时自动回退：先改用 IDAES 自带的 VLE 平滑参数（固定的 $`10^{-4}`$ mol/s 与 0.01 K，对小流股比按流量缩放的更宽，对大流股更窄），若缩放后的更窄，再从该解出发重新求解；最后才使用冷启动默认参数。

### 7.3 隐函数定理灵敏度与联立非线性优化

在非奇异稳态解 $`\mathbf{F}(\mathbf{x}^*(\mathbf{u}), \mathbf{u}) = \mathbf{0}`$ 附近，隐函数定理给出任意工程输出 $`y(\mathbf{x}, \mathbf{u})`$ 对规定量 $`u_j`$ 的精确灵敏度与无量纲弹性：

```math
\frac{d\mathbf{x}^*}{d\mathbf{u}} = -\mathbf{F}_{\mathbf{x}}^{-1}\mathbf{F}_{\mathbf{u}},
\qquad
S_{ij} = \frac{dy_i}{du_j} = \frac{\partial y_i}{\partial u_j} - \frac{\partial y_i}{\partial \mathbf{x}}\mathbf{F}_{\mathbf{x}}^{-1}\frac{\partial\mathbf{F}}{\partial u_j},
\qquad
E_{ij} = \frac{u_j}{y_i} S_{ij}.
```

[`sensitivity_analysis()`](../src/dwsim2idaes/analysis.py) 利用热启动对称微扰在毫秒级内算出完整 $`S_{ij}`$ 与 $`E_{ij}`$ 矩阵；[`optimize_flowsheet()`](../src/dwsim2idaes/analysis.py) 则放开决策变量 $`\mathbf{u}_{\mathrm{dec}} \in [\mathbf{u}_L, \mathbf{u}_U]`$，直接由 IPOPT 联立求解完整非线性规划（NLP）的 KKT 条件：

```math
\min_{\mathbf{x},\, \mathbf{u}_{\mathrm{dec}}} \; J(\mathbf{x}, \mathbf{u}_{\mathrm{dec}})
\qquad \text{subject to} \qquad
\mathbf{F}(\mathbf{x}, \mathbf{u}_{\mathrm{dec}}) = \mathbf{0}, \quad
\mathbf{g}(\mathbf{x}, \mathbf{u}_{\mathrm{dec}}) \le \mathbf{0}, \quad
\mathbf{u}_L \le \mathbf{u}_{\mathrm{dec}} \le \mathbf{u}_U.
```

---

## 8. 175 组 DWSIM 官方样例核查与理论 ↔ 代码 ↔ 验证对照表

针对 DWSIM 官方仓库全部 **175 个样例流程**的基线验证记录位于 [`docs/validation.md`](validation.md) 与 [`docs/validation.jsonl`](validation.jsonl)：`175/175` 全部无错读取，v0.1.0 共转换 `60` 个（`41` 个 IPOPT 最优收敛，`22` 个全域偏差在 `1 K`、流量 `1%`、热负荷 `1%` 以内）。v0.2.0 重点攻克了三大核心阻塞项：**NRTL/UNIQUAC 活度模型**（28 个文件）、**多物性包流程**（20 个文件）以及 **SRK 段错误崩溃**（3 个文件）。

| 理论主题 | 源码实现 | 自动化验证项 |
|---|---|---|
| 10 点高斯–勒让德焓与 $`u = \ln T`$ 熵积分 | [`correlations.py`](../src/dwsim2idaes/correlations.py) | `verify_math.py` 第 1–3 项；`test_correlations.py` |
| 精确解析 $`dP^{\mathrm{sat}}/dT`$ 与对数蒸气压 | [`correlations.py`](../src/dwsim2idaes/correlations.py), [`thermo.py`](../src/dwsim2idaes/thermo.py) | `verify_math.py` 第 4–5 项；`test_v02_features.py` |
| Pitzer 汽化热、Rackett 液密与 ChEDL/CoolProp 热容 | [`correlations.py`](../src/dwsim2idaes/correlations.py) | `verify_math.py` 第 6–7 项；`test_v02_features.py` |
| PR、PR-78 $`\kappa(\omega)`$ 与 SRK 立方方程及偏离函数 | [`thermo.py`](../src/dwsim2idaes/thermo.py) | `verify_math.py` 第 8–10 项；`test_v02_features.py` |
| 上游 IDAES/ASL SRK `b = -1.0` 崩溃根因修复 | [`thermo.py`](../src/dwsim2idaes/thermo.py) | `verify_math.py` 第 11 项；`test_srk_and_pr78_*` |
| NRTL / UNIQUAC / Wilson Gibbs–Duhem 与 Gibbs–Helmholtz | [`thermo.py`](../src/dwsim2idaes/thermo.py) | `verify_math.py` 第 12–15 项；`test_activity_*` |
| Poynting 因子、亨利定律、焓的算法、Lee–Kesler | [`correlations.py`](../src/dwsim2idaes/correlations.py)、[`thermo.py`](../src/dwsim2idaes/thermo.py)、[`lee_kesler.py`](../src/dwsim2idaes/lee_kesler.py) | `test_v040_thermo.py` |
| 光滑最值误差上界与 Underwood LMTD 精确性 | [`correlations.py`](../src/dwsim2idaes/correlations.py), [`runtime.py`](../src/dwsim2idaes/runtime.py) | `verify_math.py` 第 16–17 项 |
| 等熵压缩、焦耳–汤姆逊节流、反应衡算与 EO 灵敏度 | [`codegen.py`](../src/dwsim2idaes/codegen.py), [`analysis.py`](../src/dwsim2idaes/analysis.py) | `verify_math.py` 第 18–21 项；`test_v02_features.py` |
| 175 组 `validation.jsonl` 与 README 指标一致性 | [`docs/validation.jsonl`](validation.jsonl) | `verify_math.py` 第 22 项 |

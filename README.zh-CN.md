<div align="center">

<img src="docs/assets/logo.svg" width="96" alt="dwsim2idaes logo">

<h1>dwsim2idaes</h1>

<b>v0.5.0</b> · OpenFOAM 管流分析 · 随流量变化的压降 · 双语离线报告 · IPOPT 优化与复算

<p><b>将 DWSIM 化工流程文件（<code>.dwxmz</code> / <code>.dwxml</code>）自动编译为方程导向的 IDAES / Pyomo 模型</b><br>
23 类 DWSIM 单元 · 10 种物性包 · 多物性包联立流程 · 免撕裂 IPOPT 热启动 · 方程导向灵敏度与非线性优化</p>

<p>
  <a href="#支持范围与物性包矩阵"><img alt="23 类单元操作" src="https://img.shields.io/badge/%E5%8D%95%E5%85%83%E6%A8%A1%E5%9E%8B-23%20%E7%B1%BB-0284c7?style=flat-square"></a>
  <a href="#支持范围与物性包矩阵"><img alt="10 种物性包" src="https://img.shields.io/badge/%E7%89%A9%E6%80%A7%E6%A8%A1%E5%9E%8B-10%20%E7%A7%8D%20(PR%20%C2%B7%20SRK%20%C2%B7%20NRTL%20%C2%B7%20UNIFAC)-ea580c?style=flat-square"></a>
  <a href="#验证全景175-组-dwsim-官方样例"><img alt="175 组 DWSIM 官方样例" src="https://img.shields.io/badge/DWSIM%20%E6%A0%B7%E4%BE%8B-175%20%E7%BB%84%E6%A0%B8%E6%9F%A5-0d9488?style=flat-square"></a>
  <a href="#测试校验与开源许可"><img alt="Pytest 与 IPOPT 实测" src="https://img.shields.io/badge/Pytest%20%2B%20IPOPT-live%20solves-15803d?style=flat-square"></a>
  <a href="scripts/verify_math.py"><img alt="23 项第一性原理校验" src="https://img.shields.io/badge/%E6%95%B0%E7%90%86%E6%A0%A1%E9%AA%8C-23%20%2F%2023-7c3aed?style=flat-square"></a>
  <img alt="Python 3.10+ IDAES 2.8+" src="https://img.shields.io/badge/Python-3.10%2B%20%C2%B7%20IDAES%202.8%2B-2563eb?style=flat-square">
  <a href=".github/workflows/ci.yml"><img alt="CI 覆盖 IPOPT、数理与公式校验" src="https://img.shields.io/badge/CI-IPOPT%20%2B%20%E6%95%B0%E7%90%86%20%2B%20%E5%85%AC%E5%BC%8F%E6%A0%A1%E9%AA%8C-0f766e?style=flat-square"></a>
  <a href="LICENSE"><img alt="BSD-3-Clause 许可证" src="https://img.shields.io/badge/%E8%AE%B8%E5%8F%AF%E8%AF%81-BSD--3--Clause-3c7a1e?style=flat-square"></a>
</p>

<p align="center"><a href="https://github.com/FelixJiashengFu/dwsim2idaes#start-of-content" title="打开仓库后，点击右上角的 Star"><img src=".github/star-zh.svg" width="182" height="36" alt="在 GitHub 点星 · dwsim2idaes"></a></p>

<p><a href="README.md">English</a> · <b>简体中文</b></p>

<p>
  <a href="#项目简介">项目简介</a> ·
  <a href="#快速安装与使用">快速开始</a> ·
  <a href="docs/OPENFOAM.zh-CN.md">OpenFOAM 管流分析</a> ·
  <a href="#方程导向灵敏度与联立优化">EO 优化</a> ·
  <a href="#验证全景175-组-dwsim-官方样例">验证全景 (175)</a> ·
  <a href="#数学与物理原理精要">数理推导</a> ·
  <a href="#数值加固与上游缺陷核查">上游核查</a> ·
  <a href="#架构与仓库目录">架构与目录</a> ·
  <a href="#支持范围与物性包矩阵">覆盖范围</a> ·
  <a href="#测试校验与开源许可">测试与许可</a>
</p>

<a href="examples/cooler_grid.html"><img src="docs/assets/operating-map.png" width="920" alt="5 个进料压力和 9 个冷却器出口温度下，闪蒸气相甲烷摩尔分数的实测热图"></a>

**45 个工况均收敛，16 个达到 95% 的气相甲烷摩尔分数。** 下载 [交互热图](examples/cooler_grid.html) 后在浏览器打开，切换纯度、液相流量和热负荷。也可以直接取用 [扫描配置](examples/cooler_grid.json) 和 [原始 CSV](examples/cooler_grid.csv)。

<details><summary>查看早期验证与优化示例</summary>

<img src="docs/assets/hero-preview.zh.svg" width="900" alt="dwsim2idaes 总览：左侧为旗舰算例对拍精度，右侧为一键验证与 IPOPT 联立优化接口及核心数理加固卡片">

<sub>左图：来自 <a href="docs/validation.jsonl"><code>docs/validation.jsonl</code></a>（175 组官方样例）及 v0.2.0 实测 IPOPT 求解的旗舰精度；右图：CLI / Python 联立优化入口与经 <a href="scripts/verify_math.py"><code>scripts/verify_math.py</code></a> 验证的第一性原理核。</sub>

</details>

</div>

---

## 项目简介

[DWSIM](https://dwsim.org) 是广受欢迎的开源**序贯模块法**流程模拟软件：逐个单元顺序计算，遇到循环需插入撕裂物流（`Recycle` / `Adjust` 块）反复迭代。而 [IDAES](https://idaes.org) 将同一套工艺流程写为 [Pyomo](https://www.pyomo.org) 中统一、稀疏、可微的**方程导向（Equation-Oriented, EO）**非线性方程组，由内点牛顿求解器（IPOPT）联立求解——这正是流程优化、参数估计、隐函数灵敏度分析与高自由度工艺综合所必需的数学形态。

**`dwsim2idaes`** 自动打通两套生态，且**无需安装 DWSIM**。它直接解析 `.dwxmz` 或 `.dwxml` 文件，生成可读可改的 Python/IDAES 模型脚本（内嵌原始物性关联式、二元交互参数、收敛流股初值与一对一规定量），通过 IPOPT 联立求解并逐股对拍偏差，同时开箱提供参数延续扫描、局部灵敏度雅可比、联立非线性优化以及 Mermaid/DOT/HTML 拓扑报告。

<table>
  <tr>
    <td align="center" width="25%"><h3>23 类单元 · 10 种物性包</h3><sub>PR · PR-78 · SRK · Ideal · 水蒸气表<br>NRTL · UNIQUAC · Wilson · UNIFAC</sub></td>
    <td align="center" width="25%"><h3>131 个可生成模型</h3><sub>175 个上游样例<br>80 个无需裁剪，51 个部分转换</sub></td>
    <td align="center" width="25%"><h3>1.15 × 10⁻¹⁶</h3><sub>10 点高斯–勒让德熵积分<br><code>u = ln(T/Tref)</code> 对照 <code>scipy.quad</code></sub></td>
    <td align="center" width="25%"><h3>0 段错误 (SRK)</h3><sub>定位并根治上游 IDAES/ASL<br>立方根精确 Hessian 崩溃</sub></td>
  </tr>
</table>

| 使用场景 | 入口路径 | 核心能力 |
|---|---|---|
| **一键转换、求解并生成可视化报告** | `dwsim2idaes validate plant.dwxmz --html report.html` | IPOPT 求解 + 流股/热负荷对拍 + 离线 HTML 报告 |
| **分析流量变化对管道压降的影响** | [`dwsim2idaes cfd`](docs/OPENFOAM.zh-CN.md) | 复核 OpenFOAM 速度场与压降，向 IDAES 提供有适用范围的压降曲线 |
| **绕开未支持的单元转换外围流程** | `dwsim2idaes convert plant.dwxmz --cut-unsupported` | 干净切掉未支持单元，其出口物流自动固定为 DWSIM 收敛进料 |
| **开展参数扫描、灵敏度与联立优化** | `parametric_sweep`、`sensitivity_analysis`、`optimize_flowsheet` | 热启动延续扫描、物理/无量纲弹性雅可比与 IPOPT 约束优化 |
| **查看、对比或导出流程图与 IR** | `dwsim2idaes inspect` / `graph` / `ir` / `diff` / `survey` | Mermaid / Graphviz DOT 工艺图、SI JSON IR、双流程对比、批量扫描 |
| **研读 8 章第一性原理数理专著** | [`docs/MATH_AND_PHYSICS.zh-CN.md`](docs/MATH_AND_PHYSICS.zh-CN.md) · [`scripts/verify_math.py`](scripts/verify_math.py) | 从 Gibbs–Helmholtz 过剩焓到 SRK 崩溃证明的完整推导 + 23 项核验 |

三条核心工程原则：

1. **绝不用静默近似敷衍**：完整复刻 DWSIM 各数据库（`ChemSep`、`DWSIM`、`CheResources`、`ChEDL Thermo`、`CoolProp`、`Biodiesel`）的 25 种温度方程、单位换算与参考态（`298.15 K` 无生成焓理想气体）。对暂不支持的物理情形（如纯物质在 $`(T, P)`$ 状态变量下跨相变、超临界致密相膨胀进两相区、三相分离罐、自定义脚本单元）明确报错或通过 `--cut-unsupported` 显式裁剪。
2. **深度上游数值加固**：v0.2.0 定位并修复了上游 IDAES/ASL 的 **SRK 精确 Hessian 段错误**，将 SRK 升级至 `CubicComplementarityVLE`；将 `dPsat/dT` 数值差分替换为全方程解析导数与直接对数蒸气压接口；并为 `NRTL`、`UNIQUAC`、`Wilson` 实现闭式解析 Gibbs–Helmholtz 过剩焓与过剩熵。
3. **生成代码短小可读、可直接二次开发**：脚本顶部仅保留字面量 `THERMO`（或 `THERMO_PACKAGES`）、`STREAMS`、`DUTIES`，下方 `build_model()`、`set_specifications()`、`initialize()` 结构清晰，随时可放开变量添加自定义目标函数与约束。

---

## 快速安装与使用

需要 **Python ≥ 3.10** 与 **IDAES ≥ 2.8**（已在 IDAES 2.14 / Pyomo 6.11 上完整实测）。**无需**安装 DWSIM。

```bash
git clone https://github.com/FelixJiashengFu/dwsim2idaes.git
cd dwsim2idaes
python -m pip install -e .
idaes get-extensions              # 安装 IPOPT 及 IDAES 编译库
```

### 命令行工作流

```bash
dwsim2idaes inspect  examples/cooler_flash.dwxmz                        # 检查组分、物性包与单元可转换性
dwsim2idaes convert  examples/cooler_flash.dwxmz -o plant.py            # 生成可读 IDAES/Pyomo 模型脚本
python plant.py                                                         # 搭建、热启动初始化、求解并对比
dwsim2idaes validate examples/ethanol_water_nrtl.dwxmz --html out.html  # 转换 + IPOPT 求解 + 离线 HTML 报告
dwsim2idaes convert  plant.dwxmz --cut-unsupported --translate-controllers  # 裁剪未支持单元并翻译 Adjust/Spec
dwsim2idaes graph    examples/gas_network.dwxmz --format mermaid        # 导出 Mermaid 或 Graphviz DOT 工艺图
dwsim2idaes ir       examples/cooler_flash.dwxmz -o flowsheet.json      # 导出 SI 单位 JSON 中间表示
dwsim2idaes diff     case_a.dwxmz case_b.dwxmz                          # 逐股对比两份 DWSIM 流程文件
dwsim2idaes survey   dwsim_samples/ --cut-unsupported                   # 批量审计整个目录的可转换情况
```

```text
$ dwsim2idaes validate examples/cooler_flash.dwxmz --limit temperature=1
2 unit operations, 4 material streams, 2 compounds, property model PR
...
PASS temperature · 1.1369e-13 at VAP (limit 1 K)
```

---

## OpenFOAM 管流分析

**v0.5.0 新增。** 默认转换保留 DWSIM 保存的固定压差。想让压降随流量变化时，可以用 `--openfoam` 替换指定管道的压差设定，也可以用 `--feed-pipe` 在液体进料上加一段直管。原流程文件保持不变。

[![五个流量点的 OpenFOAM 压降曲线和速度剖面](docs/assets/water-pipe.zh.png)](docs/OPENFOAM.zh-CN.md)

仓库自带 OpenCFD v2512 的求解记录，无需安装 OpenFOAM 即可生成报告。运行优化示例还需要 IPOPT。

```bash
dwsim2idaes cfd report examples/water_pipe_openfoam.zip --html pipe.html
python examples/optimize_water_pipe.py
```

[中文算例](docs/OPENFOAM.zh-CN.md)演示如何用独立 CFD 计算复核两个候选流量，其中一个超过 1,700 Pa 的示例压降上限 2.65 Pa。当前模型仅适用于单一液相在水平光滑直管内的充分发展流动，物性取入口值并保持不变。

## 扫描工况与批量验收

在仓库根目录运行。第一条命令使用 [JSON 配置](examples/cooler_grid.json) 枚举所有温度与压力组合。第二条命令对整个示例目录做独立求解，输出可搜索的离线报告、CSV 汇总与逐流股 JSON。

```bash
dwsim2idaes sweep examples/cooler_flash.dwxmz examples/cooler_grid.json \
  --html map.html --csv points.csv

dwsim2idaes batch examples --jobs 2 --timeout 300 \
  --limit temperature=1 --limit flow=0.01 \
  --html report.html --csv cases.csv --json > cases.json
```

**如何解读示例**　在气相甲烷摩尔分数至少为 95% 的 16 个采样点中，进料压力 2.25 MPa、出口温度 225 K 所需的冷却负荷最低，约 106.33 kW。这个比较只计冷却负荷，未计加压功，也没有搜索网格之间的点。

第二条命令预期返回 `1`。三个流程都收敛，但 `gas_network` 的 H 出口计算温度为 292.11 K，与文件里的 330 K 相差 37.89 K。[该测试文件](tests/fixture.py) 使用粗略初值来检查守恒和设备规格。打开 [离线报告](examples/validation.html) 可以看到超限流股。省略 `--limit` 时只检查是否收敛。

![批量验证的实际界面，三个流程收敛，两个通过误差检查](docs/assets/batch-validation.png)

`validate` 和 `batch` 可重复传入 `--limit`。温度 `temperature` 用 K，热负荷或功率 `duty` 用 W，压力 `pressure` 除以本流股参考压力，流量 `flow` 除以全流程最大参考摩尔流量。`vapor` 和 `composition` 分别检查汽相分率和组分摩尔分数的绝对偏差。比例均用小数。缺少指定指标的数据时验收失败。进料不计入误差，微量出口仍检查流量。

Python 也可用 `validation.assess(temperature=1, flow=0.01)` 和 `grid_sweep`。扫描只接受已固定且在边界内的输入，求解失败的点留空。默认在结束后还原模型。详见 [扫描与验收说明](docs/STUDIES.md)。

---

## 方程导向灵敏度与联立优化

转换完成后，整套工艺即成为原生 Pyomo `ConcreteModel`，可直接运行热启动延续扫描、灵敏度雅可比与 IPOPT 联立约束优化（完整脚本见 [`examples/optimize_cooler_flash.py`](examples/optimize_cooler_flash.py)）：

```python
from dwsim2idaes import (
    convert_file, validate,
    parametric_sweep, sensitivity_analysis, optimize_flowsheet,
)

# 1. 一键转换并求解校验基准工况
m = validate(convert_file("examples/cooler_flash.dwxmz"), keep_model=True).model

# 2. 热启动延续参数扫描：冷却器出口温度 210 K -> 255 K
sweep = parametric_sweep(
    m, "u_COOLER.outlet.temperature", [210, 220, 230, 240, 250, 255],
    outputs={"Q_kW": lambda mod: -mod.fs.u_COOLER.heat_duty[0] / 1e3,
             "y_CH4": "u_FLASH.vap_outlet.mole_frac_comp[0, 'Methane']"},
)

# 3. 隐函数局部物理灵敏度雅可比 (dy/du) 与无量纲弹性 ((u/y) dy/du)
sens = sensitivity_analysis(
    m, inputs={"T_cool": "u_COOLER.outlet.temperature"},
    outputs={"Q_kW": lambda mod: -mod.fs.u_COOLER.heat_duty[0] / 1e3,
             "F_liq": "u_FLASH.liq_outlet.flow_mol"},
)

# 4. IPOPT 联立非线性优化：在气相甲烷纯度 >= 95% 约束下最小化制冷负荷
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

## 验证全景（175 组 DWSIM 官方样例）

**v0.4.0**　在 GitHub 的 Linux 环境上实测，每个文件 120 秒，与 0.3.1 已发布的结果对比：

| | 0.3.1 | 0.4.0 |
|---|---:|---:|
| 可生成模型（无需切除单元） | 98 (12) | **131** (80) |
| 达到最优收敛（无切除） | 67 (7) | **120** (76) |
| ……其中温差 ≤ 1 K 且流量偏差 ≤ 峰值的 1% | 51 | 93 |
| 最大热负荷偏差 ≤ 1% | 26 / 56 | 65 / 109 |
| ……≤ 10% | 38 / 56 | 91 / 109 |
| ……> 100% | 0 | 4 |
| 达到 120 秒时限 | 10 | 7 |

“最优收敛”只表示求解器收敛，不代表结果正确。[验证报告](docs/validation-v0.4.0.md)列出了每个文件的结果、仍与存档相差较大的文件及已知原因，以及仍未解出的文件。每次求解后，程序会对每个汽液状态独立再闪蒸一次，没有一个状态被否定。0.3.1 把塔全部切掉，产品固定在 DWSIM 的数值上；0.4.0 则真正求解这些塔。[原始记录](docs/validation-v0.4.0.jsonl)

<details><summary>早期实测（0.3.0 与 0.3.1）</summary>

**v0.3.1 A/B 复测**　在同一台机器上（Linux x86_64，2 个进程，每个文件 120 秒）先后运行 v0.3.0 与 v0.3.1。达到最优收敛的文件从 63 个增至 **67** 个，原来的 63 个全部保留。最大单元热负荷偏差超过 100% 的文件从 8 个降为 **0**；偏差在 10% 以内的从 54 个中的 32 个增至 56 个中的 38 个。原因有三：转化反应器的反应热单位读错（`esterification` 反应器 3,345% → 4.3%）、两相进料按温度固定（`ED_Flowsheet` 冷却器 521% → 0.01%），以及 VLE 平滑参数实际上从未被设置。详见[更新说明](CHANGELOG.md)、[A/B 报告](docs/validation-v0.3.1.md)与[原始记录](docs/validation-v0.3.1.jsonl)。

**v0.3.0 实测**　对上游 175 个样例重新检查，98 个可生成模型，其中 12 个无需切除单元，86 个只转换受支持部分。62 个达到最优收敛（7 个无切除，55 个部分转换），其中 48 个在非微量计算流股上满足温差不超过 1 K、流量偏差不超过参考峰值的 1%。9 个超过 120 秒时限。[逐项结果](docs/validation-v0.3.md) · [原始记录](docs/validation-v0.3.jsonl)

Cavett 循环流程在本轮超时，单独放宽到 300 秒后仍达到迭代上限。下表中该例的收敛数据来自早期记录。

</details>

### 历史基线与早期示例


<div align="center">
<img src="docs/assets/validation-panorama.zh.svg" width="920" alt="175 组 DWSIM 官方样例全量核查全景与 v0.2.0 突破点：左侧为分类统计并高亮 v0.2.0 针对的 51 个文件，右侧为 41 组最优收敛算例的温差与流量偏差散点图">
</div>

在 v0.1.0 基线核查中，DWSIM 官方仓库全部 **175 个样例流程**均无错读取（完整报告见 [`docs/validation.md`](docs/validation.md)，原始日志见 [`docs/validation.jsonl`](docs/validation.jsonl)，可通过 [`validation/run_samples.py`](validation/run_samples.py) 复现）。配合 `--cut-unsupported`，基线共转换 **60** 个样例（其中 **6** 个零裁剪完整转换），**41** 个 IPOPT 最优收敛，**22** 个在全部物流与单元上同时满足温差 ≤ `1 K`、流量偏差 ≤ `1%`、热负荷偏差 ≤ `1%`。

v0.2.0 针对基线中的 **51 个文件**加入了相关功能，这个数量只代表当时的开发目标：新增 **NRTL**（`17` 个）、**UNIQUAC**（`11` 个）、**多物性包流程**（`20` 个）并彻底修复 **SRK 段错误**（`3` 个），同时新增 `Wilson`、`PengRobinson1978`、`ChEDL Thermo`/`CoolProp` 热容、Pitzer 汽化热后备以及 5 类新单元操作。

| 代表算例 | 模式 | 单元 / 裁剪 | 物性模型 | 状态 | 最大 $`\lvert\Delta T\rvert`$ (K) | 最大 $`\lvert\Delta F\rvert`$ | 最大 $`\lvert\Delta \beta\rvert`$ | 最大热负荷偏差 |
|---|---|---:|---|---|---:|---:|---:|---:|
| **Cavett 嵌套循环问题** | 完整 | `12 / 0` | PR | `optimal` | `0.966` | `0.01%` | `0.006` | `0.04%` |
| **湿空气冷却至露点** | 完整 | `1 / 0` | PR | `optimal` | `2.67e-6` | `0.00%` | `0` | `0.10%` |
| **压缩与膨胀机组** | 裁剪 | `6 / 2` | PR | `optimal` | `0.147` | `0.00%` | `0` | `0.20%` |
| **苯-环己烷分离单元** | 裁剪 | `2 / 2` | PR | `optimal` | `6.59e-8` | `0.00%` | `0` | `0.00%` |
| **乙二醇回收流程** | 裁剪 | `2 / 2` | Ideal | `optimal` | `4.17e-6` | `0.00%` | `2.1e-9` | `0.00%` |
| **Collins 氦液化流程** | 裁剪 | `20 / 2` | Ideal | `optimal` | `1.77` | `2.87%` | `0` | `3.03%` |
| **乙醇-水非理想闪蒸** *（v0.2 示例）* | 完整 | `2 / 0` | NRTL | `optimal` | `0.00` | `0.00%` | `2.0e-6` | — |
| **甲烷-丙烷闪蒸** *（v0.2 修复崩溃）* | 完整 | `2 / 0` | SRK | `optimal` | `0.00` | `0.00%` | `0.00` | — |

<sub>注：Cavett 问题其余 18 股物流温差均在 `0.02 K` 以内，唯一的 `0.966 K` 偏差源于 DWSIM 文件自身存储的闪蒸液相出口温度比罐温低 `1 K`。部分官方样例在保存时循环容差较宽（质量衡算仅闭合到 `~0.3%`）或含有两液相。</sub>

---

## 数学与物理原理精要

> **完整 8 章数理专著**：[**`docs/MATH_AND_PHYSICS.zh-CN.md`**](docs/MATH_AND_PHYSICS.zh-CN.md)（[English](docs/MATH_AND_PHYSICS.md)）系统推导了所有核心方程——由 [`scripts/verify_math.py`](scripts/verify_math.py) 中的 **23 项独立数值检验**实时验证，并经 [`scripts/check_math.mjs`](scripts/check_math.mjs) 完成全量 MathJax 校验。

<div align="center">
<img src="docs/assets/thermo-eo-plots.zh.svg" width="920" alt="实算热力学与方程导向验证曲线：(a) 乙醇-水 1 atm NRTL 与理想 Raoult 相图共沸点，(b) 高斯-勒让德对数熵积分收敛，(c) 冷却闪蒸 EO 帕累托曲线与 IPOPT 最优点">
</div>

### 1. 对数变量代换 10 点高斯–勒让德积分（`correlations.py`）

指数型理想气体热容方程（如 ChemSep 16 号方程 $`C_p(T) = A + \exp(B/T + C + DT + ET^2)`$）没有初等原函数。对熵积分引入对数代换 $`u = \ln(\tau / T_{\mathrm{ref}})`$ 消除 $`1/\tau`$ 极点，使 10 点高斯–勒让德求积在 $`298.15 \to 1000\;\mathrm{K}`$ 区间达到 **`1.15 × 10⁻¹⁶` 相对误差**（对照 `scipy.integrate.quad`），同时保持光滑解析二阶导：

```math
\begin{aligned}
h_i^{\mathrm{ig}}(T) &\approx (T - T_{\mathrm{ref}})\sum_{k=1}^{10} w_k C_{p,i}^{\mathrm{ig}}\!\bigl(T_{\mathrm{ref}} + x_k(T - T_{\mathrm{ref}})\bigr), \\
s_i^{\mathrm{ig}}(T, P_{\mathrm{ref}}) &\approx \ln\!\frac{T}{T_{\mathrm{ref}}}\sum_{k=1}^{10} w_k C_{p,i}^{\mathrm{ig}}\!\Bigl(T_{\mathrm{ref}} e^{x_k \ln(T/T_{\mathrm{ref}})}\Bigr).
\end{aligned}
```

### 2. 统一立方状态方程（PR / PR-78 / SRK）与上游 SRK 崩溃修复（`thermo.py`）

Peng–Robinson（$`u=2, w=-1`$）、PR-1978（含 $`\omega > 0.491`$ 重组分三次支路）与 SRK（$`u=1, w=0`$）共享首一三次压缩因子方程 $`Z^3 + c_2 Z^2 + c_1 Z + c_0 = 0`$。将上游 IDAES 未化简的 SRK 系数 $`c_2 = -(1 + B - 1\cdot B)`$ 替换为精确代数常量 $`c_2 = -1.0`$，零近似根除 AMPL/ASL 精确 Hessian 段错误，并将 SRK 升级为 `CubicComplementarityVLE`（求解时间从 `1.59 s` 缩短至 `0.48 s`）。

### 3. 非理想活度系数模型与解析 Gibbs–Helmholtz 过剩热力学（`thermo.py`）

`DwsimNRTL`、`DwsimUNIQUAC`、`DwsimWilson` 严格复现 DWSIM 的 $`R_{\mathrm{cal}} = 1.98721`$ 交互参数表，结合修正 Raoult 对数逸度平衡（`LogBubbleDew` + `SmoothVLE`）与**闭式解析过剩焓/过剩熵**（彻底消除 DWSIM 内部数值差分 `DLNGAMMA_DT` 的步长噪声）：

```math
\begin{aligned}
\ln\hat{f}_i^L &= \ln x_i + \ln\gamma_i(T,\mathbf{x}) + \ln P_i^{\mathrm{sat}}(T) = \ln y_i + \ln P, \\
h^E &= -R T^2 \frac{\partial (g^E/RT)}{\partial T}, \qquad
s^E = \frac{h^E - g^E}{T}.
\end{aligned}
```

实测三模型均严格满足 Gibbs–Duhem 恒等式（$`\sim 3\times 10^{-11}`$）、Euler 齐次性（$`\sim 10^{-16}`$）与 Gibbs–Helmholtz 关系（$`< 10^{-9}`$），并准确捕捉乙醇-水常压最低共沸点（$`x_{\mathrm{az}} = 0.914`$）。

### 4. 免撕裂初始化、闭环闭合与隐函数灵敏度（`runtime.py`、`analysis.py`）

利用 DWSIM 已收敛的全流程状态，`rt.initialize()` 无需撕裂物流即可独立初始化每个单元；无进料制冷闭环由 `_close_loops()` 自动在单条弧上闭合流量/组成而保留温压耦合；IPOPT 通过 `bound_push = 1e-8`、`mu_init = 1e-6` 与按流量缩放的 VLE 平滑参数 $`\varepsilon_k = \max(10^{-4} F_k, 10^{-8})`$（0.3.1 起真正生效）稳定停留在牛顿局部二次收敛域内。DWSIM 报告为两相的进料改按汽化率而非温度固定，并在单元初始化之前先解出其温度。

---

## 数值加固与上游缺陷核查

| 模块 | 上游库 / 早期版本缺陷 | `dwsim2idaes` 修复与加固（版本） |
|---|---|---|
| **IDAES `ceos_common` (SRK)** | 未化简符号树 `b = -(1 + B - 1*B)` 传入 AMPL C 外部函数 `cubic_root_l/h`，触发 IPOPT 精确 Hessian 段错误/总线错误（`-10`） | `patch_idaes_srk_cubic_roots()` 传入精确代数常量 `b = -1.0`、`d = -A*B`，彻底零崩溃并解锁 `CubicComplementarityVLE` |
| **IDAES `pressure_sat_comp`** | v0.1.0 对 `dT=True` 采用 `h = 1e-2 K` 数值差分；缺少 `return_log_expression` 导致警告与 `LogBubbleDew` 潜在指数溢出 | 实现全部 25 个方程与 Lee–Kesler 的精确解析导数 `dpsat_dT_value()`（精度 `5.9e-9`）及直接对数表达式 |
| **IDAES `degrees_of_freedom`** | 逐约束独立遍历并重复展开共享的立方状态方程命名表达式（15 组分流程单次耗时数十秒） | `fast_statistics()` 跨约束共享 `named_expression_cache`，输出严格一致且降至毫秒级 |
| **IDAES VLE 平滑参数 `eps`** | 互补形式 VLE 使用固定的流量单位 `eps`，会模糊小流量物流的相边界。**v0.2.0–0.3.0 实际上从未缩放成功**：IDAES 把 `eps` 声明为带*默认值*的 `Param`，Pyomo 对其稀疏存储，遍历 `component_data_objects` 一个也取不到 | **0.3.1**：`set_vle_smoothing(m, rel=1e-4)` 改用 `component_objects` 取参数，按每个状态块设为 $`\varepsilon_k = \max(10^{-4} F_k, 10^{-8})`$；回退时恢复 IDAES 声明的默认值 |
| **IDAES `SmoothVLE` 温度平滑** | `eps_1 = 0.01 K` 使泡点处的 $`T_{\mathrm{eq}}`$ 落入两相区 5 mK；对近沸点或近纯物流，这几乎就是整个两相区，饱和液体会显示很大的汽化率 | **0.3.1**：Ideal、NRTL、UNIQUAC、Wilson 统一取 `eps_1 = 1e-4 K`、`eps_2 = 5e-6 K`（保持 IDAES 的比例） |
| **DWSIM `ReactionHeat`** | v0.2.0–0.3.0 将其当作 kJ/kg，并乘以基准反应物的摩尔质量 | **0.3.1**：按 `Reactor_Conversion.vb` 的用法解释为每摩尔基准反应物的 kJ/kmol，再乘 $`\lvert\nu_{\mathrm{base}}\rvert`$ 得到 IDAES 按反应进度计的 `dh_rxn_ref`；已对全部 157 个样例反应逐一核对 |
| **DWSIM `DLNGAMMA_DT`** | DWSIM 对活度系数过剩焓采用步长 `1e-3 K` 的前向有限差分 | 为 `NRTL`、`UNIQUAC`、`Wilson` 推导并实现 $`O(N_c^2)`$ 精确解析 Gibbs–Helmholtz 表达式 |

---

## 架构与仓库目录

<div align="center">
<img src="docs/assets/architecture-pipeline.zh.svg" width="920" alt="dwsim2idaes 0.4.0 六阶段编译与方程导向架构图">
</div>

```mermaid
flowchart LR
    DW[".dwxmz / .dwxml<br/>DWSIM 流程文件"] --> RD["reader.py · ir.py<br/>SI 中间表示 · 25 方程 · 交互参数 · 反应集"]
    RD --> TH["thermo.py · correlations.py<br/>PR · PR-78 · SRK · Ideal · NRTL · UNIQUAC · Wilson"]
    TH --> CG["codegen.py<br/>23 类单元 · 相态裁剪 · 多物性包 · 控制器翻译"]
    CG --> PY["可读可改 IDAES 脚本<br/>THERMO · STREAMS · DUTIES · build_model()"]
    PY --> RT["runtime.py · api.py<br/>免撕裂初始化 · WARM_START · IPOPT 求解"]
    RT --> AN["analysis.py · graph.py<br/>参数扫描 · 灵敏度 · NLP 优化 · Mermaid / HTML"]
```

| 路径 | 职责与内容 |
|---|---|
| [`src/dwsim2idaes/reader.py`](src/dwsim2idaes/reader.py) · [`ir.py`](src/dwsim2idaes/ir.py) | 安全 XML/ZIP 解析器与 SI 单位中间表示（组分、7 类物性交互参数、流股、反应与单元） |
| [`src/dwsim2idaes/correlations.py`](src/dwsim2idaes/correlations.py) | 25 个 DWSIM/ChemSep 温度方程、10 点高斯–勒让德积分、解析 `dpsat_dT`、Pitzer 汽化热、Rackett 液密 |
| [`src/dwsim2idaes/thermo.py`](src/dwsim2idaes/thermo.py) | `DwsimPure`、`DwsimCubicPR78`、SRK 崩溃修复、`DwsimNRTL`/`DwsimUNIQUAC`/`DwsimWilson`、`build_reaction_config` |
| [`src/dwsim2idaes/codegen.py`](src/dwsim2idaes/codegen.py) | 单元处理器、按单元相态裁剪、多物性包代码生成、无进料闭环闭合、`Adjust`/`Spec` 翻译 |
| `column.py` · `chemsep.py` · `shortcut.py` · `kinetics.py` · `reactors_eq.py` · `purefluid.py` · `steam.py` · `unifac.py` | 塔、反应器、纯流体、水蒸气表与 UNIFAC（0.4.0） |
| `equilibrium.py` · `audit.py` | 求解后的独立闪蒸核对；不求解、直接对比文件与物性模型（0.4.0） |
| [`src/dwsim2idaes/runtime.py`](src/dwsim2idaes/runtime.py) · [`api.py`](src/dwsim2idaes/api.py) | 免撕裂独立初始化、`WARM_START` IPOPT 调度器、高速 DOF 统计、逐股/热负荷对拍 |
| [`src/dwsim2idaes/analysis.py`](src/dwsim2idaes/analysis.py) · [`graph.py`](src/dwsim2idaes/graph.py) · [`cli.py`](src/dwsim2idaes/cli.py) | `parametric_sweep`、`sensitivity_analysis`、`optimize_flowsheet`、Mermaid/DOT/HTML 报告、9 个 CLI 子命令 |
| [`examples/`](examples/) | `cooler_flash`、`gas_network`、`ethanol_water_nrtl` 及 [`optimize_cooler_flash.py`](examples/optimize_cooler_flash.py) |
| [`docs/`](docs/) · [`scripts/`](scripts/) · [`validation/`](validation/) | 中英双语 [`MATH_AND_PHYSICS.zh-CN.md`](docs/MATH_AND_PHYSICS.zh-CN.md)、175 样例 [`validation.md`](docs/validation.md)、`gen_charts.py`、`verify_math.py`、`check_math.mjs` |

---

## 支持范围与物性包矩阵

### 单元操作（23 类 DWSIM 单元 + 循环块与控制器）

| DWSIM 单元 | IDAES 目标模型 | 支持的计算模式与选项 |
|---|---|---|
| `Heater`、`Cooler` | `Heater` | 出口温度、加/移热量、能流、温升、出口汽化率（饱和出口自动切为露点/泡点）；热效率、压降 |
| `Valve`、`OrificePlate` | `PressureChanger`（绝热等焓） | 出口压力、压降（Kv/Cv 与 ISO-5167 孔板模式采用 DWSIM 收敛压降/出口压力） |
| `Pump` | `Pump` | 升压、出口压力、泵效率（特性曲线模式采用 DWSIM 出口压力） |
| `Compressor`、`Expander` | `PressureChanger`（等熵） | 出口压力、压差、功率、能流；绝热/等效等熵效率 |
| `Mixer` | `Mixer` | 出口压力 = 进口最小、平均或光滑最大 |
| `Splitter` | `Separator`（`totalFlow`） | 分流比、出口质量流量或摩尔流量规定 |
| `ComponentSeparator` *（新增）* | `Separator`（`componentFlow`） | 按组分摩尔/质量收率百分比、组分摩尔或质量流量分流（等温出口） |
| `Vessel` | `Flash`（+ `Mixer`） | 绝热或带能流闪蒸、指定闪蒸温度和/或压力，支持 DWSIM 的各计算模式 |
| `HeatExchanger` | `HeatExchanger`（0D, Underwood） | 热/冷侧出口温度、热负荷、$`U`$ 与 $`A`$、面积；逆流/并流；热损失；双侧压降；支持两侧不同物性包 |
| `Pipe`、`Tank` *（新增）* | `Heater`（+ `Mixer`） | 保留 DWSIM 稳态收敛压降 $`\Delta P`$ 与热负荷/出口温度 |
| `Reactor_Conversion` *（新增）* | `StoichiometricReactor`（+ `Flash`） | 单/多反应集、计量系数、基准反应物转化率、`constant_dh_rxn` 反应热，支持绝热/等温/指定出口温度 |
| `DistillationColumn`、`AbsorptionColumn`、ChemSep（`CapeOpenUO`）*（0.4.0）* | `MeshColumn`（平衡级） | 全凝/分凝/无冷凝器与再沸器、侧线采出、多股进料、Murphree 效率；可按回流比、热负荷、温度、产品流量、纯度、收率规定；以存档的逐级剖面作初值 |
| `ShortcutColumn` *（0.4.0）* | `ShortcutColumn` | 过两个关键组分的 Fenske 线、Underwood、Gilliland；全凝或分凝 |
| `Reactor_PFR`、`Reactor_CSTR` *（0.4.0）* | 带存档速率式的 `PFR`、`CSTR` | Arrhenius 与多相催化速率式；等温、绝热（PFR）、指定出口温度；只有能在 1% 以内复现 DWSIM 结果时才转换 |
| `Reactor_Equilibrium`、`Reactor_Gibbs` *（0.4.0）* | `StoichiometricReactor` + 质量作用定律 | 汽相出口；$`K(T)`$ 取自文件；绝热、等温、指定出口温度 |
| `Recycle` | *（消失 → 普通 `Arc`）* | 自动形成联立闭合回路；无进料闭环通过 `close_loop()` 自动闭合 |
| `Adjust`、`Spec` *（新增可选）* | 原生 Pyomo `Constraint` | 默认保持 DWSIM 收敛值；加 `--translate-controllers` 可直接翻译为联立等式约束 |

### 热力学物性包（10 种 + 多物性包联立流程）

| DWSIM 物性包 | IDAES 映射实现 | VLE 与泡露点方法 | 说明 |
|---|---|---|---|
| **Peng–Robinson** (`PR`) | `Cubic` (`CubicType.PR`) | `CubicComplementarityVLE` + `LogBubbleDew` | 完整 $`k_{ij}`$，天然支持超临界组分 |
| **Peng–Robinson 1978** (`PR78`) *（新增）* | `DwsimCubicPR78` | `CubicComplementarityVLE` + `LogBubbleDew` | 精确 1978 重组分 $`\omega > 0.491`$ 三次支路 |
| **Soave–Redlich–Kwong** (`SRK`) *（已加固）* | `Cubic` (`CubicType.SRK`) | `CubicComplementarityVLE` + `LogBubbleDew` | 修复上游 ASL Hessian 崩溃（`c₂ = -1.0`） |
| **Raoult 定律** (`Ideal`) | `Ideal` + `DwsimPure` | `SmoothVLE` + `IdealBubbleDew` | 原样蒸气压与汽化热关联式（缺省启用 Pitzer 后备） |
| **NRTL** *（新增）* | `DwsimNRTL`（液）+ `Ideal`（汽） | `SmoothVLE` + `LogBubbleDew` | 精确 DWSIM $`A, B, C, \alpha`$ 与解析 Gibbs–Helmholtz $`h^E, s^E`$ |
| **UNIQUAC** *（新增）* | `DwsimUNIQUAC`（液）+ `Ideal`（汽） | `SmoothVLE` + `LogBubbleDew` | 完整 $`r_i, q_i`$ 组合+残余项与解析 $`h^E, s^E`$ |
| **Wilson** *（新增）* | `DwsimWilson`（液）+ `Ideal`（汽） | `SmoothVLE` + `LogBubbleDew` | 支持 CAS/名称交互参数解析与解析 $`h^E, s^E`$ |
| **UNIFAC**、**修正 UNIFAC（Dortmund）** *（0.4.0）* | `DwsimUNIFAC`、`DwsimMODFAC`（液）+ `Ideal`（汽） | `SmoothVLE` + `LogBubbleDew` | 基团数取自文件，参数表来自开源 `thermo` 包 |
| **水蒸气表** *（0.4.0）* | IDAES Helmholtz（IAPWS-95） | 内置 | 以流量、压力和焓为状态变量 |

### 当前局限与后续路线

* **尚不转换**：液液萃取塔与三相分离罐、带反应的塔、液相平衡反应器、固体与石油虚拟组分。可用 `--cut-unsupported` 转换它们周围的流程。
* **其余物性包**：Chao–Seader、Grayson–Streed、Lee–Kesler–Plöcker、NIST 修正 UNIFAC、PRSV2 与 `CoolProp` 流体包。
* **ChemSep 塔**：文件里没有 ChemSep 的蒸气压常数，因此多数这类塔的 K 值按存档剖面校准。在基准工况下，这样的塔不能用来检验 K 值；转换说明会逐一注明。求解不成功的塔会固定在 DWSIM 的产品上，报告里会写明。
* **沸腾或冷凝的纯流体**沿用 DWSIM 得到的相态（液、两相或汽）。扫描工况时，会报告哪些点发生了相态变化。
* **“optimal”不等于“正确”**：请结合存档结果、闪蒸核对和转换说明判断。能收敛但与 DWSIM 相差较大的文件列在[验证报告](docs/validation-v0.4.0.md)里。

---

## 测试校验与开源许可

```bash
pip install -e ".[dev]" scipy
idaes get-extensions
pytest -v                              # 单元测试与真实 IPOPT 联立求解测试
python scripts/verify_math.py          # 23 项第一性原理数学与热力学断言核验
python scripts/gen_charts.py           # 重新生成确定性中英双语 SVG 图表
node scripts/check_math.mjs README.md README.zh-CN.md docs/MATH_AND_PHYSICS.md docs/MATH_AND_PHYSICS.zh-CN.md
```

**开源许可**：**BSD 3-Clause** — 详见 [`LICENSE`](LICENSE)。DWSIM 为其作者商标并以 GPL 协议发布；本项目不含任何 DWSIM 源码，仅解析其公开的 XML 文件格式。测试与示例中的组分常数来自 DWSIM 随附的 ChemSep / DIPPR 文献数据。

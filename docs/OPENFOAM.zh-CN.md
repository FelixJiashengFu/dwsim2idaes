# 用 OpenFOAM 计算管道压降

[English guide](OPENFOAM.md) · [项目首页](../README.zh-CN.md) · [工况扫描](STUDIES.md)

原有转换把 DWSIM 保存的管道压差固定在 IDAES 模型中，方便复现原始工况。改变进料量时，固定压差不会变化。现在可以先用 OpenFOAM 计算多个流量点，再把通过检查的压降曲线写入 IDAES。IPOPT 每次迭代都能根据流量更新压降，不必反复启动 CFD 求解器。

适用范围是**单相、不可压缩的牛顿液体在水平光滑圆直管内的稳态充分发展流动**。密度、动力黏度和组成取入口值并保持不变。CFD 不考虑管件、高差、入口发展段、粗糙壁面效应、气体压缩、空化、相变或传热。请另行确认全程和拟研究的工况范围内都保持单液相，仅凭出口绝对压力为正无法作出这个判断。

![五个流量工况的管道压降与选中工况的速度剖面](assets/water-pipe.zh.png)

## 先用仓库内的算例

在包含本功能的源码目录运行 `python -m pip install -e .`。查看计算记录、生成报告和转换模型都不需要安装 OpenFOAM。

```bash
dwsim2idaes cfd list examples/water_pipe.dwxml
dwsim2idaes cfd report examples/water_pipe_openfoam.zip --html pipe.html --csv pipe.csv
dwsim2idaes convert examples/water_pipe.dwxml --openfoam examples/water_pipe_openfoam.zip -o plant.py
```

在浏览器打开 `pipe.html`，选择流量，查看轴向速度剖面、摩阻系数、壁面剪应力、流量偏差和收敛指标。报告可离线切换中英文，下载的 JSON 包含各径向网格的速度。生成的 `plant.py` 可直接查看压降约束。

要用 IPOPT 联立求解、扫描或优化，请安装 [IDAES 求解器和物性扩展](https://idaes-pse.readthedocs.io/en/latest/reference_guides/commands/get_extensions.html)。

```bash
idaes get-extensions
dwsim2idaes validate examples/water_pipe.dwxml --openfoam examples/water_pipe_openfoam.zip --json
dwsim2idaes sweep examples/water_pipe.dwxml examples/water_pipe_sweep.json --openfoam examples/water_pipe_openfoam.zip --csv sweep.csv --html map.html
python examples/optimize_water_pipe.py
```

### 压降约束附近为什么要复算

[单管水流示例](../examples/water_pipe.dwxml)为人工构造的测试输入，文件中的 1,358 Pa 来自光滑管 Colebrook 估算值取整。管道内径 25.4 mm、长度 10 m，水的密度为 997 kg/m³，动力黏度为 0.00089 Pa·s，基准流量为 0.25 kg/s。[五个求解点](../examples/water_pipe_openfoam.zip)给出基准压降 1,327.790 Pa、拟合指数 1.70614，采样点最大相对拟合误差为 0.523%。

[优化示例](../examples/optimize_water_pipe.py)试图在 1,700 Pa 的示例压降上限下提高流量。程序读取[另一次 OpenFOAM 计算](../examples/water_pipe_recheck.zip)的结果，对照两个都没参与拟合的候选工况。

| 拟合模型中的上限 | 摩尔流量 | OpenFOAM 直接复算 | 复算是否在 1,700 Pa 内 |
|---:|---:|---:|:---|
| 1,700 Pa | 16.039877 mol/s | 1,702.648 Pa | 否 |
| 1,683 Pa | 15.945668 mol/s | 1,685.478 Pa | 是 |

第一个候选点超过上限 2.648 Pa。把拟合目标降低 1% 是本算例的一次调整，不能作为通用安全裕量。更换管径、物性或工况后需要重新计算。

## 导出和运行新算例

实测环境为 **OpenCFD OpenFOAM v2512**，使用串行 `simpleFoam`。请在已加载 OpenCFD 环境、可调用 `blockMesh`、`checkMesh` 和 `simpleFoam` 的终端运行。使用 `foamRun` 的 Foundation 版本字典格式不同，本次未验证。

```bash
dwsim2idaes cfd export examples/water_pipe.dwxml --pipe P-101 --factors 0.6 0.8 1 1.2 1.4 -o water --run --html water.html --archive water.zip
dwsim2idaes cfd export examples/water_pipe.dwxml --pipe P-101 --factors 1 1.14906271860899 1.15585146994913 -o recheck --run --archive recheck.zip
```

**Windows 和 WSL 分开运行时**，先在 Windows 终端导出，不加 `--run`、`--html`、`--csv` 或 `--archive`。在已加载 OpenCFD 环境的 Linux 终端进入生成的目录，运行 `sh Allrun`。完成后回到上一级目录，执行 `dwsim2idaes cfd report water --html water.html --csv water.csv --archive water.zip`。可以在 ParaView 打开各工况目录的 `pipe.foam` 查看求解后的场。每次导出请指定新目录，`--run` 只执行本次生成的算例。

| 参数 | 含义 |
|---|---|
| `--pipe TAG` | 从现有 Pipe 读取进出口和管段。根据 [DWSIM 管道源码](https://github.com/DanWBR/dwsim/blob/1abf72d1b6b41d3e9a8cc770d3cc4e8fc76e5766/DWSIM.UnitOperations/UnitOperations/Pipe.vb#L508-L516)，内径 `DI` 用英寸保存，读入时乘 0.0254。长度和高差原本就是米。多个管段须等径且每段高差为零。 |
| `--stream TAG --diameter D --length L` | 以已保存的单液相物流做直管设计分析，内径和长度均用米。原图无需有 Pipe 或能完整转换。标签重名时使用 `cfd list` 给出的唯一键。 |
| `--density RHO --viscosity MU` | 手动指定密度 kg/m³ 和动力黏度 Pa·s。默认读取 [DWSIM 第 1 相总体液相](https://github.com/DanWBR/dwsim/blob/1abf72d1b6b41d3e9a8cc770d3cc4e8fc76e5766/DWSIM.Thermodynamics/MaterialStream/MaterialStream.vb#L372-L379)的属性。仅密度可回退到总物流值。缺少动力黏度时须提供。 |
| `--smooth-wall` | 当管壁材质或粗糙度不明、或管壁有粗糙度时，明确允许按理想光滑管计算湍流。模型未作粗糙度修正。 |
| `--factors` | 相对保存流量的倍数，必须是不同的正数，且包含 1。管道默认 `0.8 1 1.2`，物流默认 `1`，最多 41 个。 |
| `--cells` | 径向网格数，默认 64，范围 16 至 256。湍流至少 48。高雷诺数时要检查近壁分辨率和网格敏感性。 |

只导出时给出公式参考值。报告从求解器输出读取 CFD 结果。数值检查通过时退出码为 0，检查未通过为 1，输入不适用、缺文件或求解未完成为 2。单个有效点可以查看报告，拟合还需要基准流量两侧的计算点。

## 没有 Pipe 的流程也能接入

下面用仓库里的乙醇水算例演示。该测试输入没有传递所需的物性，因此明确指定了**仅供演示的数值**。请根据实际温度和组成提供自己的物性。

```bash
dwsim2idaes cfd export examples/ethanol_water_nrtl.dwxmz --stream FEED --diameter 0.02 --length 10 --density 920 --viscosity 0.0015 --factors 0.8 1 1.2 -o feed --run
dwsim2idaes validate examples/ethanol_water_nrtl.dwxmz --feed-pipe feed --json
```

`--feed-pipe` 在流程副本上，把一段绝热管道放在外部进料和原下游设备之间。新增管道的出口状态只用于初始化，不计入 DWSIM 偏差统计，原始文件保持不变。下游压力、相分率或热负荷的变化包含这项设计改动的影响。求解结果的 `hydraulics` 数组列出实际流量、压降和水力功率。

`--openfoam` 只替换指定现有 `Pipe` 的固定压差，保留热负荷或出口温度设定。`convert`、`validate` 和 `sweep` 都支持这两个选项，可重复传入不同的已求解目录或归档。来源不匹配、重复指定和新增管道的下游设备未被转换时，会明确报错。

```python
from dwsim2idaes import convert_file, read_flowsheet, validate
from dwsim2idaes.openfoam import export_study, read_results, study_from_flowsheet

fs = read_flowsheet("examples/water_pipe.dwxml")
study = study_from_flowsheet(fs, pipe="P-101", factors=(0.8, 1.0, 1.2))
export_study(study, "new-water")  # 在已配置 OpenCFD 的环境可加 run=True
saved = "examples/water_pipe_openfoam.zip"
print(read_results(saved).to_dict()["curve"])
model = convert_file("examples/water_pipe.dwxml", openfoam_cases=[saved])
print(validate(model).hydraulics)
```

## 求解原理与检查条件

- 使用[单层楔形网格](https://doc.openfoam.com/2306/tools/processing/boundary-conditions/rtm/constraint/wedge/)与[轴向周期边界](https://doc.openfoam.com/2212/tools/processing/boundary-conditions/rtm/derived/coupled/cyclic/)，通过 [meanVelocityForce](https://doc.openfoam.com/2212/tools/processing/numerics/fvoptions/sources/rtm/meanVelocityForce/) 调节平均速度。计算域长度为半个直径，压力场呈周期性。按 `压降 = 密度 × 单位密度驱动梯度 × 实际管长` 积分，驱动梯度来自 [OpenFOAM 输出](https://api.openfoam.com/2512/meanVelocityForce_8C_source.html)。
- 本工作流在 Re 小于 2,300 时使用层流模型，达到 4,000 时采用光滑管 [k–ω SST](https://doc.openfoam.com/2606/tools/processing/models/turbulence/ras/linear-evm/rtm/kOmegaSST/)，中间范围拒绝计算。实际转捩还受扰动和几何影响。
- 检查输入字典、网格结果、最终迭代步、日志和末次梯度是否一致。压力梯度和速度漂移限值均为 0.1%，截面积加权平均流量偏差限值为 0.05%，横向速度不超过平均流速的 0.01%，轴向变化不超过 0.1%。近壁速度差分与动量平衡算得的管壁剪应力相差不得超过 5%。拒绝逆流或非正出口绝对压力。
- 按 Darcy–Weisbach 关系计算参考压降，层流采用 `f = 64/Re`，湍流采用光滑管 Colebrook 公式。两种流态的压降偏差限值分别为 1% 和 15%。层流速度相对抛物线的偏差不超过平均流速的 2%。SST 首层网格要求 `y+ ≤ 1.5`。这些限值用于识别明显的计算异常，不能用来估计实验误差或预测不确定度。
- 拟合要求所有点通过检查，处于同一流态，压降随流量严格递增，且基准点两侧都有数据。组成不变时，质量流量倍数与摩尔流量倍数相等。以基准点为锚，在对数空间拟合 `压降 = 基准压降 × (F/F₀)ⁿ`。层流固定 `n = 1`。指数必须在 1 至 2 之间，各采样点的拟合误差不得超过 2%。[IDAES Heater](https://idaes-pse.readthedocs.io/en/stable/reference_guides/model_libraries/generic/unit_models/heater.html) 采用 `deltaP = −压降`，Pyomo 变量的上下界将流量限制在样本区间内。工况扫描可读取 `cfd_pressure_loss`、`cfd_mass_flow` 和 `cfd_hydraulic_power`。水力功率为体积流量乘压降，不含泵效率。
- ZIP 保留输入参数、求解字典、最后两次速度场和驱动梯度以及相关日志摘录。读取时直接重新检查这些数据，无需解压或运行脚本。需要继续求解或做完整场分析时，请保留原始目录。

## DWSIM 官方样例的额外检查

下表使用 [DWSIM 固定版本 1abf72d](https://github.com/DanWBR/dwsim/tree/1abf72d1b6b41d3e9a8cc770d3cc4e8fc76e5766/PlatformFiles/Common)中各物流保存的物性。新增管道均假设长 10 m、使用 64 个径向网格。参考压降使用相同物性。

| 文件与物流 | 内径 | Re | CFD 压降 | 参考压降 |
|---|---:|---:|---:|---:|
| `Water Electrolyzer.dwxmz` · Water Feed | 25.4 mm | 558 | 8.821 Pa | 8.819 Pa |
| `Extractive Distillation.dwxmz` · Methanol | 50 mm | 1,199 | 0.4738 Pa | 0.4737 Pa |
| `Natural Gas Water Saturator.dwxmz` · Sat Water | 50 mm | 10,312 | 83.33 Pa | 84.27 Pa |
| `Methanol Synthesis by CO2 Hydrogenation.dwxmz` · CW1 | 50 mm | 35,301 | 565.47 Pa | 590.42 Pa |

Water Feed 在 32、64、96 个径向网格下的压降分别为 8.8173、8.8205、8.8211 Pa。人工构造的湍流水管在 48、64、96 个网格下分别为 1,325.58、1,327.79、1,329.73 Pa。未参与五点拟合的 0.7 倍和 1.3 倍流量下，拟合值与直接计算值分别相差 0.121% 和 0.360%。以上对照使用相同的求解器和物理假设，尚无实验验证。

采用 `--feed-pipe`，在 `DWSIMGlucose.dwxmz` 的 `S-03 - Glucose 20%` 和 `diethylether.dwxmz` 的 `ETHANOL FEED` 进料上分别添加 50 mm 内径的管道。取 `0.8 1 1.2` 三个流量点，两条管线的基准压降分别为 68.50 Pa 和 537.30 Pa。两个完整 IDAES 模型都以零自由度收敛。`Liquid Phase Viscosity Override Script.dwxmz` 中的 `PIPE-001` 包含多相流，单液相工作流会拒绝它。

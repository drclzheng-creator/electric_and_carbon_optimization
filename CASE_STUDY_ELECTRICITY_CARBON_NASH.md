# 电-碳协同案例说明

本文档说明当前工程中 `test_case_electricity_carbon_p2p.py` 所对应的三园区电-碳协同案例，包括工程结构、mock 输入数据、算法调用链和当前结果。

## 1. 工程结构

```text
electric_and_carbon_optimization/
├── data_objects/
│   └── models.py                         # ParkConfig、MarketConfig、Problem、Result
├── config/
│   ├── defaults.py                        # 基础 mock 数据生成
│   └── case_studies.py                    # 三种交易机制案例
├── problem_solver/
│   ├── coalition_milp_solver.py          # 集中式基准和独立运行成本
│   ├── local_park_milp_solver.py         # 单园区增广拉格朗日 MILP
│   ├── quantity_admm_solver.py           # 子问题1：交易量 ADMM
│   ├── price_admm_solver.py              # 子问题2：交易价格 ADMM
│   └── distributed_nash_solver.py        # S1-S5 总调度器
├── nash/
│   └── settlement.py                     # 兼容入口，转调 S1-S5 算法
├── service/
│   └── optimization_service.py           # 对外统一 optimize() 接口
├── utils/
│   ├── io.py                             # JSON 序列化
│   ├── plot_charts.py                    # 通用 PNG 图
│   └── paper_charts.py                   # 论文式图2、图3、图4
├── test_case_electricity_carbon_p2p.py  # 电-碳协同案例配置测试
└── run_case_studies.py                   # 运行三个案例并生成结果
```

`coalition_milp_solver.py` 不是生产流程中的集中式替代算法，而是用来计算 Nash 议价的 disagreement point，即各园区不进行 P2P 交易时的独立运行成本。

## 2. 测试入口和案例生成

测试文件是：

```python
from config.case_studies import case_study_problems

case = case_study_problems(periods=24)["case_3_electricity_carbon_p2p"]
assert case.market.p2p_e_capacity > 0
assert case.market.p2p_c_capacity > 0
```

注意：这个测试文件主要验证两个交易市场都被打开。具体的 3 个园区、24 个时段 mock 数据由 `case_study_problems(24)` 自动生成，不是在测试文件中手写数组。

运行完整案例：

```bash
python3 run_case_studies.py --periods 24 --output-dir outputs/case_studies
```

调用算法模块的最小示例：

```python
from config.case_studies import case_study_problems
from service.optimization_service import optimize

problem = case_study_problems(periods=24)["case_3_electricity_carbon_p2p"]
result, settlement = optimize(problem)

print(result.status)
print(result.objective)
print(settlement["final_costs"])
```

也可以直接调用算法总调度器：

```python
from problem_solver.distributed_nash_solver import DistributedNashSolver

distributed = DistributedNashSolver(problem).solve()
```

## 3. Mock 输入数据

### 3.1 时间和园区数量

- 园区数：3，名称为 `park_1`、`park_2`、`park_3`。
- 调度时段：24 个小时。
- 时段长度：1 小时。
- 负荷和功率单位：kW。
- 储能和 EV 电量单位：kWh。

### 3.2 基础负荷和光伏

在 `config/defaults.py` 中，园区索引为 `i=0,1,2`，基础负荷和光伏按照下面公式生成：

```text
L_i,t = 450 + 80 sin((t - 6)π / 12) + 35i
PV_i,t = max(0, (220 + 25i) sin((t - 6)π / 12))
```

因此三个园区的光伏峰值分别为 220、245、270 kW，日间大约在第 8 至第 18 时段有光伏出力。

第 1 个园区的基础负荷前 6 个时段约为：

```text
370.00, 372.73, 380.72, 393.43, 410.00, 429.29
```

第 2、3 个园区分别在此基础上增加 35 kW 和 70 kW。

### 3.3 园区内部可调资源

`base_case_problem()` 在基础数据上增加以下参数：

| 参数 | 园区1 | 园区2 | 园区3 |
|---|---:|---:|---:|
| 储能初始电量 | 300 | 340 | 380 |
| 储能最小/最大电量 | 100 / 900 | 100 / 900 | 100 / 900 |
| 储能充放电功率上限 | 220 | 260 | 300 |
| 可削减负荷比例 | 17-20 时段为 8% | 17-20 时段为 8% | 17-20 时段为 8% |
| 可平移负荷功率 | 35 | 45 | 55 |
| 可平移持续时间 | 2 小时 | 2 小时 | 2 小时 |
| 平移启动窗口 | 9-16 时段 | 9-16 时段 | 9-16 时段 |
| EV 最大电量 | 220 | 250 | 280 |
| EV 初始电量 | 110 | 125 | 140 |
| EV 最大充电功率 | 70 | 80 | 90 |
| EV 最大放电功率 | 55 | 65 | 75 |

本次场景结果中 EV 净充电为 0，表示在当前价格、碳成本和终端电量约束下，优化器没有选择 EV 充电行为；这不是输入缺失。

### 3.4 外部电力市场

购电价格按时段设置为：

```text
0.38 元/kWh，7-11 时段
0.95 元/kWh，17-22 时段
0.58 元/kWh，其余时段
```

售电价格为购电价格的 65%。

### 3.5 碳市场和 P2P 交易

场景3使用：

| 参数 | 值 |
|---|---:|
| P2P 电力交易容量 | 500 kW |
| P2P 碳配额交易容量 | 500 |
| 基础碳价 | 80 |
| 碳价增长系数 β | 0.25 |
| 碳分段长度 | 100 |
| 电网排放因子 | 0.55 |
| 电力议价权重 | 0.5 |
| 碳议价权重 | 0.5 |
| 议价能力 | 园区1=1，园区2=2，园区3=3 |

各园区初始碳配额按基础负荷计算：

```text
E_i,c* = sum_t(L_i,t) × 0.55 × (0.82 + 0.04i)
```

实际值为：

| 园区 | 初始碳配额 |
|---|---:|
| park_1 | 4870.80 |
| park_2 | 5505.72 |
| park_3 | 6177.60 |

## 4. 非对称 Nash 协同优化调用链

`optimize(problem)` 内部执行以下流程。

### S1：初始化

`DistributedNashSolver` 首先使用：

```python
CoalitionMilpSolver(problem, allow_trading=False).solve()
```

计算各园区不进行 P2P 交易时的独立运行成本，作为 Nash 议价的 disagreement point `U_i`。

### S2-S3：子问题1，交易量 ADMM

`QuantityAdmmSolver` 为每个园区建立本地问题：

- 储能、EV、负荷削减、负荷平移和碳分段成本属于园区本地硬约束；
- 电力交易量和碳交易量属于园区间耦合变量；
- 将 `q_ij + q_ji = 0` 放入增广拉格朗日目标；
- 更新本地交易量、拉格朗日乘子和 `rho`；
- 根据原始残差和对偶残差判断式(18)是否收敛。

由于 HiGHS 不直接求解 MIQP，本地更新采用：

1. MILP 确定储能、EV、可削减负荷等离散运行模式；
2. 固定第一轮确定的离散模式；
3. 用连续二次优化精确处理 ADMM 二次惩罚项；
4. 收敛后把交易量投影为严格反对称，并重新求解本地可行调度。

### S4-S5：子问题2，价格 ADMM

`PriceAdmmSolver` 固定子问题1的交易量，计算非对称议价因子：

```text
theta_i = zeta_e × theta_i^e + zeta_c × theta_i^c
```

其中交易量越大、议价能力越强的园区，最终权重越高。

价格子问题使用对数 Nash 效用：

```text
max sum_i theta_i log(Gain_i)
```

并通过价格共识约束迭代：

```text
p_ij^e = p_ji^e
p_ij^c = p_ji^c
```

最后根据式(23)判断价格 ADMM 是否收敛，并计算每个园区的最终支付成本。

## 5. 场景3结果分析

结果文件为：

[outputs/case_studies/case_3_electricity_carbon_p2p/result.json](/Users/chenglin/PycharmProjects/electric_and_carbon_optimization/outputs/case_studies/case_3_electricity_carbon_p2p/result.json)

### 5.1 总体结果

| 指标 | 结果 |
|---|---:|
| 算法状态 | OPTIMAL |
| 联盟运行成本 | 1719.8511 |
| 独立运行总成本 | 7279.6662 |
| 合作盈余 | 5559.8152 |
| 数量 ADMM 迭代次数 | 20 |
| 价格 ADMM 迭代次数 | 170 |
| 电力交易绝对总量 | 51.3810 |
| 碳配额交易绝对总量 | 134.3142 |

联盟总成本满足：

```text
7279.6662 - 5559.8152 = 1719.8511
```

说明电力和碳配额协同交易产生了显著的合作盈余。

### 5.2 园区成本与 Nash 分配

| 园区 | 独立成本 | 运行成本 | Nash 最终成本 | 分配收益 |
|---|---:|---:|---:|---:|
| park_1 | 14824.9534 | 4220.4363 | 13799.4678 | 1025.4856 |
| park_2 | 967.5237 | 3578.8924 | -998.3790 | 1965.9027 |
| park_3 | -8512.8109 | -6079.4776 | -11081.2377 | 2568.4268 |

最终成本之和为：

```text
13799.4678 - 998.3790 - 11081.2377 = 1719.8511
```

三个园区的最终成本都不高于各自独立运行成本，因此满足个体理性。

### 5.3 非对称议价权重

| 园区 | 议价权重 |
|---|---:|
| park_1 | 0.1830 |
| park_2 | 0.3495 |
| park_3 | 0.4675 |

park_3 的议价权重最高，原因是它的基础负荷、设备规模、交易活动和设置的 `bargaining_power=3` 都较高；park_1 的议价能力最低，因此获得的合作盈余比例也最低。

### 5.4 交易量和交易价格

电力交易采用有序园区对 `(i,j)` 表示，正值表示低编号园区向高编号园区输出，负值表示低编号园区从高编号园区购入。

电力交易量范围：

| 交易对 | 总量 | 绝对交易量 |
|---|---:|---:|
| 0-1 | -27.7848 | 28.9189 |
| 0-2 | -19.3120 | 20.9501 |
| 1-2 | 1.5121 | 1.5121 |

碳配额交易量范围：

| 交易对 | 总量 | 绝对交易量 |
|---|---:|---:|
| 0-1 | -61.7231 | 62.2439 |
| 0-2 | -68.9453 | 68.9453 |
| 1-2 | 3.1250 | 3.1250 |

电力成交价约在 `0.247-0.950 元/kWh` 之间，随购电峰谷价格变化；碳成交价约在 `38.68-80.00` 之间，受到基础碳价和阶梯碳成本的共同影响。

### 5.5 结果图

当前案例的论文式可视化位于：

- [paper_figure_2_load_profiles.png](/Users/chenglin/PycharmProjects/electric_and_carbon_optimization/outputs/case_studies/paper_figure_2_load_profiles.png)
- [paper_figure_3_electricity_trading.png](/Users/chenglin/PycharmProjects/electric_and_carbon_optimization/outputs/case_studies/paper_figure_3_electricity_trading.png)
- [paper_figure_4_carbon_trading.png](/Users/chenglin/PycharmProjects/electric_and_carbon_optimization/outputs/case_studies/paper_figure_4_carbon_trading.png)

## 6. 复现实验

运行单个案例：

```bash
python3 - <<'PY'
from config.case_studies import case_study_problems
from service.optimization_service import optimize

problem = case_study_problems(24)["case_3_electricity_carbon_p2p"]
result, settlement = optimize(problem)
print(result.status)
print(result.objective)
print(settlement["final_costs"])
PY
```

运行全部三种交易机制并生成 PNG：

```bash
python3 run_case_studies.py --periods 24 --output-dir outputs/case_studies
```

运行测试：

```bash
python3 -m unittest discover -s . -p 'test_*.py'
```

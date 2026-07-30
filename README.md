# 零碳园区电-碳交易与多主体协同优化

本工程按参考的光储协同优化工程拆分为 `data_objects/`、`config/`、`problem_solver/`、`nash/`、`service/` 和 `utils/`。主流程按文档 S1-S5 实现：子问题1通过 ADMM 分布式优化各园区运行策略和电-碳交易量，子问题2通过非对称 Nash 对数效用和 ADMM 价格共识确定成交价格。

## 运行

```bash
python3 -m pip install -r requirements.txt
python3 run_pipeline.py --parks 3 --periods 24
```

求解器使用 SciPy 自带的 HiGHS MILP 与连续二次优化，不依赖商业求解器。输出 JSON 包含园区逐时调度、交易量、成交价格、碳成本、Nash 结果，以及两个子问题逐轮的原始/对偶残差和惩罚因子。

## 三场景案例分析

```bash
python3 run_case_studies.py --periods 24 --output-dir outputs/case_studies
```

案例按照论文末尾的对比分析思路构造：

- `case_1_electricity_p2p`：只允许园区间电力 P2P 交易。
- `case_2_carbon_p2p`：只允许园区间碳配额 P2P 交易。
- `case_3_electricity_carbon_p2p`：同时允许电力和碳配额 P2P 交易，并进行 Nash 收益分摊。

运行后会在输出目录生成每个案例的 `result.json`，以及成本对比、购电功率、储能 SOC、电力交易量、碳交易量、Nash 收益分摊等 PNG 图。

同时生成三张仿论文排版的组合图：`paper_figure_2_load_profiles.png`、`paper_figure_3_electricity_trading.png` 和 `paper_figure_4_carbon_trading.png`，分别展示园区负荷组成、电能交易量与价格、碳配额交易量与价格。

## 求解结构

- `problem_solver/coalition_milp_solver.py`：集中式基准，仅用于求独立运行成本和校验。
- `problem_solver/local_park_milp_solver.py`：公式(14)的园区本地物理模型与增广目标。
- `problem_solver/quantity_admm_solver.py`：公式(15)、(17)、(18)的交易量迭代。
- `problem_solver/price_admm_solver.py`：公式(19)、(20)、(22)、(23)的价格议价迭代。
- `problem_solver/distributed_nash_solver.py`：按 S1-S5 串联两个子问题。

## 建模边界

园区内部约束始终作为本地硬约束；交易量反对称和价格一致性是 ADMM 共识约束。由于 SciPy/HiGHS 不直接求解 MIQP，本地更新先用动态切线 MILP 确定离散运行状态，再固定这些状态，以精确二次增广目标优化连续变量。碳交易采用凸分段线性成本：负交易量按 0.4λ 计价，正交易量按 λ、(1+β)λ、(1+2β)λ、(1+3β)λ 分段计价。原文未给出的参数集中在 `config/defaults.py`，可由输入 JSON 覆盖。

式(18)的交易量残差与式(23)的价格残差量纲不同，因此分别使用 `quantity_admm_tolerance` 和 `price_admm_tolerance`。混合整数 ADMM 默认在第一轮本地求解后固定离散运行模式，以避免充放电和负荷状态在整数模式间循环；可通过 `admm_freeze_binary_after_first` 调整。

P2P 电价边界可通过 `p2p_e_price_min`、`p2p_e_price_max` 指定。电力交易同时改变购电排放和阶梯碳成本时，合理的最高支付意愿可能高于纯电网购电价；场景2将避免的边际碳成本计入电价上限，防止价格边界切断本可行的 Nash 收益转移。

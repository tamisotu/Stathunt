# StatEvolve

**最终报告：[StatEvolve_final_report.pdf](StatEvolve_final_report.pdf)**

StatEvolve 将稳健位置估计器的设计写成程序搜索问题：候选是一个完整的 Python 函数 `robust_location(x)`，LLM 根据上一代的代码和分数改写函数，本地评估器在固定模拟数据上打分，选择器保留表现最好的程序。12 代后得到第 9 代估计器。

## 智能体

```text
Seed 估计器
    ↓
Evaluator：在固定样本上计算 MSE、等变性与代码长度
    ↓
Selector：保留 top-6，锦标赛选择父代
    ↓
Proposer：LLM 读取父代代码与分数，改写完整函数
    ↓
Child 估计器
    ↓
回到 Evaluator
```

| 模块 | 实现 |
|---|---|
| Proposer | LLM 读取父代代码、总分、各 case 分数和方向提示，输出完整的新函数 |
| Evaluator | 在隔离子进程中运行候选；5 个固定 case；计算 MSE、位置等变性、代码长度；返回综合分数 |
| Selector | 每代产生 1 个 child；与历史候选合并后按分数保留 top-6；锦标赛随机抽 3 个，选最高分作父代 |
| Controller / Memory | 记录代数、父代、代码、分数和失败原因；控制预算与停止 |

候选程序必须：

- 定义 `robust_location(x)`，返回有限浮点数；
- 只使用 numpy / math；
- 禁止文件、网络、动态执行；
- 单次运行不超过 20 秒；
- 位置等变：$T(x+c)=T(x)+c$。

每次进化调用 LLM 一次。12 代共 12 次调用，`max_tokens=900`；评估器在本地运行。

## 评估

训练阶段使用 5 个固定 case，每个 case 生成 300 个独立样本并缓存，所有候选共用同一批样本。

| case | 分布 | $n$ | $\theta$ |
|---|---|---:|---:|
| `normal_n20` | $N(0,1)$ | 20 | 0 |
| `normal_n50_shift3` | $3+N(0,1)$ | 50 | 3 |
| `cn_10_5_shift-2` | $-2+\mathrm{CN}(0.10,5)$ | 30 | $-2$ |
| `cn_20_10` | $\mathrm{CN}(0.20,10)$ | 30 | 0 |
| `t5_n30_shift1` | $1+t_5$ | 30 | 1 |

综合分数：

$$
S(T)=\frac15\sum_{k=1}^{5}
\log\frac{\mathrm{MSE}_{\mathrm{med},k}}{\mathrm{MSE}_{T,k}}
-0.5E_{\mathrm{eq}}
-0.00005\max(0,\ell(T)-1800).
$$

其中 $E_{\mathrm{eq}}$ 是位置等变性误差，$\ell(T)$ 是代码长度。

Held-out 使用 5 个新 case：不同种子、$n=30/40/60$、污染 $\varepsilon=0.15,\tau=8$、$t_7$、logistic，每个 1200 次重复，不参与搜索。

## 结果

| 代 | 估计器 | 分数 |
|---|---|---:|
| 0 | 固定 20% 修剪 | 0.1903 |
| 1 | MAD 自适应筛选 | 0.2167 |
| 9 | 修剪 + Huber 混合 | **0.2393** |

12 代共提升 25.7%。正态分数从 0.2574 升到 0.3082，重尾分数从 0.1456 升到 0.1933。

Held-out 平均 log MSE 比：

| 方法 | 平均 log MSE 比 |
|---|---:|
| 均值 | −0.1078 |
| 中位数 | 0 |
| HL | 0.2656 |
| 20% 修剪 | 0.2496 |
| **StatEvolve** | **0.2896** |

## 复现

```bash
python -m pip install -e .
python -m statevolve.data
python -m statevolve.evolve --generations 12
python -m statevolve.heldout
python -m statevolve.export_report
```

需要 `.env` 中的 `DEEPSEEK_API_KEY`。评估器在本机运行，不调用 API。

## 目录

```text
StatEvolve_final_report.pdf   # 最终报告
statevolve/                   # 智能体代码
  data.py                     # 固定 case 与样本缓存
  evaluate.py                 # 候选程序的评估入口
  worker.py                   # 隔离评估进程
  evolve.py                   # 12 代进化主循环
  heldout.py                  # held-out 验证
  initial_program.py          # 种子估计器
  llm.py                      # LLM 客户端
  estimators.py               # 均值、中位数、HL、修剪均值
  results/                    # 运行结果
README.md
pyproject.toml
requirements.txt
```

## 结果文件

| 文件 | 内容 |
|---|---|
| `statevolve/results/best_program.py` | 第 9 代估计器 |
| `statevolve/results/evolution_log.jsonl` | 12 代完整日志 |
| `statevolve/results/evolution_history.csv` | 进化曲线数据 |
| `statevolve/results/summary.json` | 代数、最优代、分数 |
| `statevolve/results/heldout.json` | held-out 结果 |
| `statevolve/results/heldout_summary.csv` | held-out 对比数据 |
| `statevolve/results/heldout.csv` | 各 case 的 held-out 明细 |

## 说明

OpenEvolve 的接口与许可证说明见 [`statevolve/NOTICE`](statevolve/NOTICE)。

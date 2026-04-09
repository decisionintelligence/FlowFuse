# 代码核查报告：Ensemble Diversity / S_t 语义 / TAB Affiliated-F1 阈值

> 仓库：`oneJue/FlowFuse`，分支 `main`  
> 核查日期：2026-04-09  
> 核查方法：逐行阅读源码，不对代码做任何修改

---

## 结论摘要

| # | 问题 | 一句话结论 |
|---|------|-----------|
| 1 | Ensemble diversity 的 data subset 策略 | 每个 flow 成员使用 **随机无重复抽样（random subset without replacement，80% 比例）**，附加不同随机种子初始化和批次 shuffle；**不是** bootstrap 重采样，也无滑动窗口子采样。 |
| 2 | **S_t** 的语义与 flow 建模对象 | **S_t** 对应代码中 `block_scores`，其 4D 张量形状为 `(n_samples, n_vars, 2, 2)`（时间步 × 变量 × 域类型 × 分数类型），扁平化后输入 flow；"行是变量、列是四个视角"的说法**在概念层面与实现一致**，但代码中并不存在显式的矩阵，而是将 4 个视角直接平铺为 `n_vars×4` 维向量再送入 flow。 |
| 3 | TAB 下 Affiliated-F1 的阈值选择 | 阈值由**测试评估阶段**的 `detect_label()` 内部根据**预设的异常比例列表**（`anomaly_ratio = [0.1, 0.5, 1.0, 2, 3, 5, 10, 15, 20, 25]` 百分位）从 **训练+测试拼接分数的分位数** 一次性产生 10 个，无验证集搜索、无网格搜索、无按类别/实体分别选取。 |

---

## 1  Ensemble Diversity 的 data subset 策略

### 1.1 结论

采用的策略是：**在全训练集上随机无重复地抽取 80% 样本（`torch.randperm` + 切片），并为每个 flow 成员设置不同的随机种子**。

三重多样性来源（按优先级排列）：

| 来源 | 机制 | 代码位置 |
|------|------|---------|
| 数据子集随机性 | `torch.randperm(n_samples)[:subset_size]`，`subset_ratio=0.8` | `coupling_flow.py:159` |
| 权重初始化随机性 | `CouplingFlow(seed=42 + i)` | `coupling_flow.py:139` |
| 批次 shuffle | `DataLoader(..., shuffle=True)` | `coupling_flow.py:163` |

**不存在**的机制：bootstrap 重采样（有放回）、随机窗口子采样（random window subsampling）、基于时间/频率域的滑动窗口子集划分。

### 1.2 关键代码摘录

```python
# ts_benchmark/baselines/flowfuse/layers/coupling_flow.py
# CouplingFlowEnsemble.train_flows_independently()  行 144–184

def train_flows_independently(self, data: torch.Tensor, config: dict,
                               criterion_fn=None, subset_ratio: float = 0.8):
    n_samples = len(data)
    subset_size = int(n_samples * subset_ratio)          # 80% 大小

    for flow_idx, flow in enumerate(self.flows):
        torch.manual_seed(42 + flow_idx * 100)            # ① 不同初始化种子
        if torch.cuda.is_available():
            torch.cuda.manual_seed(42 + flow_idx * 100)

        indices = torch.randperm(n_samples)[:subset_size]  # ② 随机无放回子集
        flow_data = data[indices]

        dataset = TensorDataset(flow_data)
        dataloader = DataLoader(dataset, batch_size=config['batch_size'],
                                shuffle=True)              # ③ 批次 shuffle
        ...
```

```python
# 同文件 CouplingFlowEnsemble.__init__()  行 132–143

self.flows = nn.ModuleList([
    CouplingFlow(
        ...,
        seed=42 + i       # 每个成员使用不同初始化种子
    ).to(self.device)
    for i in range(num_flows)   # num_flows 默认为 5
])
```

```python
# ts_benchmark/baselines/flowfuse/FlowFuse.py  行 365

ensemble.train_flows_independently(block_scores, config, subset_ratio=0.8)
```

### 1.3 数据源溯源

1. 原始多变量时序 `train_data`（形状 `[T, n_vars]`）经 StandardScaler 标准化后，调用 `_collect_variable_scores` 生成每个变量的四种异常分数。
2. `_organize_block_scores` 将上述分数聚合为 `block_scores`（形状 `[T, n_vars * 4]`），作为 flow ensemble 的训练数据 `data`。
3. `train_flows_independently` 对 `data` 的 **样本维**（行，即时间步）做 `randperm` 子集抽取；不同 flow 之间的分割是独立重新抽取的（非 disjoint partition）。

---

## 2  S_t 的语义与 flow 建模对象

### 2.1 代码定位与张量维度约定

`S_t` 在代码中以变量 `block_scores` / `block_scores_flat` 体现，无统一命名，但对应论文中时间步 t 处的多视角异常分数向量。

| 张量名 | 形状 | 含义 |
|--------|------|------|
| `block_scores` | `(n_samples, n_vars, 2, 2)` | 4D 块状分数：时间步 × 变量 × 域（时间/频率）× 分数类型（聚类/重建） |
| `block_scores_flat` | `(n_samples, n_vars * 4)` | 扁平化后送入 flow，每行 = 单个时间步的全部分数 |

### 2.2 四个视角的具体构成

```python
# ts_benchmark/baselines/flowfuse/FlowFuse.py  行 327–337

score_types = ['time_cluster', 'time_recon', 'freq_cluster', 'freq_recon']

for j, score_type in enumerate(score_types):
    row = j // 2   # 0: 时域, 1: 频域
    col = j % 2    # 0: 聚类分数, 1: 重建分数
    block_scores[:, var_idx, row, col] = var_scores[score_type]
```

赋值布局（对每个变量 `var_idx`）：

```
block_scores[:, var_idx, 0, 0] = time_cluster   (j=0)
block_scores[:, var_idx, 0, 1] = time_recon     (j=1)
block_scores[:, var_idx, 1, 0] = freq_cluster   (j=2)
block_scores[:, var_idx, 1, 1] = freq_recon     (j=3)
```

扁平化后，`block_scores_flat` 中变量 `k` 的 4 个视角位于列 `[4k, 4k+1, 4k+2, 4k+3]`。

### 2.3 "行是变量、列是四个视角"的判断

**结论：该说法在概念层面与实现一致，但需要说明边界。**

对任意一个时间步 t，若将 `block_scores[t, :, :, :]` reshape 为 `(n_vars, 4)`，则：

- **行 (rows)**：n_vars 个变量，与"行是变量"吻合。
- **列 (cols)**：4 个视角（time_cluster / time_recon / freq_cluster / freq_recon），与"列是四个视角"吻合。

但在代码中，这个 `(n_vars, 4)` 矩阵**不以矩阵形式直接出现**，而是被 `view(n_samples, -1)` 扁平化为长度 `n_vars * 4` 的向量（同 C-order row-major 布局），随后一次性输入到 Coupling Flow。

### 2.4 Flow 建模的真实对象

`BlockCouplingLayer` 以 `(batch_size, n_vars * 4)` 向量为输入，其内部重组方式为：

```python
# ts_benchmark/baselines/flowfuse/layers/coupling_flow.py  行 42–51

x_blocks = x.view(batch_size, self.n_vars, 2, 2)
# axis-2=0 → 时域分数 (time_cluster, time_recon)
# axis-2=1 → 频域分数 (freq_cluster, freq_recon)

time_features = x_blocks[:, :, 0, :].reshape(batch_size, -1)  # (B, n_vars*2)
freq_features = x_blocks[:, :, 1, :].reshape(batch_size, -1)  # (B, n_vars*2)
```

Flow 交替以"时域"和"频域"特征互相条件化对方（`condition_on_time` 随层交替）。因此 flow 建模的是**每个时间步的多变量、多视角联合分布**，而非单变量时序或单一视角。

---

## 3  TAB 下 Affiliated-F1 阈值选择规则

### 3.1 TAB 的含义

本仓库语境下，TAB = **Time series Anomaly Benchmark**，采用 `UnFixedDetectLabel` / `FixedDetectLabel` 策略（调用 `model.detect_label()`），配置文件指定 `report_metrics: ["affiliation_f"]`。

### 3.2 阈值生成机制

```python
# ts_benchmark/baselines/flowfuse/FlowFuse.py  行 140–156

def detect_label(self, test: pd.DataFrame):
    test_scores_np, _ = self.detect_score(test)
    test_scores = torch.from_numpy(test_scores_np).float().to(self.device)

    # 拼接训练阶段缓存的分数与测试分数
    combined_scores = torch.cat([self.final_scores_train, test_scores])

    # 一次性生成 10 个分位数阈值
    thresholds = torch.quantile(
        combined_scores,
        torch.tensor(
            1 - np.array(self.config.anomaly_ratio) / 100.0,
            device=self.device,
            dtype=combined_scores.dtype
        )
    )

    # 为每个阈值生成一套二值预测标签
    preds = {
        ratio: (test_scores > threshold).int().cpu().numpy()
        for ratio, threshold in zip(self.config.anomaly_ratio, thresholds)
    }
    return preds, test_scores_np
```

```python
# 默认 anomaly_ratio（FlowFuse.py 行 29）
"anomaly_ratio": [0.1, 0.5, 1.0, 2, 3, 5.0, 10.0, 15, 20, 25]
```

### 3.3 阈值特性汇总

| 特性 | 说明 |
|------|------|
| **阈值类型** | 分位数阈值（quantile threshold），非固定常数 |
| **分位数级别** | 10 个预设级别（对应异常比例 0.1% ~ 25%） |
| **分数来源** | 训练分数（`final_scores_train`）与测试分数的**拼接**，再取分位数 |
| **搜索方式** | **无**网格搜索，**无**验证集调优；全部 10 个阈值同时确定 |
| **粒度** | 全局统一阈值，**无**按变量/类别/实体单独选取 |
| **时机** | 在**测试评估阶段**（`detect_label` 调用时）计算，非训练阶段 |

### 3.4 Affiliated-F1 计算调用链

```
AnomalyDetect.execute()                      [anomaly_detect.py:38]
  └─► model.detect_label(test_data)          [FlowFuse.py:140]
        └─► 返回 preds_dict（10 个阈值对应的二值标签）
  └─► for ratio, predict_label in preds_dict.items():
        └─► evaluator.evaluate_with_log(actual, predict_label)
              └─► affiliation_f(actual, predicted)   [classification_metrics_label.py:195]
                    └─► convert_vector_to_events(predicted)
                    └─► pr_from_events(events_pred, events_label, Trange)
                          └─► P, R = affiliation_precision, affiliation_recall
                          └─► F = 2*P*R/(P+R)
```

每个 `anomaly_ratio` 对应独立的一行评估结果。**不存在**从 10 个结果中挑选"最优"阈值的逻辑——所有阈值结果均被记录，最终展示由上层报告配置（`report_metrics: ["affiliation_f"]`）决定如何聚合。

---

## 4  证据索引（文件与行号）

| 文件路径 | 关键函数 / 类 | 行号范围 | 对应问题 |
|----------|--------------|---------|---------|
| `ts_benchmark/baselines/flowfuse/layers/coupling_flow.py` | `CouplingFlowEnsemble.train_flows_independently` | 144–184 | Q1 |
| `ts_benchmark/baselines/flowfuse/layers/coupling_flow.py` | `CouplingFlowEnsemble.__init__` | 121–143 | Q1 |
| `ts_benchmark/baselines/flowfuse/FlowFuse.py` | `_train_score_fusion` (调用 `train_flows_independently`) | 352–383 | Q1 |
| `ts_benchmark/baselines/flowfuse/FlowFuse.py` | `_organize_block_scores` | 320–350 | Q2 |
| `ts_benchmark/baselines/flowfuse/layers/coupling_flow.py` | `BlockCouplingLayer.forward` | 40–67 | Q2 |
| `ts_benchmark/baselines/flowfuse/layers/coupling_flow.py` | `CouplingFlow.__init__` | 80–107 | Q2 |
| `ts_benchmark/baselines/flowfuse/FlowFuse.py` | `detect_label` | 140–156 | Q3 |
| `ts_benchmark/evaluation/metrics/classification_metrics_label.py` | `affiliation_f` | 195–205 | Q3 |
| `ts_benchmark/evaluation/strategy/anomaly_detect.py` | `AnomalyDetect.execute` | 38–117 | Q3 |
| `ts_benchmark/evaluation/metrics/affiliation/metrics.py` | `pr_from_events` | 20–62 | Q3 |
| `config/unfixed_detect_label_config.json` | report_metrics 配置 | 全文 | Q3 |

---

## 5  歧义与边界

### 5.1 Import 路径不一致（已发现的代码 Bug）

`ts_benchmark/baselines/flowfuse/FlowFuse.py` 中的 import 路径与实际目录结构不符：

```python
# 代码中写的（错误路径）
from ts_benchmark.baselines.self_impl.FlowFuse.layers.clustering_module import ...
from ts_benchmark.baselines.self_impl.FlowFuse.utils.tools import ...

# 实际目录（正确路径应为）
ts_benchmark/baselines/flowfuse/layers/clustering_module.py
ts_benchmark/baselines/flowfuse/utils/tools.py
```

类似地，`coupling_flow.py` 中依赖的 `ts_benchmark.baselines.self_impl.MSFlow.utils.tools` 在仓库中不存在。此问题会导致运行时 `ImportError`，说明当前代码的可执行状态存疑，但不影响本次纯代码阅读式核查的结论。

### 5.2 "S_t" 无显式命名

代码中不存在名为 `S_t`、`score_t` 或类似的变量；核查依据是语义对应关系（每时间步的多视角分数向量），需通过 `block_scores_flat[t, :]`（`t` 为时间步索引）定位。

### 5.3 "最优阈值" 未在评估代码中实现

10 个 `anomaly_ratio` 均产生独立评估结果并全部写入输出 CSV，当前代码**没有**自动挑选"最优"那一行的逻辑。如果论文或对比实验汇报的是"最优异常比例下的 Affiliated-F1"，则该选择发生在**实验后分析阶段**（人工或脚本从结果文件中取最大值），而不是 benchmark 运行代码本身。

### 5.4 训练分数与测试分数混用阈值

`detect_label` 将训练阶段缓存的 `final_scores_train` 与测试分数拼接后再取分位数，这意味着阈值受到训练集分布的影响。这种做法在**不持有独立验证集**的无监督检测场景下是常见的近似，但在严格的 hold-out 评估中可能略有数据泄露（train 分数 ≠ 完全独立的验证集）。

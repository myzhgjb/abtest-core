# abtest-core — A/B 测试分析引擎（核心功能精简实现）

> 用 Python 标准库实现 A/B 实验的完整统计决策链路：**配置 → 两组数据 → 假设检验 → 置信区间 → 显著性判定 → 样本量估算**。零第三方依赖，开箱即跑。

本项目是「GitHub 简历贡献」系列的实验分析项目。它不追求复刻商业化 A/B 平台的全部功能，而是把统计内核抽出来，做成人人能读懂、能运行、能改的完整实现。

## 一、它解决什么问题

做 A/B 实验时，常见困惑是：两个转化率的差异到底是真实提升还是随机波动？提升幅度是否值得上线？实验前要准备多少样本？

| 困惑 | 本项目的解法 |
| --- | --- |
| 差异是否显著 | `ProportionZTest` 两比例 z 检验，`MeanTTest` 均值 t 检验（正态近似） |
| p 值怎么算，不想装 scipy | 用标准库 `statistics.NormalDist` 计算 CDF 与分位数，结果与主流库一致 |
| 提升区间有多大 | `ConfidenceInterval` 给出差值与单组比例的 95% 置信区间 |
| 显著就一定该上线吗 | `SignificanceDecider` 同时看 p 值与实际提升（MDE），避免"统计显著但业务无感" |
| 实验要跑多久 | `SampleSizeCalc` 按 MDE、α、power 估算每组所需样本量 |

## 二、核心架构

```
  ExperimentConfig（α / power / MDE / 指标类型）
        │
        ├──► VariantData（对照组 n,x / 实验组 n,x）或（n,mean,std）
        │            │
        │            ▼
        │   ┌────────────────────────┐
        │   │ ProportionZTest /      │  z/t 统计量 + p 值
        │   │ MeanTTest              │  + 差值 + 相对提升
        │   └───────────┬────────────┘
        │               │
        │   ConfidenceInterval（差值/单组比例）
        │               │
        └──► SignificanceDecider ──► 建议（上线 / 收益不足 / 继续观察）
                    ▲
  SampleSizeCalc（事前规划，MDE -> 每组样本量）
```

关键设计：

- **只用标准库**：`NormalDist().cdf()` 算 p 值、`inv_cdf()` 算临界值与 z_beta，无需 scipy/numpy。
- **合并 vs 非合并标准误**：z 统计量用合并比例估计标准误（检验假设），置信区间用非合并标准误（估计差异），与 statsmodels 常规做法一致。
- **决策双条件**：`p < α` 保证不是随机波动，`相对提升 ≥ MDE` 保证业务价值，两者同时满足才建议上线。
- **退化情形有兜底**：两组全转化/全不转化导致标准误为 0 时，显式返回 z=0/p=1，不会除零崩溃。

## 三、目录结构

```
abtest/
├── src/
│   ├── __init__.py
│   ├── stats.py            # 核心：配置 / 数据 / z检验 / t检验 / 置信区间 / 判定 / 样本量
│   └── cli.py              # 命令行演示入口（demo / mean）
├── tests/
│   ├── test_stats.py       # 28 项单元测试
│   └── make_screenshots.py # 截图生成脚本
├── screenshots/
│   ├── 01-cli-demo.png
│   └── 02-unit-tests.png
└── README.md
```

## 四、运行过程（本人实测，Windows + Python 3.13）

### 环境要求

仅 Python 3.8+（需 `statistics.NormalDist`，3.8 引入），无需 pip 安装任何包。生成截图时才需要 Pillow（可选）。

### 步骤 1：运行转化率实验演示

```bash
cd abtest
python -m src.cli demo
```

实际输出见截图 `screenshots/01-cli-demo.png`：

![CLI 演示](screenshots/01-cli-demo.png)

演示依次验证五件事：

1. **配置实验**：结算页按钮改版，转化率指标，α=0.05，power=0.8，MDE=5%
2. **两组数据**：对照组 1000 人转化 100（10.00%），实验组 1000 人转化 150（15.00%）
3. **z 检验**：z=3.3806，p=0.000723，绝对差 +0.0500，相对提升 +50.00%
4. **置信区间**：差值 95% CI `[+0.0211, +0.0789]`；单组 CI 对照 `[0.0814, 0.1186]`、实验 `[0.1279, 0.1721]`
5. **决策与规划**：`p < α` 且提升超过 MDE → 建议全量上线；事前样本量：MDE 1/2/3 个百分点分别需 14751 / 3841 / 1774 人每组

### 步骤 2：运行单元测试

```bash
python -m unittest discover -s tests -v
```

实际输出见截图 `screenshots/02-unit-tests.png`：

![单元测试](screenshots/02-unit-tests.png)

28 项测试覆盖配置校验、样本数据校验、z 统计量精确值、p 值、差值与提升、相同组退化情形、置信区间对称性与宽度、均值 t 检验、显著性/业务双条件判定（含负向）、样本量单调性与边界，全部通过。

### 步骤 3：均值型实验演示

```bash
python -m src.cli mean
```

实测：对照组均值 120/标准差 30，实验组均值 128/标准差 32，各 200 人 → t=2.5793，p=0.009900，相对提升 +6.67%，95% CI `[+1.921, +14.079]`，结论建议上线；若想检测 5 单位提升，每组约需 566 人。

### 步骤 4：重新生成截图（可选）

```bash
pip install pillow
python tests/make_screenshots.py
```

## 五、在真实实验平台中的位置

本项目只负责「分析」环节，可接入实验平台的数据管道：

```python
from src.stats import ExperimentConfig, VariantData, analyze

cfg = ExperimentConfig(name="首页推荐改版")
result = analyze(
    cfg,
    VariantData(name="control", n=12000, x=1200),
    VariantData(name="treatment", n=11800, x=1300),
)
print(result["result"].as_dict())
print(result["decision"]["verdict"])
```

生产环境还需补上：多重比较校正（同时看多个指标）、CUPED 方差缩减、序贯检验（提前停止）、分组 SRM 校验。

## 六、与商业化 A/B 平台的差距

这是教学向精简实现，刻意省略：精确 t 分布（用正态近似代替）、多重比较校正、CUPED/序贯检验、SRM 健康度检查、指标字典与分层分流、可视化看板。保留的是最核心的统计思想——**假设检验 + 置信区间 + 统计显著性与业务显著性双重判定**。核心代码约 330 行，适合作为理解 A/B 实验统计内核的入口。

## 七、许可

MIT — 可自由使用、修改、商用。

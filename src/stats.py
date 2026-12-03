"""A/B 测试分析引擎核心：实验配置 / 样本数据 / 统计检验 / 置信区间 / 显著性判定 / 样本量估算。

用 Python 标准库的 statistics.NormalDist 实现正态分布的分位数与累积概率，
不依赖 scipy / numpy，也能得到与主流统计库一致的结果（大样本近似）。

包含四类能力：
1. 双比例 z 检验（转化率实验）
2. 两样本 t 检验的正态近似（均值型实验）
3. 置信区间计算（比例 / 差值）
4. 显著性判定与最小可检测效应（MDE）驱动的样本量估算
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import NormalDist
from typing import Any


@dataclass
class ExperimentConfig:
    """实验配置：对照组/实验组名称、指标类型、显著性水平、检验效能、MDE。"""

    name: str
    control_name: str = "对照组"
    treatment_name: str = "实验组"
    metric_type: str = "proportion"       # proportion=转化率, mean=均值
    alpha: float = 0.05
    power: float = 0.80
    mde: float = 0.05                     # 最小可检测的相对提升（如 0.05 = 5%）

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("实验名称不能为空")
        if self.metric_type not in {"proportion", "mean"}:
            raise ValueError(f"未知指标类型: {self.metric_type}")
        if not 0 < self.alpha < 1:
            raise ValueError("alpha 必须在 (0, 1) 区间")
        if not 0 < self.power < 1:
            raise ValueError("power 必须在 (0, 1) 区间")
        if self.mde <= 0:
            raise ValueError("MDE 必须为正数")


@dataclass
class VariantData:
    """单个实验组的样本数据。

    转化率实验用 n + x（转化数）；均值实验用 n + mean + std。
    """

    name: str
    n: int
    x: int | None = None
    mean: float | None = None
    std: float | None = None

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("分组名称不能为空")
        if self.n <= 0:
            raise ValueError("样本量 n 必须为正整数")
        if self.x is not None and not 0 <= self.x <= self.n:
            raise ValueError("转化数 x 必须在 [0, n] 区间")
        if self.std is not None and self.std < 0:
            raise ValueError("标准差不能为负")

    @property
    def conversion_rate(self) -> float:
        """转化率；仅转化率实验有意义。"""
        if self.x is None:
            raise ValueError("该分组没有转化数 x，无法计算转化率")
        return self.x / self.n


@dataclass
class TestResult:
    """统计检验结果：统计量、p 值、绝对差、相对提升、置信区间。"""

    statistic: float
    p_value: float
    diff: float
    rel_lift: float
    ci_low: float
    ci_high: float
    standard_error: float
    method: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "statistic": round(self.statistic, 4),
            "p_value": round(self.p_value, 6),
            "diff": round(self.diff, 6),
            "rel_lift": round(self.rel_lift, 6),
            "ci": [round(self.ci_low, 6), round(self.ci_high, 6)],
            "standard_error": round(self.standard_error, 6),
        }


class ConfidenceInterval:
    """置信区间工具：基于正态分布分位数计算比例或差值的区间。"""

    @staticmethod
    def z_critical(alpha: float) -> float:
        """双侧检验的临界值；alpha=0.05 时约为 1.96。"""
        if not 0 < alpha < 1:
            raise ValueError("alpha 必须在 (0, 1) 区间")
        return NormalDist().inv_cdf(1 - alpha / 2)

    @staticmethod
    def for_proportion(p: float, n: int, alpha: float = 0.05) -> tuple[float, float]:
        """单个比例的 Wald 置信区间。"""
        if n <= 0:
            raise ValueError("样本量必须为正")
        se = math.sqrt(max(p * (1 - p), 0.0) / n)
        z = ConfidenceInterval.z_critical(alpha)
        return p - z * se, p + z * se

    @staticmethod
    def for_difference(diff: float, se: float, alpha: float = 0.05) -> tuple[float, float]:
        """两总体差值的置信区间（实验组 - 对照组）。"""
        if se < 0:
            raise ValueError("标准误不能为负")
        z = ConfidenceInterval.z_critical(alpha)
        return diff - z * se, diff + z * se


class ProportionZTest:
    """两比例 z 检验：用于转化率类指标。

    检验统计量用合并比例（pooled）估计标准误，置信区间用非合并标准误，
    这与 scipy.stats / statsmodels 的常规做法一致。
    """

    @staticmethod
    def run(
        control: VariantData, treatment: VariantData, alpha: float = 0.05
    ) -> TestResult:
        if control.x is None or treatment.x is None:
            raise ValueError("转化率检验要求两组都提供转化数 x")
        n1, n2 = control.n, treatment.n
        p1, p2 = control.conversion_rate, treatment.conversion_rate
        pooled = (control.x + treatment.x) / (n1 + n2)
        se_pooled = math.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n2))
        diff = p2 - p1

        if se_pooled == 0:
            # 退化情形：两组全 0 或全 1，标准差为 0
            z = 0.0 if diff == 0 else math.copysign(float("inf"), diff)
            p_value = 1.0 if diff == 0 else 0.0
        else:
            z = diff / se_pooled
            p_value = 2 * (1 - NormalDist().cdf(abs(z)))

        se_unpooled = math.sqrt(
            p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2
        )
        ci_low, ci_high = ConfidenceInterval.for_difference(diff, se_unpooled, alpha)
        rel_lift = diff / p1 if p1 > 0 else 0.0
        return TestResult(
            statistic=z,
            p_value=p_value,
            diff=diff,
            rel_lift=rel_lift,
            ci_low=ci_low,
            ci_high=ci_high,
            standard_error=se_pooled,
            method="two-proportion z-test",
        )


class MeanTTest:
    """两样本 t 检验（Welch 正态近似）。

    标准库没有 t 分布，这里在大样本（n≥30）下用正态分布近似 t 统计量，
    误差很小，足以支撑 A/B 实验的决策；小样本场景应改用精确 t 分布。
    """

    @staticmethod
    def run(
        control: VariantData, treatment: VariantData, alpha: float = 0.05
    ) -> TestResult:
        if control.mean is None or treatment.mean is None:
            raise ValueError("均值检验要求两组都提供 mean")
        if control.std is None or treatment.std is None:
            raise ValueError("均值检验要求两组都提供 std")
        if control.std == 0 and treatment.std == 0:
            raise ValueError("两组标准差均为 0，无法计算标准误")
        v1 = control.std ** 2 / control.n
        v2 = treatment.std ** 2 / treatment.n
        se = math.sqrt(v1 + v2)
        diff = treatment.mean - control.mean
        t = diff / se
        p_value = 2 * (1 - NormalDist().cdf(abs(t)))
        ci_low, ci_high = ConfidenceInterval.for_difference(diff, se, alpha)
        rel_lift = diff / control.mean if control.mean != 0 else 0.0
        return TestResult(
            statistic=t,
            p_value=p_value,
            diff=diff,
            rel_lift=rel_lift,
            ci_low=ci_low,
            ci_high=ci_high,
            standard_error=se,
            method="welch t-test (normal approximation)",
        )


class SignificanceDecider:
    """显著性判定：统计显著性（p < α）+ 实际提升幅度（相对提升 ≥ MDE）。"""

    def __init__(self, config: ExperimentConfig):
        self.config = config

    def decide(self, result: TestResult) -> dict[str, Any]:
        significant = result.p_value < self.config.alpha
        lift_ok = result.rel_lift >= self.config.mde
        positive = result.diff > 0
        if significant and lift_ok and positive:
            verdict = "显著且达到 MDE：建议全量上线"
        elif significant and positive:
            verdict = "统计显著但提升低于 MDE：不建议上线（收益不足）"
        elif significant and not positive:
            verdict = "显著负向：不要上线，需排查实验逻辑"
        else:
            verdict = "未达统计显著：继续观察或扩大样本量"
        return {
            "significant": significant,
            "practical": lift_ok,
            "positive": positive,
            "alpha": self.config.alpha,
            "mde": self.config.mde,
            "verdict": verdict,
        }


class SampleSizeCalc:
    """样本量估算：给定 MDE、α、power，估算每组所需样本量。"""

    @staticmethod
    def for_proportion(
        p1: float, mde_abs: float, alpha: float = 0.05, power: float = 0.80
    ) -> int:
        """转化率实验每组样本量。mde_abs 为绝对提升（如 0.02 = 2 个百分点）。"""
        if not 0 <= p1 <= 1 or mde_abs <= 0:
            raise ValueError("p1 需在 [0,1]，mde_abs 必须为正")
        p2 = p1 + mde_abs
        if p2 > 1:
            raise ValueError("p1 + mde_abs 不能超过 1")
        z_alpha = ConfidenceInterval.z_critical(alpha)
        z_beta = NormalDist().inv_cdf(power)
        p_bar = (p1 + p2) / 2
        term1 = z_alpha * math.sqrt(2 * p_bar * (1 - p_bar))
        term2 = z_beta * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))
        return math.ceil((term1 + term2) ** 2 / mde_abs ** 2)

    @staticmethod
    def for_mean(
        std: float, mde_abs: float, alpha: float = 0.05, power: float = 0.80
    ) -> int:
        """均值实验每组样本量。std 为总体标准差估计。"""
        if std <= 0 or mde_abs <= 0:
            raise ValueError("std 与 mde_abs 必须为正数")
        z_alpha = ConfidenceInterval.z_critical(alpha)
        z_beta = NormalDist().inv_cdf(power)
        return math.ceil(2 * (z_alpha + z_beta) ** 2 * std ** 2 / mde_abs ** 2)


def analyze(
    config: ExperimentConfig, control: VariantData, treatment: VariantData
) -> dict[str, Any]:
    """一站式分析入口：按指标类型选择检验方法并给出决策建议。"""
    if config.metric_type == "proportion":
        result = ProportionZTest.run(control, treatment, config.alpha)
    else:
        result = MeanTTest.run(control, treatment, config.alpha)
    return {"result": result, "decision": SignificanceDecider(config).decide(result)}

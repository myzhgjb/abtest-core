"""CLI 演示入口：一条命令展示 A/B 测试分析引擎的完整决策链路。

用法：
  python -m src.cli demo    # 转化率实验完整演示
  python -m src.cli mean    # 均值型实验演示
"""

from __future__ import annotations

import sys

from .stats import (
    ConfidenceInterval,
    ExperimentConfig,
    MeanTTest,
    ProportionZTest,
    SampleSizeCalc,
    SignificanceDecider,
    VariantData,
)


def _banner(title: str) -> None:
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


def demo() -> None:
    _banner("A/B 测试分析引擎 — 转化率实验演示")

    # 1) 实验配置
    config = ExperimentConfig(
        name="结算页按钮改版",
        control_name="对照组（旧按钮）",
        treatment_name="实验组（新按钮）",
        metric_type="proportion",
        alpha=0.05,
        power=0.80,
        mde=0.05,
    )
    print("\n[1] 实验配置")
    print(f"  实验名称: {config.name}")
    print(f"  指标类型: {config.metric_type}   显著性水平 α={config.alpha}   检验效能 power={config.power}")
    print(f"  最小可检测相对提升 MDE: {config.mde:.0%}")

    # 2) 输入两组数据
    control = VariantData(name=config.control_name, n=1000, x=100)
    treatment = VariantData(name=config.treatment_name, n=1000, x=150)
    print("\n[2] 两组样本数据")
    print(f"  {control.name:<18} n={control.n:<6} 转化数={control.x:<5} 转化率={control.conversion_rate:.2%}")
    print(f"  {treatment.name:<18} n={treatment.n:<6} 转化数={treatment.x:<5} 转化率={treatment.conversion_rate:.2%}")

    # 3) z 检验 / p 值 / 置信区间
    result = ProportionZTest.run(control, treatment, config.alpha)
    print("\n[3] 两比例 z 检验")
    print(f"  差值（实验组 - 对照组）: {result.diff:+.4f} ({result.diff:+.2%})")
    print(f"  相对提升: {result.rel_lift:+.2%}")
    print(f"  z 统计量: {result.statistic:.4f}")
    print(f"  p 值    : {result.p_value:.6f}")
    print(f"  95% 置信区间: [{result.ci_low:+.4f}, {result.ci_high:+.4f}]")
    print(f"  单组 95% 置信区间（对照/实验）:")
    for v in (control, treatment):
        lo, hi = ConfidenceInterval.for_proportion(v.conversion_rate, v.n, config.alpha)
        print(f"    {v.name:<18} [{lo:.4f}, {hi:.4f}]")

    # 4) 显著性判定与建议
    decision = SignificanceDecider(config).decide(result)
    print("\n[4] 显著性判定与建议")
    print(f"  p < α ({result.p_value:.6f} < {config.alpha}): {decision['significant']}")
    print(f"  相对提升 ≥ MDE ({result.rel_lift:.2%} ≥ {config.mde:.0%}): {decision['practical']}")
    print(f"  结论: {decision['verdict']}")

    # 5) 样本量估算（事前规划）
    print("\n[5] 事前样本量估算（每组所需样本）")
    for mde_abs in (0.01, 0.02, 0.03):
        need = SampleSizeCalc.for_proportion(0.10, mde_abs, config.alpha, config.power)
        print(f"  基线转化率 10%, MDE={mde_abs:.0%} 个百分点 -> 每组约 {need} 人")
    print("\n演示完成：全部统计量由标准库 NormalDist 计算，决策同时考虑显著性与业务提升。")


def mean() -> None:
    _banner("A/B 测试分析引擎 — 均值型实验演示")
    config = ExperimentConfig(
        name="推荐页停留时长实验", metric_type="mean", alpha=0.05, mde=0.03
    )
    control = VariantData(name="对照组", n=200, mean=120.0, std=30.0)
    treatment = VariantData(name="实验组", n=200, mean=128.0, std=32.0)
    result = MeanTTest.run(control, treatment, config.alpha)
    decision = SignificanceDecider(config).decide(result)
    print(f"\n  对照组: 均值={control.mean}, 标准差={control.std}, n={control.n}")
    print(f"  实验组: 均值={treatment.mean}, 标准差={treatment.std}, n={treatment.n}")
    print(f"  t 统计量(正态近似): {result.statistic:.4f}")
    print(f"  p 值: {result.p_value:.6f}")
    print(f"  差值: {result.diff:+.2f}, 相对提升: {result.rel_lift:+.2%}")
    print(f"  95% CI: [{result.ci_low:+.3f}, {result.ci_high:+.3f}]")
    print(f"  结论: {decision['verdict']}")
    need = SampleSizeCalc.for_mean(std=30.0, mde_abs=5.0, alpha=0.05, power=0.80)
    print(f"  若想检测 5 单位提升，每组约需 {need} 人")


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "demo"
    if cmd == "demo":
        demo()
    elif cmd == "mean":
        mean()
    else:
        print(__doc__)


if __name__ == "__main__":
    main()

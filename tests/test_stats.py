"""A/B 测试分析引擎单元测试：覆盖配置、z 检验、p 值、置信区间、
显著性判定、样本量估算与边界情形。

运行：python -m unittest discover -s tests -v
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.stats import (  # noqa: E402
    ConfidenceInterval,
    ExperimentConfig,
    MeanTTest,
    ProportionZTest,
    SampleSizeCalc,
    SignificanceDecider,
    VariantData,
    analyze,
)


class TestExperimentConfig(unittest.TestCase):
    def test_defaults(self):
        cfg = ExperimentConfig(name="exp")
        self.assertEqual(cfg.alpha, 0.05)
        self.assertEqual(cfg.power, 0.80)
        self.assertEqual(cfg.metric_type, "proportion")

    def test_invalid_config(self):
        with self.assertRaises(ValueError):
            ExperimentConfig(name="")
        with self.assertRaises(ValueError):
            ExperimentConfig(name="e", metric_type="unknown")
        with self.assertRaises(ValueError):
            ExperimentConfig(name="e", alpha=1.5)
        with self.assertRaises(ValueError):
            ExperimentConfig(name="e", power=0)
        with self.assertRaises(ValueError):
            ExperimentConfig(name="e", mde=-0.1)


class TestVariantData(unittest.TestCase):
    def test_conversion_rate(self):
        v = VariantData(name="ctrl", n=1000, x=120)
        self.assertAlmostEqual(v.conversion_rate, 0.12)

    def test_invalid_variant(self):
        with self.assertRaises(ValueError):
            VariantData(name="v", n=0, x=0)
        with self.assertRaises(ValueError):
            VariantData(name="v", n=10, x=11)
        with self.assertRaises(ValueError):
            VariantData(name="v", n=10, std=-1)

    def test_rate_without_x(self):
        v = VariantData(name="v", n=10, mean=5, std=1)
        with self.assertRaises(ValueError):
            _ = v.conversion_rate


class TestProportionZTest(unittest.TestCase):
    def setUp(self):
        self.control = VariantData(name="ctrl", n=1000, x=100)
        self.treatment = VariantData(name="trt", n=1000, x=150)

    def test_z_statistic(self):
        r = ProportionZTest.run(self.control, self.treatment)
        self.assertAlmostEqual(r.statistic, 3.3806, places=3)
        self.assertEqual(r.method, "two-proportion z-test")

    def test_p_value(self):
        r = ProportionZTest.run(self.control, self.treatment)
        self.assertLess(r.p_value, 0.05)
        self.assertAlmostEqual(r.p_value, 0.000725, places=5)

    def test_diff_and_lift(self):
        r = ProportionZTest.run(self.control, self.treatment)
        self.assertAlmostEqual(r.diff, 0.05)
        self.assertAlmostEqual(r.rel_lift, 0.5)

    def test_identical_groups(self):
        a = VariantData(name="a", n=500, x=50)
        r = ProportionZTest.run(a, a)
        self.assertAlmostEqual(r.statistic, 0.0)
        self.assertAlmostEqual(r.p_value, 1.0)
        self.assertAlmostEqual(r.diff, 0.0)

    def test_missing_x(self):
        v = VariantData(name="v", n=100, mean=1.0, std=1.0)
        with self.assertRaises(ValueError):
            ProportionZTest.run(v, self.treatment)


class TestConfidenceInterval(unittest.TestCase):
    def test_z_critical(self):
        self.assertAlmostEqual(ConfidenceInterval.z_critical(0.05), 1.959964, places=5)

    def test_proportion_interval(self):
        lo, hi = ConfidenceInterval.for_proportion(0.1, 1000, 0.05)
        self.assertLess(lo, 0.1)
        self.assertGreater(hi, 0.1)
        self.assertAlmostEqual((lo + hi) / 2, 0.1, places=6)

    def test_difference_interval(self):
        lo, hi = ConfidenceInterval.for_difference(0.05, 0.01, 0.05)
        self.assertAlmostEqual((lo + hi) / 2, 0.05)
        self.assertAlmostEqual(hi - lo, 2 * 1.959964 * 0.01, places=4)

    def test_wider_at_lower_alpha(self):
        lo1, hi1 = ConfidenceInterval.for_difference(0.05, 0.01, 0.05)
        lo2, hi2 = ConfidenceInterval.for_difference(0.05, 0.01, 0.01)
        self.assertGreater(hi2 - lo2, hi1 - lo1)

    def test_invalid_alpha(self):
        with self.assertRaises(ValueError):
            ConfidenceInterval.z_critical(0)


class TestMeanTTest(unittest.TestCase):
    def test_mean_result(self):
        a = VariantData(name="a", n=200, mean=120.0, std=30.0)
        b = VariantData(name="b", n=200, mean=128.0, std=32.0)
        r = MeanTTest.run(a, b)
        self.assertAlmostEqual(r.diff, 8.0)
        self.assertAlmostEqual(r.rel_lift, 8 / 120, places=6)
        self.assertLess(r.p_value, 0.05)
        self.assertIn("normal approximation", r.method)

    def test_zero_std_rejected(self):
        a = VariantData(name="a", n=100, mean=1.0, std=0.0)
        b = VariantData(name="b", n=100, mean=2.0, std=0.0)
        with self.assertRaises(ValueError):
            MeanTTest.run(a, b)


class TestSignificanceDecider(unittest.TestCase):
    def test_significant_and_practical(self):
        cfg = ExperimentConfig(name="e", mde=0.05)
        r = ProportionZTest.run(
            VariantData(name="a", n=1000, x=100),
            VariantData(name="b", n=1000, x=150),
        )
        d = SignificanceDecider(cfg).decide(r)
        self.assertTrue(d["significant"])
        self.assertTrue(d["practical"])
        self.assertIn("建议全量上线", d["verdict"])

    def test_below_mde(self):
        cfg = ExperimentConfig(name="e", mde=2.0)  # 要求 200% 提升，不可能达到
        r = ProportionZTest.run(
            VariantData(name="a", n=1000, x=100),
            VariantData(name="b", n=1000, x=150),
        )
        d = SignificanceDecider(cfg).decide(r)
        self.assertTrue(d["significant"])
        self.assertFalse(d["practical"])
        self.assertIn("收益不足", d["verdict"])

    def test_not_significant(self):
        cfg = ExperimentConfig(name="e")
        r = ProportionZTest.run(
            VariantData(name="a", n=100, x=10),
            VariantData(name="b", n=100, x=11),
        )
        d = SignificanceDecider(cfg).decide(r)
        self.assertFalse(d["significant"])
        self.assertIn("未达统计显著", d["verdict"])

    def test_negative_effect(self):
        cfg = ExperimentConfig(name="e", mde=0.01)
        r = ProportionZTest.run(
            VariantData(name="a", n=1000, x=200),
            VariantData(name="b", n=1000, x=100),
        )
        d = SignificanceDecider(cfg).decide(r)
        self.assertFalse(d["positive"])
        self.assertIn("显著负向", d["verdict"])


class TestSampleSizeCalc(unittest.TestCase):
    def test_proportion_size(self):
        n = SampleSizeCalc.for_proportion(0.10, 0.02)
        self.assertGreater(n, 1000)
        self.assertLess(n, 10000)

    def test_larger_mde_smaller_sample(self):
        small = SampleSizeCalc.for_proportion(0.10, 0.01)
        large = SampleSizeCalc.for_proportion(0.10, 0.03)
        self.assertGreater(small, large)

    def test_higher_power_larger_sample(self):
        n80 = SampleSizeCalc.for_proportion(0.10, 0.02, power=0.80)
        n95 = SampleSizeCalc.for_proportion(0.10, 0.02, power=0.95)
        self.assertGreater(n95, n80)

    def test_mean_size(self):
        n = SampleSizeCalc.for_mean(30.0, 5.0)
        self.assertGreater(n, 100)
        with self.assertRaises(ValueError):
            SampleSizeCalc.for_mean(0, 5.0)

    def test_invalid_proportion(self):
        with self.assertRaises(ValueError):
            SampleSizeCalc.for_proportion(0.99, 0.05)


class TestEndToEnd(unittest.TestCase):
    def test_analyze_proportion(self):
        cfg = ExperimentConfig(name="e")
        out = analyze(
            cfg,
            VariantData(name="a", n=1000, x=100),
            VariantData(name="b", n=1000, x=150),
        )
        self.assertEqual(out["result"].method, "two-proportion z-test")
        self.assertTrue(out["decision"]["significant"])

    def test_result_as_dict(self):
        r = ProportionZTest.run(
            VariantData(name="a", n=100, x=10),
            VariantData(name="b", n=100, x=12),
        )
        d = r.as_dict()
        self.assertIn("p_value", d)
        self.assertIsInstance(d["ci"], list)


if __name__ == "__main__":
    unittest.main()

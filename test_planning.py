"""验证数据完整性、时间截点、库存流水和采购约束。"""
import json
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import pandas as pd

from inventory import HORIZON, LEVELS, POLICIES, TRAIN_DAYS, VALID_DAYS, classify, live_plan, order_qty, priority
from planning import load_inputs, make_features, summarize
import workflow


class PlanningTests(TestCase):
    @classmethod
    def setUpClass(cls):
        out = Path(__file__).parent / "outputs"
        cls.bundle = json.loads((out / "plan_data.json").read_text())
        cls.csv_default = pd.read_csv(out / "replenishment_plan.csv").set_index("sku")
        cls.csv_limited = pd.read_csv(out / "budget_example.csv").set_index("sku")

    def test_complete_inputs(self):
        history, promo, product, orders = load_inputs()
        self.assertEqual((history.shape[0], promo.shape[0], product.shape[0], orders.shape[0]), (69888, 2016, 96, 82))
        self.assertEqual(product.supplier.nunique(), 12)
        self.assertEqual(product.category.nunique(), 6)

    def test_future_demand_cannot_change_features_or_test_tiers(self):
        origin = TRAIN_DAYS + VALID_DAYS
        dates = pd.date_range("2024-04-22", periods=origin + HORIZON)
        demand = np.arange(len(dates))
        promo = np.zeros(len(dates))
        before = make_features(demand, promo, dates, origin)
        config = {"unit_cost": 10}
        tiers = classify([("TE01", config, demand)], origin)
        demand[origin:] = 10000
        self.assertEqual(before, make_features(demand, promo, dates, origin))
        self.assertEqual(tiers, classify([("TE01", config, demand)], origin))

    def test_abc_xyz_thresholds(self):
        stable = np.ones(91, dtype=int)
        volatile = np.tile([0, 0, 1, 9, 0, 1, 0], 13)
        volatile[:70] = 0
        groups = classify([("A", {"unit_cost": 500}, stable), ("B", {"unit_cost": 1}, volatile)], 91)
        self.assertEqual((groups["A"]["abc"], groups["A"]["xyz"], groups["A"]["level"]), ("A", "X", 98))
        self.assertEqual((groups["B"]["abc"], groups["B"]["xyz"], groups["B"]["level"]), ("C", "Z", 95))

    def test_order_rounding(self):
        self.assertEqual(order_qty(100, 110, 18, 12), 0)
        self.assertEqual(order_qty(100, 96, 18, 12), 24)
        self.assertEqual(order_qty(100, 60, 18, 12), 48)

    def test_default_and_budget_csv(self):
        for budget, expected in ((None, self.csv_default), (self.bundle["demo_budget"], self.csv_limited)):
            for row in live_plan(self.bundle, budget=budget):
                r = expected.loc[row["sku"]]
                self.assertEqual((r["approved"], r["spend"], r["risk"]), (row["approved"], row["spend"], row["risk"]))

    def test_budget_allocation_respects_priority_and_constraints(self):
        for budget in (0, 2000, self.bundle["demo_budget"], 25000000, None):
            rows = live_plan(self.bundle, budget=budget)
            self.assertEqual(rows, sorted(rows, key=priority))
            left = budget
            for r in rows:
                unit, pack, approved = r["unit_cost"], r["pack"], r["approved"]
                expected = r["order"] if left is None else min(r["order"], left // (unit*pack)*pack)
                self.assertEqual(approved, expected if expected >= r["moq"] else 0)
                self.assertEqual(r["deferred"], r["order"]-approved)
                self.assertEqual(r["spend"], approved*unit)
                if left is not None:
                    left -= r["spend"]
                    self.assertGreaterEqual(left, 0)
            self.assertEqual(sum(r["approved"]+r["deferred"] for r in rows), sum(r["order"] for r in rows))

    def test_supplier_delay_is_isolated_and_horizon_is_safe(self):
        base = {r["sku"]: r for r in live_plan(self.bundle)}
        for level in (None, *LEVELS):
            for delay in range(4):
                for r in live_plan(self.bundle, level, delay, delay_supplier="S01"):
                    initial = base[r["sku"]]
                    self.assertEqual(r["lead"], initial["lead"]+delay if r["supplier"]=="S01" else initial["lead"])
                    self.assertGreaterEqual(r["gap"]+1e-6, initial["gap"])
                    self.assertLessEqual(r["protection"], HORIZON)
                    if level is not None:
                        self.assertEqual(r["level"], level)

    def test_backtest_flows_and_no_negative_inventory(self):
        for item in self.bundle["items"]:
            lead = item["config"]["lead"]
            for policy in POLICIES:
                run = item["backtest"][policy]
                self.assertEqual(run["level"], item["test_segment"]["level"] if policy=="tiered" else 95)
                daily = run["daily"]
                balance = item["initial_backtest_stock"]
                for t, row in enumerate(daily):
                    received = daily[t-lead]["ordered"] if t >= lead else 0
                    self.assertEqual(row["received"], received)
                    self.assertEqual(row["closing"], balance+received-(row["demand"]-row["lost"]))
                    self.assertGreaterEqual(row["closing"], 0)
                    self.assertTrue(0 <= row["lost"] <= row["demand"])
                    self.assertTrue(not row["ordered"] or t % 7 == 0)
                    balance = row["closing"]

    def test_metrics_replay(self):
        metrics, curve = summarize(self.bundle)
        self.assertEqual((metrics, curve), (self.bundle["metrics"], self.bundle["inventory"]))
        self.assertEqual(metrics["forest"]["forecast_rows"], 112*96)
        self.assertEqual(metrics["forest"]["wape"], metrics["tiered"]["wape"])

    def test_invalid_plan_controls(self):
        with self.assertRaises(ValueError):
            live_plan(self.bundle, budget=-1)
        with self.assertRaises(ValueError):
            live_plan(self.bundle, delay=4)
        with self.assertRaises(ValueError):
            live_plan(self.bundle, delay_supplier="S99")
        with self.assertRaises(ValueError):
            classify([("TE01", {"unit_cost": 10}, np.ones(60, dtype=int))], 60)

    def test_deepseek_payload_and_fallback_behavior(self):
        captured = {}

        class FakeResponse:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return json.dumps({"choices": [{"message": {"content": "复核动作测试"}}]}).encode()

        def fake_urlopen(request, timeout=30):
            captured["body"] = json.loads(request.data.decode())
            return FakeResponse()

        sample_plan = live_plan(self.bundle)
        with patch.dict("os.environ", {"DEEPSEEK_API_KEY": "test-key"}, clear=False), \
                patch.object(workflow, "urlopen", side_effect=fake_urlopen):
            text = workflow.call_deepseek(sample_plan)
        self.assertEqual(text, "复核动作测试")
        self.assertEqual(captured["body"]["model"], "deepseek-chat")
        self.assertNotIn("thinking", captured["body"])

        with patch.dict("os.environ", {}, clear=True):
            result = workflow.write_note({"plan": sample_plan, "enable_deepseek": True})
        self.assertEqual(result["note_source"], "本地规则说明")
        self.assertIn("DEEPSEEK_API_KEY", result["note"])

    def test_dashboard_exports_are_synced(self):
        root = Path(__file__).parent
        index_html = (root / "index.html").read_text(encoding="utf-8")
        cn_html = (root / "打开看板.html").read_text(encoding="utf-8")
        out_html = (root / "outputs" / "open_dashboard.html").read_text(encoding="utf-8")
        self.assertEqual(index_html, cn_html)
        self.assertEqual(index_html, out_html)
        self.assertIn("Number.isFinite(parsedBudget)", index_html)

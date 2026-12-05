"""训练并导出看板、分类清单、补货建议和策略指标。"""
import argparse
from html import escape
import json
from pathlib import Path
import re
from statistics import NormalDist

import pandas as pd

from inventory import LEVELS, POLICIES, live_plan
from planning import FORECASTS, forecast_metrics
from workflow import run_workflow

ROOT = Path(__file__).parent
OUTPUTS = ROOT / "outputs"


def dashboard_preview(plan):
    high = [r for r in plan if r["risk"] == "高"]
    cards = [
        ("计划范围", f"{len(plan)} SKU", f"{len({r['category'] for r in plan})} 个品类"),
        ("到货前高风险", f"{len(high)} SKU", f"预计缺口 {sum(r['gap'] for r in high):,.1f} 箱"),
        ("建议补货", f"{sum(r['order'] for r in plan):,} 箱", "默认分层，无新单延迟"),
        ("拟采购额", f"¥{sum(r['spend'] for r in plan):,}", "当前预算不限"),
    ]
    card_html = "".join(f'<div class="stat"><span>{label}</span><strong>{value}</strong>'
                        f'<small>{description}</small></div>' for label, value, description in cards)
    rows = []
    for row in plan:
        cells = [f"{row['sku']}　{row['name']}", row["abc"] + row["xyz"], row["supplier"], f"{row['lead']} 天",
                 f"{row['stock']:,}", f"{row['incoming']:,}", f"{row['buffer']:,}", row["risk"],
                 row["first_date"] or "—", f"{row['gap']:,.1f}", f"{row['order']:,}",
                 f"{row['approved']:,}", f"{row['deferred']:,}"]
        rows.append("<tr>" + "".join(f"<td>{escape(value)}</td>" for value in cells) + "</tr>")
    return card_html, "\n".join(rows)


def render_dashboard(bundle, plan):
    dashboard = {k: v for k, v in bundle.items() if k != "items"}
    dashboard["items"] = [
        {**{k: v for k, v in item.items() if k not in ("backtest", "forecast_test", "test_segment", "initial_backtest_stock")},
         "forecast_metrics": {m: forecast_metrics(item["forecast_test"], m) for m in FORECASTS}}
        for item in bundle["items"]
    ]
    template = (ROOT / "templates" / "dashboard.html.template").read_text(encoding="utf-8")
    payload = json.dumps(dashboard, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    cards, rows = dashboard_preview(plan)
    content = {
        "__DATA_PAYLOAD__": payload, "__PLAN_DATE__": escape(bundle["plan_date"]),
        "__PLAN_CARDS__": cards, "__PLAN_ROWS__": rows, "__SKU_COUNT__": str(len(plan)),
        "__NOTE_SOURCE__": escape(bundle["note"]["source"]), "__NOTE_TEXT__": escape(bundle["note"]["text"]),
    }
    page = re.sub(r"__[A-Z_]+__", lambda marker: content[marker.group()], template)
    for path in (ROOT / "index.html", ROOT / "打开看板.html", OUTPUTS / "open_dashboard.html"):
        path.write_text(page, encoding="utf-8")


def write_outputs(state):
    bundle = state["bundle"]
    unconstrained = sum(r["spend"] for r in state["plan"])
    demo_budget = unconstrained * 7 // 10000 * 1000
    bundle.update({"metrics": state["metrics"], "inventory": state["inventory"], "policy_labels": POLICIES,
                   "levels": {str(n): NormalDist().inv_cdf(n/100) for n in LEVELS},
                   "demo_budget": demo_budget,
                   "note": {"text": state["note"], "source": state["note_source"]}})
    OUTPUTS.mkdir(exist_ok=True)
    (OUTPUTS / "metrics.json").write_text(json.dumps(state["metrics"], ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    (OUTPUTS / "plan_data.json").write_text(json.dumps(bundle, ensure_ascii=False, allow_nan=False, separators=(",", ":")), encoding="utf-8")
    for filename, rows in (("replenishment_plan.csv", state["plan"]),
                           ("budget_example.csv", live_plan(bundle, budget=demo_budget))):
        pd.DataFrame(rows).to_csv(OUTPUTS / filename, index=False, encoding="utf-8-sig", float_format="%.4f")
    pd.DataFrame([{"sku": item["sku"], "name": item["config"]["name"], "category": item["config"]["category"],
                   "supplier": item["config"]["supplier"], **item["segment"]} for item in bundle["items"]]).to_csv(
        OUTPUTS / "sku_segments.csv", index=False, encoding="utf-8-sig", float_format="%.4f")
    render_dashboard(bundle, state["plan"])


def display(state):
    metrics = state["metrics"]
    print(f"茶饮区域仓供应链计划 · {state['bundle']['plan_date']} · {len(state['plan'])} SKU · 模拟数据")
    for k, m in metrics.items():
        wape = f"{m['wape']:.2%}" if m['wape'] is not None else "—"
        fill = f"{m['fill']:.2%}" if m['fill'] is not None else "—"
        print(f"{POLICIES[k]} | WAPE {wape} | 满足率 {fill} | 平均库存 {m['avg_stock']:,.0f} 箱 | 成本 ¥{m['cost']:,.2f}")
    print(f"计划高风险 {sum(r['risk'] == '高' for r in state['plan'])} SKU · "
          f"默认申请 {sum(r['order'] for r in state['plan']):,} 箱 · "
          f"采购货值 ¥{sum(r['spend'] for r in state['plan']):,}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--langgraph", action="store_true", help="通过 LangGraph 编排共享节点")
    parser.add_argument("--deepseek", action="store_true", help="向 DeepSeek 发送排在前列的计划摘要")
    args = parser.parse_args()
    state = run_workflow(args.langgraph, args.deepseek)
    write_outputs(state)
    display(state)


if __name__ == "__main__":
    main()

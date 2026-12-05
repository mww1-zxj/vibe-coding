# 连锁茶饮区域仓供应链计划（Vibe Coding 作品）

> **在线交互看板**：[打开茶饮区域仓供应链计划台](https://mww1-zxj.github.io/vibe-coding/) ｜ **网页版项目报告**：[project_report.html](https://mww1-zxj.github.io/vibe-coding/project_report.html) ｜ **PDF 报告**：[tea_supply_planning_report.pdf](tea_supply_planning_report.pdf)

本项目覆盖一个连锁茶饮区域仓的 **96 个常温原料、外带包材和门店耗材**（6 大品类、12 家供应商、728 天模拟日需求 + 21 天促销排期 + 82 笔在途订单）。完整实现**多输出随机森林需求预测、ABC/XYZ 物料分层、逐日缺货预警、按供应商的新单延迟模拟、预算约束下的采购分配与 112 天留出库存策略回测**，并提供零外部依赖的单文件交互看板与 10 页项目报告。

## 核心回测结果（112 天留出测试期，96 SKU）

| 补货策略 | 7 日预测 WAPE | 整体满足率 | A 类满足率 | 累计失销（箱） | 日均库存（箱） | 综合库存成本 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 上周同期 · 统一 95% | 34.04% | 99.78% | 99.76% | 1,114 | 38,492 | ¥809,477.60 |
| 随机森林 · 统一 95% | **21.58%** | 99.78% | 99.74% | 1,093 | **28,152** | **¥604,695.85** |
| 随机森林 · 分层分位（ABC/XYZ） | **21.58%** | **99.88%** | **99.89%** | **585** | 29,963 | ¥638,701.22 |

- **计划日实况（2026-04-20）**：识别到货前高风险 **14 个 SKU**；无预算上限时默认建议补货 **26,560 箱**（货值 ¥5,816,182）；载入约 70% 预算（¥4,071,000）示例后，按风险优先级自动分配可下单 **15,970 箱**、暂缓 **10,590 箱**。

## 看板预览

| 补货工作台（缺货预警与采购清单） | 策略回测（三套策略库存与成本对比） |
| --- | --- |
| [![补货工作台](evidence/01_replenishment.png)](evidence/01_replenishment.png) | [![策略回测](evidence/04_policy_backtest.png)](evidence/04_policy_backtest.png) |

| ABC/XYZ 物料分层矩阵 | 预算约束情景模拟（约 70% 预算） |
| --- | --- |
| [![物料分层](evidence/03_sku_segmentation.png)](evidence/03_sku_segmentation.png) | [![预算情景](evidence/05_budget_scenario.png)](evidence/05_budget_scenario.png) |

## 打开看板

1. **在线免下载体验**：直接访问 GitHub Pages 链接 [https://mww1-zxj.github.io/vibe-coding/](https://mww1-zxj.github.io/vibe-coding/)，或在本地双击项目根目录的 `打开看板.html`（或 `index.html`），即可在 Chrome、Safari 或 Edge 中离线使用。若附件预览仅显示默认清单，下载后再用浏览器打开，即可使用筛选、图表和导出。
2. 在「补货工作台」查看高风险物料。支持编码、名称、品类、风险和 ABC 筛选，清单可分页或整批导出。点击物料编码打开预测。
3. 在「延迟范围」选 S09，使该供应商拟下的新单延迟 2 天。比较首个缺货日、到货前缺口及建议量。已有在途仍用原预计日期。
4. 清除延迟后点击「载入约 70% 预算」。查看建议量、可下单量、暂缓量和预算余量。支持直接录入整数元预算，也可清除预算。
5. 「物料分层」展示 ABC/XYZ 矩阵；「策略回测」比较基线、随机森林统一分位、随机森林分层分位三种策略。回测与计划日预算分配是两个独立口径。导出清单供人工确认。

## 复现

Python 3.11–3.13 均可安装所列依赖，本次验证使用 Python 3.13.9。在项目根目录：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py
python -m unittest -v test_planning
```

Windows PowerShell 可用 `.venv\Scripts\Activate.ps1` 激活虚拟环境。已附上输入与实跑结果。需要重建模拟输入时执行 `python generate_data.py`，命令会覆盖 `data/` 的演示 CSV。替换为业务数据时先导入完整日历、需求和采购台账，核对单位、采购价、在途日期和起订规则。在导出计划中，采购预算使用整数元，代码要求箱采购价为正整数元；真实数据如含小数单价，应统一改用分并同步调整所有金额输入与展示。

可选步骤：安装 `requirements-optional.txt` 后运行 `python run.py --langgraph`，即可用图工作流串联同一组节点。若已配置有效的环境变量 `DEEPSEEK_API_KEY`，运行 `python run.py --deepseek` 可联网生成简短的计划复核说明。它仅发送排序靠前的 12 条建议摘要，建议量、缺口和预算继续由本地程序计算。无凭据或请求失败时给出本地规则说明。可选图编排和联网生成未进行本次实跑验收。

## 代码和数据

| 文件 | 用途 |
| --- | --- |
| `generate_data.py` | 生成固定随机种子的区域仓样例 |
| `planning.py` | 输入校验、特征构建、模型训练、策略评估 |
| `inventory.py` | 物料分层、采购量、到货前风险、预算顺序和库存流水仿真 |
| `workflow.py` | 串联共享状态节点，可选文本说明 |
| `run.py` | 重新训练并导出交付数据 |
| `templates/dashboard.html.template` | 看板源码模板，由运行脚本填入实跑结果 |
| `test_planning.py` | 12 项自动检查（数据完整性、防未来泄露、分层边界、约束补货、回测守恒与接口降级） |
| `data/history.csv` | 96 × 728 日，3 列索引/特征和需求量，共 69,888 条 |
| `data/promo_calendar.csv` | 计划日后的 21 天排期，共 2,016 条 |
| `data/products.csv` | 96 个 SKU 的采购价、提前期、现货、MOQ、包装倍数和成本参数 |
| `data/open_orders.csv` | 计划日未收货的 82 笔采购订单 |
| `outputs/metrics.json` | 3 种策略的 WAPE、满足率、平均库存、失销及成本 |
| `outputs/plan_data.json` | 预测与回测全量明细，可用于复核和重画看板 |
| `outputs/replenishment_plan.csv` | 默认分层、不限预算、无延迟的采购计划 |
| `outputs/budget_example.csv` | 预算为 4,071,000 元时逐行分配的采购计划 |
| `outputs/sku_segments.csv` | 计划日 SKU 分层、年化消耗金额和周需求变异系数 |
| `index.html` / `打开看板.html` | 交互看板入口（支持 GitHub Pages 在线打开及本地双击离线使用），已内嵌实跑结果，兼容静态预览 |
| `outputs/open_dashboard.html` | 重新训练时同步生成的相同看板 |
| `project_report.html` / `tea_supply_planning_report.pdf` | 10 页完整项目报告（网页版与 PDF 版） |
| `evidence/` | 6 张实际运行截图和验收记录（`verification.txt`） |

## 评价口径

训练 504 天，校准 112 天，测试 112 天。随机森林用过去的需求、日历和已知促销信息，按 SKU 预测 21 天。MAE 和 WAPE 按测试期每周发出的 7 日预测合计 10,752 条 SKU-日。回测按相同需求、相同初始库存、零在途和每周复核规则运行，成本仅计持有、失销与下单。采购货值单独用于计划日预算。满足率按箱数用 `1 - 失销 / 需求` 统计。目标分位用于估安全量。预算按业务优先级逐行分配，支持整包的部分下单，保留尚待审批的余量。

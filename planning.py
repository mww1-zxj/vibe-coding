"""训练、评估、库存仿真和补货建议。输入使用仓库需求，不使用实际出库量。"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

DATA = Path(__file__).parent / "data"
from inventory import (HORIZON, POLICIES, REVIEW, TRAIN_DAYS, VALID_DAYS, calibration_by_horizon,
                       classify, safety_stock, simulate)

FORECASTS = ("seasonal", "forest")


def load_inputs(directory=DATA):
    history = pd.read_csv(directory / "history.csv", parse_dates=["date"])
    calendar = pd.read_csv(directory / "promo_calendar.csv", parse_dates=["date"])
    products = pd.read_csv(directory / "products.csv").set_index("sku", verify_integrity=True)
    orders = pd.read_csv(directory / "open_orders.csv", parse_dates=["eta"])
    if products.empty or history.empty or products.isna().any().any() or orders.isna().any().any():
        raise ValueError("SKU 主数据与在途订单必须完整。")
    for frame in (history, calendar):
        if frame.isna().any().any() or set(frame.sku) != set(products.index) or frame.duplicated(["sku", "date"]).any():
            raise ValueError("需求或促销记录必须覆盖全部 SKU，且 SKU 与日期组合唯一。")
        if not frame.promo.isin([0, 1]).all():
            raise ValueError("promo 只接受 0 或 1。")
    dates = pd.DatetimeIndex(sorted(history.date.unique()))
    future = pd.date_range(dates[-1] + pd.Timedelta(days=1), periods=HORIZON)
    for frame, expected in ((history, pd.date_range(dates[0], dates[-1])), (calendar, future)):
        if any(not g.date.sort_values().reset_index(drop=True).equals(pd.Series(expected))
               for _, g in frame.groupby("sku")):
            raise ValueError("每个 SKU 必须具有连续、完整且对齐的日数据。")
    if len(dates) < TRAIN_DAYS + VALID_DAYS + HORIZON:
        raise ValueError("历史天数不足以划分训练、校准和测试集。")
    if not (history.demand.ge(0) & np.isfinite(history.demand) & history.demand.mod(1).eq(0)).all():
        raise ValueError("需求必须是有限的非负整数箱数。")
    integer_data = products[["lead", "moq", "pack", "stock", "unit_cost"]]
    costs = products[["holding_cost", "short_cost", "order_cost"]]
    if (not np.isfinite(integer_data.to_numpy()).all()
            or not integer_data.mod(1).eq(0).all().all()
            or not products.lead.between(1, HORIZON - REVIEW - 3).all()
            or (products[["pack", "moq", "unit_cost"]] < 1).any().any() or (products.stock < 0).any()
            or not np.isfinite(costs.to_numpy()).all() or (costs < 0).any().any()):
        raise ValueError("请检查提前期、起订量、包装倍数、库存和成本设置。")
    if (orders.po.duplicated().any() or not set(orders.sku).issubset(products.index)
            or not (orders.qty.gt(0) & np.isfinite(orders.qty) & orders.qty.mod(1).eq(0)).all()
            or orders.eta.lt(future[0]).any()):
        raise ValueError("在途订单的 SKU、到货日期、订单号或数量无效。")
    return history, calendar, products, orders


def make_features(demand, promo, dates, origin):
    """origin 是所预测的第一天，需求特征严格截止前一天。"""
    past_7 = demand[origin - 7:origin]
    weekday = dates[origin].weekday()
    day_of_year = dates[origin].dayofyear
    angle = 2 * np.pi * day_of_year / 365.25
    return [*past_7, demand[origin - 14], demand[origin - 28], past_7.mean(),
            demand[origin - 28:origin].mean(), demand[origin - 28:origin].std(),
            weekday, np.sin(angle), np.cos(angle), *promo[origin:origin + HORIZON]]


def train_sku(demand, promo, dates):
    """每个 SKU 训练一个多输出随机森林，一次预测未来 21 天。"""
    origins = range(28, TRAIN_DAYS - HORIZON + 1)
    x_train = [make_features(demand, promo, dates, t) for t in origins]
    y_train = [demand[t:t + HORIZON] for t in origins]
    model = RandomForestRegressor(n_estimators=100, max_depth=12, min_samples_leaf=2,
                                  random_state=2026, n_jobs=1)
    return model.fit(x_train, y_train)


def analyze(inputs):
    history, calendar, products, orders = inputs
    prepared = []
    for sku, config in products.iterrows():
        past = history[history.sku == sku].sort_values("date")
        future = calendar[calendar.sku == sku].sort_values("date")
        dates = pd.DatetimeIndex(pd.concat([past.date, future.date], ignore_index=True))
        promo = np.r_[past.promo.to_numpy(), future.promo.to_numpy()]
        prepared.append((sku, config.to_dict(), past.demand.to_numpy(), promo, dates))
    length = len(prepared[0][2])
    tier_inputs = [(sku, config, demand) for sku, config, demand, _, _ in prepared]
    planning_tiers = classify(tier_inputs, length)
    backtest_tiers = classify(tier_inputs, TRAIN_DAYS + VALID_DAYS)
    items = []
    for sku, config, demand, promo, dates in prepared:
        model = train_sku(demand, promo, dates)
        starts = np.arange(TRAIN_DAYS, length + 1)
        forest = model.predict([make_features(demand, promo, dates, t) for t in starts])
        forecasts = {"forest": dict(zip(starts, forest)),
                     "seasonal": {t: np.tile(demand[t-REVIEW:t], HORIZON//REVIEW) for t in starts}}
        calibrations = {m: calibration_by_horizon(demand, forecasts[m]) for m in FORECASTS}
        protection = config["lead"] + REVIEW
        initial = int(np.ceil(demand[TRAIN_DAYS+VALID_DAYS-28:TRAIN_DAYS+VALID_DAYS].mean() * protection))
        sku_orders = orders[orders.sku == sku]
        test = []
        for t in range(TRAIN_DAYS + VALID_DAYS, length - REVIEW + 1, REVIEW):
            for h in range(REVIEW):
                test.append({"date": dates[t+h].date().isoformat(), "actual": int(demand[t+h]),
                             **{m: float(forecasts[m][t][h]) for m in FORECASTS}})
        backtests = {}
        for policy in POLICIES:
            forecast_mode = "seasonal" if policy == "seasonal" else "forest"
            level = backtest_tiers[sku]["level"] if policy == "tiered" else 95
            buffer = safety_stock(calibrations[forecast_mode][protection-1], level)
            backtests[policy] = {"buffer": buffer, "level": level, "daily": simulate(
                demand, forecasts[forecast_mode], config, buffer, initial, dates)}
        items.append({
            "sku": sku, "config": config, "calibration": calibrations["forest"],
            "segment": planning_tiers[sku], "test_segment": backtest_tiers[sku],
            "orders": [{"day": (o.eta-dates[length]).days, "qty": int(o.qty),
                        "eta": o.eta.date().isoformat(), "po": o.po} for o in sku_orders.itertuples()],
            "history": demand[-35:].tolist(), "future": {m: forecasts[m][length].tolist() for m in FORECASTS},
            "forecast_test": test, "backtest": backtests, "initial_backtest_stock": initial,
        })
    return {"plan_date": dates[length].date().isoformat(),
            "future_dates": [dt.date().isoformat() for dt in dates[-HORIZON:]],
            "history_dates": [dt.date().isoformat() for dt in dates[length-35:length]],
            "periods": {k: [dates[a].date().isoformat(), dates[b].date().isoformat()]
                        for k, a, b in [("train", 0, TRAIN_DAYS-1),
                                        ("calibration", TRAIN_DAYS, TRAIN_DAYS+VALID_DAYS-1),
                                        ("test", TRAIN_DAYS+VALID_DAYS, length-1)]},
            "items": items}


def forecast_metrics(rows, method):
    absolute_error = sum(abs(r[method] - r["actual"]) for r in rows)
    volume = sum(r["actual"] for r in rows)
    return {"mae": absolute_error / len(rows), "wape": absolute_error / volume if volume else None}


def summarize(bundle):
    items = bundle["items"]
    test_days = len(items[0]["backtest"]["forest"]["daily"])
    forecast_rows = [r for item in items for r in item["forecast_test"]]
    metrics, inventory = {}, {}
    for policy in POLICIES:
        method = "seasonal" if policy == "seasonal" else "forest"
        demand, lost, closing, count = 0, 0, 0, 0
        cost = {"holding": 0.0, "lost": 0.0, "orders": 0.0}
        abc = {tier: {"demand": 0, "lost": 0} for tier in "ABC"}
        stock_curve = [0] * test_days
        for item in items:
            config = item["config"]
            day_rows = item["backtest"][policy]["daily"]
            abc_values = abc[item["test_segment"]["abc"]]
            for index, r in enumerate(day_rows):
                demand += r["demand"]
                lost += r["lost"]
                closing += r["closing"]
                count += bool(r["ordered"])
                cost["holding"] += config["holding_cost"] * r["closing"]
                cost["lost"] += config["short_cost"] * r["lost"]
                cost["orders"] += config["order_cost"] if r["ordered"] else 0
                abc_values["demand"] += r["demand"]
                abc_values["lost"] += r["lost"]
                stock_curve[index] += r["closing"]
        metrics[policy] = {**forecast_metrics(forecast_rows, method), "lost": lost,
                           "fill": 1-lost/demand if demand else None, "avg_stock": closing/test_days,
                           "cost": round(sum(cost.values()), 2),
                           "cost_detail": {k: round(v, 2) for k, v in cost.items()}, "orders": count,
                           "demand": demand, "forecast_rows": len(forecast_rows),
                           "abc_fill": {k: 1-v["lost"]/v["demand"] if v["demand"] else None for k, v in abc.items()}}
        inventory[policy] = stock_curve
    dates = [row["date"] for row in items[0]["backtest"]["forest"]["daily"]]
    return metrics, {"dates": dates, "series": inventory}

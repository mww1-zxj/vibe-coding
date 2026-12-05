"""物料分层、库存仿真与采购计划，箱数为统一计量单位。"""
from math import ceil
from statistics import NormalDist

import numpy as np

REVIEW, HORIZON = 7, 21
TRAIN_DAYS, VALID_DAYS = 504, 112
SERVICE = 0.95
LEVELS = (90, 95, 98, 99)
POLICIES = {"seasonal": "上周同期 · 统一95%", "forest": "随机森林 · 统一95%",
            "tiered": "随机森林 · 分层分位"}


def classify(items, end):
    """按计划截点前 13 周的消耗金额和周需求变异系数分层。"""
    if end < 91:
        raise ValueError("分层计算至少需要 91 天（13 周）历史需求。")
    ranking = []
    for sku, config, demand in items:
        weekly = demand[end-91:end].reshape(13, 7).sum(axis=1)
        annual_value = int(weekly.sum()) * 4 * int(config["unit_cost"])
        cv = float(weekly.std(ddof=0) / weekly.mean()) if weekly.mean() else None
        ranking.append((sku, annual_value, cv))
    total_value = sum(value for _, value, _ in ranking)
    classes, accumulated = {}, 0
    for sku, value, cv in sorted(ranking, key=lambda r: (-r[1], r[0])):
        share = accumulated / total_value if total_value and value else 1
        abc = "A" if share < 0.80 else "B" if share < 0.95 else "C"
        xyz = "X" if cv is not None and cv <= 0.18 else "Y" if cv is not None and cv <= 0.32 else "Z"
        index = {"A": 2, "B": 1, "C": 0}[abc] + int(xyz == "Z")
        classes[sku] = {"abc": abc, "xyz": xyz, "value": value, "cv": cv, "level": LEVELS[index]}
        accumulated += value
    return classes


def calibration_by_horizon(demand, forecasts):
    mean_and_std = []
    for protection in range(1, HORIZON + 1):
        origins = range(TRAIN_DAYS, TRAIN_DAYS + VALID_DAYS - protection + 1, REVIEW)
        errors = [demand[t:t+protection].sum() - forecasts[t][:protection].sum() for t in origins]
        std = float(np.std(errors, ddof=1)) if len(errors) > 1 else 0.0
        mean_and_std.append({"mean": float(np.mean(errors)), "std": std})
    return mean_and_std


def safety_stock(error, level):
    return max(0, ceil(error["mean"] + NormalDist().inv_cdf(level / 100) * error["std"]))


def order_qty(target, inventory_position, moq, pack):
    gap = target - inventory_position
    if gap <= 0:
        return 0
    return ((max(gap, moq) + pack - 1) // pack) * pack


def simulate(demand, forecasts, config, buffer, initial_stock, dates):
    """每周复核。每天先到货、再决定下单、最后扣门店需求。"""
    lead = config["lead"]
    stock = initial_stock
    arrivals, records = {}, []
    start = TRAIN_DAYS + VALID_DAYS
    for t in range(start, len(demand)):
        received = arrivals.pop(t, 0)
        stock += received
        ordered = 0
        if (t - start) % REVIEW == 0:
            target = ceil(forecasts[t][:lead + REVIEW].sum()) + buffer
            ordered = order_qty(target, stock + sum(arrivals.values()), config["moq"], config["pack"])
            if ordered:
                arrivals[t + lead] = arrivals.get(t + lead, 0) + ordered
        units = int(demand[t])
        served = min(stock, units)
        stock -= served
        lost = units - served
        cost = stock * config["holding_cost"] + lost * config["short_cost"] + (config["order_cost"] if ordered else 0)
        records.append({"date": dates[t].date().isoformat(), "demand": units, "lost": lost,
                        "closing": stock, "ordered": ordered, "received": received, "cost": round(cost, 2)})
    return records


def priority(row):
    """高风险优先，预计断供日、分层与缺口价值决定后续顺序。"""
    return ("高中低".index(row["risk"]), row["first_day"] if row["first_day"] is not None else HORIZON+1,
            row["abc"], "ZYX".index(row["xyz"]), -round(row["gap"] * row["unit_cost"], 6), row["sku"])


def live_plan(bundle, uniform_level=None, delay=0, budget=None, delay_supplier=None):
    if (uniform_level not in (None, *LEVELS) or delay not in range(4) or
            (budget is not None and (type(budget) is not int or budget < 0))):
        raise ValueError("分位、延迟或采购预算参数无效。")
    suppliers = {item["config"]["supplier"] for item in bundle["items"]}
    if delay_supplier is not None and delay_supplier not in suppliers:
        raise ValueError("延迟情景的供应商不存在。")
    rows = []
    dates = bundle["future_dates"]
    for entry in bundle["items"]:
        config, preds, group = entry["config"], entry["future"]["forest"], entry["segment"]
        lead = config["lead"] + (delay if delay_supplier in (None, config["supplier"]) else 0)
        protection = lead + REVIEW
        level = uniform_level if uniform_level is not None else group["level"]
        buffer = safety_stock(entry["calibration"][protection - 1], level)
        expected = sum(preds[:protection])
        eligible = sum(o["qty"] for o in entry["orders"] if o["day"] < protection)
        position = config["stock"] + eligible
        target = ceil(expected) + buffer
        order = order_qty(target, position, config["moq"], config["pack"])
        unmet, available, first_day = 0.0, float(config["stock"]), None
        for day in range(lead):
            available += sum(o["qty"] for o in entry["orders"] if o["day"] == day)
            shortage = max(0.0, preds[day] - available)
            if shortage > 1e-6 and first_day is None:
                first_day = day
            unmet += shortage
            available = max(0.0, available - preds[day])
        risk = "高" if first_day is not None else ("中" if order else "低")
        rows.append({"sku": entry["sku"], **{k: config[k] for k in ("name", "category", "supplier", "moq", "pack", "unit_cost")},
                     "abc": group["abc"], "xyz": group["xyz"], "level": level, "risk": risk, "lead": lead,
                     "protection": protection, "stock": config["stock"], "incoming": eligible, "position": position,
                     "expected": expected, "buffer": buffer, "target": target, "order": order, "gap": unmet,
                     "first_day": first_day, "first_date": dates[first_day] if first_day is not None else "",
                     "new_eta": dates[lead]})
    rows.sort(key=priority)
    remaining = budget
    for row in rows:
        units = row["order"]
        if remaining is not None:
            affordable = remaining // (row["unit_cost"] * row["pack"]) * row["pack"]
            units = min(units, affordable)
            if units < row["moq"]:
                units = 0
        spend = units * row["unit_cost"]
        row.update({"approved": units, "deferred": row["order"] - units, "spend": spend})
        if remaining is not None:
            remaining -= spend
    return rows

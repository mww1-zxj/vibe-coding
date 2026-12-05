"""生成区域仓 96 个常温物料的演示数据，库存单位为箱。"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).parent / "data"
SEED = 20261204
HISTORY, HORIZON = 728, 21
START = "2024-04-22"

# 类别、编码、基准日需求、每箱采购价格区间、包装批量、物料清单。
CATALOG = [
    ("茶叶", "TE", 44, (210, 650), (4, 6, 8), (
        "茉莉绿茶", "阿萨姆红茶", "烘焙乌龙", "铁观音乌龙", "高山乌龙", "大吉岭红茶",
        "云南滇红", "白芽奇兰", "四季春", "玄米绿茶", "普洱熟茶", "陈皮白茶")),
    ("糖浆与风味液", "SY", 36, (80, 285), (6, 8, 12), (
        "原味果糖糖浆", "黑糖糖浆", "蔗糖糖浆", "香草风味糖浆", "焦糖风味糖浆", "白桃风味糖浆",
        "桂花风味糖浆", "玫瑰风味糖浆", "海盐风味糖浆", "青提风味糖浆", "芒果风味糖浆", "椰子风味糖浆",
        "榛果风味糖浆", "蜜柚风味糖浆", "话梅风味糖浆", "红柚风味糖浆")),
    ("常温果料", "FR", 29, (110, 390), (4, 6, 8), (
        "芒果果泥", "草莓果泥", "百香果调味果浆", "黄桃罐头", "白桃果粒酱", "葡萄果粒酱",
        "荔枝罐头", "红柚果粒酱", "青柠浓缩汁", "金桔浓缩汁", "梅子调味果浆", "凤梨果粒酱",
        "山楂果浆", "桑葚果酱", "佛手柑果汁浓浆", "柚子茶酱")),
    ("粉料与干配料", "PO", 26, (125, 540), (4, 6, 8), (
        "植脂末", "全脂奶粉", "分装抹茶粉", "可可粉", "奶盖基底粉", "红豆粒常温包",
        "黑糖珍珠干料", "奇亚籽", "脆啵啵常温包", "椰果常温包", "焙茶粉", "桂花干")),
    ("杯盖与外带包材", "PK", 70, (42, 220), (8, 12, 16), (
        "500 mL 透明杯", "700 mL 透明杯", "360 mL 透明杯", "500 mL 印花杯", "700 mL 印花杯",
        "360 mL 热饮纸杯", "500 mL 热饮纸杯", "700 mL 热饮纸杯",
        "90 mm 透明平盖", "95 mm 透明平盖", "90 mm 透明球盖", "95 mm 透明球盖",
        "80 mm 热饮盖", "90 mm 热饮盖", "90 mm 封口膜", "95 mm 封口膜", "单杯纸套",
        "双杯打包袋", "四杯打包袋", "双杯手提纸袋", "四杯手提纸袋", "双杯纸托", "四杯纸托",
        "外卖封口贴", "门店定制杯贴", "单杯快送袋", "纸箱隔档", "门店补货周转内衬")),
    ("门店耗材", "CS", 21, (25, 140), (4, 6, 10), (
        "独立包装细吸管", "独立包装粗吸管", "纸质直吸管", "竹浆吸管", "外带封袋贴", "饮品名称标签",
        "打印小票纸", "厨房保鲜膜", "台面擦拭纸", "食品接触手套", "食品分装袋", "冷藏保鲜标签")),
]

SUPPLIERS = (
    ("S01", "S02", "S03"), ("S04", "S05", "S06"), ("S05", "S06", "S07"),
    ("S01", "S07", "S08"), ("S09", "S10", "S11"), ("S09", "S11", "S12"),
)


def generate():
    rng = np.random.default_rng(SEED)
    dates = pd.date_range(START, periods=HISTORY + HORIZON)
    i = np.arange(len(dates))
    weekday = np.array([0.89, 0.91, 0.97, 1.01, 1.13, 1.31, 1.24])[dates.dayofweek]
    chain_promo = ((i + 11) % 42 < 4) | ((i + 9) % 84 < 2)
    historical, future, products, orders = [], [], [], []
    for group, (category, prefix, base, prices, packs, names) in enumerate(CATALOG):
        for j, name in enumerate(names):
            sku = f"{prefix}{j+1:02}"
            supplier = SUPPLIERS[group][j % 3]
            lead = 2 + (int(supplier[1:]) * 3 + j % 3) % 8
            pack = packs[j % len(packs)]
            moq = pack * (1 + j % 4)
            cost = int(rng.integers(prices[0], prices[1] + 1))
            base_demand = base * max(0.17, (1.3 - 0.77 * j / len(names))) * rng.uniform(0.68, 1.3)
            pulse = (i + 2 * group - j * 7) % (56 + 7 * (j % 3)) < 3 + j % 3
            promo = (chain_promo | pulse).astype(int)
            seasonal = 1 + (0.09 + 0.035 * (j % 5)) * np.sin(2 * np.pi * (i - 65 + 11 * group) / 365)
            growth = 1 + i * (0.00019 + group * 0.00002)
            lift = 0.20 + 0.11 * ((j + group) % 7)
            mean = base_demand * seasonal * weekday * growth * (1 + lift * promo)
            if j % 7 == 6:
                mean = mean * (0.23 + (rng.random(len(i)) < 0.20) * 3.0)
            elif j % 5 == 4:
                mean = mean * np.clip(rng.normal(1, 0.26, len(i)), 0.15, None)
            demand = np.maximum(0, np.rint(mean + rng.normal(0, 1.5 + 0.07 * mean))).astype(int)
            recent = demand[HISTORY-28:HISTORY].mean()
            stock = int(round(recent * rng.uniform(max(0.8, lead - 3.2), lead + 7.5)))
            holding = round(cost * 0.0008, 2)
            short = round(cost * (0.09 + 0.02 * (j % 4)), 2)
            products.append((sku, name, category, supplier, lead, moq, pack, stock, cost, holding, short, 24 + 6 * (j % 5)))
            if j % 3 != 2:
                lot = max(moq, int(np.ceil(recent * rng.uniform(1.0, 4.5) / pack)) * pack)
                for split in range(1 + int(j % 6 == 0)):
                    eta = HISTORY + (j + split * 4 + group * 2) % (lead + 8)
                    orders.append((f"{sku}-P{split+1}", sku, dates[eta], lot + split * pack))
            days = pd.DataFrame({"date": dates, "sku": sku, "promo": promo, "demand": demand})
            historical.append(days.iloc[:HISTORY])
            future.append(days.iloc[HISTORY:].drop(columns="demand"))
    DATA.mkdir(exist_ok=True)
    pd.concat(historical, ignore_index=True).to_csv(DATA / "history.csv", index=False)
    pd.concat(future, ignore_index=True).to_csv(DATA / "promo_calendar.csv", index=False)
    pd.DataFrame(products, columns=["sku", "name", "category", "supplier", "lead", "moq", "pack", "stock",
                                   "unit_cost", "holding_cost", "short_cost", "order_cost"]).to_csv(DATA / "products.csv", index=False)
    pd.DataFrame(orders, columns=["po", "sku", "eta", "qty"]).to_csv(DATA / "open_orders.csv", index=False)


if __name__ == "__main__":
    generate()

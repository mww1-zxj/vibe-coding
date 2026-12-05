"""共享状态工作流，以及按需运行的 DeepSeek 复核说明。"""
import json
import os
from typing import TypedDict
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from inventory import live_plan
from planning import analyze, load_inputs, summarize


class PlanningState(TypedDict, total=False):
    inputs: tuple
    bundle: dict
    metrics: dict
    inventory: dict
    plan: list
    enable_deepseek: bool
    note: str
    note_source: str


def read_data(state):
    return {"inputs": load_inputs()}


def fit_and_backtest(state):
    bundle = analyze(state["inputs"])
    metrics, inventory = summarize(bundle)
    return {"bundle": bundle, "metrics": metrics, "inventory": inventory}


def compute_plan(state):
    return {"plan": live_plan(state["bundle"])}


def call_deepseek(plan):
    key = os.getenv("DEEPSEEK_API_KEY")
    if not key:
        raise RuntimeError("请先设置 DEEPSEEK_API_KEY。")
    model = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
    selected = [{k: row[k] for k in ("sku", "risk", "lead", "order", "gap")} for row in plan[:12]]
    data = {
        "model": model,
        "messages": [
            {"role": "system", "content": "你是连锁茶饮区域仓的计划复核助手。仅使用所给 JSON。"
             "输出三条中文复核动作，每条标明 SKU，优先关注到货前缺口。禁报库存、销量等输入以外的数字，"
             "不要变更推荐订货量或承诺自动下单。最后提示确认供应商到货承诺和始发库存。"},
            {"role": "user", "content": json.dumps(selected, ensure_ascii=False)},
        ],
        "temperature": 0.2,
        "max_tokens": 450,
    }
    request = Request("https://api.deepseek.com/chat/completions", method="POST",
                      data=json.dumps(data).encode(), headers={"Authorization": f"Bearer {key}",
                      "Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=30) as response:
            note = json.load(response)["choices"][0]["message"]["content"]
    except HTTPError as error:
        raise RuntimeError(f"DeepSeek 返回 HTTP {error.code}。") from error
    except (URLError, TimeoutError, ValueError, KeyError, IndexError, TypeError) as error:
        raise RuntimeError("DeepSeek 请求失败或响应格式无效。") from error
    if not isinstance(note, str) or not note.strip():
        raise RuntimeError("DeepSeek 返回了空说明。")
    return note.strip()


def write_note(state):
    if state.get("enable_deepseek"):
        try:
            return {"note": call_deepseek(state["plan"]), "note_source": "DeepSeek 生成 · 需人工核对"}
        except RuntimeError as error:
            failure = str(error) + " "
    else:
        failure = ""
    high = [r["sku"] for r in state["plan"] if r["risk"] == "高"]
    note = (f"{len(high)} 个物料在新单到货前存在预计缺口，优先查看 " + "、".join(high[:5]) + "。先核实在途到货时间，必要时询问调拨或加急。"
            if high else "按当前预测与到货计划，各 SKU 在新单到货前均可覆盖需求。")
    return {"note": failure + note + " 建议逐项核对库存和供应商承诺后再确认采购。",
            "note_source": "本地规则说明"}


NODES = (read_data, fit_and_backtest, compute_plan, write_note)


def run_workflow(use_langgraph=False, enable_deepseek=False):
    state: PlanningState = {"enable_deepseek": enable_deepseek}
    if use_langgraph:
        try:
            from langgraph.graph import END, START, StateGraph
        except ImportError as error:
            raise RuntimeError("可选 LangGraph 依赖缺失，请安装 requirements-optional.txt。") from error
        graph = StateGraph(PlanningState)
        for node in NODES:
            graph.add_node(node.__name__, node)
        steps = [START, *(node.__name__ for node in NODES), END]
        for before, after in zip(steps, steps[1:]):
            graph.add_edge(before, after)
        return graph.compile().invoke(state)
    for node in NODES:
        state.update(node(state))
    return state

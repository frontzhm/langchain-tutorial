"""
Command 杀手级场景二：从工具中控制流程

演示核心能力：工具函数返回 Command，同时完成两件事
1. 更新状态（工具执行结果）
2. 控制跳转（工具执行完后去哪个节点）

普通工具只能返回数据，无法控制图的走向。
返回 Command 让工具拥有了"决策权"——既干活又指路。

图结构：
    START ──→ call_tool ──(工具返回Command)──→ format ──→ END
                                              └──→ retry ──→ END
"""

from typing import Literal
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.types import Command
from langchain_core.tools import tool


class State(TypedDict):
    query: str
    search_result: str
    final_answer: str


# ──────────────────────────────────────────────
# 核心亮点：工具返回 Command
# ──────────────────────────────────────────────

@tool
def search_tool(query: str) -> Command[Literal["format_result", "retry"]]:
    """
    搜索工具：根据搜索结果质量决定下一步

    普通工具只能返回字符串/数据，无法控制流程
    返回 Command 让工具拥有了"决策权"

    - 结果有效 → Command(goto="format_result")
    - 结果无效 → Command(goto="retry")
    """
    if "好" in query:
        return Command(
            update={"search_result": f"找到关于「{query}」的优质结果"},
            goto="format_result"
        )
    else:
        return Command(
            update={"search_result": f"关于「{query}」的结果质量不佳"},
            goto="retry"
        )


def call_tool(state: State) -> Command[Literal["format_result", "retry"]]:
    """
    调用工具的节点

    工具返回 Command，节点直接透传这个 Command
    这样工具的"决策权"就传递给了图的执行引擎
    """
    cmd = search_tool.invoke({"query": state["query"]})
    return cmd


def format_result(state: State) -> dict:
    """格式化结果（搜索成功时走这里）"""
    print(f"  📋 格式化: {state['search_result']}")
    return {"final_answer": f"✅ {state['search_result']}"}


def retry(state: State) -> dict:
    """重试节点（搜索失败时走这里）"""
    print(f"  🔄 重试: {state['search_result']}")
    print(f"  🔄 建议: 改进查询后重试")
    return {"final_answer": f"⚠️ {state['search_result']}，请改进查询"}


def show_result(state: State) -> dict:
    """展示最终结果"""
    print(f"  📤 最终结果: {state['final_answer']}")
    return {}


# ──────────────────────────────────────────────
# 构建图
# ──────────────────────────────────────────────
graph = (
    StateGraph(State)
    .add_node("call_tool", call_tool)
    .add_node("format_result", format_result)
    .add_node("retry", retry)
    .add_node("show_result", show_result)
    .add_edge(START, "call_tool")
    # call_tool 返回 Command，自带路由，不需要条件边
    .add_edge("format_result", "show_result")
    .add_edge("retry", "show_result")
    .add_edge("show_result", END)
    .compile()
)

# ==================== 图结构可视化 ====================
graph.get_graph().print_ascii()


if __name__ == "__main__":
    # ── 测试1：优质查询，工具返回 Command(goto="format_result") ──
    print("=" * 50)
    print("测试1：优质查询 → 工具跳转到 format_result")
    print("=" * 50)
    result1 = graph.invoke({"query": "Python 好教程"})
    print(f"  结果: {result1['final_answer']}")

    # ── 测试2：低质查询，工具返回 Command(goto="retry") ──
    print("\n" + "=" * 50)
    print("测试2：低质查询 → 工具跳转到 retry")
    print("=" * 50)
    result2 = graph.invoke({"query": "Python 教程"})
    print(f"  结果: {result2['final_answer']}")

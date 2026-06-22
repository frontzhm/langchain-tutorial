"""
Command 最小示例：状态更新 + 路由一体化

演示 Command 的核心能力：节点返回时同时完成两件事
1. 更新状态（等同于返回 dict）
2. 控制跳转（等同于条件边路由）

对比传统写法：
    传统：节点返回 dict + add_conditional_edges 做路由（两步分开）
    Command：节点返回 Command(update=..., goto=...)（一步到位）

图结构：
    START ──→ classify ──Command(goto=...)──→ joke_handler    ──→ END
                                    └──→ story_handler ──┘
"""

from typing import Literal
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.types import Command
from llm import llm
from langchain_core.output_parsers import StrOutputParser


class State(TypedDict):
    topic: str
    result: str
    category: str


# ──────────────────────────────────────────────
# 核心节点：用 Command 同时更新状态 + 控制跳转
# ──────────────────────────────────────────────

# ⚠️ 必须加返回类型注解 Command[Literal["..."]]
# LangGraph 靠这个知道可能的跳转目标，用于图渲染和验证
def classify(state: State) -> Command[Literal["joke_handler", "story_handler"]]:
    """
    分类节点：根据 topic 决定走哪条路，同时更新状态

    传统写法需要两步：
      1. 节点返回 {"category": "joke"}
      2. add_conditional_edges 根据 category 路由

    Command 写法一步到位：
      返回 Command(update={...}, goto="...") 同时完成更新 + 路由
    """
    topic = state["topic"]

    if "笑话" in topic:
        return Command(
            update={"category": "joke"},    # 更新状态
            goto="joke_handler"              # 跳转到笑话处理器
        )
    else:
        return Command(
            update={"category": "story"},   # 更新状态
            goto="story_handler"             # 跳转到故事处理器
        )


def joke_handler(state: State) -> dict:
    """笑话处理器：生成笑话"""
    chain = llm | StrOutputParser()
    try:
        result = chain.invoke(f"请讲一个关于{state['topic']}的笑话，只需返回笑话内容")
    except Exception:
        result = f"[模拟] 关于{state['topic']}的笑话：哈哈哈！"
    return {"result": result}


def story_handler(state: State) -> dict:
    """故事处理器：生成故事"""
    chain = llm | StrOutputParser()
    try:
        result = chain.invoke(f"请写一个关于{state['topic']}的短故事，50字以内")
    except Exception:
        result = f"[模拟] 关于{state['topic']}的故事：从前有座山..."
    return {"result": result}


def show_result(state: State) -> dict:
    """展示结果"""
    print(f"\n分类: {state['category']}")
    print(f"结果: {state['result']}")
    return {}


# ──────────────────────────────────────────────
# 构建图：注意不需要 add_conditional_edges！
# ──────────────────────────────────────────────
graph = (
    StateGraph(State)
    .add_node("classify", classify)
    .add_node("joke_handler", joke_handler)
    .add_node("story_handler", story_handler)
    .add_node("show_result", show_result)

    # classify 节点返回 Command，自带路由信息，不需要条件边
    .add_edge(START, "classify")

    # 两个处理器都走到展示节点
    .add_edge("joke_handler", "show_result")
    .add_edge("story_handler", "show_result")
    .add_edge("show_result", END)
    .compile()
)

# ==================== 图结构可视化 ====================
mindmap = graph.get_graph()
mindmap.print_ascii()


if __name__ == "__main__":
    print("=" * 50)
    print("Command 示例：状态更新 + 路由一体化")
    print("=" * 50)

    # 测试 1：走笑话分支
    print("\n--- 测试1：猫的笑话 ---")
    result1 = graph.invoke({"topic": "猫的笑话"})
    print(f"  category: {result1['category']}")
    print(f"  result: {result1['result'][:50]}...")

    # 测试 2：走故事分支
    print("\n--- 测试2：猫的故事 ---")
    result2 = graph.invoke({"topic": "猫的故事"})
    print(f"  category: {result2['category']}")
    print(f"  result: {result2['result'][:50]}...")

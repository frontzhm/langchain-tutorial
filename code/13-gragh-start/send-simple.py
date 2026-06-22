"""
Send 最小示例：Map-Reduce 模式

演示如何使用 Send 实现动态扇出：
1. 从 START 直接通过条件边扇出到多个并行节点
2. 每个节点收到独立的私有状态（JokeState）
3. 并行结果通过 add reducer 自动累加回主状态（OverallState）
4. 汇总节点读取累加后的完整结果

图结构：
    START ──(条件边+Send)──→ generate_joke × 3（并行）
                                    │
                                    ▼
                              collect_jokes
                                    │
                                    ▼
                                  END
"""

from typing import Annotated, TypedDict
from operator import add
from langgraph.graph import StateGraph, START, END
from langgraph.types import Send
from llm import llm
from langchain_core.output_parsers import StrOutputParser


# ──────────────────────────────────────────────
# 两个 State 的分工是 Send 模式的关键
# ──────────────────────────────────────────────

# OverallState：图的全局状态，所有节点共享
# - jokes 用 Annotated[list[str], add] 声明
#   意味着多个并行节点返回的 jokes 列表会自动累加（而非覆盖）
#   例如：节点A返回 {"jokes": ["笑话1"]}，节点B返回 {"jokes": ["笑话2"]}
#         合并后 jokes = ["笑话1", "笑话2"]
class OverallState(TypedDict):
    jokes: Annotated[list[str], add]


# JokeState：Send 传给 generate_joke 的私有状态
# - 每次并行执行时，节点只收到 Send 携带的那份数据
# - 和 OverallState 完全独立，不共享字段
# - 这样每个并行任务只看到自己的 subject，互不干扰
class JokeState(TypedDict):
    subject: str


def generate_joke(state: JokeState) -> dict:
    """
    为单个主题生成笑话（并行执行，每个 Send 触发一次）

    - 输入：JokeState（只有 subject，由 Send 传入）
    - 输出：{"jokes": [joke]}（返回给 OverallState，通过 add reducer 累加）
    """
    subject = state["subject"]
    chain = llm | StrOutputParser()
    joke = chain.invoke(f"请讲一个关于{subject}的笑话，只需返回笑话内容")
    return {"jokes": [joke]}


def collect_jokes(state: OverallState) -> dict:
    """
    汇总所有并行结果

    - 此时 state["jokes"] 已经包含了所有并行节点累加的结果
    - 例如：["猫笑话", "狗笑话", "程序员笑话"]
    """
    print(f"\n汇总 {len(state['jokes'])} 个笑话:")
    for i, joke in enumerate(state["jokes"], 1):
        print(f"  {i}. {joke}")
    return {}


# ──────────────────────────────────────────────
# 构建图：核心是 add_conditional_edges + Send 的配合
# ──────────────────────────────────────────────
graph = (
    StateGraph(OverallState)
    .add_node("generate_joke", generate_joke)
    .add_node("collect_jokes", collect_jokes)

    # 关键行！拆解 add_conditional_edges 的三个参数：
    #
    # 参数1: START
    #   从哪个节点出发，这里直接从起点开始扇出
    #
    # 参数2: lambda state: [Send(...), Send(...), Send(...)]
    #   路由函数，返回 Send 列表
    #   - 必须是函数（callable），不能直接传列表
    #   - 第一个参数 state 是当前状态（OverallState）
    #   - 每个 Send("节点名", 状态) 会触发一次该节点执行
    #   - 返回 N 个 Send → 下游节点并行执行 N 次
    #   - 每个 Send 携带的状态就是该次执行的输入（JokeState）
    #
    # 参数3: ["generate_joke"]
    #   声明路由函数可能返回的目标节点列表
    #   - Send 指向的节点名必须在这个列表中
    #   - 这是声明式的，用于图渲染和验证
    .add_conditional_edges(
        START,
        lambda state: [
            Send("generate_joke", {"subject": "狗"}),
            Send("generate_joke", {"subject": "猫"}),
            Send("generate_joke", {"subject": "程序员"}),
        ],
        ["generate_joke"],
    )

    # 所有并行执行完的 generate_joke 都会走到 collect_jokes
    # Q: collect_jokes 怎么知道要等 3 个并行结果全部完成？
    # A: LangGraph 的 Superstep（超步）机制自动保证——
    #    同一批 Send 触发的并行任务全部完成后，才推进到下一个超步
    #    再加上 jokes 用了 add reducer，3 个结果自动累加而非覆盖
    #    所以 collect_jokes 执行时，jokes 已包含全部 3 个笑话
    #    简单记忆：Superstep 保证"等齐"，add reducer 保证"攒齐"
    .add_edge("generate_joke", "collect_jokes")
    .add_edge("collect_jokes", END)
    .compile()
)

# ==================== 图结构可视化 ====================
mindmap = graph.get_graph()
mindmap.print_ascii()


if __name__ == "__main__":
    print("=" * 50)
    print("Send 示例：Map-Reduce 模式")
    print("=" * 50)

    # invoke 传空 dict 即可，因为主题列表硬编码在 lambda 中
    # 如果想动态传主题，可以改为从 state 中读取：
    #   lambda state: [Send("generate_joke", {"subject": s}) for s in state["subjects"]]
    #   然后 invoke({"subjects": ["猫", "狗", "程序员"]})
    result = graph.invoke({})

    print("\n最终状态:")
    print(f"  笑话数: {len(result['jokes'])}")

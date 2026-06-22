"""
Command 杀手级场景一：interrupt + resume（中断恢复）

演示流程：
1. 节点执行到某一步，调用 interrupt() 暂停，等待人工审批
2. 人工审批后，用 Command(resume=...) 传入审批结果继续执行

这用 add_conditional_edges 完全做不到——条件边只能在节点之间路由，
无法"暂停整个图，等外部输入后再继续"。

图结构：
    START ──→ submit ──→ review(中断等审批) ──Command──→ execute(执行) ──→ END
                                                    └──→ reject(拒绝) ──→ END

执行时序：
    第1次 invoke: {"request": "申请休假"} → 执行到 review → interrupt 暂停
    第2次 invoke: Command(resume="批准")  → review 恢复  → 走 execute 分支
    或
    第2次 invoke: Command(resume="拒绝")  → review 恢复  → 走 reject 分支
"""

from typing import Literal
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.types import Command, interrupt
from langgraph.checkpoint.memory import MemorySaver


class State(TypedDict):
    request: str       # 用户提交的请求
    approval: str      # 审批结果："批准" 或 "拒绝"
    result: str        # 最终处理结果


def submit(state: State) -> dict:
    """提交请求（只是打印，不做实际处理）"""
    print(f"  📝 提交请求: {state['request']}")
    return {}


def review(state: State) -> Command[Literal["execute", "reject"]]:
    """
    人工审批节点 —— 整个 demo 的核心

    执行流程：
    1. interrupt("请审批此请求") 暂停整个图
       - 图的状态被 checkpointer 保存
       - invoke() 返回，包含 __interrupt__ 信息
       - 此时图"冻结"在 review 节点

    2. 外部决定审批结果后，再次 invoke(Command(resume="批准/拒绝"))
       - interrupt() 的返回值就是 resume 传入的值
       - 图从冻结点恢复，继续执行 review 节点的剩余代码

    3. 根据 approval 值返回 Command，同时更新状态 + 控制跳转
       - "批准" → Command(update={"approval": "批准"}, goto="execute")
       - 其他   → Command(update={"approval": "拒绝"}, goto="reject")
    """
    print("  ⏸️  等待人工审批...")

    # interrupt() 暂停执行，返回值由外部 Command(resume=...) 传入
    # 第一次执行到这里时，图暂停，approval 还没有值
    # 第二次用 Command(resume="批准") 恢复时，approval = "批准"
    approval = interrupt("请审批此请求")

    if approval == "批准":
        return Command(
            update={"approval": "批准"},   # 更新状态：记录审批结果
            goto="execute"                  # 跳转：去执行请求
        )
    else:
        return Command(
            update={"approval": "拒绝"},   # 更新状态：记录审批结果
            goto="reject"                   # 跳转：去拒绝请求
        )


def execute(state: State) -> dict:
    """
    执行请求（审批通过后走这里）

    注意：execute 不是"同意"的意思，而是"执行"
    - review 节点负责审批（同意/拒绝）
    - execute 节点负责把同意的请求落地执行
    - reject 节点负责处理被拒绝的请求
    """
    print(f"  ✅ 执行请求: {state['request']}（已{state['approval']}）")
    return {"result": f"已执行: {state['request']}"}


def reject(state: State) -> dict:
    """拒绝请求（审批不通过走这里）"""
    print(f"  ❌ 拒绝请求: {state['request']}（已{state['approval']}）")
    return {"result": f"已拒绝: {state['request']}"}


# ──────────────────────────────────────────────
# 构建图
# ──────────────────────────────────────────────
graph = (
    StateGraph(State)
    .add_node("submit", submit)
    .add_node("review", review)
    .add_node("execute", execute)
    .add_node("reject", reject)
    .add_edge(START, "submit")
    .add_edge("submit", "review")
    # review 返回 Command，自带路由信息，不需要 add_conditional_edges
    .add_edge("execute", END)
    .add_edge("reject", END)
    # ⚠️ 必须加 checkpointer！
    # interrupt 依赖 checkpointer 保存中断时的状态
    # 没有 checkpointer，interrupt 无法工作
    .compile(checkpointer=MemorySaver())
)

# ==================== 图结构可视化 ====================
graph.get_graph().print_ascii()


if __name__ == "__main__":
    # ── 第一次调用：执行到 review 节点时被 interrupt 暂停 ──
    print("=" * 50)
    print("第一次调用：提交请求，遇到 interrupt 暂停")
    print("=" * 50)

    # config 中的 thread_id 标识一个执行线程
    # 同一个 thread_id 的多次 invoke 共享状态（由 checkpointer 管理）
    config = {"configurable": {"thread_id": "1"}}

    result1 = graph.invoke({"request": "申请休假3天"}, config)
    # 此时图在 review 节点暂停了
    # result1 包含 __interrupt__ 信息，表示图被中断了
    print(f"  暂停后的状态: {result1}")

    # ── 第二次调用：用 Command(resume=...) 传入审批结果，恢复执行 ──
    print("\n" + "=" * 50)
    print("第二次调用：传入审批结果，恢复执行")
    print("=" * 50)

    # Command(resume="批准") 做了两件事：
    # 1. 把 "批准" 作为 interrupt() 的返回值注入
    # 2. 从 checkpointer 恢复之前保存的状态，继续执行 review 节点
    # 试试改成 Command(resume="拒绝") 看不同结果
    result2 = graph.invoke(Command(resume="批准"), config)
    print(f"\n最终结果: {result2['result']}")

    # ── 再演示一次拒绝的场景 ──
    print("\n" + "=" * 50)
    print("再试一次：拒绝场景")
    print("=" * 50)

    # 用不同的 thread_id，开启一个新的执行线程
    config2 = {"configurable": {"thread_id": "2"}}
    graph.invoke({"request": "申请加薪50%"}, config2)
    result3 = graph.invoke(Command(resume="拒绝"), config2)
    print(f"\n最终结果: {result3['result']}")

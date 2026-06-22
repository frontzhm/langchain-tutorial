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
class OverallState(TypedDict):
    subjects:list[str]
    # add至关重要，保证是累加
    jokes: Annotated[list[str], add]


# JokeState：Send 传给 generate_joke 的私有状态
class JokeState(TypedDict):
    subject: str


def generate_joke(state: JokeState) -> dict:
    subject = state["subject"]
    chain = llm | StrOutputParser()
    joke = chain.invoke(f"请讲一个关于{subject}的笑话，只需返回笑话内容")
    return {"jokes": [joke]}


def collect_jokes(state: OverallState) -> dict:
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
    .add_conditional_edges(
        START,
        lambda state: [
            # Send("generate_joke", {"subject": "狗"}),
            # Send("generate_joke", {"subject": "猫"}),
            # Send("generate_joke", {"subject": "程序员"}),
            (Send('generate_joke',{"subject": subject})) for subject in state["subjects"]
        ],
        ["generate_joke"],
    )
    .add_edge("generate_joke", "collect_jokes")
    .add_edge("collect_jokes", END)
    .compile()
)




if __name__ == "__main__":
    print("Send 示例：Map-Reduce 模式")
    result = graph.invoke({"subjects": ["猫", "狗", "程序员"]})


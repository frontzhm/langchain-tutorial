import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from shared.llm import llm
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableBranch

parser = StrOutputParser()

def wants_joke(q: str) -> bool:
    return any(k in q for k in ("笑话", "搞笑", "幽默", "段子"))

def wants_poem(q: str) -> bool:
    return any(k in q for k in ("诗", "押韵", "写一首", "歌词"))

def wants_debate(q: str) -> bool:
    return any(k in q for k in ("真的吗", "不信", "我觉得", "反驳", "杠"))

# 分支1：脱口秀演员
joke_chain = (
    ChatPromptTemplate.from_messages(
        [
            ("system", "你是脱口秀演员，回答要贫、短、有包袱，最多三句话。"),
            ("human", "{question}"),
        ]
    )
    | llm
    | parser
)

# 分支2：诗人
poem_chain = (
    ChatPromptTemplate.from_messages(
        [
            ("system", "你是现代诗人，用意象和押韵写诗，4 行以内。"),
            ("human", "{question}"),
        ]
    )
    | llm
    | parser
)

# 分支3：抬杠专家（娱乐向）
debate_chain = (
    ChatPromptTemplate.from_messages(
        [
            ("system", "你是互联网抬杠王，先反驳用户观点，再幽默收尾，别人身攻击。"),
            ("human", "{question}"),
        ]
    )
    | llm
    | parser
)

# 默认：百科小助手
default_chain = (
    ChatPromptTemplate.from_messages(
        [
            ("system", "你是温和的知识助手，两三句话讲清楚。"),
            ("human", "{question}"),
        ]
    )
    | llm
    | parser
)

# 按关键词路由到不同人设，类似 if / elif / else
router = RunnableBranch(
    (lambda x: wants_joke(x["question"]), joke_chain),
    (lambda x: wants_poem(x["question"]), poem_chain),
    (lambda x: wants_debate(x["question"]), debate_chain),
    default_chain,
)

ROLE_HINT = {
    wants_joke: "🎤 脱口秀分支",
    wants_poem: "📜 诗人分支",
    wants_debate: "🥊 抬杠分支",
}

def guess_role(question: str) -> str:
    for checker, label in ROLE_HINT.items():
        if checker(question):
            return label
    return "📚 百科分支"

demo_questions = [
    "讲个关于程序员的冷笑话",
    "写一首关于深夜加班的小诗，要押韵",
    "地球是圆的吧？我觉得可能是平的",
    "量子纠缠到底啥意思？",
]

for question in demo_questions:
    print(f"\n{'=' * 50}")
    print(f"问：{question}")
    print(f"路由 → {guess_role(question)}")
    print("-" * 50)
    print(router.invoke({"question": question}))

import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from shared.llm import llm
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda

def enrich_input(ctx: dict) -> dict:
    """RunnableLambda：在进 prompt 前，用 Python 加工输入 dict"""
    ctx = dict(ctx)
    ctx["subject_label"] = f"【{ctx['subject']}】"
    ctx["question_hint"] = f"小朋友问：{ctx['question']}"
    return ctx

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "你现在是一个小学{subject_label}老师，尽量用两三句话解释"),
        ("human", "{question_hint}"),
    ]
)

parser = StrOutputParser()

# Lambda 作为链的第一环：加工输入 → prompt → llm → parser
chain = RunnableLambda(enrich_input) | prompt | llm | parser

for chunk in chain.stream({"subject": "数学", "question": "数独是啥"}):
    print(chunk, end="", flush=True)

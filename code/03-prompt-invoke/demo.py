# 03 提示词模板 + invoke/stream/batch
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from langchain_core.prompts import ChatPromptTemplate

from shared.llm import llm

prompt = ChatPromptTemplate.from_messages([
    ("system", "你是{role}，回答要简洁"),
    ("human", "{question}"),
])

messages = prompt.format_messages(role="数学老师", question="什么是余数？")

print("【invoke】")
answer = llm.invoke(messages)
print(answer.content)

print("\n【stream】")
for chunk in llm.stream("用一句话介绍你自己"):
    print(chunk.content, end="", flush=True)
print()

print("\n【batch】")
answers = llm.batch([
    "1+1等于几？",
    "北京是哪个国家的首都？",
])
for i, ans in enumerate(answers):
    print(f"Q{i + 1}: {ans.content}")
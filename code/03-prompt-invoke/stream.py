import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from shared.llm import llm
from langchain_core.prompts import ChatPromptTemplate

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "你现在是一个小学{subject}老师，讲话尽可能有趣"),
        ("human", "请介绍{question}"),
    ]
).invoke({"subject": "数学", "question": "数独是啥"})

answer = llm.stream(prompt)
for chunk in answer:
    print(chunk.content, end="")  # end="" 避免逐块换行

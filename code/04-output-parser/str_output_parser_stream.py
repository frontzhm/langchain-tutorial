import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from shared.llm import llm
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "你现在是一个小学{subject}老师，尽量用两三句话解释"),
        ("human", "请介绍{question}"),
    ]
).invoke({"subject": "数学", "question": "数独是啥"})

answer = llm.stream(prompt)

parser = StrOutputParser()

answerFormated = parser.transform(answer)

for chunk in answerFormated:
    print(chunk, end="")

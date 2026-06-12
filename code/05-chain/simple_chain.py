# 05 LCEL Chain 基础串行链
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from shared.llm import llm
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

prompt = ChatPromptTemplate.from_messages([
    ("system", "你是小学老师，用两三句话通俗解释知识点"),
    ("human", "请讲解：{question}"),
])

chain = prompt | llm | StrOutputParser()

result = chain.invoke({"question": "什么是数独？"})
print(result)
print("结果类型：", type(result))
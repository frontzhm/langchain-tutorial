import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from shared.llm import llm
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel

parser = StrOutputParser()

# 每个分支用各自的 prompt
joke_prompt = ChatPromptTemplate.from_template("讲一个关于{topic}的冷笑话")
poem_prompt = ChatPromptTemplate.from_template("写两句关于{topic}的诗")

# 两个并行分支：笑话、短诗（同一份输入，各调一次模型）
parallel_chain = RunnableParallel(
    joke=joke_prompt | llm | parser,
    poem=poem_prompt | llm | parser,
)

answerFormated = parallel_chain.invoke({"topic": "晚霞"})

print(answerFormated["joke"])
print("---")
print(answerFormated["poem"])

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser

import sys
import os


sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from shared.llm import llm


# 第一次invoke
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "你只输出 JSON 不要 markdown 不要解释。"),
        ("human", "用 JSON 描述城市，字段：name, population。城市：{city}"),
    ]
).invoke({"city": "北京"})

# 第二次invoke
answer = llm.invoke(prompt)


parser = JsonOutputParser()

# 第三次invoke
answerFormated = parser.invoke(answer)


print(answerFormated)

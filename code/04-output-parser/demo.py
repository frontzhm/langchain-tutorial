# 04 输出解析器示例
import sys
import os


sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from shared.llm import llm
from dotenv import load_dotenv
load_dotenv()

from langchain_core.output_parsers import StrOutputParser, JsonOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

# StrOutputParser
prompt = ChatPromptTemplate.from_messages([
    ("system", "你现在是一个小学{subject}老师，尽量用两三句话解释"),
    ("human", "请介绍{question}"),
]).invoke({"subject": "数学", "question": "数独是啥"})

print("【StrOutputParser】")
print(StrOutputParser().invoke(llm.invoke(prompt)))

# JsonOutputParser
prompt2 = ChatPromptTemplate.from_messages([
    ("system", "你只输出 JSON 不要 markdown 不要解释。"),
    ("human", "用 JSON 描述城市，字段：name, population。城市：{city}"),
]).invoke({"city": "北京"})

print("\n【JsonOutputParser】")
data = JsonOutputParser().invoke(llm.invoke(prompt2))
print(data)

# with_structured_output
class Animal(BaseModel):
    name: str = Field(description="动物名称")
    emoji: str = Field(description="对应表情符号")
    age: int = Field(description="平均寿命")

structured_llm = llm.with_structured_output(Animal)
print("\n【with_structured_output】")
result = structured_llm.invoke("介绍一种家养宠物")
print(result.model_dump())
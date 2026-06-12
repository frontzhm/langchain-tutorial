import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from shared.llm import llm

from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field, RootModel

# 第 1 步：定义 schema（Field 必须从 pydantic 导入，不是 dataclasses）

class Animal(BaseModel):
    name: str = Field(
        description="动物中文名称，不超过8个字",
        min_length=1,
        max_length=8,
    )
    emoji: str = Field(description="单个 emoji 表情")
    age: int = Field(
        default=0,
        ge=0,
        le=150,
        description="年龄，0~150 整数，无则填 0",
    )

class AnimalArray(RootModel[list[Animal]]):
    """根节点是 JSON 数组 [{...}, {...}]，不是 {"animals": [...]}。"""

# 第 2 步：先建 parser，再注入 format_instructions，最后调模型
parser = PydanticOutputParser(pydantic_object=AnimalArray)

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "你只输出 JSON 不要 markdown 不要解释。\n{format_instructions}"),
        ("human", "用 JSON 数组描述三个动物，每项包含名称、emoji 和年龄"),
    ]
).invoke({"format_instructions": parser.get_format_instructions()})

answer = llm.invoke(prompt)

# 第 3 步：解析为 Pydantic 对象
answerFormated = parser.invoke(answer)

# answerFormated 是 Pydantic 对象，直接 print 可读性差
# model_dump() 转成普通 list[dict]，和模型输出的 JSON 数组结构一致，方便打印/存库/传 API
print(answerFormated.model_dump())
print(answerFormated)       # 对比：打印对象本身
print(type(answerFormated))  # <class '__main__.AnimalArray'>

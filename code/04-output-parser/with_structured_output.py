import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from shared.llm import llm

from pydantic import BaseModel, Field, RootModel

# 第 1 步：定义 schema（和 7-PydanticOutputParser.py 相同）
# Field 必须从 pydantic 导入；description 会进入 schema，帮助模型理解字段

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

# 第 2 步：用 with_structured_output 包一层 llm
# 对比 PydanticOutputParser：
#   - 不用 PydanticOutputParser
#   - 不用在 Prompt 里写 {format_instructions}
#   - 模型/API 按 schema 约束输出，直接返回 Pydantic 对象
llm_struct = llm.with_structured_output(AnimalArray)

prompt = "用 JSON 数组描述三个动物，每项包含名称、emoji 和年龄"
answerFormated = llm_struct.invoke(prompt)

# 第 3 步：直接用结果（已是 AnimalArray，无需 parser.invoke）
# .root[0].name 访问单项；.model_dump() 转 list[dict] 方便打印/存库
print(answerFormated.model_dump())
print(answerFormated)
print(type(answerFormated))  # <class '__main__.AnimalArray'>

# 06 工具调用：Agent 自动执行
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from shared.llm import llm
from shared.tools import tools
from langchain.agents import create_agent

agent = create_agent(
    llm,
    tools,
    system_prompt="你是智能助手，计算问题使用calculator工具，天气查询使用get_weather工具，优先使用工具获取精准结果",
)

result = agent.invoke({
    "messages": [("user", "北京今天天气怎么样？100乘以50再加20等于多少？")]
})

print("最终回答：", result["messages"][-1].content)
# 11 Agent 快速入门
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from code.shared.llm import llm
from code.shared.tools import tools
from langchain.agents import create_agent

agent = create_agent(
    llm,
    tools,
    system_prompt="你是智能助手，优先使用工具获取精准结果",
)

result = agent.invoke({
    "messages": [("user", "我叫小明，北京今天天气怎么样？100乘以50再加20等于多少？")]
})

print(result["messages"][-1].content)
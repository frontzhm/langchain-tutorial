# 07 短期记忆：InMemorySaver
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from shared.llm import llm
from shared.tools import tools
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver

checkpointer = InMemorySaver()

agent = create_agent(
    llm,
    tools,
    checkpointer=checkpointer,
    system_prompt="精准使用工具回答用户问题",
)

config = {"configurable": {"thread_id": "user_001"}}

res1 = agent.invoke({"messages": "我叫小明，帮我算 5+3"}, config)
print("第一轮：", res1["messages"][-1].content)

res2 = agent.invoke({"messages": "我叫什么？刚才的计算结果再乘以2"}, config)
print("第二轮：", res2["messages"][-1].content)
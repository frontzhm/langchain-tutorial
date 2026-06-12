import os

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from shared.llm import llm
from shared.tools import tools
from langchain.agents import create_agent
from langgraph.checkpoint.redis import RedisSaver

# LangGraph RedisSaver 需要 Redis Stack（含 RediSearch 模块），普通 brew redis 不支持 FT._LIST
# 验证：redis-cli MODULE LIST 应能看到 search、ReJSON
REDIS_URI = os.getenv("REDIS_URI", "redis://localhost:6379")

with RedisSaver.from_conn_string(REDIS_URI) as checkpointer:
    checkpointer.setup()  # 首次使用需初始化 Redis 索引（重复调用也安全）

    agent = create_agent(
        llm,
        tools,
        checkpointer=checkpointer,
        system_prompt="精准使用工具回答用户问题",
    )

    config = {"configurable": {"thread_id": "user_001"}}

    # 第一次运行打开这里，第二次运行注释这里。
    res1 = agent.invoke({"messages": "我叫小明，帮我算 5+3"}, config)
    print("第一轮结果：", res1["messages"][-1].content)

    res2 = agent.invoke({"messages": "我叫什么？刚才的计算结果再乘以2"}, config)
    print("第二轮结果：", res2["messages"][-1].content)

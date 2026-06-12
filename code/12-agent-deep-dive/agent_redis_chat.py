import asyncio
import os
import dotenv
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from shared.llm import llm
from langchain.agents import create_agent
from langgraph.checkpoint.redis import AsyncRedisSaver
from langchain_mcp_adapters.client import MultiServerMCPClient

dotenv.load_dotenv()

REDIS_URI = os.getenv("REDIS_URI", "redis://localhost:6379")


async def main():
    client = MultiServerMCPClient(
        {
            "baidu_map": {
                "transport": "streamable_http",
                "url": f"https://mcp.map.baidu.com/mcp?ak={os.getenv('BAIDU_MAP_AK')}",
            }
        }
    )
    tools = await client.get_tools()

    async with AsyncRedisSaver.from_conn_string(REDIS_URI) as checkpointer:
        await checkpointer.setup()

        agent = create_agent(
            llm,
            tools,
            checkpointer=checkpointer,
            system_prompt="你是一个地图助手。当用户询问天气、地址、路线、地点等信息时，必须使用工具查询。如果用户问之前说过的事，从对话历史中回忆。",
        )

        thread_id = "user_001"
        config = {"configurable": {"thread_id": thread_id}}

        print(f"🤖 Agent 已启动（会话ID: {thread_id}，存档于 Redis）")
        print("输入 exit 退出，重启程序后对话历史不会丢失\n")

        while True:
            try:
                question = input("你：").strip()
                if not question:
                    continue
                if question.lower() in ("exit", "quit", "q"):
                    print("再见！（对话已存入 Redis，下次启动继续聊）")
                    break

                result = await agent.ainvoke(
                    {"messages": [("user", question)]},
                    config,
                )
                print(f"\n助手：{result['messages'][-1].content}\n")

            except KeyboardInterrupt:
                print("\n再见！（对话已存入 Redis）")
                break


if __name__ == "__main__":
    asyncio.run(main())
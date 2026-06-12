import asyncio
from langchain_mcp_adapters.client import MultiServerMCPClient
import dotenv
import os
from langchain.agents import create_agent
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from shared.llm import llm

dotenv.load_dotenv()


async def main():
    client = MultiServerMCPClient(
        {
            "baidu_map": {
                "transport": "streamable_http",
                "url": f"https://mcp.map.baidu.com/mcp?ak={os.getenv("BAIDU_MAP_AK")}",
            }
        }
    )
    tools = await client.get_tools()
    print("✅ 工具列表：", [t.name for t in tools])

    # tool = {t.name: t for t in tools}

    # result1 = await tool["map_geocode"].ainvoke({"address": "北京市朝阳区国贸中心"})
    # print(f"\n📍 国贸中心经纬度：{result1}")

    # result2 = await tool["map_reverse_geocode"].ainvoke({"location": "116.461,39.908"})
    # print(f"🏠 反查地址：{result2}")

    # 创建Agent：绑定模型、工具、系统提示

    agent = create_agent(
        llm,
        tools,
        system_prompt="你是一个地图助手。当用户询问天气、地址、路线、地点等信息时，必须使用工具查询。",
    )

    # 2. 提问，自动调度对应工具
    result = await agent.ainvoke(
        {
            "messages": [
                ("user", "北京和上海今天天气怎么样？")
            ]
        }
    )

    # print("\n===== 对话日志 =====")
    # for i, msg in enumerate(result["messages"]):
    #     content = getattr(msg, "content", str(msg))
    #     tool_calls = getattr(msg, "tool_calls", None)
    #     if tool_calls:
    #         print(f"[{i}] {type(msg).__name__}: 调用工具 {[tc['name'] for tc in tool_calls]}")
    #     elif content:
    #         print(f"[{i}] {type(msg).__name__}: {content[:100]}")
    # print("\n===== 最终回答 =====")
    print(result["messages"][-1].content)


if __name__ == "__main__":
    asyncio.run(main())

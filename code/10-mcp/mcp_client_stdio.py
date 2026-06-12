import asyncio
from pathlib import Path
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain.agents import create_agent
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from shared.llm import llm


async def main():
    client = MultiServerMCPClient({
        "math": {
            "transport": "stdio",
            "command": "python",
            "args": [str(Path(__file__).parent / "38-mcp-server-stdio.py")],
        }
    })
    tools = await client.get_tools()
    print("✅ 工具列表：", [t.name for t in tools])

    tool = {t.name: t for t in tools}
    r = await tool["add"].ainvoke({"a": 100, "b": 50})
    print(f"100 + 50 = {r}")

    agent = create_agent(
        llm,
        tools,
        system_prompt="你是数学助手，计算必须使用工具。",
    )

    result = await agent.ainvoke({
        "messages": [("user", "100乘以50再加20等于多少？")]
    })
    print(f"\nAgent 回答：{result['messages'][-1].content}")


if __name__ == "__main__":
    asyncio.run(main())
from langchain.agents import create_agent
from langchain_mcp_adapters.client import MultiServerMCPClient
from pathlib import Path
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from shared.llm import llm
import asyncio


async def get_tools():
    client = MultiServerMCPClient({
        "math": {
            "transport": "stdio",
            "command": "python",
            "args": [str(Path(__file__).parent / "products_mcp.py")],
        }
    })
    tools = await client.get_tools()
    return tools


async def main():
    tools = await get_tools()
    agent = create_agent(
        llm,
        tools=tools,
        system_prompt="""你是电商助手，遵循ReAct模式：
        1. 先推理用户需求
        2. 选择合适的工具执行操作
        3. 基于工具结果进行下一步推理
        4. 重复直到获得完整答案

        保持推理步骤简洁明了。"""
    )

    # 测试案例1：无线耳机搜索
    result1 = await agent.ainvoke({
    "messages": [{"role": "user", "content": "查找当前最受欢迎的无线耳机并检查是否有库存"}]
    })

    print("\n" + "=" * 40)
    print("📊 最终结果:")
    for msg in result1['messages']:
        if hasattr(msg, 'content'):
            print(f"{msg.__class__.__name__}: {msg.content}")
    print("=" * 40)

    print()
    print()
    # 追踪案例1的ReAct循环
    track_react_cycle(result1['messages'])

# # 详细追踪ReAct循环过程
def track_react_cycle(messages):
    print("ReAct循环步骤分析:")
    step = 1
    for i, msg in enumerate(messages):
        msg_type = msg.__class__.__name__
        if msg_type == "AIMessage" and hasattr(msg, 'tool_calls') and msg.tool_calls:
            print(f"\n🔄 步骤{step}: Reasoning + Acting")
            for tool_call in msg.tool_calls:
                print(f"   🛠️  工具调用: {tool_call['name']}({tool_call['args']})")
            step += 1
        elif msg_type == "ToolMessage":
            print(f"   📋  观察结果: {msg.content[:80]}...")
        elif msg_type == "AIMessage" and not (hasattr(msg, 'tool_calls') and msg.tool_calls):
            print(f"\n✅ 最终回答: {msg.content}")


# 追踪案例1的ReAct循环
# track_react_cycle(result1['messages'])

if __name__ == "__main__":
    asyncio.run(main())


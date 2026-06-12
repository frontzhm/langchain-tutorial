import asyncio
import dotenv
import os
from typing import Literal
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain.agents import create_agent
from langchain.agents.structured_output import ProviderStrategy
from pydantic import BaseModel, Field
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from shared.llm import llm  # 你的模型实例

dotenv.load_dotenv()

# ==============================
#  Structured Output 定义（核心组件：结构化输出）
# ==============================
class MapResponse(BaseModel):
    """地图助手的标准化输出格式"""
    answer_type: Literal["location", "weather", "route", "poi"] = Field(description="回答类型：地址/天气/路线/地点")
    content: str = Field(description="对用户问题的自然语言回答")
    data: dict | None = Field(description="查询到的结构化数据（如经纬度、路线信息）")
    tools_used: list[str] = Field(description="本次回答用到的工具名称列表")

async def main():
    # ==============================
    # 2. Tools 配置（核心组件：工具）
    # ==============================
    client = MultiServerMCPClient(
        {
            "baidu_map": {
                "transport": "streamable_http",
                "url": f"https://mcp.map.baidu.com/mcp?ak={os.getenv('BAIDU_MAP_AK')}",
            }
        }
    )
    tools = await client.get_tools()
    print("✅ 已加载工具：", [t.name for t in tools])       

    # ==============================
    # 3. 创建 Agent（整合所有核心组件）
    # ==============================
    agent = create_agent(
        # --- 核心组件：Model ---
        model=llm,
        
        # --- 核心组件：Tools ---
        tools=tools,
        
        # --- 核心组件：System Prompt ---
        system_prompt="""
你是一个专业的地图助手，必须严格遵循以下规则：
1. 当用户询问地址、路线、天气、地点信息时，必须使用提供的地图工具查询，不得编造数据。
2. 优先使用地图工具获取真实数据，再整理成自然语言回答。
3. 回答需清晰、准确，明确告知用户使用了哪些工具。
        """.strip(),
        
        # --- 核心组件：Name ---
        name="map_assistant",  # 多智能体场景下的唯一标识
        
        # --- 核心组件：Structured Output ---
        response_format=ProviderStrategy(MapResponse),  # 结构化输出策略
    )

    # ==============================
    # 4. 调用 Agent 并处理结果
    # ==============================
    result = await agent.ainvoke(
        {
            "messages": [
                ("user", "北京市朝阳区国贸中心的经纬度是多少？附近有什么咖啡馆？")
            ]
        }
    )

    # ==============================
    # 5. 解析结构化输出
    # ==============================
    final_message = result["messages"][-1]
    print("\n===== 最终自然语言回答 =====")
    print(final_message)

if __name__ == "__main__":
    asyncio.run(main())
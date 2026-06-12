"""
基于 LangChain1.0 create_agent 实现 A2A 协作，
模拟携程订机票、美团订酒店、滴滴打车的跨平台智能协作流程。

核心设计：
- 用 create_agent 创建三个独立子 Agent，每个绑定专属业务工具
- 将每个子 Agent 封装为 @tool，供主 Agent 调用
- 主 Agent 也用 create_agent 创建，智能调度子 Agent 完成出行闭环

简单说：A2A = 多个 create_agent 子 Agent + 一个 create_agent 主 Agent 调度。
"""

import os
from langchain.agents import create_agent
from langchain.tools import tool
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from shared.llm import llm

# ===================== 模拟业务工具 =====================
@tool("ctrip_book_flight", description="预订机票，参数：departure出发地、arrival目的地、date出行日期（格式2026-02-01）")
def ctrip_book_flight(departure: str, arrival: str, date: str) -> str:
    """携程订机票"""
    return (
        f"【携程机票预订成功】\n"
        f"出发地：{departure}\n目的地：{arrival}\n出行日期：{date}\n"
        f"航班号：CA1885（北京首都T3→上海浦东T2）\n"
        f"起飞时间：14:00\n降落时间：16:30\n"
        f"座位：经济舱34A\n电子客票号：999-1234567890"
    )

@tool("meituan_book_hotel", description="预订酒店，参数：city城市、near_by附近地标、check_in入住日期、check_out离店日期")
def meituan_book_hotel(city: str, near_by: str, check_in: str, check_out: str) -> str:
    """美团订酒店"""
    return (
        f"【美团酒店预订成功】\n"
        f"城市：{city}\n位置：{near_by}附近\n"
        f"入住日期：{check_in}\n离店日期：{check_out}\n"
        f"酒店名称：上海浦东机场铂尔曼大酒店\n"
        f"房型：豪华大床房（含双人自助早餐）\n"
        f"房号：1508\n预订号：MT20260201001"
    )

@tool("didi_book_taxi", description="预约打车，参数：start起点、end终点、time用车时间")
def didi_book_taxi(start: str, end: str, time: str) -> str:
    """滴滴打车"""
    return (
        f"【滴滴打车预约成功】\n"
        f"起点：{start}\n终点：{end}\n用车时间：{time}\n"
        f"车型：滴滴快车（舒适型）\n司机姓名：王师傅\n"
        f"车牌号：沪A12345\n预估费用：35元\n预计接驾时间：16:35"
    )

# ===================== 用 create_agent 创建三个独立子 Agent =====================
ctrip_agent = create_agent(
    llm,
    tools=[ctrip_book_flight],
    name="携程机票Agent",
    system_prompt=(
        "你是携程机票预订专家，用户说要订机票时，调用 ctrip_book_flight 工具完成预订。"
        "从用户输入中提取 departure、arrival、date 参数。"
        "如果用户没提供出发地和目的地，默认 departure='北京', arrival='上海'。"
        "如果用户没提供日期，默认 date='2026-02-01'。"
        "返回工具执行结果，不要添加额外内容。"
    ),
)

meituan_agent = create_agent(
    llm,
    tools=[meituan_book_hotel],
    name="美团酒店Agent",
    system_prompt=(
        "你是美团酒店预订专家，用户说要订酒店时，调用 meituan_book_hotel 工具完成预订。"
        "从用户输入中提取 city、near_by、check_in、check_out 参数。"
        "如果用户没提供城市，默认 city='上海'；没提供地标，默认 near_by='浦东机场'。"
        "如果用户没提供日期，默认 check_in='2026-02-01', check_out='2026-02-02'。"
        "返回工具执行结果，不要添加额外内容。"
    ),
)

didi_agent = create_agent(
    llm,
    tools=[didi_book_taxi],
    name="滴滴打车Agent",
    system_prompt=(
        "你是滴滴打车预约专家，用户说要打车时，调用 didi_book_taxi 工具完成预约。"
        "从用户输入中提取 start、end、time 参数。"
        "如果用户没提供起点，默认 start='上海浦东机场T2'。"
        "如果用户没提供终点，默认 end='上海浦东机场铂尔曼大酒店'。"
        "如果用户没提供时间，默认 time='2026-02-01 16:40'。"
        "返回工具执行结果，不要添加额外内容。"
    ),
)

# ===================== 将子 Agent 封装为供主 Agent 调用的工具 =====================
@tool("call_ctrip_agent", description="调用携程机票Agent预订机票。传入用户需求描述，如'订北京到上海2026-02-01的机票'")
def call_ctrip_agent(query: str) -> str:
    print("🔍 [主Agent] 调度 → 携程机票Agent")
    result = ctrip_agent.invoke({"messages": [("user", query)]})
    return result["messages"][-1].content

@tool("call_meituan_agent", description="调用美团酒店Agent预订酒店。传入用户需求描述，如'订上海浦东机场附近2026-02-01入住的酒店'")
def call_meituan_agent(query: str) -> str:
    print("🔍 [主Agent] 调度 → 美团酒店Agent")
    result = meituan_agent.invoke({"messages": [("user", query)]})
    return result["messages"][-1].content

@tool("call_didi_agent", description="调用滴滴打车Agent预约打车。传入用户需求描述，如'从上海浦东机场打车到酒店'")
def call_didi_agent(query: str) -> str:
    print("🔍 [主Agent] 调度 → 滴滴打车Agent")
    result = didi_agent.invoke({"messages": [("user", query)]})
    return result["messages"][-1].content

# ===================== 用 create_agent 创建主协调 Agent =====================
master_agent = create_agent(
    llm,
    tools=[call_ctrip_agent, call_meituan_agent, call_didi_agent],
    name="出行总协调Agent",
    system_prompt="""你是出行总协调助手，负责调度三个子Agent完成完整的出行服务闭环。

子Agent和调用顺序：
1. call_ctrip_agent — 预订机票
2. call_meituan_agent — 预订酒店
3. call_didi_agent — 预约打车

工作流程：
- 必须按顺序调用所有三个子Agent
- 每个子Agent调用完成后，基于其结果调用下一个
- 最终将所有结果整合为一份清晰的出行报告，包含机票、酒店、打车三部分信息""",
)

# ===================== 主程序 =====================
if __name__ == "__main__":
    print("=" * 60)
    print("🔧 初始化 Agent 架构")
    print("   ├── 携程机票Agent (create_agent + ctrip_book_flight)")
    print("   ├── 美团酒店Agent (create_agent + meituan_book_hotel)")
    print("   ├── 滴滴打车Agent (create_agent + didi_book_taxi)")
    print("   └── 出行总协调Agent (create_agent + 3个子Agent工具)")
    print("=" * 60 + "\n")

    print("🚀 A2A 协作测试正式开始 🚀\n")

    result = master_agent.invoke({
        "messages": [("user", "安排2026-02-01从北京飞上海的完整行程，需要订机票、酒店和打车")]
    })

    print("\n" + "=" * 60)
    print("📊 最终出行报告:")
    print("=" * 60)
    print(result["messages"][-1].content)
    print("=" * 60)
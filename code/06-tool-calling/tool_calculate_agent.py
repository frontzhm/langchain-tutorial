# from langchain.agents import create_agent
# from langchain_core.tools import tool
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# from shared.llm import llm

# # 第 1 步：定义工具
# @tool
# def cal(a: float, b: float, op: str):
#     """计算两个数的四则运算
#     :param a: 第一个数
#     :param b: 第二个数
#     :param op: 运算符，支持 + - * /
#     """
#     match op:
#         case "+":
#             return a + b

#         case "-":
#             return a - b

#         case "*":
#             return a * b

#         case "/":
#             if b == 0:
#                 raise ValueError("除数不能是0")
#             return a / b
#         case _:
#             raise ValueError(f"不支持的运算符：{op}")


# @tool
# def get_weather(city: str) -> str:
#     """查询指定城市的天气
#     :param city: 城市名，如 北京、上海
#     """
#     return f"{city} 今天晴朗，25℃"


# # 第 2 步：创建 Agent（自动循环：模型判断 → 调工具 → 再问模型）
# agent = create_agent(
#     llm,
#     tools=[cal, get_weather],
#     system_prompt="计算用 cal，天气用 get_weather",
# )

# # 第 3 步：调用，取 messages 最后一条即为最终回答
# # result 的格式
# # {
# #     "messages": [ ... ],           # 完整对话历史（必有）
# #     "structured_response": ...     # 仅配置了 response_format 时才有
# # }
# result = agent.invoke({"messages": [("user", "北京天气怎么样？100*50=?")]})
# for i, msg in enumerate(result["messages"]):
#     print(f"[{i}] {type(msg).__name__}: {msg}")
# print(result["messages"][-1].content)


from langchain.agents import create_agent
from shared.llm import llm
from shared.tools import tools


# 1. 创建Agent：绑定模型、工具、系统提示
agent = create_agent(
    llm,
    tools,
    system_prompt="你是智能助手，计算问题使用calculator工具，天气查询使用get_weather工具，优先使用工具获取精准结果",
)

# 2. 批量提问，自动调度对应工具
result = agent.invoke({
    "messages": [("user", "我叫小名，北京今天天气怎么样？100乘以50再加20等于多少？")]
})


# 3. 输出完整对话流程和最终答案
print("\n===== 完整对话日志 =====")
for idx, msg in enumerate(result["messages"]):
    print(f"[{idx}] {type(msg).__name__}: {msg.content}")

print("\n===== 最终回答 =====")
print(result["messages"][-1].content)
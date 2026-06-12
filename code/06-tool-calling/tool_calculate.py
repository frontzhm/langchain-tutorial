# from langchain_core.messages import HumanMessage, ToolMessage
# from langchain_core.tools import tool
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# from shared.llm import llm
# from shared.tools import tools

# # 第 1 步：定义工具

# # 第 2 步：绑定工具
# # bind_tools 让模型感知可用工具，invoke 时可能返回 tool_calls 而非直接文本
# llm_with_tools = llm.bind_tools(tools)

# # 第 3 步：第一轮调用 —— 模型判断是否需要工具
# # 需要工具时：content 通常为空，tool_calls 非空
# # 直接回答时：content 有文本，tool_calls 为空列表
# messages = [HumanMessage('先算 3+3，再乘以 2')]
# res = llm_with_tools.invoke(messages)

# # res 示例（需要工具时）：
# # tool_calls: [{"name": "cal", "args": {"a": 3, "b": 3, "op": "+"}, "id": "xxx"}]
# print(res)

# # 第 4 步：循环执行工具，直到模型不再返回 tool_calls（和 create_agent 内部逻辑一致）
# # messages 链：HumanMessage → AIMessage(tool_calls) → ToolMessage → AIMessage → ...
# tool_map = {t.name: t for t in tools}
# tool_calls = res.tool_calls

# while tool_calls:
#     # 把模型的 tool_call 请求放进对话历史，ToolMessage 才能通过 call_id 对应上
#     messages.append(res)
#     for tc in tool_calls:
#         tool_result = tool_map[tc["name"]].invoke(tc["args"])
#         # tool_call_id 必须和 AIMessage 里 tool_calls 的 id 一致
#         messages.append(ToolMessage(content=str(tool_result), tool_call_id=tc["id"]))

#     # 继续用 llm_with_tools，支持多轮工具调用（如「先算 3+3，再乘以 2」）
#     res = llm_with_tools.invoke(messages)
#     tool_calls = res.tool_calls

# print(res.content)

from langchain_core.messages import HumanMessage, ToolMessage
from shared.llm import llm
from shared.tools import tools

# 1. 初始化对话上下文
messages = [HumanMessage(content="先计算3+3，结果再乘以2?北京和上海天气怎么样")]
# 绑定工具
llm_with_tools = llm.bind_tools(tools)
tool_map = {t.name: t for t in tools}

# 2. 模型首次推理
# res的tool_calls是 [{"name": "cal", "args": {"a": 3, "b": 3, "op": "+"}, "id": "xxx"}]
res = llm_with_tools.invoke(messages)
tool_calls = res.tool_calls

# 3. 循环执行工具（支持多轮嵌套调用）
while tool_calls:
    # 记录模型工具调用请求到上下文
    messages.append(res)
    # 遍历执行所有工具调用
    for tc in tool_calls:
        print(f"调用工具：{tc['name']}，参数：{tc['args']}")  # 看每次调了什么
        # 执行工具逻辑
        tool_result = tool_map[tc["name"]].invoke(tc["args"])
        # 工具结果写入上下文，关联调用ID
        messages.append(ToolMessage(content=tool_result, tool_call_id=tc["id"]))
    # 二次推理：基于工具结果继续判断是否需要新一轮工具调用
    res = llm_with_tools.invoke(messages)
    tool_calls = res.tool_calls

# 输出最终整合答案
print("最终回答：", res.content)

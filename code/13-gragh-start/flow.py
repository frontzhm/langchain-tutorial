# ==================== 导入依赖 ====================
# StrOutputParser: 将 LLM 输出（AIMessage 对象）转为纯字符串
from langchain_core.output_parsers import StrOutputParser
# START / END: 图的虚拟起止节点（不是真实处理节点）
# StateGraph: LangGraph 的核心类，用于构建有状态的有向图
from langgraph.graph import START, END, StateGraph

# llm: 从本地 llm.py 导入的 ChatModel 实例（DeepSeek-V3）
from llm import llm
# TypedDict: 用于定义带类型提示的字典结构，作为图的"全局状态"
from typing import TypedDict


# ==================== 定义全局状态 State ====================
# ChatState 是整个图在节点之间传递的共享状态
# 每个节点函数接收当前 state，返回 dict 来更新 state 中对应的字段
# 运行时 ChatState 就是一个普通 dict，如 {"question": "...", "answer": "...", "q_type": "..."}
class ChatState(TypedDict):
    question: str   # 用户输入的问题
    answer: str     # 最终生成的回答
    q_type: str     # 问题分类结果：chat（闲聊）或 tech（技术）


# ==================== 定义节点函数 ====================
# 在 LangGraph 中，"节点"就是一个普通函数
# 约定：接收 state 参数，返回 dict 来部分更新 state

# 节点1：问题分类
# 调用 LLM 判断用户问题是"闲聊"还是"技术问题"
# 将分类结果写入 state["q_type"]
def classify_question(state: ChatState) -> ChatState:
    # LCEL 链：llm 生成 → StrOutputParser() 提取纯文本
    chain = llm | StrOutputParser()
    # invoke 传入字符串 prompt，LLM 返回 "chat" 或 "tech"
    res = chain.invoke(f"判断问题类型，返回 chat 或 tech：{state['question']}")
    # 只返回需要更新的字段，会自动合并到全局 state
    return {"q_type": res}


# 节点2：闲聊回复
# 当 q_type == "chat" 时走这个节点
def chat_reply(state: ChatState) -> ChatState:
    chain = llm | StrOutputParser()
    res = chain.invoke(f"友好闲聊回复：{state['question']}")
    return {"answer": res}


# 节点3：技术问题回复
# 当 q_type != "chat" 时走这个节点
def tech_reply(state: ChatState) -> ChatState:
    chain = llm | StrOutputParser()
    res = chain.invoke(f"专业简洁解答技术问题：{state['question']}")
    return {"answer": res}


# ==================== 定义条件路由 ====================
# 节点名称常量，用于 add_node / add_edge / add_conditional_edges 中引用
NODE_CLASSIFY_QUESTION = "classify_question"
NODE_CHAT_REPLY = "chat_reply"
NODE_TECH_REPLY = "tech_reply"

# path_map: 条件路由的"可能路径"映射
# key = route_by_type 函数的返回值（节点名称）
# value = 实际要跳转到的节点名称
# 这里 key 和 value 相同，表示直接跳转到对应节点
nodes = [NODE_CHAT_REPLY, NODE_TECH_REPLY]
path_map = {node: node for node in nodes}


# 路由函数：根据 state 中的 q_type 决定下一个走哪个节点
# LangGraph 会调用此函数，传入当前 state，用返回值查 path_map 确定下一节点
def route_by_type(state: ChatState) -> str:
    if state["q_type"] == "chat":
        return NODE_CHAT_REPLY
    else:
        return NODE_TECH_REPLY


# ==================== 组装并编译图 ====================
# 流程：START → classify_question → (条件分支) → chat_reply / tech_reply → END
graph = (
    StateGraph(ChatState)                              # 1. 创建图实例，指定状态类型
    .add_node(NODE_CLASSIFY_QUESTION, classify_question)  # 2. 注册节点（名称, 处理函数）
    .add_node(NODE_CHAT_REPLY, chat_reply)
    .add_node(NODE_TECH_REPLY, tech_reply)
    .add_edge(START, NODE_CLASSIFY_QUESTION)            # 3. 固定边：START → 分类节点
    .add_conditional_edges(                             # 4. 条件边：分类节点 → 根据路由函数分流
        NODE_CLASSIFY_QUESTION,                         #    源节点
        route_by_type,                                  #    路由函数
        path_map                                        #    路径映射表
    )
    .add_edge(NODE_CHAT_REPLY, END)                     # 5. 固定边：闲聊回复 → END
    .add_edge(NODE_TECH_REPLY, END)                     # 6. 固定边：技术回复 → END
    .compile()                                          # 7. 编译图，生成可执行的 Runnable
)


# ==================== 图结构可视化 ====================
mindmap = graph.get_graph()

# 方式1：ASCII 文本图，直接在终端打印
mindmap.print_ascii()

# 方式2：Mermaid 语法，可粘贴到 https://mermaid.live 在线渲染
mermaid = mindmap.draw_mermaid()
print(mermaid)

# 方式3：导出 PNG 图片保存到本地（需要安装 grandalf: pip install grandalf）
png_bytes = mindmap.draw_mermaid_png()
with open("mindmap.png", "wb") as f:
    f.write(png_bytes)


# ==================== 运行测试 ====================

# 测试1：闲聊问题
# invoke 传入初始 state（只需提供 question，其余字段由节点逐步填充）
res1 = graph.invoke({"question": "今天天气怎么样？"})
print("【闲聊问题回复】\n", res1["answer"], "\n")

# 测试2：技术问题
res2 = graph.invoke({"question": "Python 列表和元组的区别？"})
print("【技术问题回复】\n", res2["answer"])

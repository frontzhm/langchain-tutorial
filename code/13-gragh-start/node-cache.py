import operator
import time
from typing import Annotated, TypedDict

# ──────────────────────────────────────────────
# 三层缓存/持久化机制（本文件涉及全部三层）
# ──────────────────────────────────────────────
# 第一层：LLM 缓存 —— 缓存 LLM API 的响应结果
#   来源：langchain_core.caches.InMemoryCache
#   作用：相同 prompt 再次调用 LLM 时直接返回缓存，不再发 API 请求
#   设置方式：set_llm_cache(InMemoryCache()) 全局生效
#   缓存粒度：LLM 调用级别（只缓存模型返回值，节点中其他逻辑不缓存）
#
# 第二层：节点缓存 —— 缓存节点函数的完整输出
#   来源：langgraph.cache.memory.InMemoryCache（注意和第一层不是同一个类）
#   作用：相同输入状态再次进入节点时，直接返回缓存结果，函数体不执行
#   设置方式：add_node(cache_policy=CachePolicy(...)) + compile(cache=GraphCache())
#   缓存粒度：节点函数级别（包括 LLM 调用 + 数据处理等所有逻辑）
#   ⚠️ 两个条件缺一不可：cache_policy 定义"怎么缓存"，cache 提供"缓存在哪存"
#
# 第三层：检查点持久化 —— 保存图的执行状态
#   来源：langgraph.checkpoint.memory.MemorySaver
#   作用：保存/恢复图的执行状态，支持断点续跑、人工审批后继续
#   设置方式：compile(checkpointer=MemorySaver()) + invoke(..., config)
#   ⚠️ 不是缓存！不会跳过节点执行，只是让图能记住"执行到哪了"
# ──────────────────────────────────────────────

# 第一层：LLM 缓存（全局设置，对所有 LLM 调用生效）
from langchain_core.caches import InMemoryCache
from langchain_core.globals import set_llm_cache

# 第二层：节点缓存所需的存储后端
from langgraph.cache.memory import InMemoryCache as GraphCache
from langgraph.types import CachePolicy

# 第三层：检查点持久化
from langgraph.checkpoint.memory import MemorySaver

# 重试策略
from langgraph.types import RetryPolicy

# 其他导入
from langchain_core.output_parsers import StrOutputParser
from langgraph.graph import START, END, StateGraph, add_messages
from llm import llm

# 启用第一层：LLM 缓存
set_llm_cache(InMemoryCache())


class StateMessage(TypedDict):
    messages: Annotated[list, add_messages]
    listNumber: Annotated[float, operator.add]
    question: str


def answer_qs(state):
    chain = llm | StrOutputParser()
    return {"messages": [chain.invoke(state["question"])]}


def smile1(state):
    return {"listNumber": 1}


def smile2(state):
    return {"listNumber": 2}


NODE_QUESTION_QS = "answer_qs"
NODE_SMILE1 = "smile1"
NODE_SMILE2 = "smile2"

# ──────────────────────────────────────────────
# 重试策略 RetryPolicy
# ──────────────────────────────────────────────
# 当节点函数抛出异常时，LangGraph 会按策略自动重试
#
# 参数说明：
#   max_attempts      最大尝试次数（含首次执行），默认 3
#                     例如 max_attempts=3 表示最多执行 3 次（1 次正常 + 2 次重试）
#   initial_interval  首次重试前的等待秒数，默认 0.5
#   backoff_factor    退避倍数，每次重试等待时间 = 上次 × backoff_factor，默认 2.0
#                     例如 initial_interval=1.0, backoff_factor=2.0
#                     则等待序列为：1s → 2s → 4s → 8s ...
#   max_interval      最大等待秒数上限，默认 128.0
#                     退避时间不会超过此值
#   jitter            是否添加随机抖动，默认 True
#                     避免多个请求在同一时刻同时重试（惊群效应）
#   retry_on          触发重试的异常条件，默认所有 Exception
#                     可传异常类型：retry_on=ConnectionError
#                     可传异常元组：retry_on=(ConnectionError, TimeoutError)
#                     可传判断函数：retry_on=lambda e: "rate limit" in str(e)
#
# 本例配置：最多 3 次，首次等 1s，退避倍数 2（1s → 2s → 4s）
retry = RetryPolicy(max_attempts=3, initial_interval=1.0, backoff_factor=2.0)

# ──────────────────────────────────────────────
# 节点缓存策略 CachePolicy
# ──────────────────────────────────────────────
# 当相同输入状态再次进入节点时，直接返回缓存结果，跳过函数执行
#
# 参数说明：
#   ttl       缓存过期时间（秒），默认 None 表示永不过期
#             例如 ttl=60 表示缓存 60 秒后自动失效
#   key_func  缓存 key 的生成函数，默认用 pickle 序列化输入后哈希
#             一般不需要自定义，除非你想控制"什么算相同输入"
#
# ⚠️ 注意：cache_policy 只定义"怎么缓存"，还需要在 compile() 中传入
#    cache=GraphCache() 提供"缓存在哪存"，两者缺一不可！
#    只设 cache_policy 不传 cache，缓存不会生效。
cache_policy = CachePolicy(ttl=60)

graph = (
    StateGraph(StateMessage)
    # answer_qs 节点同时启用重试策略和缓存策略
    .add_node(NODE_QUESTION_QS, answer_qs, retry_policy=retry, cache_policy=cache_policy)
    .add_node(NODE_SMILE1, smile1)
    .add_node(NODE_SMILE2, smile2)

    .add_edge(START, NODE_QUESTION_QS)
    .add_edge(NODE_QUESTION_QS, NODE_SMILE1)
    .add_edge(NODE_SMILE1, NODE_SMILE2)
    .add_edge(NODE_SMILE2, END)

    # checkpointer=MemorySaver()  → 第三层：检查点持久化（保存执行状态）
    # cache=GraphCache()          → 第二层：节点缓存的存储后端（配合 cache_policy 使用）
    .compile(checkpointer=MemorySaver(), cache=GraphCache())
)

# 使用 checkpointer 时必须传入 config（包含 thread_id）
# LangGraph 依据 thread_id 区分不同会话的状态
config = {"configurable": {"thread_id": "1"}}

t1 = time.time()
print("第一次执行：")
print(graph.invoke({'question': '1+2=? 直接返回答案就行'}, config))
print(f"耗时: {time.time()-t1:.2f}s")

print("\n1111111111111111111111111111")

t2 = time.time()
print("第二次运行（利用缓存，瞬间返回）：")
print(graph.invoke({'question': '1+2=? 直接返回答案就行'}, config))
print(f"耗时: {time.time()-t2:.2f}s")

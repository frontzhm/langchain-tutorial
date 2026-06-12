# Agent 快速入门：10 分钟上手智能体

> 本文是 [LangChain 零基础入门系列](../README.md) 第 11 篇。读完这篇文章，你将能：**用 `create_agent` 创建智能体**、**让 AI 自动选择工具**、**让 Agent 记住对话历史**。

---

## 先看效果

给 AI 两个工具——计算器 + 天气查询，一句话同时问天气和数学：

```python
from langchain.agents import create_agent
from code.shared.llm import llm
from code.shared.tools import tools  # [calculator, get_weather]

agent = create_agent(
    llm,
    tools,
    system_prompt="你是智能助手，优先使用工具获取精准结果",
)

result = agent.invoke({
    "messages": [("user", "我叫小明，北京今天天气怎么样？100乘以50再加20等于多少？")]
})

print(result["messages"][-1].content)
```

输出：

```
北京今天晴朗，温度23°C。100 × 50 + 20 = 5020。
```

**AI 自己判断：** 天气问题调 `get_weather`，数学问题调 `calculator`，闲聊直接答。你不需要写任何 `if` 判断逻辑。

---

## Agent 是什么

一句话：**Agent = 大模型 + 工具 + 循环。** 大模型在循环里反复调用工具，直到完成任务。

```
用户: "北京天气 + 100×50+20"
         │
         ▼
    ┌─────────────────┐
    │  LLM 思考        │ ← 我需要查天气和算数
    │  → 调 get_weather("北京")  │
    │  → 调 calculator("100*50+20")│
    └────────┬────────┘
         │  工具返回结果
         ▼
    ┌─────────────────┐
    │  LLM 综合回答    │
    │  "北京晴，5020"  │
    └─────────────────┘
```

和普通 LLM 调用的区别：

| | 普通 LLM | Agent |
|------|------|------|
| 能调工具吗 | 否 | 是，自动判断调哪个 |
| 能多步推理吗 | 否，一次调用出结果 | 是，循环调用直到完成 |
| 能记住上下文吗 | 否，无状态 | 是，带 checkpointer 可以 |

---

## 最小可用 Agent

```python
from langchain.agents import create_agent
from langchain.tools import tool

@tool
def add(a: float, b: float) -> float:
    """两数相加"""
    return a + b

agent = create_agent(
    "openai:gpt-4",        # 模型
    tools=[add],           # 工具
    system_prompt="你是数学助手。",
)

result = agent.invoke({
    "messages": [("user", "3加5等于多少？")]
})
print(result["messages"][-1].content)  # "3加5等于8"
```

**`create_agent` 的三个必填参数：**

| 参数 | 作用 | 你可以传什么 |
|------|------|------|
| `model` | 大模型 | 字符串 `"openai:gpt-4"` 或已初始化的模型对象 |
| `tools` | 工具列表 | `@tool` 函数、MCP 工具、任何可调用对象 |
| `system_prompt` | 系统指令 | 字符串，告诉 Agent 它是什么角色 |

---

## 核心组件详解

### 1. 工具：告诉 AI 能做什么

```python
from langchain.tools import tool

@tool
def get_weather(city: str) -> str:
    """查询指定城市的天气。city 参数是城市中文名称，如"北京"."""
    # 实际项目中对接天气 API
    return f"{city}今天晴朗，温度23°C"

@tool
def calculator(expression: str) -> float:
    """计算数学表达式，如 '100*50+20'"""
    return eval(expression)
```

**关键：** 函数的 docstring 就是给大模型的"使用说明书"。写清楚参数含义和返回值，大模型才能正确调用。

本系列共享模块中已预置了两个工具，可以直接使用：

```python
from code.shared.tools import tools  # [calculator, get_weather]
```

### 2. 系统提示词：告诉 AI 怎么做事

```python
from code.shared.llm import llm
from code.shared.tools import tools

agent = create_agent(
    llm,
    tools,
    system_prompt="你是智能助手。计算问题用 calculator，天气用 get_weather。必须使用工具获取精准结果，不要凭空猜测。",
)
```

**好的 system_prompt 三要素：**
1. 角色定义："你是 XX 助手"
2. 工具使用指引："XX 情况用 XX 工具"
3. 行为约束："不要凭空猜测"、"如果不知道就说不知道"

### 3. 模型：Agent 的大脑

```python
# 方式一：字符串（最简单）
agent = create_agent("openai:gpt-4", tools=tools)

# 方式二：传入模型实例（本系列推荐）
from code.shared.llm import llm
agent = create_agent(llm, tools=tools)
```

---

## 三种调用方式

### `invoke` — 等结果，一次性返回

```python
result = agent.invoke({
    "messages": [("user", "1+1等于多少？")]
})
print(result["messages"][-1].content)
```

Agent 内部可能调了多次工具，但 `invoke` 只返回最终结果。

### `ainvoke` — 异步调用

```python
result = await agent.ainvoke({
    "messages": [("user", "北京天气怎么样？")]
})
```

MCP 工具必须用 `ainvoke`，因为 MCP 工具只支持异步。

### `stream` — 实时看 Agent 思考过程

```python
for chunk in agent.stream(
    {"messages": [("user", "查天气并计算100*50+20")]},
    stream_mode="values"
):
    msg = chunk["messages"][-1]
    if hasattr(msg, "tool_calls") and msg.tool_calls:
        print(f"调用工具: {[tc['name'] for tc in msg.tool_calls]}")
    elif msg.content:
        print(f"{msg.content}")
```

输出：

```
调用工具: ['get_weather']
调用工具: ['calculator']
北京今天晴朗，23°C。100×50+20 = 5020。
```

---

## 让 Agent 记住对话

默认 Agent 不记上下文。加上 `checkpointer` 就能记住：

```python
from langgraph.checkpoint.memory import InMemorySaver
from code.shared.llm import llm
from code.shared.tools import tools

agent = create_agent(
    llm, tools,
    checkpointer=InMemorySaver(),
    system_prompt="精准使用工具回答用户问题",
)

config = {"configurable": {"thread_id": "user_001"}}

# 第一轮
agent.invoke({"messages": "我叫小明，帮我算 5+3"}, config)
# 第二轮 —— Agent 记得"我叫小明"
result = agent.invoke({"messages": "我叫什么？刚才的结果再乘2"}, config)
print(result["messages"][-1].content)  # "你叫小明。5+3=8，8×2=16"
```

**关键参数：** `thread_id` 是会话 ID，不同用户/会话用不同 ID。

三种持久化方式：

| 方式 | 适用场景 |
|------|------|
| `InMemorySaver` | 开发测试，重启丢失 |
| `InMemorySaver` + 窗口截断 | 长对话防止超 token |
| `RedisSaver` | 生产环境持久化，重启不丢 |

---

## 实战：Redis 存档 + 无限对话

用 `RedisSaver` 替代 `InMemorySaver`，实现重启后对话不丢失：

```python
import os
from code.shared.llm import llm
from code.shared.tools import tools
from langchain.agents import create_agent
from langgraph.checkpoint.redis import RedisSaver

REDIS_URI = os.getenv("REDIS_URI", "redis://localhost:6379")

with RedisSaver.from_conn_string(REDIS_URI) as checkpointer:
    checkpointer.setup()

    agent = create_agent(
        llm,
        tools,
        checkpointer=checkpointer,
        system_prompt="你是智能助手，优先使用工具获取精准结果。如果用户问之前说过的事，从对话历史中回忆。",
    )

    thread_id = "user_001"
    config = {"configurable": {"thread_id": thread_id}}

    print(f"Agent 已启动（会话ID: {thread_id}，存档于 Redis）")

    while True:
        try:
            question = input("你：").strip()
            if not question:
                continue
            if question.lower() in ("exit", "quit", "q"):
                print("再见！（对话已存入 Redis，下次启动继续聊）")
                break

            result = agent.invoke(
                {"messages": [("user", question)]},
                config,
            )
            print(f"\n助手：{result['messages'][-1].content}\n")

        except KeyboardInterrupt:
            print("\n再见！（对话已存入 Redis）")
            break
```

效果演示：

```
# 第一次运行
你：我叫小明，帮我算 5+3
助手：5+3=8
你：exit

# 第二次运行（对话从 Redis 恢复）
你：我叫什么？刚才的结果再乘2
助手：你叫小明。5+3=8，8×2=16  ← 还记得！
```

三个关键点：
- `RedisSaver` 替代 `InMemorySaver`，数据存 Redis，重启不丢
- `thread_id` 是会话标识，同一个 ID = 同一段对话
- `while True` 无限聊，`exit` 退出

## 总结

1. Agent = 大模型 + 工具 + 循环，AI 自己判断什么时候调什么工具
2. `create_agent(model, tools, system_prompt)` 三行代码创建一个 Agent
3. 工具用 `@tool` 装饰器，docstring 就是使用说明书
4. 加 `checkpointer` 就能让 Agent 记住对话历史
5. MCP 工具用 `ainvoke`，普通工具 `invoke` 或 `ainvoke` 都行

> 官方文档：[LangChain Agents](https://docs.langchain.com/oss/python/langchain/agents)

---

## 附录 A：Agent 底层是怎么工作的？

`create_agent` 内部做的事本质上就是一个 `while` 循环——LLM 说"我需要调工具"→ 执行工具 → 结果给 LLM → LLM 说"还需要调"或"我回答完了"：

```python
llm_with_tools = llm.bind_tools(tools)
tool_map = {t.name: t for t in tools}

messages = [HumanMessage(content="1+1等于多少？")]

while True:
    res = llm_with_tools.invoke(messages)
    if not res.tool_calls:       # LLM 觉得不需要调工具了
        break                     # → 结束，返回最终回答

    messages.append(res)
    for tc in res.tool_calls:
        tool_result = tool_map[tc["name"]].invoke(tc["args"])
        messages.append(ToolMessage(content=str(tool_result), tool_call_id=tc["id"]))
        # → 把工具结果塞回对话，LLM 继续思考
```

---

## 附录 B：进阶功能速查

以下功能新手阶段不需要，需要时再回来看：

### 结构化输出

让 Agent 返回固定格式的 JSON：

```python
from pydantic import BaseModel

class Answer(BaseModel):
    summary: str
    confidence: float

agent = create_agent(llm, tools, response_format=Answer)
result = agent.invoke({"messages": [("user", "总结AI趋势")]})
print(result["structured_response"])  # Answer(summary="...", confidence=0.9)
```

### 流式输出

实时看 Agent 每一步在干什么：

```python
for chunk in agent.stream(
    {"messages": [("user", "...")]},
    stream_mode="values"
):
    last_msg = chunk["messages"][-1]
    if hasattr(last_msg, "tool_calls") and last_msg.tool_calls:
        print(f"[{t['name'] for t in last_msg.tool_calls]}")
    elif last_msg.content:
        print(f"{last_msg.content}")
```

### 多 Agent 协作

给 Agent 起名字，嵌入到更复杂的多 Agent 系统中：

```python
agent = create_agent(llm, tools, name="research_assistant")
```

### 中间件（Middleware）

在 Agent 循环中插入自定义逻辑——日志、鉴权、重试、人类审批：

```python
from langchain.agents.middleware import wrap_model_call

@wrap_model_call
def log_every_call(request, handler):
    print(f"[Agent] 第 {len(request.messages)} 条消息")
    return handler(request)

agent = create_agent(llm, tools, middleware=[log_every_call])
```

常用内置中间件：

| 中间件 | 作用 |
|------|------|
| `SummarizationMiddleware` | 对话太长时自动摘要 |
| `ModelRetryMiddleware` | 模型调用失败自动重试 |
| `ToolRetryMiddleware` | 工具调用失败自动重试 |
| `HumanInTheLoopMiddleware` | 关键操作需要人类批准 |
| `PIIMiddleware` | 自动脱敏敏感信息 |

---

## 附录 C：常见踩坑

**Q1：Agent 不调工具，直接瞎编答案**

检查 system_prompt 是否明确说了"必须使用工具"。改成 "你是 XX 助手，必须使用工具获取精准结果，不要凭空猜测"。

**Q2：`agent.invoke()` 报错 "does not support sync invocation"**

MCP 工具只支持异步。改用 `await agent.ainvoke(...)`。

**Q3：Agent 无限循环，一直调工具不停**

system_prompt 加一句："如果工具返回了足够的信息，请直接回答问题，不要再调用工具"。

**Q4：对话太长报 token 超限**

用 `InMemorySaver` + 窗口截断机制，或上 `SummarizationMiddleware`。

---

> 上一篇：[10.MCP：模型上下文协议](./10-mcp.md) | 下一篇：[12.Agent 深度实战](./12-agent-deep-dive.md)
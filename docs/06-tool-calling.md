> 本文是 [LangChain 零基础入门系列](../README.md) 第 6 篇

# 工具调用：让 LLM 使用外部工具

在大模型应用开发中，纯文本 LLM 无法解决实时计算、外部数据查询、API 交互等落地场景问题。LangChain 工具调用能力，核心是**将自定义 Python 函数、外部能力封装为大模型可识别、可自主调度的标准化工具**，让 LLM 自主判断何时调用工具、传递什么参数，最终结合工具输出结果生成精准回答。

本文将从零拆解 LangChain 工具调用的核心原理、核心组件、基础实操、手动/生产级两种实现方案、多工具调度、LCEL 整合及生产避坑规范，所有代码均可直接运行，适配 OpenAI、硅基流动等主流模型服务。

## 一、工具调用核心本质与核心概念

### 1.1 什么是 LangChain 工具（Tool）

LangChain 中的工具，本质是**可被 LLM 自主调用的外部能力载体**，是对普通 Python 函数、第三方 API、数据库查询、计算器等能力的标准化封装。

简单来说：LLM 只擅长文本推理，无法执行计算、联网查询、读写数据，工具就是弥补 LLM 能力短板的外部插件，常见工具场景：

- 基础能力：四则运算、单位换算、数据校验

- 外部查询：天气查询、知识库检索、数据库查询

- 业务交互：调用第三方 API、发送邮件、执行脚本、流程操作

### 1.2 工具调用核心运行逻辑

LangChain 工具调用的核心链路可总结为一句话：**函数标准化封装 → 模型绑定工具 → LLM 自主决策调用 → 工具执行回传结果 → LLM 整合输出答案**。

全程无需人工干预参数传递和工具触发，由模型根据用户问题自主判断是否需要调用工具。

## 二、工具调用五大核心组件

LangChain 工具调用依赖固定核心组件，各司其职，构成完整调用闭环，核心组件及作用如下：

| 核心组件 | 核心作用 |
|---|---|
| `@tool` 装饰器 | 将普通 Python 函数转为 LangChain 标准结构化工具，自动生成参数规约、工具描述 |
| 支持工具调用的 LLM | 如 DeepSeek-V3、GPT-3.5/4，具备工具决策、参数生成能力 |
| `bind_tools()` | 将工具列表绑定到模型，让 LLM 感知可用工具的能力、参数、使用场景 |
| `ToolMessage` | 标准化工具执行结果，接入对话上下文，供 LLM 二次推理 |
| Agent / AgentExecutor | 自动化完成多轮工具调用、循环推理，实现生产级闭环执行 |

## 三、工具定义与模型初始化

本系列已在 `code/shared/` 下提供了统一的基础设施，直接导入即可使用：

```python
from code.shared.llm import llm
from code.shared.tools import tools, calculator, get_weather
```

### 3.1 共享工具模块简介

`code/shared/tools.py` 提供了两个开箱即用的工具：

- **`calculator`**：四则运算工具，支持 `+`、`-`、`*`、`/` 四种运算符
- **`get_weather`**：模拟天气查询工具，支持北京、上海、广州三个城市
- **`tools`**：工具列表 `[calculator, get_weather]`，统一管理所有可用工具

### 3.2 工具绑定核心代码

```python
from code.shared.llm import llm
from code.shared.tools import tools

# 为模型绑定所有可用工具，生成具备工具调用能力的模型实例
llm_with_tools = llm.bind_tools(tools)
```

绑定后，模型推理时会自动根据用户问题判断：是否需要调用工具、调用哪个工具、传递什么参数。

---

## 四、两种工具调用实现方案（从调试到生产）

LangChain 工具调用分为**手动解析版（调试专用）**和**Agent 自动执行版（生产专用）**，适配不同开发场景。

### 4.1 方案一：手动解析工具调用（适合调试、学习原理）

手动实现「模型决策→工具执行→结果回传→多轮循环」全流程，直观理解工具调用底层逻辑，适合新手学习和问题调试。

核心规则：模型返回的 `tool_calls` 非空则需调用工具，`content` 为空；无需调用工具时 `tool_calls` 为空，`content` 为直接回答。

```python
from langchain_core.messages import HumanMessage, ToolMessage
from code.shared.llm import llm
from code.shared.tools import tools

# 1. 初始化对话上下文
messages = [HumanMessage(content="先计算3+3，结果再乘以2?北京和上海天气怎么样")]
# 绑定工具
llm_with_tools = llm.bind_tools(tools)
tool_map = {t.name: t for t in tools}

# 2. 模型首次推理
# res的tool_calls是 [{"name": "calculator", "args": {"a": 3, "b": 3, "op": "+"}, "id": "xxx"}]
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
```

### 4.2 方案二：Agent 自动执行（生产级首选）

手动写法冗余且易出错，LangChain 提供 `create_agent` 快速构建智能 Agent，**自动完成多轮工具调用、上下文管理、循环推理**，是企业开发标准方案。

```python
from langchain.agents import create_agent
from code.shared.llm import llm
from code.shared.tools import tools

# 1. 创建Agent：绑定模型、工具、系统提示
agent = create_agent(
    llm,
    tools,
    system_prompt="你是智能助手，计算问题使用calculator工具，天气查询使用get_weather工具，优先使用工具获取精准结果",
)

# 2. 批量提问，自动调度对应工具
result = agent.invoke({
    "messages": [("user", "北京今天天气怎么样？100乘以50再加20等于多少？")]
})

# 3. 输出完整对话流程和最终答案
print("\n===== 完整对话日志 =====")
for idx, msg in enumerate(result["messages"]):
    print(f"[{idx}] {type(msg).__name__}: {msg.content}")

print("\n===== 最终回答 =====")
print(result["messages"][-1].content)
```

---

## 五、总结

1. LangChain 工具调用的核心是**标准化封装 + 模型绑定 + 智能调度**，`@tool` 装饰器实现 Python 函数到大模型可识别工具的协议转换；

2. 手动解析方案适合原理学习与调试，Agent 自动执行是生产环境首选，大幅简化多轮工具调用逻辑；

3. 工具描述、类型注解、异常处理是保障工具稳定调用的三大核心规范。

---

| ← [上一篇：LCEL Chain：构建 AI 流水线](./05-chain.md) | [下一篇：短期记忆实战](./07-memory.md) → |
|:--|:--|
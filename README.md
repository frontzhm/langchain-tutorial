# LangChain 零基础入门系列

从零开始，用 12 篇文章系统掌握 LangChain 核心开发能力。每篇聚焦一个主题，附带可运行代码，边学边练。

## 学习路线

```
第 1 篇：快速开始            ← 从这里出发，5 分钟跑通第一次调用
    ↓
第 2 篇：工业级调用           ← 从 Demo 到可交付的工程代码
    ↓
第 3 篇：提示词模板与调用方式   ← 学会拼 Prompt 和三种调用方式
    ↓
第 4 篇：输出解析器           ← 把模型回复变成结构化数据
    ↓
第 5 篇：LCEL Chain          ← 用管道符串联 AI 流水线
    ↓
第 6 篇：工具调用             ← 让 LLM 使用外部工具
    ↓
第 7 篇：短期记忆             ← 让对话记住上下文
    ↓
第 8 篇：向量模型与向量数据库   ← 文本变成数字，语义搜索的基础
    ↓
第 9 篇：RAG 实战            ← 搭建私有知识库问答系统
    ↓
第 10 篇：MCP 协议           ← 工具标准化的 USB 接口
    ↓
第 11 篇：Agent 快速入门      ← 大模型 + 工具 + 循环 = 智能体
    ↓
第 12 篇：Agent 深度实战      ← ReAct、中间件、多 Agent 协作
```

## 系列目录

| 序号 | 标题 | 核心收获 |
|------|------|----------|
| 01 | [快速开始：LangChain 调用各大模型](./docs/01-quickstart.md) | 跑通第一次调用，搞清模型/服务商/兼容标准 |
| 02 | [从 Demo 到企业级：工业级调用](./docs/02-production.md) | 配置外置、分层、日志、重试、流式输出 |
| 03 | [提示词模板与调用方式](./docs/03-prompt-and-invoke.md) | `ChatPromptTemplate` + `invoke`/`stream`/`batch` |
| 04 | [输出解析器](./docs/04-output-parser.md) | 把 `AIMessage` 转成 `str`/`dict`/Pydantic 对象 |
| 05 | [LCEL Chain：构建 AI 流水线](./docs/05-chain.md) | `|` 管道符串联组件，串行/并行/分支/透传 |
| 06 | [工具调用](./docs/06-tool-calling.md) | `@tool` 封装 + `bind_tools` + Agent 自动调度 |
| 07 | [短期记忆实战](./docs/07-memory.md) | `checkpointer` + `thread_id` + Redis 持久化 |
| 08 | [向量模型与向量数据库](./docs/08-vector.md) | Embedding、余弦相似度、Chroma 本地向量库 |
| 09 | [RAG：检索增强生成](./docs/09-rag.md) | 加载→切分→向量化→存库→检索→生成 |
| 10 | [MCP：模型上下文协议](./docs/10-mcp.md) | 用别人的 MCP Server、自己写 MCP Server |
| 11 | [Agent 快速入门](./docs/11-agent-quickstart.md) | `create_agent` 三行代码创建智能体 |
| 12 | [Agent 深度实战](./docs/12-agent-deep-dive.md) | ReAct 循环、中间件、多 Agent 协作 |

## 环境准备

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置环境变量

复制 `.env.example` 为 `.env`，填入你的 API 密钥：

```bash
cp .env.example .env
```

需要两个服务商：

- **硅基流动**：用于文本对话模型（DeepSeek-V3 等）。注册地址：https://cloud.siliconflow.cn/
- **阿里云百炼**：用于向量模型（text-embedding-v4）。注册地址：https://bailian.console.aliyun.com/

### 3. 运行示例

每篇文章对应的代码在 `code/` 目录下，可直接运行：

```bash
python code/01-quickstart/hello.py
```

## 共享模块

`code/shared/` 目录提供了本系列通用的基础设施：

- `llm.py` — 统一的大模型和向量模型初始化
- `tools.py` — 计算器和天气查询工具

后续章节的代码示例默认从 `code/shared` 导入这些模块。

## 适合谁

- 想入门 AI 应用开发的 Python 开发者
- 需要快速搭建 LLM 原型的工程师
- 想系统了解 LangChain 生态的技术负责人

## 前置要求

- Python 3.10+
- 基本的 Python 编程能力
- 一个能访问大模型 API 的网络环境
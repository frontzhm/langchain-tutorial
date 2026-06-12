import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from shared.llm import llm
from shared.tools import tools
from langchain.agents import create_agent
from langchain.agents.middleware import wrap_model_call
from langgraph.checkpoint.memory import InMemorySaver

KEEP_ROUNDS = 3  # 窗口截断：只保留最近 N 轮 user 提问（含当前这轮）


@wrap_model_call
def trim_window(request, handler):
    messages = request.messages
    human_idxs = [i for i, m in enumerate(messages) if m.type == "human"]
    if len(human_idxs) > KEEP_ROUNDS:
        start = human_idxs[-KEEP_ROUNDS]
        messages = messages[start:]
        # 调试：看实际发给模型的 user 消息（注释掉即可）
        kept = [m.content for m in messages if m.type == "human"]
        print(f"[截断] 保留 {len(kept)} 轮 user 消息 → {kept}")
    return handler(request.override(messages=messages))


# 初始化内存记忆 。“内存存档器”
checkpointer = InMemorySaver()

# 4. 创建带记忆的Agent
agent = create_agent(
    llm,
    tools,
    checkpointer=checkpointer,  # 开启短期记忆（核心关键，须用关键字传参）
    middleware=[trim_window],  # 发给模型前截断，避免超长上下文
    system_prompt="精准使用工具回答用户问题；同时记住用户在对话中提到的姓名、喜好等信息",
)

# 5. 会话配置：固定thread_id，保持对话记忆
config = {"configurable": {"thread_id": "user_001"}}


res = agent.invoke({"messages": "我叫小明，帮我算 5+3，我是一名数学老师"}, config)
print("第一轮结果：", res["messages"][-1].content)

res = agent.invoke({"messages": "我喜欢打乒乓球"}, config)
print("第二轮结果：", res["messages"][-1].content)

res = agent.invoke({"messages": "我喜欢钓鱼"}, config)
print("第三轮结果：", res["messages"][-1].content)

# 第四轮结果： 根据我们之前的对话，您提到了喜欢 **打乒乓球** 和 **钓鱼**，这些都是您的兴趣爱好。  
# 不过，您还没有提到过您的职业信息，所以我暂时不知道您是从事什么工作的。如果您愿意分享一下，我会记住的！ 😊
res = agent.invoke({"messages": "我喜欢什么？我的职业是什么？"}, config)
print("第四轮结果：", res["messages"][-1].content)
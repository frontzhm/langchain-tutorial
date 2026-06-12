import asyncio
import os
import dotenv
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from shared.llm import llm
from langchain.agents import create_agent
from langchain.tools import tool
from langchain.embeddings import init_embeddings
from langchain_chroma import Chroma
from langchain_text_splitters import CharacterTextSplitter
from langgraph.checkpoint.redis import AsyncRedisSaver
from langchain_mcp_adapters.client import MultiServerMCPClient

dotenv.load_dotenv()

REDIS_URI = os.getenv("REDIS_URI", "redis://localhost:6379")

# ===================== 初始化知识库 =====================
os.environ["OPENAI_API_KEY"] = os.getenv("DASHSCOPE_API_KEY")
os.environ["OPENAI_BASE_URL"] = os.getenv("DASHSCOPE_BASE_URL")

embedding = init_embeddings(
    "openai:text-embedding-v4",
    dimensions=1024,
    check_embedding_ctx_length=False,
)

origin_docs = [
    "小猫是典型的肉食动物，日常喜欢吃鱼和老鼠，体内需要牛磺酸维持视力。",
    "猫咪属于家养宠物，性格温顺，喜欢晒太阳、睡觉，睡眠时间占全天大部分时间。",
    "狗狗是杂食动物，忠诚度高，常作为伴侣宠物，适合陪伴人类。",
    "金毛犬性格友善、智商高，非常适合作为家庭陪伴犬。",
]

text_splitter = CharacterTextSplitter(chunk_size=100, chunk_overlap=20)
split_docs = text_splitter.create_documents(origin_docs)

vector_db = Chroma.from_documents(
    documents=split_docs,
    embedding=embedding,
    persist_directory="./chroma_db",
)
print("✅ 知识库已就绪\n")

# ===================== 将知识库封装为工具 =====================
@tool
def search_knowledge_base(query: str) -> str:
    """搜索本地知识库，获取宠物、动物相关的知识。"""
    results = vector_db.similarity_search(query, k=2)
    if not results:
        return "知识库中未找到相关信息。"
    return "\n".join(f"{i}. {doc.page_content}" for i, doc in enumerate(results, 1))


async def main():
    client = MultiServerMCPClient(
        {
            "baidu_map": {
                "transport": "streamable_http",
                "url": f"https://mcp.map.baidu.com/mcp?ak={os.getenv('BAIDU_MAP_AK')}",
            }
        }
    )
    mcp_tools = await client.get_tools()

    async with AsyncRedisSaver.from_conn_string(REDIS_URI) as checkpointer:
        await checkpointer.setup()

        agent = create_agent(
            llm,
            tools=[search_knowledge_base] + mcp_tools,
            checkpointer=checkpointer,
            system_prompt="你是一个助手，可以使用地图工具查询地点信息，也可以搜索本地知识库获取宠物相关知识。",
        )

        thread_id = "user_001"
        config = {"configurable": {"thread_id": thread_id}}

        print(f"🤖 Agent 已启动（会话ID: {thread_id}，存档于 Redis）")
        print("输入 exit 退出\n")

        while True:
            try:
                question = input("你：").strip()
                if not question:
                    continue
                if question.lower() in ("exit", "quit", "q"):
                    print("再见！")
                    break

                result = await agent.ainvoke(
                    {"messages": [("user", question)]},
                    config,
                )
                print(f"\n助手：{result['messages'][-1].content}\n")

            except KeyboardInterrupt:
                print("\n再见！")
                break


if __name__ == "__main__":
    asyncio.run(main())
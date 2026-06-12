import os
from dotenv import load_dotenv
from langchain.embeddings import init_embeddings

# 加载环境变量
load_dotenv()

# 映射OpenAI标准环境变量，适配LangChain
os.environ["OPENAI_API_KEY"] = os.getenv("DASHSCOPE_API_KEY")
os.environ["OPENAI_BASE_URL"] = os.getenv("DASHSCOPE_BASE_URL")

# 初始化向量模型
text_embedding = init_embeddings(
    "openai:text-embedding-v4",
    dimensions=1024,
    check_embedding_ctx_length=False,  # 百炼必填参数
)

# 1. 单条文本（用户检索提问）
query_vec = text_embedding.embed_query("小猫喜欢吃鱼")
print(f"单条向量维度：{len(query_vec)}")
print(f"向量前5位数值：{query_vec[:5]}\n")

# 2. 批量文本（知识库文档入库）
doc_list = [
    "小猫是一种肉食动物，喜欢吃鱼和老鼠。",
    "狗是杂食动物，也吃狗粮。",
    "鱼富含蛋白质和牛磺酸。",
]
docs_vec = text_embedding.embed_documents(doc_list)
print(f"批量向量总数：{len(docs_vec)}")
print(f"单条文档向量维度：{len(docs_vec[0])}")
print(f"第一条文档向量前5位：{docs_vec[0][:5]}")
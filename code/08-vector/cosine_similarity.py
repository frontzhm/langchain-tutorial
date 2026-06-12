import numpy as np
import os

from dotenv import load_dotenv
from langchain.embeddings import init_embeddings

load_dotenv()

# init_embeddings 读 OPENAI_* 环境变量，把百炼配置映射过去（同 init_chat_model 思路）
os.environ["OPENAI_API_KEY"] = os.getenv("DASHSCOPE_API_KEY")
os.environ["OPENAI_BASE_URL"] = os.getenv("DASHSCOPE_BASE_URL")

embedding = init_embeddings(
    "openai:text-embedding-v4",
    dimensions=1024,
    # 百炼兼容接口要传原始文本，不能先 tiktoken 分词
    check_embedding_ctx_length=False,
)


def cosine_similarity(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


# 测试三组文本向量
v1 = embedding.embed_query("小猫喜欢吃鱼")
v2 = embedding.embed_query("猫咪爱吃鱼")
v3 = embedding.embed_query("今天股市大涨")

print(f"相似文本相似度：{cosine_similarity(v1, v2):.2f}")  # 约0.85+
print(f"无关文本相似度：{cosine_similarity(v1, v3):.2f}")  # 约0.2左右

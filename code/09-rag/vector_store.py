
from langchain_redis import RedisConfig, RedisVectorStore
from redisvl.index import SearchIndex
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from shared.llm import text_embedding

from langchain_core.documents import Document

texts = [
    "我喜欢吃苹果",
    "苹果是我最喜欢吃的水果",
    "我喜欢用苹果手机",
]
# 生成向量
embeddings = text_embedding.embed_documents(texts)

# 包装为 Document 对象
docs = [
    Document(
        page_content=t,
        metadata={"segment_id": str(i)}
    )
    for i, t in enumerate(texts, 1)
]




INDEX_NAME = "newsgroups"
REDIS_URL = "redis://localhost:6379"

# 清空历史向量数据（测试/教学必加，防止重复数据）
try:
    SearchIndex.from_existing(name=INDEX_NAME, redis_url=REDIS_URL).delete(drop=True)
    print("旧索引已清理")
except Exception:
    print("暂无历史索引")

# 创建向量库索引
vector_store = RedisVectorStore(text_embedding, config=RedisConfig(index_name=INDEX_NAME, redis_url=REDIS_URL))
# 向向量库写入文档
ids = vector_store.add_documents(docs)

print(f"已存储 {len(ids)} 条记录，ID: {ids}")
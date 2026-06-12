import os
from http import HTTPStatus

from dashscope import TextEmbedding
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("DASHSCOPE_API_KEY")

# 用户提问 → 用 query
query_vec = TextEmbedding.call(
    model="text-embedding-v4",
    input="小猫喜欢吃什么？",
    text_type="query",
    dimension=1024,
    api_key=api_key,
)

# 知识库文档 → 用 document
doc_vec = TextEmbedding.call(
    model="text-embedding-v4",
    input=[
        "小猫是一种肉食动物，喜欢吃鱼和老鼠。",
        "狗是杂食动物，也吃狗粮。",
        "鱼富含蛋白质和 taurine。",
    ],
    text_type="document",
    dimension=1024,
    api_key=api_key,
)

for resp in (query_vec, doc_vec):
    if resp.status_code != HTTPStatus.OK:
        raise RuntimeError(resp.message)
    print(len(resp.output["embeddings"][0]["embedding"]))
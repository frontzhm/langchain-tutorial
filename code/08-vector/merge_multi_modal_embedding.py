import os
from http import HTTPStatus

from dashscope import MultiModalEmbedding
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("DASHSCOPE_API_KEY")

# tongyi-embedding-vision-plus 只支持独立向量；融合用 qwen3-vl-embedding + enable_fusion
resp = MultiModalEmbedding.call(
    model="qwen3-vl-embedding",
    api_key=api_key,
    input=[
        {"text": "一只橘猫在晒太阳"},
        {"image": "https://dashscope.oss-cn-beijing.aliyuncs.com/images/256_1.png"},
    ],
    enable_fusion=True,  # 图文融合为 1 个向量
    dimension=1024,
)

if resp.status_code != HTTPStatus.OK:
    raise RuntimeError(f"{resp.code}: {resp.message}")

# [
#   {"embedding": [0.01, -0.02, ..., 0.03], ...}  ← 只有这一条
# ]
vec = resp.output["embeddings"][0]["embedding"]
print(len(vec))  # 1 个融合向量，1024 维
print(vec[:5])

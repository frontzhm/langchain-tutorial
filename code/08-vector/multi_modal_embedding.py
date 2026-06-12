import os
from http import HTTPStatus

from dashscope import MultiModalEmbedding
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("DASHSCOPE_API_KEY")

resp = MultiModalEmbedding.call(
    model="tongyi-embedding-vision-plus",
    api_key=api_key,
    # 图文各自单独生成向量
    input=[
        {"text": "一只橘猫在晒太阳"},
        {"image": "https://dashscope.oss-cn-beijing.aliyuncs.com/images/256_1.png"},
    ],
    dimension=1024,
)

if resp.status_code != HTTPStatus.OK:
    raise RuntimeError(f"{resp.code}: {resp.message}")

for i, item in enumerate(resp.output["embeddings"]):
    print(i, len(item["embedding"]))  # 0→文本向量 1→图片向量 # 长度都是1024

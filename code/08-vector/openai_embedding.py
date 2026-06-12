import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    api_key=os.getenv("DASHSCOPE_API_KEY") or os.getenv("DASHSCOPE_KEY"),
    base_url=os.getenv(
        "DASHSCOPE_BASE_URL",
        "https://dashscope.aliyuncs.com/compatible-mode/v1",
    ),
)

completion = client.embeddings.create(
    model="text-embedding-v4",
    input="衣服的质量杠杠的，很漂亮，不枉我等了这么久啊，喜欢，以后还来这里买",
    dimensions=1024,       # v3/v4 支持指定维度
    encoding_format="float",
)

vec = completion.data[0].embedding
print(len(vec), vec[:5])
# 01 快速开始：ChatOpenAI 调用大模型
import os
import sys
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("SILICON_API_KEY")
base_url = os.getenv("SILICON_BASE_URL", "https://api.siliconflow.cn/v1")

if not api_key:
    sys.exit("请先配置 .env 文件中的 SILICON_API_KEY")

from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    api_key=api_key,
    base_url=base_url,
    model="deepseek-ai/DeepSeek-V3",
    temperature=0.7,
)

print(llm.invoke("用一句话介绍你自己").content)
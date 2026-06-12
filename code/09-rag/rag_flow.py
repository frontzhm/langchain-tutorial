# import os
# from pathlib import Path
# from langchain_core.runnables import RunnablePassthrough
# from langchain_core.prompts import ChatPromptTemplate
# from langchain_text_splitters import RecursiveCharacterTextSplitter
# from langchain_redis import RedisConfig, RedisVectorStore
# from redisvl.index import SearchIndex
# # Word 文档加载器
# from langchain_community.document_loaders import Docx2txtLoader
# # 导入你的大模型 & 嵌入模型
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# from shared.llm import llm, text_embedding

# # ===================== 配置项（统一管理，方便修改）=====================
# # Redis Stack 连接 & 向量索引名（需 RediSearch 模块，普通 redis 不支持）
# # 启动：docker run -d --name redis-stack -p 6379:6379 redis/redis-stack-server:latest
# # 验证：redis-cli MODULE LIST  应能看到 search、ReJSON
# REDIS_URL = os.getenv("REDIS_URI", "redis://localhost:6379")
# VECTOR_INDEX_NAME = "alibaba_java"
# # 文档路径
# DOC_FILE_PATH = Path(__file__).parent / "assets" / "alibaba-java.docx"
# # 分片参数
# CHUNK_SIZE = 1000
# CHUNK_OVERLAP = 100
# # 检索返回条数
# RETRIEVE_K = 2
# # ====================================================================

# # 提示词模板（修复结构，补齐 human 占位符，RAG 标准格式）
# system_prompt = """
# 请使用以下提供的文本内容来回答问题。仅使用提供的文本信息，
# 如果文本中没有相关信息，请回答"抱歉，提供的文本中没有这个信息"。

# 文本内容：
# {context}
# """

# # 构建对话提示词
# prompt = ChatPromptTemplate.from_messages([
#     ("system", system_prompt),
#     ("human", "{question}")
# ])

# # 1. 加载 Word 文档
# print("=== 开始加载文档 ===")
# loader = Docx2txtLoader(file_path=str(DOC_FILE_PATH))
# doc_list = loader.load()
# print(f"原始文档片段数：{len(doc_list)}")

# # 2. 文档分片
# print("=== 开始文本分片 ===")
# text_splitter = RecursiveCharacterTextSplitter(
#     chunk_size=CHUNK_SIZE,
#     chunk_overlap=CHUNK_OVERLAP,
#     length_function=len
# )
# split_docs = text_splitter.split_documents(doc_list)
# print(f"分片后文档块数：{len(split_docs)}")

# # 3. 清空历史向量数据（测试/教学必加，防止重复数据）
# print("=== 清理历史向量索引 ===")
# try:
#     SearchIndex.from_existing(
#         name=VECTOR_INDEX_NAME,
#         redis_url=REDIS_URL,
#     ).delete(drop=True)
#     print("旧索引清理完成")
# except Exception:
#     print("暂无历史索引，跳过清理")

# # 4. 文档向量化并存入 Redis Stack 向量库
# print("=== 文档向量化并写入 Redis Stack ===")
# redis_config = RedisConfig(
#     index_name=VECTOR_INDEX_NAME,
#     redis_url=REDIS_URL,
# )
# vector_store = RedisVectorStore.from_documents(
#     documents=split_docs,
#     embedding=text_embedding,
#     config=redis_config,
# )

# # 5. 构建检索器
# retriever = vector_store.as_retriever(search_kwargs={"k": RETRIEVE_K})

# # 6. 组装标准 RAG 链路
# rag_chain = (
#     {"context": retriever, "question": RunnablePassthrough()}
#     | prompt
#     | llm
# )

# # 7. 执行问答
# if __name__ == "__main__":
#     print("\n=== 开始 RAG 问答 ===")
#     question = "00000和A0001分别是什么意思"
#     # 修复：invoke 必须传入字典格式
#     result = rag_chain.invoke(question)

#     print(f"\n【用户问题】：{question}")
#     print(f"【回答结果】：{result.content}")
import os
from pathlib import Path
from langchain_core.runnables import RunnablePassthrough
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_redis import RedisConfig, RedisVectorStore
from redisvl.index import SearchIndex
from langchain_community.document_loaders import Docx2txtLoader
from shared.llm import llm, text_embedding

# ========== 配置 ==========
REDIS_URL = os.getenv("REDIS_URI", "redis://localhost:6379")
VECTOR_INDEX_NAME = "alibaba_java"
DOC_FILE_PATH = Path(__file__).parent / "assets" / "alibaba-java.docx"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 100
RETRIEVE_K = 2

# ========== Prompt 模板 ==========
system_prompt = """
请使用以下提供的文本内容来回答问题。仅使用提供的文本信息，
如果文本中没有相关信息，请回答"抱歉，提供的文本中没有这个信息"。

文本内容：
{context}
"""
prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", "{question}")
])

# ========== 1. 加载文档 ==========
loader = Docx2txtLoader(file_path=str(DOC_FILE_PATH))
doc_list = loader.load()
print(f"加载文档：{len(doc_list)} 个片段")

# ========== 2. 文本分片 ==========
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP, length_function=len
)
split_docs = text_splitter.split_documents(doc_list)
print(f"分片后：{len(split_docs)} 个文本块")

# ========== 3. 清理旧索引 ==========
try:
    SearchIndex.from_existing(name=VECTOR_INDEX_NAME, redis_url=REDIS_URL).delete(drop=True)
except Exception:
    pass

# ========== 4. 向量化 + 存入 Redis ==========
redis_config = RedisConfig(index_name=VECTOR_INDEX_NAME, redis_url=REDIS_URL)
vector_store = RedisVectorStore.from_documents(
    documents=split_docs, embedding=text_embedding, config=redis_config
)

# ========== 5. 构建检索器 ==========
retriever = vector_store.as_retriever(search_kwargs={"k": RETRIEVE_K})
# retriever 内部自动将问题转向量 → Redis 相似度搜索 → 返回最相关文本块

# ========== 6. 组装 RAG 链路 ==========
rag_chain = (
    {"context": retriever, "question": RunnablePassthrough()}
    | prompt
    | llm
)

# ========== 7. 问答 ==========
if __name__ == "__main__":
    question = "00000和A0001分别是什么意思"
    result = rag_chain.invoke(question)
    print(f"\n【问题】{question}")
    print(f"【答案】{result.content}")
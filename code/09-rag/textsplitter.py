import time

from langchain_community.document_loaders import TextLoader

# from langchain_text_loaders import TextLoader
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter

file_path = Path(__file__).parent / "assets" / "sample.txt"


# TextLoader
loader = TextLoader(file_path=file_path)


doc_list = loader.load()  # 返回List[Document]

text_splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=20, length_function=len)
splitter_documents = text_splitter.split_documents(doc_list)


# 输出分割后的文档信息
print(f"分割文档数量：{len(splitter_documents)}")

for splitter_document in splitter_documents:
    print(f"文档片段：{splitter_document.page_content}")
    print(f"文档片段大小：{len(splitter_document.page_content)}, 文档元数据：{splitter_document.metadata}")


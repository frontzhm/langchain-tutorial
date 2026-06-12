import time

from langchain_community.document_loaders import TextLoader

# from langchain_text_loaders import TextLoader
from pathlib import Path

from langchain_docling.loader import DoclingLoader


file_path = Path(__file__).parent / "assets" / "sample.txt"

# 普通读文本
start = time.perf_counter()
text = file_path.read_text(encoding="utf-8")
print(text[0:30])
print(f"read_text 耗时: {time.perf_counter() - start:.3f}s")  # ~0.000s


# TextLoader
start = time.perf_counter()
loader = TextLoader(file_path=file_path)


doc_list = loader.load()  # 返回List[Document]
print(doc_list[0].page_content[0:30])
print(f"TextLoader 耗时: {time.perf_counter() - start:.3f}s")  # 0.01s


start = time.perf_counter()
# DoclingLoader
loader = DoclingLoader(file_path=str(file_path))  # 更耗时
doc_list = loader.load()
print(doc_list[0].page_content[0:30])
print(f"DoclingLoader 耗时: {time.perf_counter() - start:.3f}s")  # 2.2s

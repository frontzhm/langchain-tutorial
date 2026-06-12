import time

from langchain_community.document_loaders import PyPDFLoader

from pathlib import Path

# DoclingLoader 对 sample.pdf 当前解析会失败，此处用 PyPDFLoader


file_path = Path(__file__).parent / "assets" / "sample.pdf"


# PyPDFLoader
loader = PyPDFLoader(
    file_path=str(file_path),
    extraction_mode="plain",  # plain 提取文本；layout 按布局提取
)
start = time.perf_counter()
doc_list = loader.load()  # 返回List[Document]，每页一个 Document
print(f"PyPDFLoader 耗时: {time.perf_counter() - start:.3f}s")  # ~1.6s
print(doc_list[0].page_content[:30])


# DoclingLoader 对复杂 PDF 可能失败，需 docling 完整依赖
# loader = DoclingLoader(file_path=str(file_path))
# start = time.perf_counter()
# doc_list = loader.load()
# print(f"DoclingLoader 耗时: {time.perf_counter() - start:.3f}s")
# print(doc_list[0].page_content[:30])

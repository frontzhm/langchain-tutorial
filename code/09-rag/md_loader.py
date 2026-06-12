import time

from langchain_community.document_loaders import UnstructuredMarkdownLoader

from pathlib import Path

from langchain_docling.loader import DoclingLoader


file_path = Path(__file__).parent / "assets" / "sample.md"


# read_text
start = time.perf_counter()
text = file_path.read_text(encoding="utf-8")
print(text[:30])
print(f"read_text 耗时: {time.perf_counter() - start:.3f}s")  # ~0.000s


# UnstructuredMarkdownLoader
loader = UnstructuredMarkdownLoader(
    file_path=str(file_path),
    mode="single",  # single 返回单个 Document；elements 按标题切分
)
start = time.perf_counter()
doc_list = loader.load()  # 返回List[Document]
print(f"UnstructuredMarkdownLoader 耗时: {time.perf_counter() - start:.3f}s")  # ~2.2s
print(doc_list[0].page_content[:30])


# DoclingLoader
loader = DoclingLoader(file_path=str(file_path))
start = time.perf_counter()
doc_list = loader.load()  # 返回List[Document]
print(f"DoclingLoader 耗时: {time.perf_counter() - start:.3f}s")  # ~0.25s
print(doc_list[0].page_content[:30])

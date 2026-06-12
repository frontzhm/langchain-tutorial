import time

from langchain_community.document_loaders.csv_loader import CSVLoader

from pathlib import Path

from langchain_docling.loader import DoclingLoader


file_path = Path(__file__).parent / "assets" / "sample.csv"


# read_text
start = time.perf_counter()
text = file_path.read_text(encoding="utf-8")
print(text[:30])
print(f"read_text 耗时: {time.perf_counter() - start:.3f}s")  # ~0.000s


# CSVLoader
loader = CSVLoader(file_path=str(file_path))
start = time.perf_counter()
doc_list = loader.load()  # 返回List[Document]
print(f"CSVLoader 耗时: {time.perf_counter() - start:.3f}s")  # ~0.001s
print(doc_list)


# DoclingLoader
loader = DoclingLoader(file_path=str(file_path))
start = time.perf_counter()
doc_list = loader.load()  # 返回List[Document]
print(f"DoclingLoader 耗时: {time.perf_counter() - start:.3f}s")  # ~0.06s
print(doc_list[0].page_content[:30])

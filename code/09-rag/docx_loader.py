import time

from langchain_community.document_loaders import UnstructuredWordDocumentLoader

from pathlib import Path

from langchain_docling.loader import DoclingLoader


# .doc 旧格式需系统安装 LibreOffice(soffice)；.docx 用 python-docx 即可
file_path = Path(__file__).parent / "assets" / "Doc21.docx"


loader = UnstructuredWordDocumentLoader(file_path=file_path)
start = time.perf_counter()
doc_list = loader.load()
print(f"UnstructuredWordDocumentLoader 耗时: {time.perf_counter() - start:.3f}s")
print(doc_list[0].page_content[0:30]) #  1.778s


# DoclingLoader
loader = DoclingLoader(file_path=str(file_path)) 
start = time.perf_counter()
doc_list = loader.load()  # 返回List[Document]
print(f"DoclingLoader 耗时: {time.perf_counter() - start:.3f}s")  # 0.045s
print(doc_list[0].page_content[0:30])

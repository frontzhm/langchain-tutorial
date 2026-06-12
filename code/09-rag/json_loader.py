import json
import time

from langchain_community.document_loaders import JSONLoader

from pathlib import Path

# pip install jq


file_path = Path(__file__).parent / "assets" / "sample.json"


# json.loads
start = time.perf_counter()
data = json.loads(file_path.read_text(encoding="utf-8"))
print(str(data)[:30])
print(f"json.loads 耗时: {time.perf_counter() - start:.3f}s")  # ~0.000s


# JSONLoader
loader = JSONLoader(
    file_path=str(file_path),
    jq_schema=".",  # 提取所有字段
    text_content=False,
)
start = time.perf_counter()
doc_list = loader.load()  # 返回List[Document]
print(f"JSONLoader 耗时: {time.perf_counter() - start:.3f}s")  # ~1.1s
print(str(doc_list[0].page_content)[:30])


# DoclingLoader 不支持 json 格式

from pathlib import Path

from langchain_docling.loader import DoclingLoader
# import warnings
# warnings.filterwarnings("ignore")

ASSETS_DIR = Path(__file__).parent / "assets"
PREVIEW_LEN = 30

document_list = []

# loader = DoclingLoader(file_path=str(ASSETS_DIR/"sample.txt"))
# loader = DoclingLoader(file_path=str(ASSETS_DIR/"alibaba-more.docx"))
# loader = DoclingLoader(file_path=str(ASSETS_DIR/"sample.csv"))
# loader = DoclingLoader(file_path=str(ASSETS_DIR/"sample.md"))
# loader = DoclingLoader(file_path=str(ASSETS_DIR/"sample.json")) # 不行
loader = DoclingLoader(file_path=str(ASSETS_DIR/"sample.pdf")) # 不行
docs = loader.load()
print(docs[0].page_content[0:30])
# for document in loader.lazy_load():
#     print(document)

# for file_path in sorted(ASSETS_DIR.iterdir()):
#     if not file_path.is_file():
#         continue

#     print("=" * 60)
#     print(f"📄 文件: {file_path.name}")
#     print("=" * 60)

#     try:
#         docs = DoclingLoader(file_path=str(file_path)).load()
#         document_list.extend(docs)
#         print(f"✅ 解析出 {len(docs)} 个 Document\n")

#         for i, doc in enumerate(docs, 1):
#             content = doc.page_content.strip()
#             preview = content[:PREVIEW_LEN]
#             if len(content) > PREVIEW_LEN:
#                 preview += "..."

#             print(f"--- Document {i} ---")
#             print(f"内容预览 ({len(content)} 字符):\n{preview}\n")
#             print(f"元数据: {doc.metadata}\n")
#     except Exception as e:
#         print(f"❌ 解析失败: {e}\n")

# print(f"📦 共加载 {len(document_list)} 个 Document")

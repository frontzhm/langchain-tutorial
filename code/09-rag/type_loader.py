from pathlib import Path
from langchain_community.document_loaders import TextLoader, CSVLoader, JSONLoader

assets_dir = Path(__file__).parent / "assets"
document_list = []

for file_path in sorted(assets_dir.iterdir()):
    if not file_path.is_file():
        continue

    suffix = file_path.suffix.lower()
    if suffix in (".txt", ".md"):
        docs = TextLoader(str(file_path), encoding="utf-8").load()
    elif suffix == ".csv":
        docs = CSVLoader(str(file_path)).load()
    else:
        print(f"跳过不支持的文件: {file_path.name}")
        continue

    document_list.extend(docs)

for doc in document_list:
    print(doc.page_content[0:20])
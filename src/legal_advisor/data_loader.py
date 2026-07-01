from pathlib import Path
from typing import List
import os
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_community.document_loaders import PyMuPDFLoader

load_dotenv()

data_path = os.getenv("DATA_DIR", "data")

# Ne koristim PyPDFLoader: lose cepa reci kod justified teksta i vraca
# svaku stranu kao zaseban doc. pymupdf4llm.to_markdown daje cist markdown.


def load_all_documents(data_dir: str = data_path) -> List[Document]:
    """Load all PDF files from data_dir as LangChain Documents (one per file)."""
    base = Path(data_dir).resolve()
    print("Data path:", base)

    documents: List[Document] = []
    pdf_files = list(base.glob("**/*.pdf"))
    print(f"[DEBUG] Found {len(pdf_files)} PDF files: {[str(f) for f in pdf_files]}")

    for file in pdf_files:
        try:
            loader = PyMuPDFLoader(str(file))
            loaded_pages = loader.load()
            full_text = "\n".join([page.page_content for page in loaded_pages])
            metadata = loaded_pages[0].metadata

            documents.append(Document(page_content=full_text, metadata=metadata))
            
            print(f"[DEBUG] Loaded {len(loaded_pages)} pages from {file.name}")
        except Exception as e:
            print(f"[ERROR] Failed to load PDF {file}: {e}")

    return documents


if __name__ == "__main__":
    docs = load_all_documents()
    print(f"Loaded {len(docs)} documents.")
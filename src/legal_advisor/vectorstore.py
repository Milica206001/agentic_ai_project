import os
from typing import List, Any
from sentence_transformers import SentenceTransformer
from .embedding import EmbeddingPipeline
import chromadb
import numpy as np
from dotenv import load_dotenv

load_dotenv()
CHROMA_PATH = os.getenv("CHROMA_DIR")


class LegalVectorStore:
    def __init__(self, persist_dir: str = CHROMA_PATH,
                 embedding_model: str = "BAAI/bge-m3",
                 chunk_size: int = 1000, chunk_overlap: int = 200):
        self.persist_dir = persist_dir
        self.chroma_client = chromadb.PersistentClient(path=persist_dir)
        self.collection = self.chroma_client.get_or_create_collection(name="legal_database")
        self.model = SentenceTransformer(embedding_model)   
        self.pipeline = EmbeddingPipeline(model=self.model,
                                          chunk_size=chunk_size,
                                          chunk_overlap=chunk_overlap)

    def build_from_documents(self, documents: List[Any]):
        chunks = self.pipeline.chunk_documents(documents)
        texts = [c.page_content for c in chunks]
        embeddings = self.pipeline.embed_chunks(chunks)
        metadatas = [getattr(c, "metadata", {}) or {} for c in chunks]
        self._add(texts, embeddings, metadatas)

    def _add(self, documents: List[str], embeddings: List[list], metadatas: List[dict]):
        base = self.collection.count()
        ids = [f"doc_{base + i}" for i in range(len(documents))]
        self.collection.add(embeddings=embeddings, documents=documents,
                            metadatas=metadatas, ids=ids)

    def search(self, query, top_k: int = 5):
        if isinstance(query, str):
            query_embeddings = self.model.encode([query]).tolist()
        elif isinstance(query, np.ndarray):
            query_embeddings = [query.tolist()] if query.ndim == 1 else query.tolist()
        else:
            query_embeddings = query
        return self.collection.query(
            query_embeddings=query_embeddings,
            n_results=top_k,
            include=["documents", "metadatas", "distances"],   
        )

    def get_all(self):
        """Vraca sve chunkove iz kolekcije (za gradnju BM25 indeksa)."""
        data = self.collection.get(include=["documents", "metadatas"])
        return data["documents"], data["metadatas"]
    
    def is_empty(self) -> bool:
        return self.collection.count() == 0
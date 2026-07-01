import os
from dotenv import load_dotenv
from .vectorstore import LegalVectorStore
from langchain_groq import ChatGroq
from .data_loader import load_all_documents
from .hybrid import BM25Index, rrf_multi
from .multiquery import generate_queries
from sentence_transformers import CrossEncoder


class LegalRAG:
    def __init__(self, embedding_model="BAAI/bge-m3",
                 llm_model="llama-3.1-8b-instant"):
        self.vectorstore = LegalVectorStore(embedding_model=embedding_model)
        if self.vectorstore.is_empty():
            print("Baza je prazna ucitavam dokumenta")
            docs = load_all_documents()
            self.vectorstore.build_from_documents(docs)
        else:
            print("Baza uspesno ucitana sa diska")
        # BM25 nad istim chunkovima
        texts, metas = self.vectorstore.get_all()
        self.bm25 = BM25Index(texts, metas)
        self.reranker = CrossEncoder("BAAI/bge-reranker-v2-m3")
        print(f"BM25 index izgradjen nad {len(texts)} chunkova")
        self.llm = ChatGroq(model_name=llm_model,temperature=0)
        print("Groq llm initialized")

    def search(self, query: str, top_k: int = 5):
        en_query = self._translate_to_en(query)
        raw = self.vectorstore.search(en_query, top_k * 3)
        docs = raw.get("documents", [[]])[0]
        metas = raw.get("metadatas", [[]])[0]
        dense = [{"text": d, "metadata": m} for d, m in zip(docs, metas) if d]
        sparse = self.bm25.search(en_query, top_k * 3)
        candidates = rrf_multi([dense, sparse], top_k=20)
        pairs = [[en_query, c["text"]] for c in candidates]
        scores = self.reranker.predict(pairs)
        ranked = sorted(zip(candidates, scores), key=lambda x: -x[1])
        return [c for c, _ in ranked[:top_k]]

    def _translate_to_en(self, query: str) -> str:
        prompt = ("Translate this legal query to English. "
                "Output ONLY the translation, no explanation:\n\n" + query)
        return self.llm.invoke([prompt]).content.strip()
        
    def summarize(self, query : str , context: str) -> str:
        """
        [ZADUŽENJE ZA: CASE_LAW / DRAFTER AGENTA]
        Prima gotov kontekst i pitanje, pa tek onda pokreće LLM (.invoke)
        da generiše odgovor ili rezime.
        """
        if not context or context == "No relevant documents found":
            return "No relevant context provided to summarize."

        prompt = f"""Summarize the following context for the query: '{query}'\n\nContext:\n{context}\n\nSummary:"""
        
        response = self.llm.invoke([prompt])
        return response.content

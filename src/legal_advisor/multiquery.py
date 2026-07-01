from typing import List
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document
import re

_PROMPT = (
    "Ti si pravni asistent za GDPR. Generisi {n} razlicitih verzija datog pitanja "
    "radi boljeg pretrazivanja baze pravnih tekstova. "
    "Pokrij i laicke i strucne formulacije, sinonime i moguce brojeve clanova. "
    "Vrati svaku verziju u zasebnom redu, BEZ numeracije, BEZ objasnjenja.\n\n"
    "Pitanje: {q}"
)
 
 
def _parse(raw: str) -> List[str]:
    lines = []
    for ln in raw.splitlines():
        ln = ln.strip()
        ln = re.sub(r"^\s*[\d\-\*\.\)]+\s*", "", ln)  
        if ln:
            lines.append(ln)
    return lines
 
 
def generate_queries(query: str, llm, n: int = 4) -> List[str]:
    """
    Vraca listu upita: [originalni] + do n reformulacija.
    Original je UVEK ukljucen (najpouzdaniji). Ako LLM zakaze -> [original, expand(original)].
    """
    try:
        resp = llm.invoke([_PROMPT.format(n=n, q=query)])
        variants = _parse(resp.content)
        variants = [v for v in variants if v.lower() != query.lower()][:n]
        return [query] + variants
    except Exception as e:
        print(f"[multiquery] LLM fallback na expand: {e}")
        #return [query, expand(query)]

def reciprocal_rank_fusion(results: List[List[Document]], k: int = 60, top_k: int = 5):
    """
    results: lista listi rangiranih dokumenata (po jedna lista po query verziji).
    k: RRF konstanta (60 je standard iz originalnog rada).
    Vraća top_n dokumenata po RRF skoru.
    """
    scores = {}
    docs_by_key = {}
 
    def doc_key(d: Document) -> str:
        return d.metadata.get("clan") or d.page_content[:200]
 
    for doc_list in results:
        for rank, doc in enumerate(doc_list):
            key = doc_key(doc)
            docs_by_key[key] = doc
            scores[key] = scores.get(key, 0.0) + 1.0 / (rank + k)
 
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [(docs_by_key[key], score) for key, score in ranked[:top_k]]

#da li da dam i query expansion?? - ne
#ako je slozen upit query decomposition znaci neko rutiranje za njega, imam vec agentic flow koji se vraca necu, on sam misli da li je sve odg
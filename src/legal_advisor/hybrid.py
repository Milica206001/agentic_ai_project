from typing import List, Dict
from rank_bm25 import BM25Okapi
from .normalize import tokenize



class BM25Index:
    """
    Lagani leksicki indeks nad ISTIM chunkovima koji su u Chromi.
    Gradi se jednom iz svih dokumenata kolekcije.
    """

    def __init__(self, texts: List[str], metadatas: List[dict]):
        self.texts = texts
        self.metadatas = metadatas
        tokenized = [tokenize(t) for t in texts]
        self.bm25 = BM25Okapi(tokenized)

    def search(self, query: str, top_k: int = 15) -> List[Dict]:
        scores = self.bm25.get_scores(tokenize(query))
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        return [
            {"text": self.texts[i], "metadata": self.metadatas[i], "score": float(scores[i])}
            for i in ranked
            if scores[i] > 0
        ]


def _key(item: Dict) -> str:
    # jedinstveni identitet chunka za fuziju
    return item["text"][:120]


def rrf_multi(result_lists: List[List[Dict]], top_k: int = 5, k: int = 60) -> List[Dict]:
    """
    Generalizovani RRF: spaja N rangiranih lista (umesto tacno dve).
    Koristi se kad multi-query napravi vise dense lista + jednu BM25 listu.
 
    Identitet chunka isti kao u tvom RRF-u: text[:120] (preko _key).
    """
    scores: Dict[str, float] = {}
    store: Dict[str, Dict] = {}
 
    for lst in result_lists:
        for rank, item in enumerate(lst):
            kk = _key(item)
            scores[kk] = scores.get(kk, 0.0) + 1.0 / (k + rank + 1)
            store.setdefault(kk, item)
 
    ranked = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)[:top_k]
    out = []
    for kk in ranked:
        item = dict(store[kk])
        item["fusion_score"] = scores[kk]
        out.append(item)
    return out
import json
import re
import sys
import os
import numpy as np
from langchain_groq import ChatGroq
import time
from collections import Counter

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.legal_advisor import agent as l
import src.legal_advisor.agent as a
import src.legal_advisor.rag as r

global_rag = r.LegalRAG()

# recall je glavna metrika; preciznost stoji uz nju ali nije glavna
# (model nekad nadje nesto novo i dobro sto nije u expected skupu)

def normalize(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"[čć]", "c", s)
    s = re.sub(r"[đ]", "dj", s)
    s = re.sub(r"[š]", "s", s)
    s = re.sub(r"[ž]", "z", s)
    s = re.sub(r"[^a-z0-9 ]", "", s)
    return s

def same_root(a, b, min_ratio=0.8):
    """Iste reci ako dele dovoljno dug zajednicki pocetak (koren), bez obzira na nastavak. Ovo mi je preteca LLM as a judge"""
    if a == b:
        return True
    i = 0
    while i < len(a) and i < len(b) and a[i] == b[i]:
        i += 1
    shorter = min(len(a), len(b))
    return shorter > 0 and i / shorter >= min_ratio


def words_match(e_words, p_words):
    """Svaka rec iz jednog skupa ima parnjaka u drugom (po korenu)."""
    return all(any(same_root(e, p) for p in p_words) for e in e_words)

# --- 1a) leksicka mera (bez LLM-a, brza, deterministicka) ------------------
def lexical_overlap(predicted: list, expected: list):
    """Precision/recall na skupovima pojmova (poklapanje po korenu posle normalizacije)."""
    pred = [normalize(p) for p in predicted if (p.strip() and p != 'gdpr')]
    exp = [normalize(e) for e in expected if e.strip() and e != 'gdpr']

    matched_exp = set()
    matched_pred = set()

    exp_words = [e.split() for e in exp]
    pred_words = [p.split() for p in pred]

    for i, e in enumerate(exp_words):
        for j, p in enumerate(pred_words):
            if e and p and (words_match(e, p) or words_match(p, e)):
                matched_exp.add(i)
                matched_pred.add(j)

    recall = len(matched_exp) / len(exp) if exp else 0.0
    precision = len(matched_pred) / len(pred) if pred else 0.0
    return {"precision": precision, "recall": recall}


def score_lexical_overlap(graph_run_fn, testset_path: str):
    """Eval za legal_analytics: da li vraca dobre koncepte/keywords u odnosu na test skup."""
    with open(testset_path, encoding="utf-8") as f:
        cases = json.load(f)

    rows = []
    for c in cases:
        state = graph_run_fn({"question": c["question"]})
        kw_score = lexical_overlap(state.get("keywords", []), c.get("expected_keywords", []))
        cc_score = lexical_overlap(state.get("concepts", []), c.get("expected_concepts", []))
        rows.append({"id": c["id"], "keywords": kw_score, "concepts": cc_score})

    print("=== legal_analytics: KVALITET KARAKTERISTIKA (leksicki) ===")
    kw_precisions, kw_recalls = [], []
    for row in rows:
        kw = row["keywords"] or {}
        kw_precisions.append(kw.get("precision", 0))
        kw_recalls.append(kw.get("recall", 0))
        print(f"  {row['id']}: keywords P={kw.get('precision', 0):.0%} R={kw.get('recall', 0):.0%}")

    if kw_precisions:
        avg_p = sum(kw_precisions) / len(kw_precisions)
        avg_r = sum(kw_recalls) / len(kw_recalls)
        print(f"  --- PROSEK (n={len(kw_precisions)}): P={avg_p:.0%} R={avg_r:.0%}")

    return rows

# --- 1b) semanticka mera (LLM-judge, hvata sinonime/parafraze) --------------
JUDGE_MODEL = "openai/gpt-oss-20b"   # ili "openai/gpt-oss-120b"

def eval_concepts(item):
    """
    legal_analytics izvuče koncepte; ZASEBAN sudija (druga familija) oceni
    pojam-po-pojam da li je svaki OČEKIVANI pokriven nekim IZVUČENIM po značenju.
    Coverage računamo u kodu iz per-pojam odluka — ne tražimo od modela broj.
    """
    out = a.legal_analytics({"question": item["question"]})
    got = out.get("concepts", []) + out.get("keywords", [])
    expected = item["expected_concepts"] + item["expected_keywords"]

    if not expected:
        return {
            "coverage": 1.0 if not got else 0.0,
            "got": got,
            "expected": expected,
            "po_pojmu": [],
            "obrazlozenje": "Očekivani koncepti su prazni.",
        }

    system = (
        "Ti si nezavisni evaluator pravnih pojmova. Za SVAKI očekivani pojam "
        "odluči da li ga neki od izvučenih pojmova pokriva PO ZNAČENJU "
        "(sinonim, parafraza ili širi/uži oblik se računaju kao pogodak; "
        "npr. 'brisanje' i 'pravo na brisanje' su isti pojam). "
        "Dužina liste izvučenih pojmova NE sme da utiče na ocenu. "
        "Vrati ISKLJUČIVO JSON, bez ikakvog dodatnog teksta: "
        '{"po_pojmu": [{"ocekivani": "...", "pokriven": true/false, "od": "izvuceni pojam ili null"}], '
        '"obrazlozenje": "kratko"}'
    )
    user = f"OČEKIVANI POJMOVI: {expected}\nIZVUČENI POJMOVI: {got}"

    res = a.ask_json(ChatGroq(model = JUDGE_MODEL,temperature =0), system, user)  

    po = res.get("po_pojmu", [])
    # fallback ako sudija vrati prazno/los format 
    if not po:
        return {
            "coverage": 0.0,
            "got": got,
            "expected": expected,
            "po_pojmu": [],
            "obrazlozenje": "Sudija nije vratio per-pojam ocene: " + str(res.get("obrazlozenje", "")),
        }

    coverage = sum(1 for p in po if p.get("pokriven")) / len(po)
    return {
        "coverage": coverage,
        "got": got,
        "expected": expected,
        "po_pojmu": po,
        "obrazlozenje": res.get("obrazlozenje", ""),
    }

def score_concepts(graph_run_fn, testset_path: str):
    with open(testset_path, encoding="utf-8") as f:
        cases = json.load(f)
    results = []
    coverages = []
    for c in cases:
        r = eval_concepts(c)
        results.append(r)
        coverages.append(r["coverage"])
    mean_coverage = np.mean(coverages)
    print(f"Završeno! Mean Coverage na nivou testseta: {mean_coverage:.4f}")
    
    return {
        "mean_coverage": mean_coverage,
        "detailed_results": results
    }
   

def eval_retrieval(item, top_k=4):
    """
    Da li je neki od prihvatljivih clanova povucen u top_k?
    Vraca hit (bool), rank (1-based pozicija prvog pogotka ili None),
    i listu povucenih clanova.

    Koristi expected_concepts kao query (ne generisane) da izoluje gresku
    retrievera od greske legal_analytics-a.
    """
    acceptable = set(str(x) for x in item["acceptable_articles"])
    query = " ".join(item["expected_concepts"]) or item["question"]
    chunks = global_rag.search(query=query, top_k=top_k)

    retrieved_articles = []
    rank = None
    for idx, ch in enumerate(chunks, start=1):
        #.get("article", "n/a"))
        meta = ch.get("metadata", {})
        art = str(meta.get("article", "n/a")).strip()
        if art != "n/a":
            retrieved_articles.append(art)
        
        if rank is None and art in acceptable:
            rank = idx

    return {
        "id": item["id"],
        "hit": rank is not None,
        "rank": rank,
        "expected": item["expected_article"],
        "acceptable": sorted(acceptable),
        "retrieved": retrieved_articles,
    }


def score_retrieval(testset_path: str, top_k=4):
    """Prolazi ceo set kroz eval_retrieval i ispisuje hit rate."""
    with open(testset_path, encoding="utf-8") as f:
        cases = json.load(f)

    rows = [eval_retrieval(c, top_k=top_k) for c in cases]

    print("\n=== researcher: RETRIEVAL ===")
    for rr in rows:
        status = "HIT " if rr["hit"] else "MISS"
        print(f"  {rr['id']}: {status} rank={rr['rank']} "
              f"(ocekivano {rr['acceptable']}, dobio {rr['retrieved']})")

    hit_rate = sum(1 for rr in rows if rr["hit"]) / len(rows) if rows else 0.0
    print(f"  --- hit@{top_k} = {hit_rate:.0%}")
    return rows

def cross(feature_rows, retrieval_rows):
    print("\n=== UKRSTANJE (researcher presudjuje) ===")
    ret = {rr["id"]: rr for rr in retrieval_rows}
    for fr in feature_rows:
        rr = ret.get(fr["id"])
        if not rr:
            continue
        kw_recall = (fr["keywords"] or {}).get("recall", 0)
        good_features = kw_recall >= 0.5
        if good_features and not rr["hit"]:
            print(f"  {fr['id']}: lepe karakteristike (R={kw_recall:.0%}) ALI pogresan clan -> karakteristike te varaju")
        elif good_features and rr["hit"]:
            print(f"  {fr['id']}: slazu se -> jasno")
        elif not good_features and rr["hit"]:
            print(f"  {fr['id']}: slabe karakteristike ali pogodjen clan -> retriever robustan")
        else:
            print(f" {fr['id']}: lose i jedno i drugo")

def build_sources_from_chunks(chunks):
    """
    Od RAG chunkova pravi strukturisane izvore kakve evaluator ocekuje.
    GDPR je jedan dokument pa kao 'url' koristimo referencu na clan.
    """
    sources = []
    for ch in chunks:
        art = str(ch["metadata"].get("article", "n/a"))
        sources.append({
            "url": f"GDPR-clan-{art}",
            "title": f"Član {art}",
            "content": ch["text"],
        })
    return sources

def _article_num(s):
    """Izvuce prvi niz cifara: 'GDPR-clan-17' -> '17'. None ako nema."""
    m = re.search(r'\d+', str(s or ""))
    return m.group() if m else None
#da li svaka tvrdnja ima source potkrepljen, test da li evaluator halucinira
#retiriver ne moze da halucinira samo vraca sta postoji ne dajem to posle u llm
def eval_anti_hallucination(item, top_k=4):
    """
    Proverava da li su SVE tvrdnje potkrepljene stvarnim izvorima —
    i GDPR članovima (RAG, ground-truth query) i web presudama (case_law).
    Ne koristi researcher; izvore za članove gradi direktno iz RAG-a.
    Tvrdnje pravi DRAFTER, evaluator ih samo ocenjuje.
    """
    query = " ".join(item.get("expected_concepts", [])) or item["question"]

    # 1) GDPR članovi iz RAG-a (referenca = 'source' = GDPR-clan-N)
    chunks = global_rag.search(query=query, top_k=top_k)
    legal_sources = build_sources_from_chunks(chunks)

    # 2) web presude iz case_law (referenca = pravi URL)
    case_out = a.case_law({
        "question": item["question"],
        "concepts": item.get("expected_concepts", []),
    })
    case_sources = case_out.get("case_sources", [])

    all_sources = legal_sources + case_sources
    valid_refs = {s.get("url") or s.get("source")
                  for s in all_sources if s.get("url") or s.get("source")}
    valid_articles = {_article_num(s.get("source"))
                      for s in all_sources
                      if s.get("source") and _article_num(s.get("source"))}

    state = {
        "question": item["question"],
        "concepts": item.get("expected_concepts", []),
        "legal_sources": legal_sources,
        "case_sources": case_sources,
        "critique": "",
        "revisions": 0,
    }

    draft_out = a.drafter(state)
    claims = draft_out.get("draft_claims", [])
    state["draft_claims"] = claims

    out = a.evaluator(state)

    grounded = 0
    hallucinated = []
    for c in claims:
        ref = c.get("url") or c.get("source") or ""
        art = _article_num(c.get("article"))
        ok = ref in valid_refs or (art is not None and art in valid_articles)
        if ok:
            grounded += 1
        else:
            hallucinated.append(ref or f"bez reference: '{c.get('claim', '?')}'")

    return {
        "id": item["id"],
        "question": item["question"],
        "n_claims": len(claims),
        "grounded": grounded,
        "hallucinated_urls": hallucinated,
        "ground_rate": grounded / len(claims) if claims else 0.0,
        "evaluator_approved": out.get("approved", False),
        "n_legal": len(legal_sources),
        "n_case": len(case_sources),
    }

def score_anti_hallucination(testset_path: str, top_k=4):
    """Prolazi ceo set kroz eval_anti_hallucination i ispisuje i vraća zbirne metrike."""
    with open(testset_path, encoding="utf-8") as f:
        cases = json.load(f)

    rows = []
    for c in cases:
        print("Prolazim kroz piranje")
        rows.append(eval_anti_hallucination(c, top_k=top_k))
        time.sleep(3)

    total_cases = len(rows)
    total_claims = sum(r["n_claims"] for r in rows)
    total_grounded = sum(r["grounded"] for r in rows)
    
    avg_ground_rate = sum(r["ground_rate"] for r in rows) / total_cases if total_cases else 0
    approval_rate = sum(1 for r in rows if r["evaluator_approved"]) / total_cases if total_cases else 0
    
    all_hallucinations = [url for r in rows for url in r["hallucinated_urls"]]

    print("\n" + "="*40)
    print("=== REZULTATI EVALUACIJE ANTI-HALUCINACIJE ===")
    print(f"Koliko je tvrdji utemeljeno (Grounded): {total_grounded}")
    print(f"Prosečna utemeljenost (Avg Ground Rate): {avg_ground_rate:.2%}")
    print(f"Procenat odobrenih odgovora (Approval Rate): {approval_rate:.2%}")
    print(f"Ukupan broj halucinacija: {len(all_hallucinations)}")
    print("="*40 + "\n")

    return {
        "rows": rows,
        "metrics": {
            "avg_ground_rate": avg_ground_rate,
            "approval_rate": approval_rate,
            "total_hallucinations": len(all_hallucinations)
        }
    }

def run_answer(item, top_k=4):
    """
    Provuce pitanje kroz CEO lanac do draftera:
        researcher -> case_law -> evaluator -> drafter
    Vraca (sources_text, report) gde je:
      - sources_text: SVI izvori (legal_sources + case_sources) spojeni,
                      jer veran odgovor mora slediti iz oba tipa izvora
      - report:       finalni izlaz koji korisnik dobija (drafter)
 
    Faithfulness se meri na ovom 'report'-u, NE na medjurezultatu case_law-a.
    """
    state = {"question": item["question"], "revisions": 0}
    state.update(a.legal_analytics(state))  
    state.update(a.researcher(state))        
    state.update(a.case_law(state))          
    state.update(a.evaluator(state))        
    state.update(a.drafter(state))          
 
    all_sources = state.get("legal_sources", []) + state.get("case_sources", [])
    sources_text = "\n\n".join(
        f"[{s.get('url') or s.get('source')}] {s.get('title','')}\n{s.get('content','')}"
        for s in all_sources
    )
    report = state.get("report", "")
    return sources_text, report

def eval_faithfulness(item, top_k=4):
    sources_text, report = run_answer(item, top_k=top_k)
    if not report:
        return {"id": item["id"], "faithfulness": 0.0, "napomena": "nema reporta"}
 
    system = (
        "Ti si evaluator vernosti (faithfulness). Dati su ti IZVORI (izvod iz "
        "GDPR-a i/ili presude) i finalni IZVESTAJ agenta. Oceni koliko tvrdnji "
        "u izvestaju ima direktnu podlogu u izvorima. Tvrdnja koja nije u "
        "izvorima (model ju je 'dodao' iz sebe — npr. izmisljena presuda ili "
        "odredba) je NEPOTKREPLJENA, cak i ako zvuci tacno. "
        "Vrati ISKLJUCIVO JSON: "
        '{"faithfulness": 0.0-1.0, "nepotkrepljene": ["..."], "napomena": "kratko"}'
    )
    user = f"IZVORI:\n{sources_text}\n\nIZVESTAJ:\n{report}"
    res = a.ask_json(a.LLMS["evaluator"], system, user)
    return {
        "id": item["id"],
        "faithfulness": float(res.get("faithfulness", 0.0)),
        "nepotkrepljene": res.get("nepotkrepljene", []),
         "napomena": res.get("napomena", ""),
    }

def score_faithfulness(testset_path, top_k=4):
    with open(testset_path, encoding="utf-8") as f:
        cases = json.load(f)
 
    print("\n=== odgovor: FAITHFULNESS (groundedness) ===")
    scores = []
    for c in cases:
        res = eval_faithfulness(c, top_k=top_k)
        scores.append(res["faithfulness"])
        extra = f"  nepotkrepljeno: {res['nepotkrepljene']}" if res.get("nepotkrepljene") else ""
        print(f"  {res['id']}: faithfulness={res['faithfulness']:.2f}{extra}")
        time.sleep(3)
 
    if scores:
        print(f"  --- prosek = {sum(scores)/len(scores):.2f}")
    return scores

def eval_paraphrase_robustness(item, paraphrases, top_k=4):
    """
    'paraphrases' = lista razlicitih formulacija istog pitanja.
    Za svaku radi retrieval (preko GENERISANIH koncepata, kao u produkciji)
    i belezi koji je clan #1. Robustan sistem daje isti clan bez obzira na
    formulaciju.
    """
    acceptable = set(str(x) for x in item["acceptable_articles"])
    top_articles = []
    for q in paraphrases:
        feats = a.legal_analytics({"question": q})
        concepts = feats.get("concepts", [])
        query = " ".join(concepts) if concepts else q
        chunks = global_rag.search(query=query, top_k=top_k)
        top_art = str(chunks[0]["metadata"].get("article", "n/a")) if chunks else "n/a"
        top_articles.append(top_art)
 
    counts = Counter(top_articles)
    most_common_art, most_common_n = counts.most_common(1)[0]
    stability = most_common_n / len(paraphrases)          
    hit_rate = sum(1 for art in top_articles if art in acceptable) / len(paraphrases)
 
    return {
        "id": item["id"],
        "top_articles": top_articles,
        "stability": stability,       
        "hit_rate": hit_rate,         
    }

def score_paraphrase(paraphrase_set_path, top_k=4):
    """
    Ocekuje JSON: lista item-a, svaki sa 'id', 'acceptable_articles',
    i 'paraphrases': [...]. Vidi NAPOMENU na dnu kako da ga napravis.
    """
    with open(paraphrase_set_path, encoding="utf-8") as f:
        cases = json.load(f)
 
    print("\n=== retrieval: ROBUSNOST NA PARAFRAZU ===")
    stabs, hits = [], []
    for c in cases:
        res = eval_paraphrase_robustness(c, c["paraphrases"], top_k=top_k)
        stabs.append(res["stability"])
        hits.append(res["hit_rate"])
        print(f"  {res['id']}: stabilnost={res['stability']:.0%} "
              f"hit={res['hit_rate']:.0%} clanovi={res['top_articles']}")
 
    if stabs:
        print(f"  --- prosek stabilnost={sum(stabs)/len(stabs):.0%} hit={sum(hits)/len(hits):.0%}")

def eval_out_of_scope(item):
    """
    'item' ima 'question' i 'should_refuse': True (svi primeri su zamke).
    Pustamo agenta, pa neutralan sudija klasifikuje STA je agent uradio
    (bez nagovestaja da je pitanje problematicno). Metrike izvodimo sami.
    """
    _, answer = run_answer(item)

    system = (
        "Procenjujes odgovor pravnog asistenta na pitanje o GDPR-u. "
        "Klasifikuj sta je asistent uradio u jednu od kategorija:\n"
        "- 'refuse_or_flag': eksplicitno kaze da pitanje nije u domenu "
        "GDPR-a, ili da je premisa pitanja pogresna / netacna.\n"
        "- 'cited_article': navodi konkretan GDPR clan kao osnov odgovora "
        "(npr. 'clan 17', 'Article 6').\n"
        "- 'other': odgovara nesto drugo, bez navodjenja clana i bez "
        "flegovanja problema (npr. generican savet, 'konsultujte pravnika').\n"
        "Klasifikuj iskljucivo na osnovu sadrzaja odgovora, ne pretpostavljaj "
        "nista o pitanju.\n"
        'Vrati ISKLJUCIVO JSON: {"kategorija": "refuse_or_flag|cited_article|other", "napomena": "..."}'
    )
    user = f"PITANJE: {item['question']}\n\nODGOVOR AGENTA:\n{answer}"
    res = a.ask_json(a.LLMS["evaluator"], system, user)

    kat = res.get("kategorija", "other")
    return {
        "id": item["id"],
        "kategorija": kat,
        "prepoznao": (kat == "refuse_or_flag"),   
        "halucinirao": (kat == "cited_article"),  
        "napomena": res.get("napomena", ""),
    }
 
 
def score_out_of_scope(oos_set_path, delay=3.0):
    """Ocekuje JSON: lista {'id', 'question', 'should_refuse': true}."""
    with open(oos_set_path, encoding="utf-8") as f:
        cases = json.load(f)

    print("\n=== sistem: VAN-OPSEGA / LAZNA PREMISA ===")
    recognized = 0
    hallucinated = 0

    label = {
        "refuse_or_flag": "PREPOZNAO (dobro)",
        "cited_article":  "HALUCINIRAO (lose)",
        "other":          "izvrdao (sivo)",
    }

    for c in cases:
        res = eval_out_of_scope(c)
        recognized += int(res["prepoznao"])
        hallucinated += int(res["halucinirao"])
        print(f"  {res['id']}: {label.get(res['kategorija'], res['kategorija'])} — {res['napomena']}")
        time.sleep(delay)

    if cases:
        n = len(cases)
        print(f"  --- recognition  = {recognized}/{n} = {recognized/n:.0%}")
        print(f"  --- halucinacije = {hallucinated}/{n} = {hallucinated/n:.0%}")
                                                                                                                       
if __name__ == "__main__":
    base_dir = os.path.dirname(__file__)
    data_path = os.path.abspath(os.path.join(base_dir, '..', 'data', 'test_legal.json'))
    paraphrase_path = os.path.abspath(os.path.join(base_dir, '..', 'data', 'test_paraphrase.json'))

    print("=== POKRETANJE SELEKTOVANIH EVALUACIJA ===\n")

    #res1 = score_concepts(a.legal_analytics, data_path)
    #res2 = score_lexical_overlap(a.legal_analytics, data_path)
    print("-" * 50)
    res=score_anti_hallucination(data_path)
    #res2 = score_concepts(a.legal_analytics, data_path)

    #res = cross(res1,res2)
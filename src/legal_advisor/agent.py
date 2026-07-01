import os
import sys
import json
import time
import random
from langchain_core.messages import SystemMessage, HumanMessage
from typing import List, Dict, Any, TypedDict, Annotated
from urllib import response
from langsmith import Client, evaluate
import pandas as pd
from langgraph.graph.message import add_messages
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_tavily import TavilySearch
from langgraph.graph import StateGraph, START, END
from dotenv import load_dotenv
from .rag import LegalRAG
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..')))
import time
import re

DISCLAIMER = (
    "OBRAZOVNI ALAT — NIJE PRAVNI SAVET. Za stvarne odluke konsultujte "
    "kvalifikovanog pravnika za zastitu podataka."
)

load_dotenv()

data_path = os.getenv("DATA_DIR", "data")

MODEL_FOR = {
    "legal_analytics": "llama-3.1-8b-instant",
    "researcher": "llama-3.1-8b-instant",
    "case_law": "llama-4-scout-17b-16e-instruct",
    "evaluator": "gemini-2.0-flash", 
    "drafter": "gemini-2.0-flash",
}

JSON_AGENTS = {"legal_analytics", "evaluator","drafter"}

LLMS = {}
for agent, name in MODEL_FOR.items():
    kwargs = {"model": name, "temperature": 0}
    
    if agent in JSON_AGENTS:
        kwargs["model_kwargs"] = {"response_format": {"type": "json_object"}}
    
    if ":free" in name:
        kwargs["openai_api_key"] = os.getenv("GOOGLE_API_KEY")
        LLMS[agent] = ChatOpenAI(**kwargs, max_retries=5)
    
    else:
        LLMS[agent] = ChatGroq(**kwargs)

search_tool = TavilySearch(max_results=5)

class LegalState(TypedDict):
    messages: Annotated[list, add_messages]
    question: str
    standalone_question: str
    concepts: List[str]      
    keywords: List[str]      
    legal_sources: List[Dict] 
    case_sources: List[Dict] 
    draft_claims: List[Dict] 
    context : str
    critique: str 
    approved: bool
    revisions: int
    report: str
    answer: str 
    
#ovo ubacila zbog problema sa parsiranje json nekih modela kao gemma
def _extract_json_block(raw: str) -> str:
    s = raw.strip()
    s = s.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    start = min([i for i in (s.find("{"), s.find("[")) if i != -1], default=-1)
    if start == -1:
        return s
    end = max(s.rfind("}"), s.rfind("]"))
    return s[start:end + 1] if end > start else s

def ask_json(llm, system: str, user: str,
             max_attempts: int = 5) -> dict:
    """
    Otporno na DVE klase kvarova besplatnog tira:
      A) 429 rate-limit -> spavaj retry_after sekundi pa probaj ponovo
      B) nevalidan JSON -> json_repair pa retry
    """
    msgs = [SystemMessage(content=system), HumanMessage(content=user)]
    last_raw = ""
 
    for attempt in range(1, max_attempts + 1):
        try:
            raw = llm.invoke(msgs).content
        except Exception as e:
            status = getattr(e, "status_code", None) or \
                     getattr(getattr(e, "response", None), "status_code", None)
            if status == 429 and attempt < max_attempts:
                wait = _retry_after_seconds(e) + random.uniform(0, 3) 
                print(f"[ask_json] 429 rate-limit, spavam {wait:.0f}s "
                      f"(pokusaj {attempt}/{max_attempts})")
                time.sleep(wait)
                continue
            if attempt < max_attempts:
                wait = min(2 ** attempt, 30)  
                print(f"[ask_json] greska {type(e).__name__}, backoff {wait}s")
                time.sleep(wait)
                continue
            print(f"[ask_json] poziv pao definitivno: {e}")
            return {}
 
        last_raw = raw
        cleaned = _extract_json_block(raw)
 
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            pass
        try:
            from json_repair import repair_json
            parsed = json.loads(repair_json(cleaned))
            print(f"[ask_json] JSON popravljen (pokusaj {attempt})")
            return parsed
        except Exception:
            print(f"[ask_json] nevalidan JSON, pokusaj {attempt}/{max_attempts}")
            time.sleep(1)
 
    print(f"--- PARSE FAILED posle {max_attempts} pokusaja ---\n{last_raw}\n--- END ---")
    return {}
    
def _retry_after_seconds(err, default=30):
    """Izvuci preporuceno cekanje iz 429 greske; fallback na default."""
    try:
        meta = err.response.json().get("error", {}).get("metadata", {})
        return float(meta.get("retry_after_seconds", default))
    except Exception:
        return default
    
def web(query: str) -> List[Dict]:
    """Helper za web pretragu, vraca [{title, url, content}]."""
    res = search_tool.invoke({"query": query})
    items = res.get("results", []) if isinstance(res, dict) else res
    return [{"title": r.get("title", ""), "url": r.get("url", ""),
             "content": r.get("content", "")} for r in items]


def contextualize(state: LegalState) -> dict:
    history = state.get("messages", [])
    new_msgs = [HumanMessage(content=state["question"])]
    if not history:
        return {"standalone_question": state["question"], "messages": new_msgs}
    system = (
        "Dat ti je istorija razgovora i novo pitanje. Ako novo pitanje zavisi "
        "od konteksta (zamenice, 'a sta ako', nedoreceno), prepisi ga u "
        "SAMOSTALNO pitanje. Ako je vec samostalno, vrati nepromenjeno. "
        'Vrati ISKLJUCIVO JSON: {"standalone_question": "..."}'
    )
    hist = "\n".join(
        f"{m.type}: {m.content}" for m in history[-6:]
    )
    user = f"ISTORIJA:\n{hist}\n\nNOVO PITANJE: {state['question']}"
    res = ask_json(LLMS["legal_analytics"], system, user)
    return {"standalone_question": res.get("standalone_question", state["question"]), "messages": new_msgs}

def legal_analytics(state: LegalState) -> dict:
    """"Prevodi korisnicko pitanje u pravne koncepte, ključne reči, relevantne zakone i sudske presedane. Dodaje te stvari u state."""
    system = (
    "Ti si srpski pravni analiticar. Korisnik postavlja laicko pitanje. "
    "Prevedi ga u KANONSKE GDPR termine, kratko i bez objasnjenja. "
    "Pravila: "
    "- Koncept i kljucna napisi do 3 reci"
    "- Napisi do 5 koncepta i do 5 kljucne reci"
    "- Ne ukljucuj 'GDPR'. "
    "- Bez celih recenica, bez parafraza. "
    'Vrati ISKLJUCIVO JSON: {"concepts": [...], "keywords": [...]}'
    )
    print(f"Legal analytics prima pitanje: '{state['question']}'")
    q = state.get("standalone_question") or state["question"]
    data = ask_json(LLMS["legal_analytics"], system, f"PITANJE: {q}")
    concepts = data.get("concepts", [])
    keywords = data.get("keywords", [])
    print(f"Legal analytics je izvukao koncepte: {concepts} i kljucne reci: {keywords} za pitanje '{state['question']}'")
    return {"concepts": data.get("concepts", []), "keywords": data.get("keywords", [])}

def case_law(state: LegalState) -> dict:
    """
    Trazi KONKRETNE sudske presude i kazne na webu (CJEU, EUR-Lex,
    odluke nadzornih organa). Vraca case_sources sa PRAVIM URL-ovima.
    Razlikuje se od researcher-a: researcher = tekst zakona (RAG),
    case_law = primena u praksi (web).
    """
    concepts = state.get("concepts", [])
    query = " ".join(concepts) if concepts else state["question"]
    search_query = f"GDPR presuda {query} CJEU EUR-Lex"

    results = web(search_query)   
    case_sources = []
    for hit in results[:4]:
        case_sources.append({
            "url": hit["url"],         
            "title": hit.get("title", ""),
            "content": hit.get("content", "") or hit.get("content", ""),
        })
    return {"case_sources": case_sources}

#izvlaci tvrdnje i proverava ih, tvrdnje i researchera i case law
#dodaj ovde i url i article
def _article_num(s):
        m = re.search(r'\d+', str(s or ""))
        return m.group() if m else None

def _ref_ok(c, valid_refs, valid_articles):
    ref = c.get("url") or c.get("source") or ""
    if ref in valid_refs:
        return True
    art = _article_num(c.get("article"))
    return art is not None and art in valid_articles

#ako evaluator odobri, onda sastavlja finalni izvestaj
def evaluator(state: LegalState) -> dict:
    """NEZAVISNI recenzent: dobija GOTOVE tvrdnje od draftera i samo ih ocenjuje.
    Ne sastavlja tvrdnje — to je drafterov posao."""
    print("Expert is evaluating the claims")
    all_sources = state.get("legal_sources", []) + state.get("case_sources", [])
    valid_refs = {s.get("source") for s in all_sources if s.get("source")} | \
                 {s.get("url") for s in all_sources if s.get("url")}
    valid_articles = {
    _article_num(s.get("source"))
    for s in all_sources
    if s.get("source") and _article_num(s.get("source"))
    }
    sources_text = "\n\n".join(
        f"[{s.get('source') or s.get('url')}] {s.get('title','')}\n{s.get('content','')}"
        for s in all_sources
    )

    claims = state.get("draft_claims", [])
    if not claims:
        return {"approved": False,
                "critique": "Nema tvrdnji za ocenu.",
                "revisions": state["revisions"] + 1}

    feedback = ""
    if state.get("critique"):
        feedback = f"\n\nPRETHODNA KRITIKA:\n{state['critique']}"

    system = (
        "Ti si strog pravni recenzent (djavolji advokat) za GDPR. "
        "Dobijaš GOTOVE tvrdnje i izvore. NE sastavljaš nove tvrdnje. "
        "Za svaku tvrdnju proceni: ima li direktnu podlogu u izvorima, "
        "da li je nešto preuvelicano, da li je zaključak pravno siguran. "
        "Tvrdnja bez podloge u izvorima je NEPOTKREPLJENA. "
        "Vrati ISKLJUCIVO JSON: "
        '{"ocene": [{"claim": "...", "potkrepljena": true/false, "razlog": "..."}], '
        '"approved": true/false, "critique": "konkretno šta popraviti"}'
    )
    user = (
        f"PITANJE: {state['question']}\n"
        f"DOSTUPNE REFERENCE: {list(valid_refs)}\n\n"
        f"TVRDNJE ZA OCENU:\n{json.dumps(claims, ensure_ascii=False, indent=2)}\n\n"
        f"IZVORI:\n{sources_text}{feedback}"
    )

    data = ask_json(LLMS["evaluator"], system, user)
    ocene = data.get("ocene", [])

    # determinističko kapija: svaka tvrdnja mora imati ref koja postoji + LLM je oceni potkrepljenom
    
    all_sourced = bool(claims) and all(_ref_ok(c,valid_refs,valid_articles) for c in claims)
    llm_ok = bool(data.get("approved")) and all(o.get("potkrepljena") for o in ocene) if ocene else False
    approved = llm_ok and all_sourced

    critique = data.get("critique", "")
    if not all_sourced:
        critique += " [Auto-provera: neke tvrdnje nemaju validnu referencu iz izvora.]"

    print(f"   -> {len(claims)} tvrdnji, {'ODOBRENO' if approved else 'VRACAM NA DORADU'}")
    return {"approved": approved, "critique": critique,
            "revisions": state["revisions"] + 1}

def drafter(state: LegalState) -> dict:
    """Sastavlja tvrdnje iz izvora (sa source/url), pa piše izveštaj.
    Ako postoji kritika iz evaluatora, popravlja prema njoj."""
    all_sources = state.get("legal_sources", []) + state.get("case_sources", [])
    print(f"Pisem claims iz {len(all_sources)} izvora")
    sources_text = "\n\n".join(
        f"[{s.get('source') or s.get('url')}] {s.get('title','')}\n{s.get('content','')}"
        for s in all_sources
    )
    feedback = ""
    if state.get("critique"):
        feedback = f"\n\nPOPRAVI PREMA KRITICI:\n{state['critique']}"

    # korak 1: izvuci tvrdnje sa referencom (source za član, url za presudu)
    claim_system = (
        "Iz datih izvora izvuci tvrdnje koje odgovaraju na pitanje. "
        "Svaka tvrdnja MORA imati referencu iz izvora: za GDPR član popuni 'source' "
        "i 'article', za presudu popuni 'url'. Ne izmišljaj tvrdnje van izvora. "
        "Vrati ISKLJUCIVO JSON: "
        '{"claims": [{"claim": "...", "article": "...", "source": "...", "url": "..."}]}'
    )
    claim_user = f"PITANJE: {state['question']}\n\nIZVORI:\n{sources_text}{feedback}"
    claims = ask_json(LLMS["drafter"], claim_system, claim_user).get("claims", [])

    # korak 2: napiši izveštaj iz tih tvrdnji
    write_system = (
        "Ti si pravni pisac. Na osnovu tvrdnji napiši mišljenje na srpskom u tri dela:\n"
        "1) IZVRSNI SAZETAK (2-3 rečenice za laika)\n"
        "2) PRAVNA ANALIZA (sa citatima u formatu [Izvor: source/url])\n"
        "3) KONKRETNE PREPORUKE (korak po korak)\n"
        "Ne dodaj tvrdnje kojih nema u ulazu."
    )
    write_user = f"PITANJE: {state['question']}\n\nTVRDNJE:\n{json.dumps(claims, ensure_ascii=False, indent=2)}"
    body = LLMS["drafter"].invoke(
        [SystemMessage(content=write_system), HumanMessage(content=write_user)]
    ).content
    report = f"{DISCLAIMER}\n\n{body}\n\n{DISCLAIMER}"
    return {"draft_claims": claims, "report": report,
            "messages": [AIMessage(content=report)]}

#rutiranje posle evaluatora
def route(state: LegalState) -> str:
    if state["approved"]:
        print("Tvrdnje odobrene -> kraj.")
        return "end"
    if state["revisions"] >= 3:
        print("Previse revizija -> kraj sa trenutnim.")
        return "end"
    print("Vraćam drafteru na doradu prema kritici.")
    return "drafter"

#pravimo graf
def build_graph(rag: LegalRAG) -> StateGraph:
    """Prima vec instanciran RAG (dependency injection) i ugradjuje ga
    u researcher node preko closure-a. RAG se NE pravi ovde."""
 
    def researcher(state: LegalState) -> dict:
        concepts = state.get("concepts", [])
        search_query = " ".join(concepts) if concepts else state["question"]
        chunks = rag.search(query=search_query, top_k=4)
        legal_sources = [
            {"source": f"GDPR-clan-{c['metadata'].get('article', 'n/a')}",
              "title": f"GDPR-clan-{c['metadata'].get('article', 'n/a')}",
             "content": c["text"]}
            for c in chunks
        ]
        context = "\n".join(c["text"] for c in chunks)
        return {"context": context, "legal_sources": legal_sources}
 
    g = StateGraph(LegalState)
    g.add_node("contextualize", contextualize)
    g.add_node("researcher", researcher)
    g.add_node("legal_analytics", legal_analytics)
    g.add_node("case_law", case_law)
    g.add_node("evaluator", evaluator)
    g.add_node("drafter", drafter)
 
    g.add_edge(START, "contextualize")
    g.add_edge("contextualize", "legal_analytics")
    g.add_edge("legal_analytics", "researcher")
    g.add_edge("legal_analytics", "case_law")
    g.add_edge("researcher", "drafter")     
    g.add_edge("case_law", "drafter")
    g.add_conditional_edges("evaluator", route,
                            {"drafter": "drafter", "end": END})
    g.add_edge("drafter", "evaluator")     
 
    return g.compile(checkpointer=MemorySaver())

def main():

    questions = pd.read_json(os.path.join(data_path, "test_legal.json"))

    graph = build_graph()

    initial_state = LegalState(
        question=questions.loc[0, "question"],
        concepts=[],
        keywords=[],
        legal_sources=[],
        case_sources=[],
        draft_claims=[],
        critique="",
        approved=False,
        revisions=0,
        report=""
    )
    config = {"configurable": {"thread_id": "razgovor-1"}}

    res = graph.invoke(initial_state, config)
    print(res["report"][:200])

    res = graph.invoke(
    {"question": "A sta ako je maloletnik?",
     "revisions": 0, "approved": False, "critique": "",
     "draft_claims": [], "legal_sources": [], "case_sources": []},
    config
    )
    print(res["report"][:200])

if __name__ == "__main__":
    main()


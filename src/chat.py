import uuid
import time
import logging
import streamlit as st
try:
    from legal_advisor.agent import build_graph, LegalState
except Exception as e:
    import streamlit as st
    st.error(f"Import nije uspeo: {e}")
    st.stop()
from dotenv import load_dotenv
logging.basicConfig(level=logging.INFO)

st.set_page_config(page_icon="⚖️", layout="wide", page_title="GDPR Pravni Asistent")

st.title("⚖️ GDPR Pravni Asistent")
st.caption("Obrazovni alat — nije pravni savet.")

@st.cache_resource
def get_rag():
    "Dizem jednom transformer model ne na svaki rerun"
    from legal_advisor.rag import LegalRAG
    return LegalRAG()

@st.cache_resource
def get_graph():
    """Graf se kompajlira jednom (RAG + LLM-ovi su skupi za init)."""
    return build_graph(get_rag())

NODE_LABELS = {
    "contextualize":   "Razumem pitanje u kontekstu razgovora…",
    "legal_analytics": "Prevodim u pravne pojmove…",
    "researcher":      "Pretražujem tekst GDPR-a…",
    "case_law":        "Tražim sudske presude i odluke…",
    "evaluator":       "Proveravam i potkrepljujem tvrdnje…",
    "drafter":         "Pišem pravno mišljenje…",
}

with st.spinner("Pripremam pravni asistent (učitavanje modela)..."):
    graph = get_graph()

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
if "messages" not in st.session_state:
    st.session_state.messages = []   
if "first_turn" not in st.session_state:
    st.session_state.first_turn = True

config = {"configurable": {"thread_id": st.session_state.thread_id}}

with st.sidebar:
    st.subheader("Razgovor")
    if st.button("🗑️ Novi razgovor", use_container_width=True):
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.messages = []
        st.session_state.first_turn = True
        st.rerun()
    st.caption(f"Thread: `{st.session_state.thread_id[:8]}`")

def render_meta(msg: dict):
    """Prikazuje vreme, izvore i kontekst ispod odgovora pravnog asistenta"""
    if msg.get("duration") is not None:
        st.caption(f"⏱️ {msg['duration']:.2f}s")
    
    sources = msg.get("sources") or []
    if sources:
        with st.expander(f"📎 Izvori ({len(sources)})"):
            for s in sources:
                url = s.get("url", "")
                title = s.get("title", "") or url
                if url.startswith("http"):
                    st.markdown(f"- [{title}]({url})")
                else:
                    st.markdown(f"- **{title}** (`{url}`)")
 
    context = msg.get("context")
    if context:
        with st.expander("🔍 Korišćeni kontekst (RAG)"):
            st.text_area("", context, height=200, disabled=True,
                         key=f"ctx_{msg.get('idx')}")


for i, msg in enumerate(st.session_state.messages):
    avatar = "⚖️" if msg["role"] == "assistant" else "🧑‍💻"
    with st.chat_message(msg["role"], avatar=avatar):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            msg.setdefault("idx", i)
            render_meta(msg)

if prompt := st.chat_input("Postavite pitanje o GDPR-u..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar="🧑‍💻"):
        st.markdown(prompt)
 
    if st.session_state.first_turn:
        inp = LegalState(
            question=prompt, concepts=[], keywords=[],
            legal_sources=[], case_sources=[], draft_claims=[],
            critique="", approved=False, revisions=0, report="",
        )
        st.session_state.first_turn = False
    else:
        inp = {
            "question": prompt, "concepts": [], "keywords": [],
            "legal_sources": [], "case_sources": [], "draft_claims": [],
            "critique": "", "approved": False, "revisions": 0,
        }
 
    with st.chat_message("assistant", avatar="⚖️"):
        report = "Nema odgovora."
        sources, context, duration = [], None, None
        status = st.status("Pokrećem agente…", expanded=True)
        start = time.time()
 
        try:
            graph = get_graph()
 
            final_state = {}
            for chunk in graph.stream(inp, config):
                for node_name, node_output in chunk.items():
                    label = NODE_LABELS.get(node_name, f"Korak: {node_name}")
                    status.update(label=label)
                    if isinstance(node_output, dict):
                        final_state.update(node_output)
                    logging.info(f"Node zavrsen: {node_name}")
 
            duration = time.time() - start
            report = final_state.get("report", "Nema odgovora.")

            sources = (final_state.get("legal_sources") or []) + \
                      (final_state.get("case_sources") or [])
            context = final_state.get("context")
 
            status.update(label=f"Gotovo ({duration:.2f}s)", state="complete",
                          expanded=False)
 
        except Exception as e:
            duration = time.time() - start
            logging.error(f"Greska pri obradi upita: {e}", exc_info=True)
            status.update(label="Došlo je do greške", state="error", expanded=False)
            report = (f"⚠️ Žao mi je, došlo je do greške pri obradi zahteva.\n\n"
                      f"Tip greške: `{type(e).__name__}`")
 
        st.markdown(report)
 
        assistant_msg = {
            "role": "assistant", "content": report,
            "sources": sources, "context": context,
            "duration": duration, "idx": len(st.session_state.messages),
        }
        render_meta(assistant_msg)
 
    st.session_state.messages.append(assistant_msg)
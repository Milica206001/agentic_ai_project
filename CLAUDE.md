# agentic-ai-project

## Šta je ovaj projekat

**GDPR Legal Advisory System** — agentički sistem zasnovan na LangGraph-u koji odgovara na laička pitanja vezana za GDPR srpskim jezikom. Sistem koristi više LLM agenata organizovanih u graf koji iterativno istražuje, evaluira i sastavlja pravni izveštaj.

Projekat je u fazi razvoja. RAG pipeline postoji kao skeleton ali još nije integrisan u agenta (agent trenutno koristi web pretragu).

---

## Struktura projekta

```
agentic_ai_project/
├── src/
│   └── legal_advisor/          # Glavni paket
│       ├── agent.py            # LangGraph graf i svi agentički node-ovi
│       ├── data_loader.py      # Prazan — za buduće učitavanje dokumenata
│       ├── embedding.py        # EmbeddingPipeline (sentence-transformers LaBSE)
│       └── vectorstore.py      # Skeleton — za buduće čuvanje embeddings-a
├── eval/
│   ├── critic_eval.py          # Evaluacija critic/evaluator agenta (hallucination detection)
│   ├── feature_eval.py         # Evaluacija legal_analytics agenta (keyword/concept quality)
│   └── testset_generator.py    # Generiše test set pitanja koristeći LLM
├── data/                       # JSON test podaci (generišu se sa testset_generator.py)
│   ├── testset_legal.json      # Generisan test set sa expected_article/concepts/keywords
│   └── test_claims.json        # Tvrdnje za critic eval (label: supported/hallucination)
├── notebooks/
│   ├── rag.ipynb               # RAG eksperimenti
│   └── temp.ipynb              # Scratch notebook
├── main.py                     # Entry point — pokreće graph na jednom pitanju
├── pyproject.toml              # uv projekat, Python >=3.14
├── requirements.txt            # Ručna lista dodatnih zavisnosti
└── .env                        # API ključevi (nije u git-u)
```

---

## LangGraph agent (`src/legal_advisor/agent.py`)

### Graf

```
START → legal_analytics → researcher → case_law → evaluator ──► drafter → END
                                            ▲           │
                                            └───────────┘ (ako nije odobreno, max 3 revizije)
```

### Node-ovi

| Node | Model | Uloga |
|------|-------|-------|
| `legal_analytics` | llama-3.3-70b-versatile | Prevodi laičko pitanje u GDPR koncepte i ključne reči (JSON output) |
| `researcher` | llama-3.1-8b-instant | Web pretraga GDPR izvora (Tavily), vraća `legal_sources` |
| `case_law` | llama-4-scout-17b-16e-instruct | Web pretraga sudskih presuda i kazni, vraća `case_sources` |
| `evaluator` | llama-3.3-70b-versatile | Proverava tvrdnje, detektuje halucinacije, odobrava ili vraća na doradu |
| `drafter` | llama-3.3-70b-versatile | Sastavlja finalni izveštaj u 3 dela: sazetak, pravna analiza, preporuke |

### State (`LegalState`)

```python
question: str
concepts: List[str]       # izvučeni GDPR koncepti
keywords: List[str]       # ključne reči za pretragu
legal_sources: List[Dict] # [{title, url, content}]
case_sources: List[Dict]  # [{title, url, content}]
draft_claims: List[Dict]  # [{claim, source_url}]
critique: str             # feedback od evaluatora
approved: bool
revisions: int            # broj iteracija (max 3)
report: str               # finalni izveštaj
```

### Bitne napomene
- Evaluator vrši **tvrdu proveru URL-ova**: svaka tvrdnja mora imati `source_url` koji zaista postoji u `legal_sources` ili `case_sources`, inače se automatski odbija.
- Svaki izveštaj počinje i završava se disclaimerom: *"OBRAZOVNI ALAT — NIJE PRAVNI SAVET."*
- `JSON_AGENTS` (`legal_analytics`, `evaluator`) koriste `response_format: json_object`.

---

## Evaluacija (`eval/`)

### `critic_eval.py`
Izolovana evaluacija evaluator agenta. Testira da li model ispravno detektuje halucinacije u tvrdnjama.
- Ulaz: `data/test_claims.json` — lista `{id, claim, source_url, label}` gde je label `"supported"` ili `"hallucination"`
- Metrika: **Recall** (najvažniji — propuštena halucinacija završi u izveštaju), Precision, Accuracy
- Poredi modele: `llama-3.1-8b-instant` vs `llama-3.3-70b-versatile`
- Pokretanje: `python eval/critic_eval.py` ili sa `--runs 3` za više prolaza

### `feature_eval.py`
Evaluacija `legal_analytics` node-a — da li izvlači ispravne GDPR koncepte i ključne reči.
- Ulaz: `data/test_legal.json` (generiše `testset_generator.py`)
- Metrika: leksički overlap (precision/recall) na skupovima pojmova, hit rate na tačnom GDPR članu
- Sadrži i `score_retrieval()` — proverava da li retriever pronalazi pravi GDPR član

### `testset_generator.py`
Generiše test set koristeći `llama-3.3-70b-versatile`. Za svako od 26 predefinisanih pitanja LLM vraća:
- `expected_article` (npr. "17" za pravo na brisanje)
- `acceptable_articles` (alternativni relevantni članovi)
- `expected_concepts` i `expected_keywords`
- Izlaz: `data/testset_legal.json`

---

## RAG Pipeline (`src/legal_advisor/`)

Postoji kao skeleton, još nije integrisan u agenta (agent koristi web).

- **`embedding.py`** — `EmbeddingPipeline`: chunking dokumenata (`RecursiveCharacterTextSplitter`, chunk_size=1000, overlap=200) + embeddings (`sentence-transformers/LaBSE`, višejezični model)
- **`vectorstore.py`** — prazan skeleton za čuvanje i pretraživanje embeddings-a
- **`data_loader.py`** — prazan, za učitavanje pravnih dokumenata

Planirani naredni korak: zameniti `researcher` node sa RAG pretragom umesto weba.

---

## Environment varijable (`.env`)

```
GROQ_API_KEY=...       # Groq API za sve LLM pozive
TAVILY_API_KEY=...     # Tavily za web pretragu
GOOGLE_API_KEY=...     # Google Gemini (nije trenutno korišćen u agentu)
```

---

## Dependency management

Projekat koristi **uv**. Zavisnosti su u `pyproject.toml`:

```
langchain, langchain-community, langchain-groq, langchain-google-genai,
langchain-openai, langchain-tavily, langchain-text-splitters,
langgraph, langsmith, sentence-transformers, python-dotenv,
ipykernel, pandas
```

Instalacija: `uv sync`

---

## Pokretanje

```bash
# Pokretanje agenta na jednom pitanju
python main.py

# Generisanje test seta
python eval/testset_generator.py

# Evaluacija critic agenta
python eval/critic_eval.py
python eval/critic_eval.py --runs 3

# Evaluacija feature extraction
python eval/feature_eval.py
```

---

## Poznati problemi i TODO

- `data_loader.py` i `vectorstore.py` su prazni — RAG nije funkcionalan
- `evaluate()` funkcija u `agent.py` ima bug-ove (pogrešne varijable `data`, `label`, nedostaje `pd` import) — duplira logiku iz `eval/` foldera, verovatno za brisanje
- `critic_eval.py` — promenljiva `SYSTEM` je definisana kao `LEGAL_ANALYTICS_SYSTEM` ali se referencuje kao `SYSTEM` u `evaluate_once()` — bug
- `args` se koristi u `critic_eval.py` ali `argparse` parser nije inicijalizovan u `main()`
- Plan: dodati RAG umesto web pretrage u `researcher` node
- Plan: zasebna evaluacija za svaki node (Andrew Ng pristup)

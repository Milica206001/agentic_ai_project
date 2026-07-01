from typing import List, Any
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
from langchain_core.documents import Document
import re
import unicodedata
import logging
from dotenv import load_dotenv
import os
from .data_loader import load_all_documents

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Regexi
# ---------------------------------------------------------------------------
# Header "Official Journal" se u PDF-u prelama na zasebne redove:
#   4.5.2016
#   L 119/1
#   Official Journal of the European Union
#   EN
# Svaki red hvatamo zasebno (red mora biti SAMO ta stvar -> ^...$).
HEADER_LINE_RE = re.compile(
    r"^\s*("
    r"\d{1,2}\.\d{1,2}\.\d{4}"                      # datum: 4.5.2016
    r"|L\s*\d+/\d+"                                 # L 119/1
    r"|Official Journal of the European Union"      # naziv lista
    r"|EN"                                          # jezik
    r")\s*$",
    re.IGNORECASE,
)

load_dotenv()
FOOTNOTE_PATH = os.path.join(os.getenv("DATA_DIR",""),"footnotes.txt")
print(FOOTNOTE_PATH)
CHAPTER_RE = re.compile(r"^\s*#*\s*CHAPTER\s+([IVXLC]+)\s*$", re.IGNORECASE)
ARTICLE_RE = re.compile(r"^\s*#*\s*Article\s+(\d+)\s*$", re.IGNORECASE)
RECITAL_RE = re.compile(r"^\s*\((\d{1,3})\)")
SECTION_RE = re.compile(r"^\s*#*\s*Section\s+(\d+)\s*$", re.IGNORECASE)

# Footnote marker bilo gde u tekstu: "(1)", "(12)" ...
FN_MARKER_RE = re.compile(r"\(\d{1,3}\)")

# Koliko redova maksimalno spajamo dok pokusavamo da prepoznamo footnote.
MAX_FN_LOOKAHEAD = 4


def _normalize(text: str) -> str:
    """
    Svodi tekst na uporedivu formu:
    - NFKC: ligature, superscript brojevi (vazno za footnote markere), full-width znakovi
    - sve crtice -> '-'
    - sve vrste razmaka (nbsp \\xa0, tanki razmaci) -> obican space
    - markdown sum (*, _, `, #, >) skinut
    - whitespace kolabiran u jedan space, lowercase
    """
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"[\u2010-\u2015\u2212]", "-", text)        
    text = re.sub(r"[\u00a0\u202f\u2009\u200a]", " ", text)   
    text = re.sub(r"[*_`#>]", "", text)                       
    text = re.sub(r"\s+", " ", text)
    return text.strip().lower()

def load_footnote_fingerprints(path: str = FOOTNOTE_PATH) -> List[str]:
    if not os.path.exists(path):
        logger.warning("footnotes file not found: %s (no footnotes filtered)", path)
        return []
    fps = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                norm = _normalize(line)
                if norm:
                    fps.append(norm)
    # duze prvo -> precizniji match pre kracih
    fps.sort(key=len, reverse=True)
    return fps

class EmbeddingPipeline:
    def __init__(self, model: SentenceTransformer = None,
                 model_name: str = "sentence-transformers/LaBSE",
                 chunk_size: int = 1000, chunk_overlap: int = 200,
                 footnotes: List[str] = None):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.model = model if model is not None else SentenceTransformer(model_name)
        self.footnotes = load_footnote_fingerprints()
        logger.info("Loaded %d footnote fingerprints.", len(self.footnotes))

    def _is_header(self, line: str) -> bool:
        return bool(HEADER_LINE_RE.match(line))
    

    def _fingerprint_for(self, norm_text: str):
        """
        Vraca fingerprint koji odgovara datom (normalizovanom) tekstu, ili None.
        Match je u oba smera:
          - norm_text je PREFIKS fusnote  -> prelomljeni komad (jos nije ceo)
          - fusnota je prefiks norm_text  -> cela fusnota (mozda + visak iza)
        Anchor 20 znakova da '(1) oj c 229...' ne pomesa recital '(1) the ...'.
        """
        if not norm_text or not FN_MARKER_RE.match(norm_text):
            return None
        for fp in self.footnotes:
            if len(fp) < 20:
                if norm_text.startswith(fp):
                    return fp
                continue
            # cela fusnota (ili duza) stane u tekst
            if norm_text.startswith(fp):
                return fp
            # tekst je prefiks fusnote (prelomljeni pocetni komad)
            if len(norm_text) >= 20 and fp.startswith(norm_text):
                return fp
            # redak slucaj: kratak srednji komad koji je deo fusnote
            if len(norm_text) >= 20 and norm_text in fp:
                return fp
        return None

    def _consume_footnote(self, raw_lines: List[str], start: int):
        """
        Pokusava da prepozna footnote koja POCINJE na liniji `start`
        (footnote moze biti prelomljena preko vise redova).

        Vraca (next_index, prefix_keep) gde:
          - next_index: indeks PRVE linije posle pojedene footnote
                        (== start ako footnote nije prepoznata),
          - prefix_keep: tekst koji treba zadrzati sa POSLEDNJE pojedene
                        linije (ako se footnote zavrsila u sredini reda,
                        ostatak tog reda je pravi tekst), inace "".

        Kljucna razlika u odnosu na staru verziju:
        NE gutamo "do sledeceg recitala/chaptera", nego gutamo TACNO
        onoliko redova koliko fusnota traje (poredeci sa fingerprintom).
        Time se ne jede pravi tekst koji sledi posle fusnote.
        """
        n = len(raw_lines)
        combined = ""
        best_end = -1          # poslednji indeks koji je deo fusnote
        matched_fp = None

        j = start
        steps = 0
        while j < n and steps < MAX_FN_LOOKAHEAD:
            piece = raw_lines[j].strip()
            if not piece:
                j += 1
                steps += 1
                continue
            combined = (combined + " " + piece).strip() if combined else piece
            norm = _normalize(combined)
            fp = self._fingerprint_for(norm)
            if fp is not None:
                # da li smo vec dostigli ili presli celu fusnotu?
                if len(norm) >= len(fp):
                    best_end = j
                    matched_fp = fp
                    break
                # jos uvek prefiks fusnote -> nastavi da spajas
                best_end = j
                matched_fp = fp
            else:
                # combined vise nije ni prefiks ni nadskup nijedne fusnote
                if best_end >= 0:
                    break
                # ni prvi red nije fusnota -> ovo uopste nije footnote
                return start, ""
            j += 1
            steps += 1

        if best_end < 0 or matched_fp is None:
            return start, ""

        # Da li je footnote zavrsila u SREDINI poslednjeg reda?
        # Ako jeste, rep tog reda je pravi tekst koji treba zadrzati.
        prefix_keep = ""
        last_line = raw_lines[best_end].strip()
        norm_last_full = _normalize(combined)  # ceo spojeni normalizovan
        # koliko karaktera fusnote "vise" ima od fingerprinta u spojenom tekstu
        extra = len(norm_last_full) - len(matched_fp)
        if extra > 2:
            # postoji visak iza fusnote -> nadji gde se zavrsava fusnota u
            # ORIGINALNOM poslednjem redu i zadrzi ostatak.
            # Heuristika: fusnote se cesto zavrsavaju sa ").", ") ." ili samo ".".
            m = re.search(r"\)\s*\.", last_line)
            if m:
                tail = last_line[m.end():].strip()
                if tail and _normalize(tail) not in matched_fp:
                    prefix_keep = tail

        return best_end + 1, prefix_keep

    def _strip_inline_footnote(self, line: str) -> str:
        """
        RUPA 1: footnote NIJE na pocetku reda nego u sredini/na kraju, posle
        pravog teksta. Npr:
            '...slobodnom protoku takvih podataka. (1) directive (eu) 2016/680...'
        Trazimo footnote marker '(n)' negde u redu i proveravamo da li tekst
        OD TOG MARKERA do kraja odgovara nekoj fusnoti. Ako da -> odsecamo rep,
        a zadrzavamo pravi tekst ispred.
        """
        for m in FN_MARKER_RE.finditer(line):
            if m.start() == 0:
                continue  # to hvata _consume_footnote (footnote na pocetku)
            tail = line[m.start():].strip()
            if self._fingerprint_for(_normalize(tail)) is not None:
                head = line[:m.start()].rstrip()
                # zadrzi samo ako ispred ima smislenog teksta
                if len(head) >= 3:
                    return head
        return line

    def chunk_documents(self, documents: List[Any]) -> List[Any]:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " ", ""],
            add_start_index=True,
        )

        out: List[Document] = []
        dropped = 0

        for doc in documents:
            chapter = "unknown"
            article = None
            recital = None
            section = None
            seen_chapter = False
            block: List[str] = []

            def flush():
                content = "\n".join(block).strip()
                block.clear()
                if not content:
                    return
                meta = {
                    **doc.metadata,
                    "chapter": chapter,
                    "section": section if section else "n/a",
                    "article": article if article else "n/a",
                    "recital": recital if recital else "n/a",
                }
                if len(content) <= self.chunk_size:
                    out.append(Document(page_content=content, metadata=meta))
                else:
                    for piece in splitter.split_text(content):
                        out.append(Document(page_content=piece, metadata=dict(meta)))

            raw_lines = [ln.strip() for ln in doc.page_content.splitlines()]
            n = len(raw_lines)
            i = 0
            while i < n:
                line = raw_lines[i]
                if not line:
                    i += 1
                    continue

                # 1) header/footer: zasebni prelomljeni redovi -> baci
                if self._is_header(line):
                    i += 1
                    continue

                # 2) footnote NA POCETKU reda (mozda prelomljena preko vise redova).
                #    Pojede TACNO koliko fusnota traje (ne do sledece strukture).
                norm_line = _normalize(line)
                if self._fingerprint_for(norm_line) is not None:
                    next_i, prefix_keep = self._consume_footnote(raw_lines, i)
                    if next_i > i:
                        dropped += 1
                        i = next_i
                        if prefix_keep:
                            # rep posle fusnote je pravi tekst -> obradi ga normalno
                            raw_lines[i - 1] = prefix_keep
                            i -= 1
                        continue

                # 3) footnote U SREDINI reda (posle pravog teksta) -> odseci rep
                cleaned = self._strip_inline_footnote(line)
                if cleaned != line:
                    line = cleaned  # zadrzavamo pravi tekst, footnote rep bacen

                # 4) struktura GDPR-a
                if m := CHAPTER_RE.match(line):
                    flush()
                    chapter, article, recital = m.group(1), None, None
                    seen_chapter = True
                elif seen_chapter and (m := SECTION_RE.match(line)):
                    flush()
                    section_num = m.group(1)
                    # naziv sekcije je u sledecem nepraznom redu
                    title = ""
                    k = i + 1
                    while k < n and not raw_lines[k].strip():
                        k += 1
                    if k < n and not (
                        ARTICLE_RE.match(raw_lines[k]) or
                        CHAPTER_RE.match(raw_lines[k]) or
                        SECTION_RE.match(raw_lines[k])
                    ):
                        title = raw_lines[k].strip()
                        i = k          # preskoci i red sa nazivom
                    section = f"{section_num} {title}".strip()
                    article, recital = None, None
                elif seen_chapter and (m := ARTICLE_RE.match(line)):
                    flush()
                    article, recital = m.group(1), None
                elif not seen_chapter and (m := RECITAL_RE.match(line)):
                    flush()
                    recital = m.group(1)

                block.append(line)
                i += 1

            flush()

        logger.info("Split %d docs into %d chunks (dropped %d footnote/header blocks).",
                    len(documents), len(out), dropped)
        return out

    def embed_chunks(self, chunks: List[Any]) -> List[list]:
        texts = []
        for c in chunks:
            meta = c.metadata or {}
            art = meta.get("article", "n/a")
            rec = meta.get("recital", "n/a")
            if art and art != "n/a":
                prefix = f"Clan {art}. "
            elif rec and rec != "n/a":
                prefix = f"Uvodna odredba {rec}. "
            else:
                prefix = ""
            texts.append(prefix + c.page_content)
        print(f"[INFO] Embedding {len(texts)} chunks...")
        embeddings = self.model.encode(texts, show_progress_bar=True)
        return embeddings.tolist()
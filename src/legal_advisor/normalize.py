import unicodedata

# Koristi se za BM25 / leksicki sloj.


_REPL = {
    "č": "c", "ć": "c", "š": "s", "ž": "z", "đ": "dj",
    "Č": "c", "Ć": "c", "Š": "s", "Ž": "z", "Đ": "dj",
}

_SUFFIXES = [
    "ovanjima", "ivanjima", "avanjima",
    "ovanja", "ovanju", "ovanje", "ivanja", "ivanju", "ivanje",
    "avanja", "avanju", "avanje",
    "anjima", "enjima",
    "anja", "anju", "anje", "enja", "enju", "enje", "njima", "nja", "nju", "nje",
    "ijama", "ijema", "ija", "iju", "ije", "iji",
    "ima", "ama", "oga", "ega", "omu", "emu",
    "ih", "im", "om", "em", "og", "eg",
    "ti", "ci", "la", "lo", "li", "le",
    "a", "o", "u", "e", "i",
]
_MIN_STEM = 4  
 
 
def stem(token: str) -> str:
    if len(token) <= _MIN_STEM:
        return token
    for suf in _SUFFIXES:
        if token.endswith(suf) and len(token) - len(suf) >= _MIN_STEM:
            return token[: -len(suf)]
    return token

def tokenize(text: str):
    return [stem(t) for t in normalize(text).split()]
 

def normalize(text: str) -> str:
    if not text:
        return ""
    text = text.lower()
    for a, b in _REPL.items():
        text = text.replace(a, b)
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    return text


def tokenize(text: str):
    return normalize(text).split()
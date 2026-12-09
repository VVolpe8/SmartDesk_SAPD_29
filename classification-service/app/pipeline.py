"""Pipes and Filters del Classification Service.

Ogni filtro ha una sola responsabilita' e un'interfaccia comune (testo in ingresso,
testo/vettore in uscita). Gli stessi filtri sono usati in addestramento (train.py)
e in inferenza (main.py), garantendo coerenza tra le due fasi.

    testo grezzo -> [validazione] -> [normalizzazione] -> [TF-IDF parole + caratteri] -> [classificatore] -> [soglia]

Il classificatore non e' fissato qui: train.py confronta Naive Bayes, Logistic Regression e
Linear SVM calibrata e sceglie il migliore in cross-validation.
"""
import re
import unicodedata

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer

MIN_LEN = 10
MAX_LEN = 5000

# Stopword italiane essenziali (sklearn fornisce solo quelle inglesi).
ITALIAN_STOPWORDS = sorted({
    "a", "ad", "al", "alla", "alle", "agli", "ai", "allo", "anche", "che", "chi", "ci",
    "come", "con", "così", "cosi", "da", "dal", "dalla", "dalle", "dai", "dagli", "dallo",
    "del", "della", "delle", "dei", "degli", "dello", "di", "e", "ed", "è", "gli", "ha",
    "hanno", "ho", "i", "il", "in", "io", "la", "le", "lei", "lo", "loro", "lui", "ma",
    "me", "mi", "mia", "mie", "miei", "mio", "ne", "nel", "nella", "nelle", "nei", "negli",
    "nello", "noi", "non", "o", "per", "più", "piu", "quale", "quando", "quella", "quelle",
    "quelli", "quello", "questa", "queste", "questi", "questo", "se", "si", "sia", "sono",
    "su", "sul", "sulla", "sulle", "sui", "sugli", "sullo", "suo", "sua", "tra", "fra",
    "ti", "tu", "un", "una", "uno", "vi", "voi", "salve", "buongiorno", "buonasera",
    "grazie", "gentile", "cordiali", "saluti", "vorrei", "sapere",
})


class InvalidInputError(ValueError):
    """Sollevata dal primo filtro: interrompe la pipeline con un esito di errore esplicito."""


# --- Filtro 1: validazione dell'input -------------------------------------------------
def validate(text: str) -> str:
    if not isinstance(text, str):
        raise InvalidInputError("Il testo del ticket deve essere una stringa.")
    text = text.strip()
    if len(text) < MIN_LEN:
        raise InvalidInputError(f"Il ticket deve contenere almeno {MIN_LEN} caratteri.")
    if len(text) > MAX_LEN:
        raise InvalidInputError(f"Il ticket non può superare {MAX_LEN} caratteri.")
    return text


# --- Filtro 2: normalizzazione del testo ----------------------------------------------
def normalize_one(text: str) -> str:
    text = text.lower()
    text = re.sub(r"\S+@\S+", " ", text)          # e-mail
    text = re.sub(r"https?://\S+", " ", text)     # URL
    text = re.sub(r"\d+", " ", text)              # numeri (matricole, importi, date)
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))  # rimuove accenti
    text = re.sub(r"[^a-z\s]", " ", text)         # punteggiatura e simboli
    return re.sub(r"\s+", " ", text).strip()


def normalize(texts):
    return [normalize_one(t) for t in texts]


# Le stopword passano dalla stessa normalizzazione del testo (es. "più" -> "piu").
_STOPWORDS = sorted({normalize_one(w) for w in ITALIAN_STOPWORDS})


def word_vectorizer(ngram_max: int = 2) -> TfidfVectorizer:
    """TF-IDF su parole (unigrammi o unigrammi + bigrammi), senza stopword italiane."""
    return TfidfVectorizer(
        stop_words=_STOPWORDS,
        ngram_range=(1, ngram_max),
        sublinear_tf=True,
        min_df=1,
    )


def char_vectorizer() -> TfidfVectorizer:
    """TF-IDF su n-grammi di 3-5 caratteri dentro le parole: robusto a refusi e varianti
    morfologiche dell'italiano (es. "iscrizione"/"iscriversi") senza bisogno di uno stemmer."""
    return TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        sublinear_tf=True,
        min_df=2,
    )


def build_pipeline(clf=None, use_char: bool = True, ngram_max: int = 2) -> Pipeline:
    """Filtri 2-4 come scikit-learn Pipeline (serializzata con joblib dopo il training).

    Il filtro di vettorizzazione e' l'unione di due rappresentazioni TF-IDF (parole e
    caratteri); quella sui caratteri puo' essere disattivata ("drop") in fase di model selection.
    Il classificatore deve fornire predict_proba, necessario per la soglia di confidenza.
    """
    if clf is None:
        clf = LogisticRegression(C=10.0, max_iter=3000, class_weight="balanced")
    return Pipeline([
        ("normalize", FunctionTransformer(normalize)),
        ("features", FeatureUnion([
            ("word", word_vectorizer(ngram_max)),
            ("char", char_vectorizer() if use_char else "drop"),
        ])),
        ("clf", clf),
    ])

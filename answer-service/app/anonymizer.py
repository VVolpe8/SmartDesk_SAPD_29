"""Filtro di anonimizzazione: nessun dato personale deve raggiungere Gemini (GDPR).

1. regex per i dati a formato fisso (e-mail, codice fiscale, telefono, IBAN, matricola);
2. nomi presentati dallo studente ("sono vito lorusso", "mi chiamo anna bianchi"): riconosciuti
   anche se scritti in minuscolo, quando la parola dopo la formula di presentazione e' un nome
   proprio italiano di un elenco (gazetteer); il cognome che segue viene incluso;
3. nomi preceduti da un titolo ("prof. Rossi", "la dott.ssa Bianchi");
4. spaCy (modello italiano) per gli altri nomi di persona, con due correzioni ai suoi errori:
   - EntityRuler prima del NER: corsi, materie e piattaforme ("Fisica II", "Esse3") non possono
     diventare persone (vedi entity_rules.py);
   - un'entita' "persona" di una sola parola si maschera solo se e' un nome proprio dell'elenco:
     cosi' "Buonasera", "Quanti", "Posso", "Saluti" a inizio frase non vengono sostituiti.
"""
import re

import spacy

from app.entity_rules import PATTERNS as _DOMAIN_PATTERNS

_nlp = spacy.load("it_core_news_sm")
_nlp.add_pipe("entity_ruler", before="ner").add_patterns(_DOMAIN_PATTERNS)

# L'ordine conta: prima i pattern piu' specifici.
_PATTERNS = [
    (re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"), "[EMAIL]"),
    (re.compile(r"\b[A-Z]{6}\d{2}[A-EHLMPR-T]\d{2}[A-Z]\d{3}[A-Z]\b", re.IGNORECASE), "[CODICE_FISCALE]"),
    (re.compile(r"\bIT\d{2}[A-Z]\d{10}[0-9A-Z]{12}\b", re.IGNORECASE), "[IBAN]"),
    (re.compile(r"(?:\+39[\s.-]?)?\b3\d{2}[\s.-]?\d{3}[\s.-]?\d{3,4}\b"), "[TELEFONO]"),
    (re.compile(r"\b(matricola|matr\.?)\s*(?:n\.?|nr\.?|numero)?\s*:?\s*\d{4,8}\b", re.IGNORECASE), r"\1 [MATRICOLA]"),
    (re.compile(r"\b\d{6}\b"), "[MATRICOLA]"),  # numeri a 6 cifre isolati (tipico formato matricola)
]

# Nomi propri italiani piu' comuni. Si usano solo subito dopo una formula di presentazione, quindi
# anche nomi che sono parole comuni (es. "serena") non causano sostituzioni nel resto del testo.
_FIRST_NAMES = set("""
alessandro alessia alberto alice andrea angela angelo anna antonella antonio arianna aurora
beatrice benedetta bianca carlo carla carmela carmine caterina cesare chiara claudia claudio cosimo
cristina cristian daniela daniele dario davide debora denise diego domenico donato edoardo elena
eleonora elisa elisabetta emanuele emma enrico erika fabio fabrizio federica federico filippo
francesca francesco franco gabriele gabriella gaetano giacomo gianluca gianni giorgia giorgio
giovanna giovanni giulia giulio giuseppe giuseppina gloria grazia graziana greta ilaria irene
jacopo laura leonardo letizia lorenzo luca lucia luciano luigi luisa manuela marco margherita
maria mariangela marianna mario marta martina massimo matilde matteo mattia maurizio michela
michele miriam monica nadia nicola nicolo noemi paola paolo pasquale patrizia pietro raffaele
raffaella riccardo rita roberta roberto rocco rosa rosanna rossella ruggiero sabrina salvatore
samuele sara saverio serena sergio silvia simona simone sofia stefania stefano teresa tommaso
valentina valeria valerio vincenzo viola vito vittoria
""".split())

# Parole che chiudono il nome: dopo il nome proprio si includono fino a due parole di cognome,
# fermandosi alla punteggiatura o a una di queste parole (congiunzioni, verbi e forme frequenti).
_STOP = set("""
e ed o ma che non ho ha sono sto vorrei volevo avrei scrivo chiedo devo posso mi ti si ci vi
matricola matr studente studentessa iscritto iscritta al allo alla ai agli alle a da in con per su
del dello della dei degli delle nel nello nella nei negli nelle il lo la i gli le un uno una
del corso anno primo secondo terzo fuori qui grazie salve buongiorno buonasera ciao
perché perche perchè quando come dove se anche già gia molto ancora
""".split())
_PARTICLES = {"de", "di", "del", "della", "dello", "d", "la", "lo", "le", "li", "van", "von"}

_INTRO = re.compile(r"\b(?:sono|mi chiamo|il mio nome (?:è|e'|e)|sottoscritt[oa])\s+", re.IGNORECASE)
_WORD = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)?")


def _mask_introduced_names(text: str) -> str:
    """Sostituisce con [NOME] il nome (e cognome) che segue una formula di presentazione, se la
    prima parola e' un nome proprio dell'elenco: funziona anche con il testo tutto in minuscolo."""
    spans = []
    for m in _INTRO.finditer(text):
        first = _WORD.match(text, m.end())
        if not first or first.group(0).lower() not in _FIRST_NAMES:
            continue
        end, pos = first.end(), first.end()
        for _ in range(3):  # fino a due parole di cognome, piu' un'eventuale particella (de, di...)
            nxt = re.compile(r"[ \t]+").match(text, pos)
            word = _WORD.match(text, nxt.end()) if nxt else None
            if not word:
                break
            w = word.group(0).lower()
            if w in _PARTICLES:  # "de santis", "della rocca": la particella conta solo se segue il cognome
                pos = word.end()
                continue
            if w in _STOP:
                break
            pos = end = word.end()
        spans.append((first.start(), end))
    for start, end in reversed(spans):
        text = text[:start] + "[NOME]" + text[end:]
    return text


# Titolo seguito da un nome con l'iniziale maiuscola ("prof. Rossi", "la professoressa Maria Rossi").
# "ing." e "arch." sono esclusi perche' abbreviano anche "ingegneria" e "architettura".
_TITLED = re.compile(
    r"\b((?i:prof\.?ssa|prof\.|professoressa|professore|dott\.?ssa|dott\.|dottoressa|dottore|dottor"
    r"|sig\.?ra|sig\.|signora|signor|signore))\s+"
    r"([A-ZÀ-Ý][a-zà-ÿ']+(?:\s+(?:[Dd]e|[Dd]i|[Dd]el|[Dd]ella)?\s*[A-ZÀ-Ý][a-zà-ÿ']+)?)")
_DOMAIN_WORDS = {w for p in _DOMAIN_PATTERNS for tok in p["pattern"]
                 for w in tok.get("LOWER", {}).get("IN", []) if isinstance(tok.get("LOWER"), dict)}


def _mask_titled_names(text: str) -> str:
    def repl(m):
        if m.group(2).split()[0].lower() in _DOMAIN_WORDS:  # es. "prof. Fisica": non e' un nome
            return m.group(0)
        return f"{m.group(1)} [NOME]"
    return _TITLED.sub(repl, text)


def anonymize(text: str) -> str:
    for pattern, repl in _PATTERNS:
        text = pattern.sub(repl, text)
    text = _mask_introduced_names(text)
    text = _mask_titled_names(text)

    # Sostituzione dei nomi di persona riconosciuti dal NER (dalla fine per non spostare gli indici).
    doc = _nlp(text)
    for ent in reversed(doc.ents):
        if ent.label_ != "PER":
            continue
        # Regola "parola singola": saluti e verbi a inizio frase sono l'errore tipico del NER.
        if len(ent) == 1 and ent.text.lower() not in _FIRST_NAMES:
            continue
        text = text[: ent.start_char] + "[NOME]" + text[ent.end_char:]
    return text

"""Regole di dominio per il NER (EntityRuler di spaCy).

Il modello statistico di spaCy e' addestrato su notizie e Wikipedia: nomi di corsi, materie e
piattaforme universitarie ("Fisica II", "Ingegneria Meccanica", "Esse3") non li conosce e spesso li
scambia per nomi di persona. Questi pattern li marcano come entita' DOMINIO *prima* del NER, che
quindi non puo' piu' etichettarli come persone: arrivano intatti a Gemini.
"""

PLATFORMS = [
    "esse3", "universitaly", "pagopa", "spid", "almalaurea", "teams", "moodle", "office", "outlook",
    "onedrive", "zoom", "github", "matlab", "autocad", "solidworks", "linkedin", "facebook", "telegram",
    "instagram", "whatsapp", "youtube", "chatgpt", "cus", "isee", "inps", "adisu", "erasmus", "ofa",
    "cfu", "poliba",
]
# Parole che compongono i nomi di materie e corsi di laurea.
SUBJECTS = [
    "fisica", "analisi", "matematica", "geometria", "algebra", "chimica", "meccanica", "elettrotecnica",
    "informatica", "elettronica", "automatica", "automazione", "controlli", "automatici", "ricerca",
    "operativa", "basi", "dati", "fondamenti", "scienza", "costruzioni", "tecnica", "termodinamica",
    "idraulica", "statistica", "economia", "programmazione", "calcolatori", "reti", "sistemi", "segnali",
    "misure", "disegno", "industriale", "gestionale", "civile", "edile", "ambientale", "elettrica",
    "energetica", "aerospaziali", "medicali", "navali", "telecomunicazioni", "materiali", "ingegneria",
    "architettura", "design", "tecnologie", "internet", "razionale", "applicata", "impianti", "macchine",
    "strutture", "topografia", "urbanistica", "robotica", "comunicazioni", "creatività", "digitale",
    "calcolo", "numerico", "electronics", "engineering",
]
CONNECTORS = ["di", "dei", "delle", "della", "del", "e", "per"]

PATTERNS = [
    {"label": "DOMINIO", "pattern": [{"LOWER": {"IN": PLATFORMS}}]},
    {"label": "DOMINIO", "pattern": [{"LOWER": {"REGEX": r"^tolc-?[a-z]*$"}}]},
    # Materia o corso: una parola dell'elenco, eventualmente seguita da altre parole dell'elenco o
    # connettivi ("Basi di Dati", "Ingegneria dei Sistemi Medicali") e da un numero ("Fisica II").
    {"label": "DOMINIO", "pattern": [
        {"LOWER": {"IN": SUBJECTS}},
        {"LOWER": {"IN": SUBJECTS + CONNECTORS}, "OP": "*"},
        {"TEXT": {"REGEX": r"^(I{1,3}|IV|V|[AB12])$"}, "OP": "?"},
    ]},
]

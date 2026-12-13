"""Anteprima del prompt che l'Answer Service invierebbe a Gemini, SENZA chiamare Gemini.

Esegue sul ticket gli stessi filtri dell'endpoint /answer, fermandosi prima dell'adapter Gemini:
    validazione -> scelta dello store -> anonimizzazione -> prompt da template
e stampa sul terminale ogni passaggio: testo originale, dati personali sostituiti e prompt finale.

Se la categoria non viene indicata, la chiede al Classification Service come nel caso d'uso 3
(se il classificatore va in fallback o "fuori ambito", Gemini non verrebbe chiamato).

Uso (dalla root del progetto, con i servizi avviati):
    docker compose exec answer-service python -m scripts.preview_prompt "testo del ticket" --category "Tasse e contributi"
    docker compose exec answer-service python -m scripts.preview_prompt "testo del ticket"
    docker compose exec -it answer-service python -m scripts.preview_prompt          (modalita' interattiva)
"""
import argparse
import difflib
import json
import os
import re
import urllib.request

# Garanzia che nessuna chiamata a Gemini sia possibile: l'Answer Service viene caricato con l'adapter
# finto (MockAdapter), che comunque questo script non usa.
os.environ["GEMINI_MOCK"] = "true"

from pydantic import ValidationError  # noqa: E402

from app.anonymizer import anonymize  # noqa: E402
from app.main import AnswerRequest, load_stores  # noqa: E402
from app.prompt import build_prompt  # noqa: E402

CLASSIFICATION_URL = os.getenv("CLASSIFICATION_URL", "http://classification-service:8000")
SEP = "=" * 78


def section(title: str) -> None:
    print(f"\n{SEP}\n{title}\n{SEP}")


def classify(text: str) -> dict:
    req = urllib.request.Request(f"{CLASSIFICATION_URL}/classify", data=json.dumps({"text": text}).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=10) as r:
        return json.loads(r.read())


def replacements(original: str, anonymized: str) -> list[tuple[str, str]]:
    """Coppie (testo originale, segnaposto) ricavate confrontando i due testi parola per parola."""
    a, b = original.split(), anonymized.split()
    out = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes():
        if op != "equal":
            out.append((" ".join(a[i1:i2]), " ".join(b[j1:j2])))
    return out


def preview(text: str, category: str | None) -> None:
    section("1. TICKET ORIGINALE (quello che scrive lo studente)")
    print(text)

    if not category:
        section("Categoria non indicata: la chiedo al Classification Service (come nel caso d'uso 3)")
        try:
            res = classify(text)
        except Exception as e:  # servizio spento o non raggiungibile
            print(f"Classification Service non raggiungibile ({e}). Indica la categoria con --category.")
            return
        print(f"esito: {res['status']}, categoria: {res.get('category')}, confidenza: {res.get('confidence')}")
        if res["status"] != "ok":
            print("\n-> Gemini NON verrebbe chiamato: l'orchestratore risponde allo studente con il messaggio "
                  "di fallback senza passare dall'Answer Service.")
            return
        category = res["category"]

    try:  # filtro 1: stessa validazione dell'endpoint /answer
        req = AnswerRequest(text=text, category=category)
    except ValidationError as e:
        print("\n-> Ticket rifiutato dalla validazione, Gemini NON verrebbe chiamato:")
        for err in e.errors():
            print(f"   - {err['loc'][0]}: {err['msg']}")
        return

    store = load_stores().get(req.category)
    section(f"2. CATEGORIA E STORE DI DOCUMENTI")
    print(f"categoria: {req.category}\nstore File Search: {store}")
    if store is None:
        print("\n-> Nessuno store per questa categoria: l'Answer Service risponde con un fallback, "
              "Gemini NON verrebbe chiamato.")
        return

    safe = anonymize(req.text)  # filtro 2
    section("3. DATI PERSONALI SOSTITUITI (anonimizzazione)")
    subs = replacements(req.text, safe)
    if subs:
        for orig, placeholder in subs:
            print(f"  {orig!r:45} -> {placeholder!r}")
    else:
        print("  nessuno: il ticket non contiene dati personali riconosciuti")
    leftovers = re.findall(r"\[(?:NOME|EMAIL|CODICE_FISCALE|TELEFONO|IBAN|MATRICOLA)\]", safe)
    print(f"\n  segnaposti nel testo: {len(leftovers)}")

    section("4. PROMPT FINALE CHE VERREBBE INVIATO A GEMINI (con lo store indicato sopra)")
    print(build_prompt(safe, req.category))  # filtro 3
    print(f"{SEP}\nGemini NON e' stato chiamato: questa e' solo un'anteprima.")


def interactive() -> None:
    cats = list(load_stores())
    print("Anteprima del prompt per Gemini (nessuna chiamata a Gemini).")
    print("Categorie disponibili: " + "; ".join(f"{i + 1}) {c}" for i, c in enumerate(cats)))
    while True:
        try:
            text = input("\nTicket (invio a vuoto per uscire): ").strip()
        except EOFError:
            break
        if not text:
            break
        choice = input("Categoria (numero, oppure invio per farla scegliere al classificatore): ").strip()
        category = cats[int(choice) - 1] if choice.isdigit() and 1 <= int(choice) <= len(cats) else None
        preview(text, category)


def main():
    parser = argparse.ArgumentParser(description="Anteprima del prompt per Gemini, senza chiamarlo")
    parser.add_argument("text", nargs="?", help="testo del ticket (se assente: modalita' interattiva)")
    parser.add_argument("--category", help="categoria (se assente: la sceglie il classificatore)")
    args = parser.parse_args()
    if args.text:
        preview(args.text, args.category)
    else:
        interactive()


if __name__ == "__main__":
    main()

"""Crea un File Search store per ogni categoria e vi carica i PDF ufficiali.

Struttura attesa (cartella docs/ nella root del progetto):
    docs/<nome categoria>/*.pdf

Il nome della cartella DEVE coincidere con l'etichetta della categoria usata nel dataset
del classificatore. Al termine viene scritto config/stores.json (categoria -> store).

Lo script e' ripristinabile: riusa gli store gia' esistenti (cercandoli per nome) e carica
solo i documenti mancanti, quindi puo' essere rilanciato senza creare duplicati.

Uso:
    docker compose run --rm answer-service python -m scripts.setup_stores
    (opzione --reset per eliminare e ricreare da zero gli store)
"""
import argparse
import json
import os
import shutil
import tempfile
import time
import unicodedata
from pathlib import Path

from google import genai

DOCS_DIR = Path(os.getenv("DOCS_DIR", "docs"))
STORES_FILE = Path(os.getenv("STORES_FILE", "config/stores.json"))


def nfc(s: str) -> str:
    """macOS salva i nomi file in forma decomposta (es. 'a' + accento): li ricompone."""
    return unicodedata.normalize("NFC", s)


def wait(client, op):
    while not op.done:
        time.sleep(3)
        op = client.operations.get(op)
    if getattr(op, "error", None):
        raise RuntimeError(op.error)
    return op


def upload(client, store_name: str, pdf: Path, title: str):
    # L'SDK inserisce il nome del file in un header HTTP (solo ASCII): si carica una copia
    # temporanea con nome ASCII, mentre il titolo citato come fonte mantiene gli accenti.
    with tempfile.TemporaryDirectory() as tmp:
        safe = Path(tmp) / (unicodedata.normalize("NFKD", pdf.name).encode("ascii", "ignore").decode() or "doc.pdf")
        shutil.copy(pdf, safe)
        op = client.file_search_stores.upload_to_file_search_store(
            file=str(safe),
            file_search_store_name=store_name,
            config={"display_name": title, "mime_type": "application/pdf"},
        )
        wait(client, op)


def save(stores: dict):
    STORES_FILE.parent.mkdir(parents=True, exist_ok=True)
    STORES_FILE.write_text(json.dumps(stores, indent=2, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reset", action="store_true", help="elimina gli store esistenti prima di ricrearli")
    args = parser.parse_args()

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    stores = json.loads(STORES_FILE.read_text()) if STORES_FILE.exists() else {}
    remote = {s.display_name: s.name for s in client.file_search_stores.list()}  # store gia' su Gemini

    for cat_dir in sorted(p for p in DOCS_DIR.iterdir() if p.is_dir()):
        category = nfc(cat_dir.name)
        pdfs = sorted(cat_dir.glob("*.pdf"))
        if not pdfs:
            print(f"- '{category}': nessun PDF, salto")
            continue

        display = f"smartdesk-{category}"[:100]
        store_name = stores.get(category) or remote.get(display)
        if store_name and args.reset:
            client.file_search_stores.delete(name=store_name, config={"force": True})
            store_name = None
        if store_name is None:
            store_name = client.file_search_stores.create(config={"display_name": display}).name
            print(f"- '{category}': creato {store_name}")
        else:
            print(f"- '{category}': uso lo store esistente {store_name}")
        stores[category] = store_name
        save(stores)

        loaded = {nfc(d.display_name or "") for d in client.file_search_stores.documents.list(parent=store_name)}
        for pdf in pdfs:
            title = nfc(pdf.stem)  # il titolo che Gemini userà come fonte
            if title in loaded:
                print(f"    già presente: {pdf.name}")
                continue
            upload(client, store_name, pdf, title)
            print(f"    caricato {nfc(pdf.name)}")

    print(f"\nConfigurazione salvata in {STORES_FILE}: {list(stores)}")


if __name__ == "__main__":
    main()

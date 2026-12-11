"""Answer Service: validazione -> anonimizzazione -> prompt -> Gemini File Search -> controllo fallback."""
import json
import logging
import os
from pathlib import Path
from typing import Annotated, Literal, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, StringConstraints

from app.anonymizer import anonymize
from app.gemini_adapter import GeminiAdapter, MockAdapter
from app.prompt import NOT_FOUND_MARKER, build_prompt

STORES_FILE = Path(os.getenv("STORES_FILE", "config/stores.json"))
GEMINI_MOCK = os.getenv("GEMINI_MOCK", "false").lower() == "true"

log = logging.getLogger("uvicorn.error")
app = FastAPI(title="SmartDesk - Answer Service")

if GEMINI_MOCK:
    llm = MockAdapter()
elif os.getenv("GEMINI_API_KEY"):
    llm = GeminiAdapter(
        api_key=os.environ["GEMINI_API_KEY"],
        model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
        timeout_s=float(os.getenv("GEMINI_TIMEOUT", "25")),
    )
else:
    llm = None
    log.warning("GEMINI_API_KEY non impostata: le richieste di risposta andranno in fallback (caso 4)")


def load_stores() -> dict[str, str]:
    """Mappa categoria -> File Search store (configurazione esterna, riletta a ogni richiesta)."""
    if not STORES_FILE.exists():
        return {}
    return json.loads(STORES_FILE.read_text())


class AnswerRequest(BaseModel):  # filtro 1: validazione con Pydantic
    # Spazi iniziali e finali rimossi prima del controllo: un testo di soli spazi non raggiunge Gemini.
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=10, max_length=5000)]
    category: str = Field(min_length=1)


class AnswerResponse(BaseModel):
    status: Literal["ok", "fallback"]
    answer: Optional[str] = None
    sources: list[str] = []
    detail: Optional[str] = None


@app.get("/health")
def health():
    return {"status": "ok", "mock": GEMINI_MOCK, "categories": list(load_stores())}


@app.get("/categories")
def categories():
    return list(load_stores())


@app.post("/answer", response_model=AnswerResponse)
def answer(req: AnswerRequest):
    store = load_stores().get(req.category)
    if store is None:
        return AnswerResponse(status="fallback", detail=f"Nessun documento configurato per '{req.category}'")

    safe_text = anonymize(req.text)                 # filtro 2: anonimizzazione
    prompt = build_prompt(safe_text, req.category)  # filtro 3: prompt da template

    if llm is None:
        raise HTTPException(503, "GEMINI_API_KEY non configurata")
    try:                                            # filtro 4: adapter Gemini
        result = llm.generate(prompt, store)
    except Exception as e:
        log.error("Errore Gemini: %s", e)
        raise HTTPException(502, "Servizio LLM non disponibile")

    # Controllo di fallback: marker esplicito o risposta vuota -> nessuna risposta inventata.
    if not result.text or NOT_FOUND_MARKER in result.text:
        return AnswerResponse(status="fallback", detail="Informazione non presente nei documenti")
    return AnswerResponse(status="ok", answer=result.text, sources=result.sources)

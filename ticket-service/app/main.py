"""Ticket Service: orchestratore e unico punto di ingresso del backend.

- Strategy: ogni modalita' scelta dallo studente ha la propria funzione di flusso.
- Timeout e Fallback: qualsiasi errore/timeout dei microservizi diventa un messaggio comprensibile (caso 4).
- Health Check: /health verifica lo stato dei microservizi a valle.
- Validazione unica del ticket all'ingresso: qualsiasi client (frontend, app, bot) riceve sempre una
  risposta con "outcome", anche per un input non valido, e mai un errore tecnico.
"""

import os
from typing import Literal, Optional

import httpx
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel

CLASSIFICATION_URL = os.getenv("CLASSIFICATION_URL", "http://classification-service:8000")
ANSWER_URL = os.getenv("ANSWER_URL", "http://answer-service:8000")
CLASSIFICATION_TIMEOUT = float(os.getenv("CLASSIFICATION_TIMEOUT", "5"))
ANSWER_TIMEOUT = float(os.getenv("ANSWER_TIMEOUT", "30"))

# Stessi limiti del filtro di validazione del Classification Service, applicati a tutte le modalità.
MIN_LEN = 10
MAX_LEN = 5000

DISCLAIMER = ("Questa risposta è generata da un sistema di intelligenza artificiale e non sostituisce "
              "quella ufficiale degli uffici. In caso di dubbi contatta l'ufficio competente.")
# Messaggio unico quando il classificatore non assegna una categoria: sia per confidenza sotto
# soglia (outcome "fallback") sia per richiesta riconosciuta come fuori ambito (outcome "out_of_scope").
MSG_NO_CATEGORY = ("La tua richiesta non sembra riguardare i servizi gestiti da SmartDesk (tasse e contributi, "
                   "ammissioni e immatricolazioni, didattica ed esami, laurea e prova finale). "
                   "Ti invitiamo a rivolgerti al servizio competente del Politecnico.")
MSG_NOT_FOUND = ("Il sistema non è riuscito a trovare una soluzione nei documenti ufficiali per questa categoria. "
                 "Ti invitiamo a contattare di persona l'ufficio competente.")
MSG_UNAVAILABLE = ("Il servizio è temporaneamente non disponibile. Riprova più tardi "
                   "oppure contatta direttamente gli uffici.")
MSG_TOO_SHORT = f"Il ticket deve contenere almeno {MIN_LEN} caratteri."
MSG_TOO_LONG = f"Il ticket non può superare {MAX_LEN} caratteri."
MSG_BAD_REQUEST = "Richiesta non valida: indica il testo del ticket e il tipo di supporto richiesto."

app = FastAPI(title="SmartDesk - Ticket Service")


class TicketRequest(BaseModel):
    text: str  # lunghezza verificata in validate_text, per rispondere con un outcome e non con un 422
    mode: Literal["category", "answer_with_category", "answer"]
    category: Optional[str] = None


class TicketResponse(BaseModel):
    outcome: Literal["category", "answer", "out_of_scope", "fallback", "unavailable", "invalid"]
    message: str
    category: Optional[str] = None
    confidence: Optional[float] = None
    answer: Optional[str] = None
    sources: list[str] = []
    disclaimer: Optional[str] = None


class ServiceUnavailable(Exception):
    pass


async def _post(url: str, payload: dict, timeout: float) -> dict:
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            r = await client.post(url, json=payload)
            r.raise_for_status()
            return r.json()
    except (httpx.HTTPError, ValueError) as e:  # timeout, connessione rifiutata, 4xx/5xx, JSON non valido
        raise ServiceUnavailable(str(e)) from e


async def classify(text: str) -> dict:
    return await _post(f"{CLASSIFICATION_URL}/classify", {"text": text}, CLASSIFICATION_TIMEOUT)


async def generate_answer(text: str, category: str) -> TicketResponse:
    res = await _post(f"{ANSWER_URL}/answer", {"text": text, "category": category}, ANSWER_TIMEOUT)
    if res["status"] != "ok":
        return TicketResponse(outcome="fallback", message=MSG_NOT_FOUND, category=category)
    return TicketResponse(outcome="answer", message="Ecco la risposta basata sui documenti ufficiali.",
                          category=category, answer=res["answer"], sources=res.get("sources", []),
                          disclaimer=DISCLAIMER)


# --- Strategy: un flusso per ciascuna modalità ----------------------------------------
async def flow_category(req: TicketRequest) -> TicketResponse:
    """Caso 1: solo classificazione."""
    res = await classify(req.text)
    if res["status"] == "error":
        return TicketResponse(outcome="invalid", message=res.get("detail") or "Ticket non valido.")
    if res["status"] == "fallback":
        return TicketResponse(outcome="fallback", message=MSG_NO_CATEGORY, confidence=res.get("confidence"))
    if res["status"] == "out_of_scope":
        return TicketResponse(outcome="out_of_scope", message=MSG_NO_CATEGORY, confidence=res.get("confidence"))
    return TicketResponse(outcome="category", category=res["category"], confidence=res["confidence"],
                          message=f"La tua richiesta rientra nella categoria \"{res['category']}\": "
                                  "puoi rivolgerti all'ufficio competente per questa area.")


async def flow_answer_with_category(req: TicketRequest) -> TicketResponse:
    """Caso 2: categoria indicata dallo studente -> solo Answer Service."""
    if not req.category:
        return TicketResponse(outcome="invalid", message="Seleziona una categoria.")
    return await generate_answer(req.text, req.category)


async def flow_answer(req: TicketRequest) -> TicketResponse:
    """Caso 3: classificazione e poi risposta; si interrompe se la categoria non è affidabile
    o se la richiesta è fuori ambito (l'Answer Service non viene chiamato)."""
    first = await flow_category(req)
    if first.outcome != "category":
        return first
    return await generate_answer(req.text, first.category)


STRATEGIES = {
    "category": flow_category,
    "answer_with_category": flow_answer_with_category,
    "answer": flow_answer,
}


def validate_text(text: str) -> Optional[str]:
    """Validazione del ticket, uguale per tutte le modalità: restituisce il messaggio d'errore o None."""
    if len(text) < MIN_LEN:
        return MSG_TOO_SHORT
    if len(text) > MAX_LEN:
        return MSG_TOO_LONG
    return None


@app.exception_handler(RequestValidationError)
async def invalid_request(request: Request, exc: RequestValidationError):
    """Richiesta malformata (campi mancanti, modalità sconosciuta): risposta con outcome, non solo "detail"."""
    return JSONResponse(status_code=422,
                        content=TicketResponse(outcome="invalid", message=MSG_BAD_REQUEST).model_dump())


@app.post("/tickets", response_model=TicketResponse)
async def handle_ticket(req: TicketRequest):
    req.text = req.text.strip()
    error = validate_text(req.text)
    if error:
        return TicketResponse(outcome="invalid", message=error)
    try:
        return await STRATEGIES[req.mode](req)
    except ServiceUnavailable:  # Caso 4: degradazione controllata, mai un errore tecnico allo studente
        return TicketResponse(outcome="unavailable", message=MSG_UNAVAILABLE)


@app.get("/categories")
async def categories():
    """Categorie selezionabili nel caso 2 (quelle che hanno documenti configurati)."""
    try:
        async with httpx.AsyncClient(timeout=CLASSIFICATION_TIMEOUT) as client:
            r = await client.get(f"{ANSWER_URL}/categories")
            r.raise_for_status()
            return r.json()
    except httpx.HTTPError:
        return []


@app.get("/health")
async def health():
    status = {}
    async with httpx.AsyncClient(timeout=3) as client:
        for name, url in (("classification-service", CLASSIFICATION_URL), ("answer-service", ANSWER_URL)):
            try:
                r = await client.get(f"{url}/health")
                status[name] = "ok" if r.status_code == 200 else f"non pronto ({r.status_code})"
            except httpx.HTTPError:
                status[name] = "irraggiungibile"
    return {"ticket-service": "ok", **status}

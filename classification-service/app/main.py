"""Classification Service: espone la pipeline addestrata via REST."""
import os
from pathlib import Path
from typing import Literal, Optional

import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from app.pipeline import InvalidInputError, validate

MODEL_PATH = Path(os.getenv("MODEL_PATH", "model/model.joblib"))
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.7"))
# Classe del dataset per le richieste che non riguardano nessuna delle categorie coperte.
OUT_OF_SCOPE_LABEL = os.getenv("OUT_OF_SCOPE_LABEL", "Altro")

app = FastAPI(title="SmartDesk - Classification Service")
model = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None  # caricato una sola volta all'avvio


class ClassifyRequest(BaseModel):
    text: str


class ClassifyResponse(BaseModel):
    status: Literal["ok", "out_of_scope", "fallback", "error"]
    category: Optional[str] = None
    confidence: Optional[float] = None
    probabilities: dict[str, float] = {}
    detail: Optional[str] = None


@app.get("/health")
def health():
    if model is None:
        raise HTTPException(503, f"Modello non trovato in {MODEL_PATH}: eseguire train.py")
    return {"status": "ok", "classes": [str(c) for c in model.classes_]}


@app.get("/categories")
def categories():
    """Categorie di supporto: la classe "fuori ambito" non e' una categoria selezionabile."""
    if model is None:
        raise HTTPException(503, "Modello non disponibile")
    return [str(c) for c in model.classes_ if str(c) != OUT_OF_SCOPE_LABEL]


@app.post("/classify", response_model=ClassifyResponse)
def classify(req: ClassifyRequest):
    if model is None:
        raise HTTPException(503, "Modello non disponibile")

    # Filtro 1: validazione (un input non valido interrompe la pipeline).
    try:
        text = validate(req.text)
    except InvalidInputError as e:
        return ClassifyResponse(status="error", detail=str(e))

    # Filtri 2-4: normalizzazione -> TF-IDF -> classificatore (scikit-learn Pipeline).
    proba = model.predict_proba([text])[0]
    probs = {str(c): round(float(p), 4) for c, p in zip(model.classes_, proba)}
    best = max(probs, key=probs.get)

    # Filtro finale: soglia di confidenza -> meglio un fallback che una categoria sbagliata.
    if probs[best] < CONFIDENCE_THRESHOLD:
        return ClassifyResponse(status="fallback", confidence=probs[best], probabilities=probs)
    # Richiesta riconosciuta con sicurezza come estranea alle categorie coperte.
    if best == OUT_OF_SCOPE_LABEL:
        return ClassifyResponse(status="out_of_scope", confidence=probs[best], probabilities=probs)
    return ClassifyResponse(status="ok", category=best, confidence=probs[best], probabilities=probs)

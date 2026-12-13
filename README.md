# SmartDesk – Gruppo 29 (SAPD 2026/2027)

Helpdesk intelligente per gli studenti del Politecnico di Bari. SmartDesk:

- **classifica i ticket** in una delle quattro categorie gestite con un modello ML (TF-IDF su parole e
  caratteri + Logistic Regression);
- **riconosce le richieste fuori ambito** (classe `Altro`) e quelle incerte (confidenza sotto soglia),
  rimandando lo studente al servizio competente;
- **genera risposte basate sui documenti ufficiali** tramite **Gemini File Search** (RAG gestito) con il
  modello `gemini-3.1-flash-lite`, dopo aver anonimizzato i dati personali del ticket.

Categorie gestite: `Tasse e contributi`, `Ammissioni e immatricolazioni`,
`Didattica, esami e piani di studio`, `Laurea e prova finale`.

## Architettura

```
Studente ─► frontend (Streamlit, :8501) ─► ticket-service (orchestratore FastAPI)
                                              ├─► classification-service (FastAPI + scikit-learn)
                                              └─► answer-service (FastAPI + Gemini + spaCy) ─► Gemini API + File Search
```

| Servizio | Cartella | Responsabilità |
|---|---|---|
| Web Interface | `frontend/` | Raccoglie il ticket e chiama il Ticket Service |
| Ticket Service | `ticket-service/` | Orchestratore: validazione, scelta della modalità, timeout e fallback |
| Classification Service | `classification-service/` | Classificazione del ticket con soglia di confidenza |
| Answer Service | `answer-service/` | Anonimizzazione, costruzione del prompt e risposta tramite Gemini |

Solo il frontend espone una porta; i microservizi comunicano sulla rete Docker interna.

## Requisiti

- Docker Desktop
- Una API key Gemini gratuita: https://aistudio.google.com/apikey
- Il dataset dei ticket in `classification-service/data/Dataset.csv`
- I PDF ufficiali Poliba suddivisi per categoria in `docs/<categoria>/` (il nome della cartella deve
  coincidere con l'etichetta della categoria)

## Installazione e avvio

Tutti i comandi si eseguono dalla root del progetto.

### 1. Configurazione

```bash
cp .env.example .env
```

Apri `.env` e inserisci `GEMINI_API_KEY`. Le altre variabili principali sono già impostate:

| Variabile | Valore | Significato |
|---|---|---|
| `GEMINI_MODEL` | `gemini-3.1-flash-lite` | Modello Gemini usato con File Search |
| `GEMINI_MOCK` | `false` | `true` per provare il sistema senza consumare quota Gemini |
| `CONFIDENCE_THRESHOLD` | `0.6` | Sotto questa probabilità il ticket va in fallback |
| `CLASSIFICATION_TIMEOUT` / `ANSWER_TIMEOUT` | `5` / `38` s | Timeout dell'orchestratore |
| `GEMINI_TIMEOUT` | `35` s | Timeout della chiamata a Gemini |

### 2. Build delle immagini

```bash
docker compose build
```

### 3. Addestramento del classificatore

```bash
docker compose run --rm classification-service python train.py --data data/Dataset.csv --text-col testo --label-col categoria
```

Lo script confronta più modelli, salva il migliore in `classification-service/model/model.joblib` e le
metriche in `metrics.json`.

### 4. Caricamento dei documenti su Gemini File Search

```bash
docker compose run --rm answer-service python -m scripts.setup_stores
```

Crea uno store per categoria, carica i PDF e scrive `answer-service/config/stores.json`. Può essere
rilanciato dopo aver aggiunto nuovi PDF senza creare duplicati; `--reset` ricrea tutto da zero.

### 5. Avvio del sistema

```bash
docker compose up -d
```

Apri http://localhost:8501

### Comandi utili

```bash
docker compose ps
```
```bash
docker compose logs -f answer-service
```
```bash
docker compose down
```

Se modifichi il codice di un servizio, rifai `docker compose build`.

## Team
Michele Mucedola, Luca Pontassuglia, Vincenzo Volpe.
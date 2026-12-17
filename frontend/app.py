"""Web Interface (thin client): raccoglie il ticket, chiama solo il Ticket Service e mostra l'esito."""
import base64
import os
from pathlib import Path

import httpx
import streamlit as st

TICKET_URL = os.getenv("TICKET_SERVICE_URL", "http://ticket-service:8000")
MIN_LEN, MAX_LEN = 10, 5000  # aiuto immediato per lo studente; la validazione vera è nel Ticket Service
UNAVAILABLE = {"outcome": "unavailable",
               "message": "Il servizio è temporaneamente non disponibile. Riprova più tardi."}

# Due sezioni al posto dei tre radio button:
#  - "office": solo classificatore (mode "category")
#  - "answer": risposta generata; la tendina sceglie tra "answer" (Automatica) e "answer_with_category"
SECTIONS = {
    "office": ("Trova l'ufficio", ":material/apartment:",
               "Il sistema indica l'ufficio a cui rivolgerti."),
    "answer": ("Ottieni una risposta", ":material/forum:",
               "Il sistema risponde in base ai documenti ufficiali. Puoi scegliere tu la categoria "
               "oppure lasciare che la individui il sistema."),
}
AUTO = "Automatica (la individua il sistema)"

LOGO_PATH = Path(__file__).with_name("logo.svg")

st.set_page_config(page_title="SmartDesk · Poliba", page_icon=str(LOGO_PATH), layout="wide")

# Logo accanto al titolo: l'SVG va inline in base64 perché st.title non accetta immagini.
logo_b64 = base64.b64encode(LOGO_PATH.read_bytes()).decode()
st.markdown(
    f'<div style="display:flex;align-items:center;gap:0.75rem;margin-bottom:-0.5rem">'
    f'<img src="data:image/svg+xml;base64,{logo_b64}" alt="" width="56" height="56">'
    f'<span style="font-size:2.75rem;font-weight:700;line-height:1.2">SmartDesk</span></div>',
    unsafe_allow_html=True,
)
st.caption("Helpdesk intelligente per gli studenti del Politecnico di Bari")

st.session_state.setdefault("section", "office")


def select_section(key: str) -> None:
    # Cambiando sezione si nasconde l'esito precedente, che apparteneva all'altra modalità.
    if st.session_state["section"] != key:
        st.session_state["section"] = key
        st.session_state.pop("last_result", None)


@st.cache_data(ttl=60)
def get_categories() -> list[str]:
    try:
        return httpx.get(f"{TICKET_URL}/categories", timeout=5).json()
    except Exception:
        return []


def show_result(res: dict) -> None:
    # Risposta senza la forma attesa (es. errore imprevisto del backend): mai un errore tecnico a video.
    if not isinstance(res, dict) or not isinstance(res.get("message"), str):
        res = UNAVAILABLE
    outcome = res.get("outcome")
    if outcome == "category":
        st.success(res["message"])
        conf = res.get("confidence")
        st.metric("Categoria", res.get("category") or "-",
                  help=f"Confidenza: {conf:.0%}" if isinstance(conf, (int, float)) else None)
    elif outcome == "answer":
        st.info(f"Categoria: **{res.get('category')}**")
        st.markdown(res.get("answer") or "")
        if res.get("sources"):
            st.caption("Documenti consultati: " + ", ".join(res["sources"]))
        if res.get("disclaimer"):
            st.warning(res["disclaimer"], icon="⚠️")
    elif outcome == "invalid":
        st.error(res["message"])
    else:  # out_of_scope / fallback / unavailable
        st.warning(res["message"], icon="ℹ️")


col_form, col_result = st.columns([2, 3], gap="large")

with col_form:
    section = st.session_state["section"]

    # I due pulsanti in alto fanno da selettore di sezione: quello attivo è evidenziato.
    for col, (key, (label, icon, _)) in zip(st.columns(2), SECTIONS.items()):
        col.button(label, icon=icon, use_container_width=True,
                   type="primary" if key == section else "secondary",
                   on_click=select_section, args=(key,))

    with st.container(border=True):
        st.caption(SECTIONS[section][2])
        # Stessa key in entrambe le sezioni: il testo scritto resta quando si cambia sezione.
        text = st.text_area("Descrivi il tuo problema", height=160, max_chars=MAX_LEN, key="ticket_text",
                            placeholder="Es. Non riesco a pagare la seconda rata delle tasse, cosa devo fare?")

        mode, category = "category", None
        if section == "answer":
            cats = get_categories()
            choice = st.selectbox("Categoria", [AUTO] + cats)
            if not cats:
                st.caption("Categorie non disponibili al momento: verrà usata la scelta automatica.")
            if choice == AUTO:
                mode = "answer"
            else:
                mode, category = "answer_with_category", choice

        too_short = len(text.strip()) < MIN_LEN
        submitted = st.button("Invia ticket", type="primary", disabled=too_short)
        if text.strip() and too_short:
            st.caption(f"Scrivi almeno {MIN_LEN} caratteri per inviare il ticket.")

with col_result:
    # Il riquadro della risposta compare solo dopo il primo invio.
    if submitted or "last_result" in st.session_state:
        with st.container(border=True):
            if submitted:
                with st.spinner("Elaborazione in corso..."):
                    try:
                        r = httpx.post(f"{TICKET_URL}/tickets",
                                       json={"text": text, "mode": mode, "category": category}, timeout=40)
                        st.session_state["last_result"] = r.json()
                    except Exception:
                        st.session_state["last_result"] = UNAVAILABLE

            show_result(st.session_state["last_result"])

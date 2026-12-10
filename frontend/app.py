"""Web Interface (thin client): raccoglie il ticket, chiama solo il Ticket Service e mostra l'esito."""
import os

import httpx
import streamlit as st

TICKET_URL = os.getenv("TICKET_SERVICE_URL", "http://ticket-service:8000")
MIN_LEN, MAX_LEN = 10, 5000  # aiuto immediato per lo studente; la validazione vera è nel Ticket Service
UNAVAILABLE = {"outcome": "unavailable",
               "message": "Il servizio è temporaneamente non disponibile. Riprova più tardi."}

MODES = {
    "Voglio solo sapere a quale ufficio rivolgermi": "category",
    "Voglio una risposta e indico io la categoria": "answer_with_category",
    "Voglio una risposta (la categoria la individua il sistema)": "answer",
}

st.set_page_config(page_title="SmartDesk · Poliba", layout="wide")
st.title("SmartDesk", anchor=False)
st.caption("Helpdesk intelligente per gli studenti del Politecnico di Bari")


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
    with st.container(border=True):
        text = st.text_area("Descrivi il tuo problema", height=160, max_chars=MAX_LEN,
                            placeholder="Es. Non riesco a pagare la seconda rata delle tasse, cosa devo fare?")
        mode_label = st.radio("Che tipo di supporto ti serve?", list(MODES))
        mode = MODES[mode_label]

        category = None
        if mode == "answer_with_category":
            cats = get_categories()
            if cats:
                category = st.selectbox("Categoria", cats)
            else:
                st.warning("Nessuna categoria disponibile al momento.")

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

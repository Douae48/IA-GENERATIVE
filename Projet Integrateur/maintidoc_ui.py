import os
API = os.getenv('API_URL', 'http://127.0.0.1:8000')
import base64
import httpx
import streamlit as st

st.title("MAINTiDOC")
key = st.sidebar.text_input("Clé d’accès", type="password")
with st.form("assistant"):
    query = st.text_area("Question sur un équipement")
    photo = st.file_uploader("Photo facultative", type=["jpg","jpeg","png"])
    submit = st.form_submit_button("Consulter les manuels")
if submit and query.strip():
    try:
        with st.spinner("Recherche documentaire…"):
            response = httpx.post(API+"/ask", timeout=300,
                headers={"Authorization":"Bearer "+key},
                json={"question":query,"photo":base64.b64encode(photo.getvalue()).decode() if photo else None})
            response.raise_for_status()
        result = response.json()
        st.text(result["answer"])
        for field in ("uncertainty", "clarification"):
            if result[field]:
                st.warning(result[field])
        for c in result["citations"]:
            with st.expander(f"{c['document']} · {c['version']} · p. {c['page']}"):
                st.text(c["excerpt"])
    except httpx.HTTPError as error:
        st.error(f"Vérifiez la clé et le serveur local. {error}")


st.divider()
st.subheader("Suivi des interventions")
equipment = st.text_input("Identifiant du matériel", "P-001")


def operation(**payload):
    try:
        response = httpx.post(API+"/operations", timeout=100, json=payload,
                              headers={"Authorization":"Bearer "+key})
        response.raise_for_status()
        return response.json()
    except httpx.HTTPError:
        st.error("Action refusée ou service indisponible.")
        return None


for action, label in [("history","Historique"),("tickets","Mes tickets ouverts")]:
    if st.button(label):
        data = operation(action=action,equipment_id=equipment)
        if data is not None:
            st.json(data["items"])

with st.form("draft"):
    title = st.text_input("Titre")
    description = st.text_area("Observations")
    if st.form_submit_button("Préparer un brouillon"):
        st.session_state.draft = operation(action="draft",equipment_id=equipment,
                                           title=title,description=description)
draft = st.session_state.get("draft")
if draft:
    st.info("Vérifiez ce brouillon avant de confirmer. Validité de 15 minutes.")
    st.json(draft)
    for action, label in [("approve","Confirmer la création"),("cancel","Annuler")]:
        if st.button(label,key=action+draft["id"]):
            result = operation(action=action,ref=draft["id"])
            if result:
                st.session_state.pop("draft",None)
                st.success("Ticket créé" if action=="approve" else "Brouillon annulé")
                st.json(result)

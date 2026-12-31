import os
API = os.getenv('API_URL', 'http://127.0.0.1:8000')
import base64
import httpx
import streamlit as st

st.set_page_config(page_title="MAINTiDOC", page_icon="🔧")
st.title("MAINTiDOC")
local = os.getenv("MAINT_MODE") == "local"
st.caption("Simulation locale · Extraits vérifiables sans génération" if local else "Recherche multimodale · Vérifiez les références avant toute intervention.")
def reset_user():
    for field in ("draft", "last_answer", "observations", "equipment", "ticket_title"):
        st.session_state.pop(field,None)
key = st.sidebar.text_input("Clé d’accès", type="password", on_change=reset_user)
with st.form("assistant"):
    query = st.text_area("Question sur un équipement")
    photo = None if local else st.file_uploader("Photo facultative", type=["jpg","jpeg","png"])
    submit = st.form_submit_button("Consulter les manuels")
if submit and query.strip():
    try:
        with st.spinner("Recherche documentaire…"):
            response = httpx.post(API+"/ask", timeout=900,
                headers={"Authorization":"Bearer "+key},
                json={"question":query,"photo":base64.b64encode(photo.getvalue()).decode() if photo else None})
            response.raise_for_status()
        result = response.json()
        st.session_state.last_answer = result
    except httpx.HTTPError as error:
        st.session_state.pop("last_answer",None)
        st.error(f"Vérifiez la clé et le serveur local. {error}")

if "last_answer" in st.session_state:
        result = st.session_state.last_answer
        st.text(result["answer"])
        for field in ("uncertainty", "clarification"):
            if result[field]:
                st.warning(result[field])
        for c in result["citations"]:
            with st.expander(f"{c['document']} · {c['version']} · p. {c['page']}"):
                st.text(c["excerpt"])
        if result["citations"] and st.button("Reprendre la réponse dans un brouillon"):
            c = result["citations"][0]
            st.session_state.observations = (result["answer"] + "\nSource : " + c["document"] + ", p. " + str(c["page"]))[:1200]
            if c["version"] == "demo-1":
                st.session_state.equipment = c["document"].removesuffix(".pdf")


st.divider()
st.subheader("Suivi des interventions")
st.session_state.setdefault("equipment", "P-001")
equipment = st.text_input("Identifiant du matériel",key="equipment")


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
    title = st.text_input("Titre",key="ticket_title")
    description = st.text_area("Observations",key="observations")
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

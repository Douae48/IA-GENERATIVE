"""MAINTiDOC — interface locale pour le corpus déjà indexé."""
from pathlib import Path
import streamlit as st

st.set_page_config(page_title='MAINTiDOC', page_icon='📚', layout='wide')
ROOT = Path(__file__).resolve().parent
st.title('MAINTiDOC')
st.caption('Multimodal Agentic RAG — prototype local')
try:
    from src.agent import run_agent, check_database, check_ollama
    from src.database import list_documents
    from src.pipeline import ingest, LOCK
except Exception as exc:
    st.error(f'Impossible de charger src.agent : {exc}')
    st.stop()

with st.sidebar:
    st.header('Corpus indexé')
    uploaded=st.file_uploader('Importer un PDF',type=['pdf'])
    if uploaded is not None and st.button('Indexer le PDF'):
        try:
            with st.status('Indexation en cours',expanded=True) as status:
                doc=ingest(uploaded.getvalue(),uploaded.name,st.write)
                status.update(label='Indexation terminée',state='complete')
            st.session_state.history=[]
        except Exception as exc: st.error(str(exc))
    try: docs=list_documents()
    except Exception as exc: st.error(str(exc)); st.stop()
    if not docs: st.info('Importer un PDF pour commencer'); st.stop()
    selected=st.selectbox('Document actif',docs,format_func=lambda d:f"{d['source']} ({d['document_id'][:8]})")
    if st.session_state.get('active_doc')!=selected['document_id']:
        st.session_state.history=[]
        st.session_state.active_doc=selected['document_id']
    if st.button('Vérifier les services'):
        try:
            check_database()
            st.success('PGVector accessible — index vérifié')
            st.success(f'Ollama : {check_ollama()}')
        except Exception as exc:
            st.error(str(exc))
    if st.button('Effacer la conversation'):
        st.session_state.history = []
        st.rerun()

if 'history' not in st.session_state:
    st.session_state.history = []

def render_result(result):
    if not result['valid']:
        st.warning('Réponse rejetée : citations invalides ou preuves insuffisamment justifiées.')
    elif result['abstained']:
        st.info('Informations insuffisantes dans le document.')
    else:
        st.write(result['answer'])
    st.caption(f"Durée : {result['duration_seconds']} s — contrôle formel et vérification par LLM (non garantie)")
    with st.expander('Sources et preuves récupérées'):
        for label, source in result['sources'].items():
            cited = label in result['cited'] and result['valid']
            st.markdown(f"**[{label}] — page {source['page']} — {source['modality']}**" + (' (citée)' if cited else ' (non citée)'))
            st.text(str(source['source']))
            st.text(str(source['content']))
            if source['modality'] == 'table':
                st.caption('Extraction brute : vérifier les cellules sur le visuel original.')
            path = source.get('image_path')
            if path:
                candidate = (ROOT / str(path)).resolve()
                if candidate.is_relative_to(ROOT / 'data') and candidate.is_file() and candidate.suffix.lower() in {'.png','.jpg','.jpeg','.webp'}:
                    st.image(str(candidate))
            st.divider()
    with st.expander('Trace de l’agent'):
        st.write('Plan initial du LLM :', result['initial_plan'])
        st.write('Plan exécuté :', result['plan'])
        st.json(result['trace'])

for item in st.session_state.history:
    with st.chat_message('user'):
        st.write(item['question'])
    with st.chat_message('assistant'):
        render_result(item)

question = st.chat_input('Posez une question sur le PDF indexé…', max_chars=1000)
if question and question.strip():
    with st.chat_message('user'):
        st.write(question)
    with st.chat_message('assistant'):
        try:
            with st.spinner('Recherche documentaire et génération en cours…'):
                with LOCK:
                    result = run_agent(question, selected['document_id'])
            st.session_state.history.append(result)
            render_result(result)
        except Exception as exc:
            st.error(f'Erreur pendant la recherche : {exc}')
            st.info('Vérifiez Docker, PostgreSQL et Ollama avant de réessayer.')

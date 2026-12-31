"""Recherche extractive sur les seules fiches de simulation."""
import re
from functools import lru_cache
from threading import Lock

lock = Lock()


@lru_cache
def index():
    from .evaluate import lexical_search
    return lexical_search()


def answer(req, role):
    from .maintidoc import Answer
    if role != "tech":
        return Answer(answer="Aucune source accessible.")
    refs = set(re.findall(r"\b[PM]-\d{3}\b", req.question.upper()))
    if len(refs) != 1:
        return Answer(answer="Référence incertaine.", clarification="Indiquez un seul identifiant, par exemple P-001.")
    ref = refs.pop()
    if req.photo:
        return Answer(answer="Analyse visuelle indisponible en mode local.",
                      clarification="Consultez la fiche avec la référence seule ou activez le mode multimodal.")
    with lock:
        hits = [c for c in index()(req.question) if c.document == ref+".pdf"]
    if not hits:
        return Answer(answer="Aucune fiche correspondante.", clarification="Vérifiez la référence.")
    patterns = ["zone|emplacement|situe|trouve|où", "dossier", "équipe|groupe|suivi"]
    pages = [i for i,p in enumerate(patterns,1) if re.search(p,req.question.lower())]
    if len(pages)!=1:
        return Answer(answer="Question ambiguë.", clarification="Précisez zone, dossier ou équipe.")
    for c in hits:
        if c.page == pages[0]:
            return Answer(answer=c.excerpt.split("Registre - ")[-1].split(" Exercice")[0],
                          citations=[c], uncertainty="Extrait de simulation, sans génération.")
    return Answer(answer="Passage introuvable.",clarification="Reformulez la question.")
"""Vérification intégrée texte, page photographiée simulée et ticket isolé."""
import base64
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import pymupdf
from fastapi.testclient import TestClient
from .maintidoc import app


def run():
    folder = Path("data/processed/demo")
    with pymupdf.open(folder/"P-001.pdf") as pdf:
        image = pdf[0].get_pixmap(dpi=90).tobytes("png")
    report = {}
    with TemporaryDirectory() as tmp, patch.dict(os.environ, MAINTIDOC_KEYS='{"test":"tech"}',
            TICKET_DB=str(Path(tmp)/"tickets.db")), TestClient(app) as api:
        def post(name, route, **kwargs):
            start = perf_counter()
            res = api.post(route,headers={"Authorization":"Bearer test"},json=kwargs)
            res.raise_for_status()
            data = res.json()
            report[name] = dict(seconds=round(perf_counter()-start,2),result=data)
            (folder/"smoke.json").write_text(json.dumps(report,indent=2),encoding="utf8")
            return data
        question = "Dans quelle zone se trouve P-001 ?"
        answer = post("text","/ask",question=question)
        if not any(c["document"]=="P-001.pdf" and c["page"]==1 for c in answer["citations"]) or "Zone-00" not in answer["answer"]:
            raise ValueError("Réponse ou citation incorrecte")
        ref = post("draft","/operations",action="draft",equipment_id="P-001",
                   title="Vérifier le repère",description=answer["answer"][:500])["id"]
        post("approve","/operations",action="approve",ref=ref)
        post("repeat","/operations",action="approve",ref=ref)
        tickets = post("tickets","/operations",action="tickets",equipment_id="P-001")
        assert len(tickets["items"]) == 1
        if os.environ.get("VLM"):
            visual = post("photo","/ask",question=question,photo=base64.b64encode(image).decode())
            assert visual["clarification"] or ("Zone-00" in visual["answer"] and
                    any(c["document"]=="P-001.pdf" and c["page"]==1 for c in visual["citations"]))
    print("Parcours validé",list(report))


if __name__ == "__main__":
    run()
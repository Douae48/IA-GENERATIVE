"""Corpus pédagogique fictif. Aucune consigne de maintenance réelle."""
import json
from pathlib import Path

import pymupdf

ROOT = Path("data/processed/demo")
FIELDS = [
    ("emplacement", "Dans quelle zone se trouve", "Zone"),
    ("référence du dossier", "Quel dossier correspond à", "DOS"),
    ("groupe de suivi", "Quelle équipe suit", "Equipe"),
]


def generate():
    ROOT.mkdir(exist_ok=True, parents=True)
    catalog, groups, records = [], [], []
    for i in range(30):
        family, prefix = ("pompes", "P") if i % 2 == 0 else ("moteurs", "M")
        equipment = f"{prefix}-{i+1:03}"
        path = ROOT / f"{equipment}.pdf"
        catalog.append(dict(path=path.as_posix(), version="demo-1", family=family, roles=["tech"]))
        with pymupdf.open() as pdf:
            for j, (field, _, label) in enumerate(FIELDS):
                value = f"{label}-{(17*i+7*j)%31:02}"
                page = pdf.new_page()
                page.insert_text((45,65), "MAINTiDOC | SIMULATION - Données fictives", fontsize=16)
                page.insert_text((45,110), f"Famille : {family}    Matériel : {equipment}    Révision : demo-1")
                page.insert_text((45,150), f"Registre - {field} : {value}", fontsize=14)
                page.insert_text((45,195), "Exercice documentaire uniquement. Aucune instruction technique.")
                page.draw_rect((40,225,300,315))
                page.draw_circle((100,270), 30)
                page.insert_text((155,275), equipment)
                records.append(dict(id=f"{equipment}:p{j+1}",text=" ".join(page.get_text().split()),
                                    equipment=equipment,field=j,value=value))
            pdf.save(path)
    for i, r in enumerate(records):
        start, size = (0,60) if i < 60 else (60,30)
        pool = records[start:start+size]
        candidates = [c for c in pool if c["equipment"] == r["equipment"]]
        others = [c for c in pool if c["field"] == r["field"] and c not in candidates]
        candidates += (others+others)[i%len(others):i%len(others)+7]
        candidates.sort(key=lambda c: c["id"])
        rows = [dict(id=c["id"],text=c["text"],label=int(r["value"] in c["text"])) for c in candidates]
        assert len(rows)==10 and [c["id"] for c in rows if c["label"]] == [r["id"]]
        groups.append(dict(query=f'{FIELDS[r["field"]][1]} {r["equipment"]} ?', candidates=rows,
                           verified=True, validation="synthetic-rule", split="train" if start==0 else "test"))
    (ROOT/"catalog.json").write_text(json.dumps(catalog, indent=2), encoding="utf8")
    (ROOT/"pairs.jsonl").write_text("".join(json.dumps(g)+"\n" for g in groups),encoding="utf8")


if __name__ == "__main__":
    generate()

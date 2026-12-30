"""Comparaison sur les mêmes candidats récupérés par Qdrant."""
import json
import statistics
import time
from pathlib import Path

from .demo import ROOT
from .maintidoc import database, retrieve
from .tune import BASE, metrics


def evaluate():
    from sentence_transformers import CrossEncoder
    groups, latency = [], []
    for line in (ROOT/"pairs.jsonl").read_text("utf8").splitlines():
        sample = json.loads(line)
        if sample["split"] != "test":
            continue
        expected = next(c["id"] for c in sample["candidates"] if c["label"])
        start = time.perf_counter()
        hits = retrieve(database(), "tech", sample["query"])
        latency.append(time.perf_counter()-start)
        unique = {}
        for hit in hits:
            ref = f"{Path(hit.document).stem}:p{hit.page}"
            unique.setdefault(ref, dict(text=hit.excerpt, label=int(ref == expected)))
        groups.append(dict(query=sample["query"],candidates=list(unique.values())))
    valid = [g for g in groups if any(c["label"] for c in g["candidates"])]
    recall = len(valid)/len(groups)
    report = {"queries":len(groups),"recall":recall,
              "median_search_seconds":statistics.median(latency)}
    for label, path in [("fusion",None),("initial",BASE),("adapted","data/processed/synthetic-v1")]:
        model = CrossEncoder(path,max_length=256) if path else None
        scores = []
        for g in valid:
            pairs = [(g["query"],c["text"]) for c in g["candidates"]]
            scores.append(model.predict(pairs).reshape(-1) if model else [0]*len(pairs))
        # Les absences de la page pertinente valent zéro pour les deux métriques.
        result = metrics(valid,scores) if valid else {"nDCG@5":0,"MRR@10":0}
        report[label] = {k:v*recall for k,v in result.items()}
        del model
    print(json.dumps(report,indent=2))
    (ROOT/"retrieval.json").write_text(json.dumps(report,indent=2))


if __name__ == "__main__":
    evaluate()

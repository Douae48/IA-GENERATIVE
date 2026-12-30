"""Comparaison sur les mêmes candidats récupérés par Qdrant."""
import json
import statistics
import time
import sys
from pathlib import Path

from .demo import ROOT
from .maintidoc import database, retrieve
from .tune import BASE, metrics


def lexical_search():
    """Baseline reproductible sans poids BGE ni CLIP."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from qdrant_client import QdrantClient, models as m
    from .maintidoc import Citation, Document, passages

    docs = json.loads((ROOT/"catalog.json").read_text("utf8"))
    rows = [meta for doc in docs for kind, _, meta in passages(Document(**doc)) if kind == "text"]
    tfidf = TfidfVectorizer(analyzer="char_wb",ngram_range=(3,5))
    matrix = tfidf.fit_transform([row["excerpt"] for row in rows])
    db = QdrantClient(":memory:")
    db.create_collection("demo",vectors_config=m.VectorParams(size=matrix.shape[1],distance=m.Distance.COSINE))
    db.upsert("demo",[m.PointStruct(id=i,vector=matrix[i].toarray()[0].tolist(),payload=row)
                      for i,row in enumerate(rows)])

    def search(query):
        vec = tfidf.transform([query]).toarray()[0].tolist()
        acl = m.Filter(must=[m.FieldCondition(key="roles",match=m.MatchValue(value="tech"))])
        return [Citation.model_validate(hit.payload) for hit in
                db.query_points("demo",query=vec,query_filter=acl,limit=10).points]
    return search


def evaluate(lexical=False):
    from sentence_transformers import CrossEncoder
    search = lexical_search() if lexical else lambda q: retrieve(database(), "tech", q)
    groups, latency = [], []
    for line in (ROOT/"pairs.jsonl").read_text("utf8").splitlines():
        sample = json.loads(line)
        if sample["split"] != "test":
            continue
        expected = next(c["id"] for c in sample["candidates"] if c["label"])
        start = time.perf_counter()
        hits = search(sample["query"])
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
    for label, path in [("tfidf" if lexical else "fusion",None),("initial",BASE),("adapted","data/processed/synthetic-v1")]:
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
    (ROOT/("lexical.json" if lexical else "retrieval.json")).write_text(json.dumps(report,indent=2))


if __name__ == "__main__":
    evaluate("--lexical" in sys.argv)

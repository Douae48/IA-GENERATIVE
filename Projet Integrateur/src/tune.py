"""Adaptation supervisée du classifieur mMARCO, sur listes de candidats figées."""
import json
import math
import sys
from pathlib import Path

BASE = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"


def pilot():
    import pymupdf
    path = next(Path("data/pdfs").rglob("Grundfos_Maintenance.pdf"))
    with pymupdf.open(path) as pdf:
        pages = {n: " ".join(pdf[n-1].get_text().split())[:950] for n in range(3, 9)}
    questions = ["Comment manutentionner la pompe ?", "Où trouver les conditions de stockage ?",
                 "Comment décoder la désignation KPL ?", "Quels outils pour la maintenance ?",
                 "Où sont listés les outils de levage ?", "Où figurent les couples de serrage ?"]
    for n, q in enumerate(questions, 3):
        group = range(3, 6) if n < 6 else range(6, 9)
        yield dict(query=q, split="train" if n < 6 else "test",
                   candidates=[dict(id=f"Grundfos:p{i}", text=pages[i], label=int(i == n))
                               for i in group])


def metrics(groups, scores):
    values = []
    for group, row in zip(groups, scores, strict=True):
        labels = [c["label"] for c in group["candidates"]]
        ranked = [labels[i] for i in sorted(range(len(labels)), key=lambda i: -row[i])]
        def dcg(items):
            return sum(v/math.log2(i+2) for i, v in enumerate(items[:5]))
        values.append((dcg(ranked)/dcg(sorted(labels, reverse=True)),
                       next((1/i for i, v in enumerate(ranked[:10], 1) if v), 0)))
    return dict(zip(["nDCG@5", "MRR@10"], [sum(x)/len(x) for x in zip(*values)]))


def train(groups, out, demo=False):
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    torch.manual_seed(42)
    torch.set_num_threads(4)
    seen = {"train": set(), "test": set()}
    count = 0
    for g in groups:
        cs = g["candidates"]
        if {c["label"] for c in cs} != {0, 1} or len({c["id"] for c in cs}) != len(cs):
            raise ValueError("Il faut des passages distincts, positifs et négatifs")
        seen[g["split"]].update([g["query"].lower().strip(), *[c["id"] for c in cs],
                                 *[c["text"].strip() for c in cs]])
        count += len(cs)
        if not demo and g.get("verified") is not True:
            raise ValueError("Annotation non validée")
    if not all(seen.values()) or seen["train"] & seen["test"]:
        raise ValueError("Séparer les questions et passages train/test")
    if not demo and not 800 <= count <= 1500:
        raise ValueError("800 à 1500 paires validées requises")
    if out.exists():
        raise FileExistsError(out)
    tokenizer = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForSequenceClassification.from_pretrained(BASE)
    model.base_model.requires_grad_(False)
    model.eval()
    optimizer = torch.optim.AdamW(model.classifier.parameters(), lr=0.0002)
    def score(g):
        cs = g["candidates"]
        batch = tokenizer([g["query"]]*len(cs), [c["text"] for c in cs],
                          padding=True, truncation=True, max_length=256, return_tensors="pt")
        return model(**batch).logits.flatten()
    test = [g for g in groups if g["split"] == "test"]
    report = dict(base=BASE, pilot=demo, pairs=count, questions_test=len(test),
                  original_order=metrics(test, [[0]*len(g["candidates"]) for g in test]))
    report["initial"] = metrics(test, [score(g).tolist() for g in test])
    for g in groups:
        if g["split"] == "train":
            optimizer.zero_grad()
            target = torch.tensor([float(c["label"]) for c in g["candidates"]])
            loss = -(target * score(g).log_softmax(0)).sum()/target.sum()
            loss.backward()
            optimizer.step()
    report["adapted"] = metrics(test, [score(g).tolist() for g in test])
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    (out/"metrics.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    source, destination = sys.argv[1:]
    demo = source == "--pilot"
    groups = list(pilot()) if demo else [json.loads(s) for s in Path(source).read_text("utf8").splitlines()]
    train(groups, Path(destination), demo)

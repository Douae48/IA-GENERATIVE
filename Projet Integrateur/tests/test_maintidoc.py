import unittest
from unittest.mock import patch
from fastapi.testclient import TestClient
from src.maintidoc import *
from src.tune import metrics


def fake(model, value):
    return [1.] + [0.] * (1023 if model == TEXT else 511)


class Tests(unittest.TestCase):
    def test_acl(self):
        db = QdrantClient(":memory:")
        import tempfile
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name)/"fixture.pdf"
        with pymupdf.open() as fixture:
            for i in range(4):
                page = fixture.new_page()
                page.insert_text((40,80),f"KPL {i}")
                page.draw_rect((40,100,100,150))
            fixture.save(path)
        doc = Document(path=path,
                       family="pompes", version="test", roles=["tech"])
        self.assertEqual(build([doc], db, fake), 8)
        self.assertFalse(retrieve(db, "guest", "KPL", encode=fake))
        hits = retrieve(db, "tech", "KPL", Image.new("RGB",(10,10)), fake)
        self.assertTrue(hits)
        with pymupdf.open(doc.path) as pdf:
            for hit in hits:
                self.assertIn(hit.excerpt, " ".join(pdf[hit.page-1].get_text().split()))
        db.close()

    def test_access(self):
        with patch.dict(os.environ, MAINTIDOC_KEYS='{"test":"tech"}'):
            client = TestClient(app)
            self.assertEqual(client.post("/ask", json={"question":"Q"}).status_code,401)
            with patch("src.maintidoc.respond", return_value=Answer(answer="ok")) as call:
                self.assertEqual(client.post("/ask", json={"question":"Q","role":"admin"},
                    headers={"Authorization":"Bearer test"}).status_code,200)
                self.assertEqual(call.call_args.args[1], "tech")

    def test_metrics(self):
        result = metrics([{"candidates":[{"label":0},{"label":1}]}], [[1,0]])
        self.assertEqual(result["MRR@10"], .5)
        self.assertAlmostEqual(result["nDCG@5"], .63093, places=5)

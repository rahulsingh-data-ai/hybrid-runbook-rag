import unittest
from fastapi.testclient import TestClient
from app import app
from rag import DOCS, Index, answer


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.index = Index()

    def test_known_questions_and_source_lines(self):
        examples = [("What is the store inventory reporting cutoff?", "inventory.md", "06:00"),
                    ("Which version determines current safety case status?", "safety.md", "highest"),
                    ("How long does the weekly archive retain reporting extracts?", "reporting.md", "28 days"),
                    ("What makes a migration pass reconciliation?", "warehouse.md", "transaction key")]
        for question, source, expected in examples:
            with self.subTest(question=question):
                result = answer(self.index, question)
                filename, line = result["citations"][0].split("#L")
                self.assertEqual(filename, source)
                self.assertIn(expected, result["answer"])
                self.assertEqual((DOCS/filename).read_text().splitlines()[int(line)-1], result["answer"])

    def test_outside_corpus(self):
        self.assertFalse(answer(self.index, "What is the lunar launch velocity?")["answered"])

    def test_fabricated_quote_and_reference(self):
        for bad in [{"citation":"invented.md#L1","quote":"something"},
                    {"citation":"inventory.md#L3","quote":"The cutoff is noon."}]:
            self.assertFalse(answer(self.index, "inventory reporting cutoff", lambda q,h:bad)["answered"])

    def test_http(self):
        client = TestClient(app)
        self.assertTrue(client.post("/ask",json={"question":"daily inventory cutoff"}).json()["answered"])
        self.assertEqual(client.post("/ask",json={"question":""}).status_code, 422)

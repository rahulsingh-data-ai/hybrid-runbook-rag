import json
import os
import unittest
from io import BytesIO
from unittest.mock import patch
import numpy as np
from rag import Index, answer, model_selection


class ModelPathTests(unittest.TestCase):
    def test_model_selection_verified_for_both_adapters(self):
        index = Index()
        q = "What is the inventory reporting cutoff?"
        hit = index.search(q)[0]
        selected = json.dumps({"citation":hit.ref, "quote":hit.text})
        for provider, payload in [("ollama",{"message":{"content":selected}}),
                                  ("openai",{"choices":[{"message":{"content":selected}}]})]:
            with self.subTest(provider=provider), patch.dict(os.environ, {"OPENAI_API_KEY":"test"}), patch(
                    "rag.urlopen", return_value=BytesIO(json.dumps(payload).encode())):
                result = answer(index, q, lambda q,h:model_selection(q,h,"test",provider))
                self.assertEqual(result["citations"], [hit.ref])

    def test_semantic_candidate_without_shared_words(self):
        def embed(texts):
            return np.array([[1.,0.] if "06:00" in t or "deadline" in t else [0.,1.] for t in texts])
        index = Index(embed=embed)
        self.assertEqual(index.search("deadline"), [])
        self.assertEqual(index.search("deadline", allow_semantic_only=True)[0].ref,"inventory.md#L3")

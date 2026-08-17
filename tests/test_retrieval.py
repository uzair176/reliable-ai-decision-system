import unittest

import numpy as np

from document_loader import make_chunks, split_text
from rag import LocalVectorStore


class RetrievalTests(unittest.TestCase):
    def test_split_text_keeps_overlap(self):
        text = "one two three four five six seven eight nine ten"
        chunks = split_text(text, chunk_size=20, overlap=6)
        self.assertGreater(len(chunks), 1)
        self.assertIn("four", chunks[0])
        self.assertIn("four", chunks[1])

    def test_retrieval_selects_refund_document(self):
        chunks = make_chunks([
            {"source": "refund_policy.txt", "text": "Refunds are available within 30 days of purchase with an order number."},
            {"source": "shipping_policy.txt", "text": "Express shipping arrives in one to two business days."},
        ])
        # Deterministic fake vectors test the retrieval layer without an API key.
        store = LocalVectorStore(chunks, [[1, 0], [0, 1]])
        result = store.search(np.array([0.95, 0.05]).tolist(), top_k=1)
        self.assertEqual(result[0]["source"], "refund_policy.txt")

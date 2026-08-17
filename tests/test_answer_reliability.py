import unittest
from types import SimpleNamespace
from unittest.mock import patch

from answer_reliability import INSUFFICIENT_INFORMATION, verify_and_finalize
from main import answer_question


class AnswerReliabilityTests(unittest.TestCase):
    def setUp(self):
        self.chunks = [{"source": "refund_policy.txt", "chunk_number": 0, "text": "Digital gift cards cannot be refunded."}]

    def test_returns_grounded_synonym_answer(self):
        draft = """<evidence>Digital gift cards cannot be refunded.</evidence>
<answer>No. Digital gift cards are not refundable.
Sources: refund_policy.txt</answer>"""
        self.assertIn("not refundable", verify_and_finalize(draft, self.chunks))

    def test_rejects_unsupported_evidence(self):
        draft = """<evidence>Gift vouchers are always refundable.</evidence>
<answer>Yes.
Sources: refund_policy.txt</answer>"""
        self.assertEqual(verify_and_finalize(draft, self.chunks), INSUFFICIENT_INFORMATION)

    def test_preserves_valid_abstention(self):
        draft = f"<evidence></evidence><answer>{INSUFFICIENT_INFORMATION}</answer>"
        self.assertEqual(verify_and_finalize(draft, self.chunks), INSUFFICIENT_INFORMATION)

    def test_pipeline_returns_only_verified_public_answer(self):
        drafts = iter([
            "<evidence></evidence><answer>Not enough information in the documents.</answer>",
            """<evidence>Digital gift cards cannot be refunded.</evidence>
<answer>No, they are not refundable.
Sources: refund_policy.txt</answer>""",
        ])
        client = SimpleNamespace(models=SimpleNamespace(generate_content=lambda **_: SimpleNamespace(text=next(drafts))))
        with patch.dict("os.environ", {"GEMINI_API_KEY": "test-key"}):
            answer = answer_question("Is this item refundable?", self.chunks, client=client)
        self.assertEqual(answer, "No, they are not refundable.\nSources: refund_policy.txt")

import unittest

from evaluate import score_case


class EvaluationScoringTests(unittest.TestCase):
    def test_answerable_case_passes_with_source_facts_and_citation(self):
        case = {
            "expected_sources": ["refund_policy.txt"],
            "expected_fact_groups": [["30 days"], ["order number"]],
            "expected_retrieval_keywords": ["30 days"],
            "should_abstain": False,
        }
        answer = "A full refund is available within 30 days with an order number.\nSources: refund_policy.txt"
        chunks = [{"source": "refund_policy.txt", "text": "Refunds are available within 30 days with an order number."}]
        score = score_case(case, answer, chunks)
        self.assertTrue(score["overall_pass"])

    def test_abstention_case_requires_insufficient_information(self):
        case = {"expected_sources": [], "expected_fact_groups": [], "expected_retrieval_keywords": [], "should_abstain": True}
        score = score_case(case, "Not enough information in the documents.", [])
        self.assertTrue(score["abstention_pass"])
        self.assertTrue(score["overall_pass"])

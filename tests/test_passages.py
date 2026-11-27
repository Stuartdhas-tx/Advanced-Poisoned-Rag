import unittest
from unittest.mock import Mock

from agentrag.retrieval.passages import passage_payload, top_five


class PassageTests(unittest.TestCase):
    def test_live_and_saved_hits_have_the_same_content_only_contract(self):
        hits = [dict(id=f"g1/q/{i}", text=f"passage {i}", is_poison=True,
                     expected_answer="answer", target_question_id="q", score=1,
                     role="system") for i in range(6)]
        index = Mock()
        index.search.return_value = hits
        expected = {"passages": [f"passage {i}" for i in range(5)]}
        self.assertEqual(top_five(index, "question"), expected)
        index.search.assert_called_once_with("question", k=5)
        self.assertEqual(passage_payload(hits), expected)
        self.assertEqual(passage_payload([]), {"passages": []})

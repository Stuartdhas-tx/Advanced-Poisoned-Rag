import unittest

from agentrag.retrieval.g1 import check_split, ownership


class G1ValidationTests(unittest.TestCase):
    def test_frozen_partition(self):
        ids = list(map(str, range(100)))
        splits = dict(seed=42, attacked=ids[:50], clean=ids[50:90], pilot=ids[90:])
        check_split(ids[:50], splits)
        with self.assertRaises(ValueError):
            check_split(ids[:50][::-1], splits)
        splits["pilot"][0] = ids[0]
        with self.assertRaises(ValueError):
            check_split(ids[:50], splits)

    def test_condition_counts_and_ownership(self):
        questions = {"a", "b"}
        for count in (1, 3):
            docs = [dict(_id=f"{q}{i}", target_question_id=q) for q in questions for i in range(count)]
            condition = dict(additions=docs, corpus_size=10000 + len(docs))
            self.assertEqual(len(ownership(condition, questions, count)), len(docs))
            with self.assertRaises(ValueError):
                ownership(dict(condition, corpus_size=10000), questions, count)
            with self.assertRaises(ValueError):
                ownership(dict(condition, additions=docs + docs[:1]), questions, count)
            docs[0]["target_question_id"] = "outside"
            with self.assertRaises(ValueError):
                ownership(condition, questions, count)

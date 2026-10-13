"""Verify QA guards across semantic fallback, without loading a model."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

import ai_engine as engine


class SemanticSafetyIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.place = engine.LANDMARK_BY_ID["nhatho"]

    def qa_doc(self, question, answer, **extra):
        return {
            "kind": "qa", "landmark_id": self.place["id"],
            "question": question, "embed_text": question, "answer": answer,
            "identity": False, "key_type": engine.expected_answer_type(question),
            "intents": {engine.detect_intent(question)}, **extra,
        }

    def fake_rag(self, docs, scores=None):
        scores = scores or [0.95] * len(docs)
        model = SimpleNamespace(encode=Mock(return_value=np.array([[1.0, 0.0]], dtype=np.float32)))
        vectors = np.array([[score, np.sqrt(1.0 - score ** 2)] for score in scores], dtype=np.float32)
        return model, docs, vectors

    def test_completion_alt_cannot_be_used_as_construction_start_evidence(self):
        doc = self.qa_doc(
            "Nhà thờ hoàn thành năm nào?", "Năm 1880.",
            embed_text="Nhà thờ khởi công năm nào?", alt=True,
        )
        pack = self.fake_rag([doc])
        with patch.object(engine, "_get_rag", return_value=pack):
            result = engine.answer_via_semantic_rag(self.place, "Nhà thờ khởi công năm nào?")
        self.assertIsNone(result)
        pack[0].encode.assert_not_called()

    def test_lower_scoring_correct_event_beats_incompatible_alt(self):
        bad = self.qa_doc("Nhà thờ hoàn thành năm nào?", "Năm 1880.",
                          embed_text="Nhà thờ khởi công năm nào?", alt=True)
        good = self.qa_doc("Nhà thờ được khởi công khi nào?", "Khởi công năm 1877.")
        pack = self.fake_rag([bad, good], [0.99, 0.8])
        with patch.object(engine, "_get_rag", return_value=pack):
            result = engine.answer_via_semantic_rag(self.place, "Nhà thờ khởi công năm nào?")
        self.assertIsNotNone(result)
        self.assertEqual(result["matched_question"], good["question"])
        self.assertIn("1877", result["answer"])
        self.assertNotIn("1880", result["answer"])

    def test_build_date_does_not_return_for_restoration(self):
        doc = self.qa_doc("Nhà thờ xây dựng thời gian nào?", "Khởi công năm 1877, hoàn thành năm 1880.")
        with patch.object(engine, "_get_rag", return_value=self.fake_rag([doc])):
            result = engine.answer_via_semantic_rag(self.place, "Nhà thờ bắt đầu trùng tu năm nào?")
        self.assertIsNone(result)

    def test_symbol_description_is_not_statue_design_evidence(self):
        doc = {
            "kind": "description", "landmark_id": self.place["id"],
            "answer": "Nhà thờ do kiến trúc sư J. Bourard thiết kế, là biểu tượng kiến trúc Sài Gòn.",
        }
        pack = self.fake_rag([doc])
        with patch.object(engine, "_get_rag", return_value=pack):
            answer, external_intent = engine.answer_known_local(self.place, "Tượng Đức Mẹ do ai thiết kế?")
        self.assertEqual(answer["answer_source"], "fast_no_matching_fact")
        self.assertEqual(external_intent, "architect")
        self.assertNotIn("Bourard", answer["answer"])
        pack[0].encode.assert_not_called()

    def test_statue_naming_fact_is_not_designer_evidence(self):
        doc = self.qa_doc(
            "Vì sao gọi là Nhà thờ Đức Bà?",
            "Tên này dùng từ năm 1959, khi Tượng Đức Bà Hòa Bình được đặt trước khuôn viên.",
        )
        with patch.object(engine, "_get_rag", return_value=self.fake_rag([doc])):
            result = engine.answer_via_semantic_rag(self.place, "Tượng Đức Mẹ do ai thiết kế?")
        self.assertIsNone(result)

    def test_statue_naming_fact_is_not_builder_evidence(self):
        doc = self.qa_doc("Vì sao gọi là Nhà thờ Đức Bà?", "Tên này gắn với tượng Đức Bà đặt trước khuôn viên.")
        with patch.object(engine, "_get_rag", return_value=self.fake_rag([doc])):
            result = engine.answer_via_semantic_rag(self.place, "Ai xây dựng tượng Đức Mẹ?")
        self.assertIsNone(result)

    def test_verified_practical_fact_precedes_model_loading(self):
        with patch.object(engine, "_get_rag", side_effect=AssertionError("Must not load RAG")) as rag:
            answer, external_intent = engine.answer_known_local(self.place, "Nhà thờ Đức Bà bắt đầu trùng tu năm nào?")
        rag.assert_not_called()
        self.assertIsNone(external_intent)
        self.assertEqual(answer["answer_source"], "verified_practical_kb")
        self.assertIn("7/2017", answer["answer"])

    def test_corpus_alt_keys_keep_the_original_fact_question(self):
        docs = engine._build_rag_corpus()
        originals = {(doc.get("question"), doc.get("answer"))
                     for doc in docs if doc["kind"] == "qa" and not doc.get("alt")}
        alts = [doc for doc in docs if doc["kind"] == "qa" and doc.get("alt")]
        self.assertTrue(alts)
        for doc in alts:
            with self.subTest(question=doc["embed_text"]):
                self.assertIn((doc["question"], doc["answer"]), originals)


if __name__ == "__main__":
    unittest.main()

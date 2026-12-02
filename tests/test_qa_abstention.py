import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from hcm_tourvqa import ai_engine as engine
from hcm_tourvqa import fast_qa_engine as fast
from hcm_tourvqa import local_qa
from scripts import calibrate_qa_abstention as calib


class ContentTokenTests(unittest.TestCase):
    def test_fillers_and_place_name_are_not_content(self):
        skip = frozenset(fast.norm("Nhà thờ Đức Bà Sài Gòn").split())
        tokens = fast.content_tokens("Quả chuông của nhà thờ nặng bao nhiêu vậy nhỉ?", skip)
        self.assertEqual(tokens, ["qua", "chuong", "nang"])

    def test_unsupported_tokens_are_the_ones_the_evidence_never_mentions(self):
        missing = fast.unsupported_tokens("Quả chuông nặng bao nhiêu?", "Tháp chuông cao 57 mét")
        self.assertEqual(missing, ["qua", "nang"])


class SemanticCrossCheckTests(unittest.TestCase):

    def setUp(self):
        self.place = engine.LANDMARK_BY_ID["nhatho"]

    def qa_doc(self, question, answer, **extra):
        return {
            "kind": "qa", "landmark_id": self.place["id"],
            "question": question, "embed_text": question, "answer": answer,
            "identity": False, "key_type": engine.expected_answer_type(question),
            "intents": {engine.detect_intent(question)}, **extra,
        }

    def ask(self, docs, scores, question):
        model = SimpleNamespace(encode=Mock(return_value=np.array([[1.0, 0.0]], dtype=np.float32)))
        vectors = np.array([[s, np.sqrt(1.0 - s ** 2)] for s in scores], dtype=np.float32)
        with patch.object(local_qa, "_get_rag", return_value=(model, docs, vectors)):
            return local_qa.answer_via_semantic_rag(self.place, question)

    def test_high_cosine_alone_does_not_answer_an_unrelated_question(self):
        doc = self.qa_doc("Nhà thờ được xây dựng vào thời gian nào?", "Khởi công năm 1877, hoàn thành năm 1880.")
        question = "Lễ rửa tội đầu tiên ở nhà thờ diễn ra năm nào?"
        self.assertIsNone(self.ask([doc], [0.95], question))
        with patch.object(local_qa, "SEM_SUPPORT_MIN", 0.0):
            unchecked = self.ask([doc], [0.95], question)
        assert unchecked is not None
        self.assertIn("1877", unchecked["answer"])

    def test_paraphrase_sharing_the_topic_words_is_answered(self):
        doc = self.qa_doc("Gạch xây mặt tiền nhà thờ được nhập từ đâu?", "Nhập khẩu từ Pháp.")
        result = self.ask([doc], [0.95], "Gạch ở mặt tiền lấy từ nước nào?")
        assert result is not None
        self.assertEqual(result["answer"], "Nhập khẩu từ Pháp.")
        self.assertEqual(result["unsupported"], 2)
        self.assertAlmostEqual(result["support"], 0.6)

    def test_two_equally_close_facts_are_not_guessed_between(self):
        style = self.qa_doc("Nhà thờ mang phong cách kiến trúc nào?", "Kiến trúc Roman kết hợp Gothic.")
        feature = self.qa_doc("Đặc điểm kiến trúc nổi bật trong ảnh là gì?", "Hai tháp chuông cao và mặt tiền bằng gạch đỏ.")
        question = "Kiến trúc bên ngoài trông thế nào?"
        self.assertIsNone(self.ask([style, feature], [0.80, 0.78], question))
        clear = self.ask([style, feature], [0.80, 0.60], question)
        assert clear is not None
        self.assertEqual(clear["matched_question"], style["question"])
        self.assertAlmostEqual(clear["rag_margin"], 0.20, places=3)

    def test_identity_question_is_exempt_because_the_answer_is_only_the_recognised_name(self):
        identity = self.qa_doc("Bức ảnh này chụp địa danh nào?", "Đây là Nhà thờ Đức Bà Sài Gòn.", identity=True)
        religion = self.qa_doc("Đây là công trình thuộc tôn giáo nào?", "Công giáo.")
        result = self.ask([identity, religion], [0.70, 0.69], "Đây là thánh đường nào thế?")
        assert result is not None
        self.assertTrue(result["identity_answer"])
        self.assertIn("Nhà thờ Đức Bà", result["answer"])


class LexicalAgreementTests(unittest.TestCase):

    def setUp(self):
        self.place = engine.LANDMARK_BY_ID["nguyenhue"]
        self.question = "Phố đi bộ Nguyễn Huệ dài mấy mét?"

    def test_switched_off_keeps_the_lexical_answer_without_consulting_the_sentence_model(self):
        with patch.object(local_qa, "LEX_SEMANTIC_MIN", -9.0), \
                patch.object(local_qa, "_get_rag", return_value=False), \
                patch.object(local_qa, "semantic_agreement", side_effect=AssertionError("must stay off")):
            answer, external_intent = local_qa.answer_known_local(self.place, self.question)
        self.assertIsNone(external_intent)
        self.assertEqual(answer["answer_source"], "fast_lexical_qa")
        self.assertIn("670", answer["answer"])

    def test_enabled_check_rejects_low_agreement_except_for_unaccented_typing(self):
        with patch.object(local_qa, "LEX_SEMANTIC_MIN", 0.75), \
                patch.object(local_qa, "_get_rag", return_value=False), \
                patch.object(local_qa, "answer_via_semantic_rag", return_value=None), \
                patch.object(local_qa, "semantic_agreement", return_value=0.4) as agreement:
            _answer, external_intent = local_qa.answer_known_local(self.place, self.question)
            plain, plain_intent = local_qa.answer_known_local(self.place, "pho di bo nguyen hue dai may met")
        self.assertIsNotNone(external_intent)
        self.assertIsNone(plain_intent)
        self.assertEqual(plain["answer_source"], "fast_lexical_qa")
        self.assertEqual(agreement.call_count, 1)


class CalibrationLogicTests(unittest.TestCase):
    def test_equivalent_accepts_same_numbers_in_other_words_but_not_other_numbers(self):
        norm = fast.norm
        self.assertTrue(calib.equivalent("Khởi công năm 1877, hoàn thành năm 1880.", "Xây từ 1877 đến 1880.", norm))
        self.assertTrue(calib.equivalent("Nhập khẩu từ Pháp.", "Gạch: nhập khẩu từ Pháp, chở bằng tàu.", norm))
        self.assertFalse(calib.equivalent("Năm 1995.", "Bảo tàng thành lập năm 1975.", norm))

    def probe(self, kind, outcome, source, **sem):
        return {"kind": kind, "landmark_id": "x", "outcome": outcome, "source": source,
                "semantic_proposed": "support" in sem, "identity": sem.get("identity", False),
                "support": sem.get("support"), "unsupported": sem.get("unsupported"),
                "key_support": sem.get("key_support"), "margin": sem.get("margin"),
                "agreement": sem.get("agreement")}

    def test_outcomes_follow_the_forced_reject_runs_when_a_tier_is_rejected(self):
        weak = dict(support=0.2, unsupported=2, key_support=0.0, margin=0.3)
        t0 = [self.probe("neg", calib.WRONG, "semantic_rag_local", **weak),
              self.probe("pos", calib.RIGHT, calib.LEX, agreement=0.5),
              self.probe("pos", calib.RIGHT, "semantic_rag_local", identity=True, **weak)]
        t1 = [t0[0], self.probe("pos", calib.WRONG, "semantic_rag_local", **weak), t0[2]]
        t2 = [self.probe("neg", calib.ABSTAIN, "needs_external"), t0[1], t0[2]]
        t3 = [t2[0], self.probe("pos", calib.ABSTAIN, "needs_external"), t0[2]]
        traces = calib.Traces(t0, t1, t2, t3, ["x"])
        gates = {"SEM_SUPPORT_MIN": 0.34, "SEM_UNSUPPORTED_MIN": 1.0, "SEM_MARGIN_MIN": 0.1,
                 "SEM_KEY_SUPPORT_MIN": 0.5, "LEX_SEMANTIC_MIN": -9.0}
        self.assertEqual(list(traces.outcomes(calib.OFF)), [calib.WRONG, calib.RIGHT, calib.RIGHT])
        self.assertEqual(list(traces.outcomes(gates)), [calib.ABSTAIN, calib.RIGHT, calib.RIGHT])
        self.assertEqual(list(traces.outcomes({**gates, "LEX_SEMANTIC_MIN": 0.75})),
                         [calib.ABSTAIN, calib.ABSTAIN, calib.RIGHT])
        self.assertEqual(traces.metrics(gates)["false_answer"], 0.0)
        self.assertEqual(traces.metrics(calib.OFF)["false_answer"], 1.0)


if __name__ == "__main__":
    unittest.main()

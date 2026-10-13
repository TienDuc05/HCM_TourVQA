"""Offline regressions for event, object and source selection in landmark QA."""

import unittest
from unittest.mock import patch

import fast_qa_engine as fast
import general_knowledge_engine as knowledge


class LocalQaSafetyTests(unittest.TestCase):
    def answer(self, landmark_id, question):
        return fast.answer_known_fast(fast.LANDMARK_BY_ID[landmark_id], question)

    def test_construction_start_and_completion_choose_different_facts(self):
        start = self.answer("dinhdoclap", "Dinh Độc Lập khởi công năm nào?")
        end = self.answer("dinhdoclap", "Dinh Độc Lập hoàn thành năm nào?")
        self.assertIn("1962", start["answer"])
        self.assertNotIn("1966", start["answer"])
        self.assertIn("1966", end["answer"])
        self.assertNotIn("1962", end["answer"])
        self.assertNotEqual(start["matched_question"], end["matched_question"])
        self.assertFalse(knowledge.should_external_fallback("Dinh Độc Lập khởi công năm nào?", start)[0])

    def test_restoration_uses_existing_verified_evidence(self):
        place = fast.LANDMARK_BY_ID["nhatho"]
        question = "Nhà thờ Đức Bà bắt đầu trùng tu năm nào?"
        local = self.answer("nhatho", question)
        fallback, intent = knowledge.should_external_fallback(question, local)
        self.assertEqual(local["answer_source"], "fast_no_matching_fact")
        self.assertTrue(fallback)
        practical = knowledge.answer_practical_local(place, question, intent)
        self.assertIsNotNone(practical)
        self.assertIn("7/2017", practical["answer"])
        self.assertNotIn("1877", practical["answer"])
        self.assertEqual(practical["answer_source"], "verified_practical_kb")
        self.assertTrue(practical["external_sources"][0]["url"])

    def test_missing_repair_date_does_not_return_build_date(self):
        result = self.answer("bitexco", "Bitexco được sửa chữa vào năm nào?")
        self.assertEqual(result["answer_source"], "fast_no_matching_fact")
        self.assertNotIn("2010", result["answer"])

    def test_statue_designer_is_not_the_church_architect(self):
        result = self.answer("nhatho", "Tượng Đức Mẹ do ai thiết kế?")
        self.assertEqual(result["answer_source"], "fast_no_matching_fact")
        self.assertNotIn("Bourard", result["answer"])
        church = self.answer("nhatho", "Ai là người thiết kế Nhà thờ Đức Bà?")
        self.assertIn("Bourard", church["answer"])

    def test_component_location_is_not_the_landmark_district(self):
        result = self.answer("dinhdoclap", "Cổng chính của Dinh Độc Lập nằm ở đâu?")
        self.assertEqual(result["answer_source"], "fast_no_matching_fact")
        self.assertNotIn("Quận 1", result["answer"])

    def test_name_request_has_priority_over_descriptive_details(self):
        cases = (
            ("buudien", "Công trình nằm bên cạnh Nhà thờ Đức Bà này tên là gì?"),
            ("chobenthanh", "Ngôi chợ có tháp đồng hồ này tên là gì?"),
            ("chuagiaclam", "Ngôi chùa lâu đời nhất này tên là gì?"),
        )
        for landmark_id, question in cases:
            with self.subTest(question=question):
                result = self.answer(landmark_id, question)
                self.assertEqual(result["intent"], "identity")
                self.assertTrue(result["answer"].startswith("Đây là " + fast.LANDMARK_BY_ID[landmark_id]["landmark"]))
                self.assertFalse(knowledge.should_external_fallback(question, result)[0])

    def test_name_of_a_neighboring_river_is_not_place_identity(self):
        question = "Toà nhà nằm sát con sông tên gì?"
        self.assertFalse(fast.is_descriptive_identity(fast.norm(question)))
        self.assertNotEqual(fast.detect_intent(question), "identity")

    def test_weak_intent_matches_can_request_fallback(self):
        result = {"answer_source": "fast_intent_qa", "retrieval_score": 0.2, "intent": "architect"}
        self.assertTrue(knowledge.should_external_fallback("Ai thiết kế công trình?", result)[0])

    def test_authored_questions_still_use_their_supervised_fact(self):
        for row in fast.QA_DATA:
            with self.subTest(qa_id=row["id"]):
                result = fast.answer_known_fast(fast.LANDMARK_BY_NAME[row["landmark"]], row["question"])
                self.assertEqual(result["answer_source"], "fast_exact_qa")
                self.assertEqual(result["matched_question"], row["question"])

    def test_completion_paraphrases_accept_a_construction_range(self):
        cases = (
            ("buudien", "Bưu điện trung tâm hoàn thành vào năm nào?", "1886", "1891"),
            ("chobenthanh", "Chợ Bến Thành xây xong năm nào?", "1912", "1914"),
        )
        for landmark_id, question, start, end in cases:
            with self.subTest(question=question):
                result = self.answer(landmark_id, question)
                self.assertIn(start, result["answer"])
                self.assertIn(end, result["answer"])

    def test_specific_paraphrases_keep_their_fact_intent(self):
        cases = (
            ("chuangochoang", "Chùa Ngọc Hoàng còn được gọi bằng tên gì?", "alternate_name"),
            ("pholongden", "Khi nào phố lồng đèn nhộn nhịp nhất?", "seasonal_event"),
            ("vietnamquoctu", "Hạng mục kiến trúc nào ở chùa gây ấn tượng nhất?", "architecture_feature"),
        )
        for landmark_id, question, intent in cases:
            with self.subTest(question=question):
                result = self.answer(landmark_id, question)
                self.assertEqual(result["intent"], intent)
                self.assertIsNotNone(result["matched_question"])

    def test_build_event_does_not_reuse_an_unrelated_date(self):
        result = self.answer("cotcothungu", "Người Pháp dựng công trình này năm nào?")
        self.assertIn("1865", result["answer"])
        self.assertNotIn("2016", result["answer"])


class WikipediaQaSafetyTests(unittest.TestCase):
    def test_external_lookup_disabled_still_uses_verified_local_facts(self):
        with patch.object(knowledge, "_search", side_effect=AssertionError("Offline means no requests")):
            self.assertIsNone(knowledge.answer_external_landmark(
                fast.LANDMARK_BY_ID["bitexco"], "Bitexco sửa chữa năm nào?", allow_external=False))
            result = knowledge.answer_external_landmark(
                fast.LANDMARK_BY_ID["nhatho"], "Nhà thờ Đức Bà trùng tu năm nào?", allow_external=False)
            self.assertIn("7/2017", result["answer"])

    def test_near_names_and_different_cities_are_rejected(self):
        cases = (
            ("nhatho", "Nhà thờ Tân Định"),
            ("nhatho", "Nhà thờ Đức Bà Paris"),
            ("nhatho", "Notre Dame Cathedral Paris"),
            ("chuagiaclam", "Chùa Giác Viên"),
            ("baotanglichsu", "Bảo tàng Mỹ thuật Thành phố Hồ Chí Minh"),
            ("buudien", "Bưu điện Hà Nội"),
            ("chobenthanh", "Chợ Bến Ngự"),
        )
        for landmark_id, title in cases:
            with self.subTest(title=title):
                self.assertFalse(knowledge._is_about_place(fast.LANDMARK_BY_ID[landmark_id], title))

    def test_declared_and_shortened_titles_remain_supported(self):
        cases = (
            ("nhatho", "Nhà thờ chính tòa Đức Bà Sài Gòn"),
            ("buudien", "Bưu điện Sài Gòn"),
            ("chuagiaclam", "Chùa Giác Lâm"),
            ("dinhdoclap", "Independence Palace"),
            ("nhahat", "Nhà hát Thành phố Hồ Chí Minh"),
            ("baotangmythuat", "Ho Chi Minh City Museum of Fine Arts"),
        )
        for landmark_id, title in cases:
            with self.subTest(title=title):
                self.assertTrue(knowledge._is_about_place(fast.LANDMARK_BY_ID[landmark_id], title))

    def test_wrong_article_is_rejected_before_extract(self):
        place = fast.LANDMARK_BY_ID["chuagiaclam"]
        article = "Chùa Giác Lâm được xây dựng năm 1744, là một ngôi chùa cổ ở Sài Gòn."
        with patch.object(knowledge, "WIKIS", [("viwiki", "offline-api")]), \
                patch.object(knowledge, "_search", return_value=["Chùa Giác Viên", "Chùa Giác Lâm"]), \
                patch.object(knowledge, "_extract", return_value=article) as extract, \
                patch.object(knowledge, "_save_wiki_cache"):
            result = knowledge.answer_external_landmark(place, "Chùa Giác Lâm được xây dựng năm nào?", "construction_date", allow_external=True)
        extract.assert_called_once_with("offline-api", "Chùa Giác Lâm")
        self.assertIsNotNone(result)
        self.assertIn("1744", result["answer"])
        self.assertEqual(result["external_sources"], [{"wiki": "viwiki", "title": "Chùa Giác Lâm"}])

    def test_composer_rejects_wrong_event_and_wrong_article(self):
        place = fast.LANDMARK_BY_ID["nhatho"]
        construction = "Nhà thờ Đức Bà được xây dựng năm 1877 và hoàn thành năm 1880."
        wrong_article = "Nhà thờ Tân Định bắt đầu trùng tu năm 1929 và có nhiều thay đổi."
        docs = [("viwiki", "Nhà thờ Đức Bà Sài Gòn", construction),
                ("viwiki", "Nhà thờ Tân Định", wrong_article)]
        self.assertIsNone(knowledge._compose_answer(place, "Nhà thờ Đức Bà trùng tu năm nào?", "construction_date", docs))


if __name__ == "__main__":
    unittest.main()

import unittest
from unittest.mock import patch

from hcm_tourvqa import fast_qa_engine as fast
from hcm_tourvqa import general_knowledge_engine as knowledge
from hcm_tourvqa import local_qa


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
        assert practical is not None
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
            assert result is not None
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
                self.assertFalse(knowledge.is_about_place(fast.LANDMARK_BY_ID[landmark_id], title))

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
                self.assertTrue(knowledge.is_about_place(fast.LANDMARK_BY_ID[landmark_id], title))

    def test_wrong_article_is_rejected_before_extract(self):
        place = fast.LANDMARK_BY_ID["chuagiaclam"]
        article = "Chùa Giác Lâm được xây dựng năm 1744, là một ngôi chùa cổ ở Sài Gòn."
        with patch.object(knowledge, "WIKIS", [("viwiki", "offline-api")]), \
                patch.object(knowledge, "_search", return_value=["Chùa Giác Viên", "Chùa Giác Lâm"]), \
                patch.object(knowledge, "_extract", return_value=article) as extract, \
                patch.object(knowledge, "_save_wiki_cache"):
            result = knowledge.answer_external_landmark(place, "Chùa Giác Lâm được xây dựng năm nào?", "construction_date", allow_external=True)
        extract.assert_called_once_with("offline-api", "Chùa Giác Lâm")
        assert result is not None
        self.assertIn("1744", result["answer"])
        self.assertEqual(result["external_sources"], [{"wiki": "viwiki", "title": "Chùa Giác Lâm"}])

    def test_composer_rejects_wrong_event_and_wrong_article(self):
        place = fast.LANDMARK_BY_ID["nhatho"]
        construction = "Nhà thờ Đức Bà được xây dựng năm 1877 và hoàn thành năm 1880."
        wrong_article = "Nhà thờ Tân Định bắt đầu trùng tu năm 1929 và có nhiều thay đổi."
        docs = [("viwiki", "Nhà thờ Đức Bà Sài Gòn", construction),
                ("viwiki", "Nhà thờ Tân Định", wrong_article)]
        self.assertIsNone(knowledge._compose_answer(place, "Nhà thờ Đức Bà trùng tu năm nào?", "construction_date", docs))


class AskedDateAndLocationTests(unittest.TestCase):
    def test_asked_date_parsing_and_matching(self):
        self.assertEqual(fast.asked_date("Ngày 30/4/1975 ở đây xảy ra gì?"), ("1975", (30, 4)))
        self.assertEqual(fast.asked_date("Ngày 30 tháng 4 năm 1975 có gì?"), ("1975", (30, 4)))
        self.assertEqual(fast.asked_date("Năm 1911 ở đây có sự kiện gì?"), ("1911", None))
        self.assertIsNone(fast.asked_date("Giá vé 40.000 đồng phải không?"))
        asked = ("1975", (30, 4))
        self.assertTrue(fast.mentions_asked_date("Lúc 11 giờ 30 phút ngày 30 tháng 4 năm 1975, xe tăng...", asked))
        self.assertTrue(fast.mentions_asked_date("gắn liền với sự kiện 30/4/1975", asked))
        self.assertFalse(fast.mentions_asked_date("Ngày 8 tháng 4 năm 1975, phi công ... ném bom dinh", asked))

    def test_date_question_never_gets_an_event_from_another_date(self):
        from hcm_tourvqa import ai_engine as engine

        wrong = {"answer": "Ngày 8 tháng 4 năm 1975, phi công Nguyễn Thành Trung lái máy bay F-5E ném bom dinh.",
                 "answer_source": "semantic_rag_local", "matched_question": "Dinh Độc Lập bị ném bom năm 1975 như thế nào?",
                 "rag_score": 0.9, "intents": set()}
        place = engine.LANDMARK_BY_ID["dinhdoclap"]
        with patch.object(local_qa, "_get_rag", return_value=False), \
                patch.object(local_qa, "answer_via_semantic_rag", return_value=wrong):
            ans, _ext = engine.answer_known_local(place, "Ngày 30/4/1975 ở đây xảy ra gì?")
        self.assertNotIn("8 tháng 4", ans["answer"])
        if ans["answer"]:
            self.assertTrue(fast.mentions_asked_date(ans["answer"], ("1975", (30, 4))))
        dated = engine.local_date_answer(place, ("1975", (30, 4)))
        assert dated is not None
        self.assertIn("30/4/1975", dated["answer"])

    def test_address_needs_a_real_street_and_directions_need_transport(self):
        place = fast.LANDMARK_BY_ID["chobenthanh"]
        docs = [("viwiki", "Chợ Bến Thành",
                 "Tại bốn cửa chợ gắn phù điêu mang biểu tượng, địa điểm chợ chỉ hiện diện trong sách vở của Thành phố "
                 "Hồ Chí Minh. Chợ nằm giữa các đường Phan Bội Châu - Phan Chu Trinh - Lê Thánh Tôn tại phường Bến "
                 "Thành. Đường dây thép Sài Gòn – Hà Nội dài 2000 km đã chính thức hoạt động.")]
        address = knowledge._compose_answer(place, "Địa chỉ ở đâu?", "street", docs)
        assert address is not None
        self.assertTrue(address["answer"].startswith("Chợ nằm giữa các đường Phan Bội Châu"))
        self.assertNotIn("Đường dây thép", address["answer"])
        self.assertIsNone(knowledge._compose_answer(place, "Đường đi tới đây?", "directions", docs))
        fallback = knowledge.answer_external_landmark(place, "Đường đi tới đây?", intent="directions",
                                                      allow_external=False)
        assert fallback is not None
        self.assertEqual(fallback["answer_source"], "local_location")
        self.assertIn("Quận 1", fallback["answer"])

    def test_opening_hours_reuse_a_note_about_hours_from_another_fact(self):
        practical = knowledge.answer_practical_local(fast.LANDMARK_BY_ID["chobenthanh"], "Giờ mở cửa?")
        assert practical is not None
        self.assertIn("Giờ", practical["answer"])


class MeasureQuestionTests(unittest.TestCase):
    def test_floors_and_height_come_from_the_description_when_the_kb_has_no_pair(self):
        from hcm_tourvqa import ai_engine as engine

        place = engine.LANDMARK_BY_ID["bitexco"]
        with patch.object(local_qa, "answer_via_semantic_rag", return_value=None):
            floors, floors_ext = engine.answer_known_local(place, "Toà nhà có bao nhiêu tầng?")
            height, _ext = engine.answer_known_local(place, "Công trình cao bao nhiêu mét?")
        self.assertEqual(floors["answer_source"], "local_description")
        self.assertIn("68 tầng", floors["answer"])
        self.assertIsNone(floors_ext)
        self.assertIn("262,5m", height["answer"])
        self.assertIsNone(engine.local_measure_answer(engine.LANDMARK_BY_ID["chobenthanh"], "floor_count"))

    def test_an_area_is_never_given_as_a_height(self):
        from hcm_tourvqa import ai_engine as engine

        area = {"answer": "13.056 m², nằm giữa các đường Phan Bội Châu, Phan Chu Trinh.",
                "answer_source": "semantic_rag_local", "matched_question": "Chợ rộng bao nhiêu?",
                "rag_score": 0.99, "intents": {"height"}}
        with patch.object(local_qa, "answer_via_semantic_rag", return_value=area):
            ans, _ext = engine.answer_known_local(engine.LANDMARK_BY_ID["chobenthanh"], "Công trình cao bao nhiêu mét?")
        self.assertNotIn("m²", ans["answer"])

    def test_a_matching_kb_answer_still_wins_over_the_description(self):
        from hcm_tourvqa import ai_engine as engine

        statue = {"answer": "Bằng đồng, cao 1,7 m.", "answer_source": "semantic_rag_local",
                  "matched_question": "Tượng Đức Thánh Trần làm bằng gì?", "rag_score": 0.99, "intents": {"height"}}
        with patch.object(local_qa, "answer_via_semantic_rag", return_value=statue):
            ans, _ext = engine.answer_known_local(engine.LANDMARK_BY_ID["dentranhungdao"],
                                                  "Tượng Đức Thánh Trần trong đền làm bằng gì, cao bao nhiêu?")
        self.assertEqual(ans["answer_source"], "semantic_rag_local")


class NameAddressAndScopeTests(unittest.TestCase):
    def answer(self, landmark_id, question):
        return fast.answer_known_fast(fast.LANDMARK_BY_ID[landmark_id], question)

    def test_official_and_former_names_are_not_answered_with_identity(self):
        self.assertEqual(fast.detect_intent("Chợ này lúc đầu tên là gì?"), "alternate_name")
        self.assertEqual(fast.detect_intent("Chùa này dân gian gọi là chùa gì?"), "alternate_name")
        self.assertEqual(fast.detect_intent("Chợ này tên gì vậy?"), "identity")
        official = self.answer("chuabathienhau", "Chùa Bà Thiên Hậu tên chính thức là gì?")
        self.assertEqual(official["answer_source"], "fast_name_fact")
        self.assertIn("Tuệ Thành", official["answer"])
        former = self.answer("chobinhtay", "Chợ Bình Tây ban đầu tên là gì?")
        self.assertNotIn("Đây là", former["answer"])
        self.assertNotIn("Chợ Lớn Mới", former["answer"])

    def test_former_name_question_rejects_a_semantic_alias(self):
        alias = {"answer": "Chợ Lớn Mới.", "answer_source": "semantic_rag_local",
                 "matched_question": "Chợ Bình Tây còn được gọi là gì?", "rag_score": 0.99,
                 "intents": {"alternate_name"}}
        with patch.object(local_qa, "answer_via_semantic_rag", return_value=alias):
            ans, _ext = local_qa.answer_known_local(fast.LANDMARK_BY_ID["chobinhtay"], "Chợ Bình Tây ban đầu tên là gì?")
        self.assertNotEqual(ans["answer_source"], "semantic_rag_local")

    def test_street_question_uses_the_address_in_a_location_answer(self):
        self.assertIn("141", self.answer("khachsanrex", "Khách sạn Rex ở số mấy?")["answer"])

    def test_district_fallback_only_for_questions_about_the_place_location(self):
        place = fast.LANDMARK_BY_ID["chobenthanh"]
        self.assertIsNone(knowledge._location_fallback(place, "location", "Quầy bán vải nằm ở cửa nào của chợ?"))
        located = knowledge._location_fallback(place, "location", "Chợ Bến Thành nằm ở đâu?")
        assert located is not None
        self.assertIn("Quận 1", located["answer"])
        street = knowledge._location_fallback(place, "street", "Chợ Bến Thành ở đường nào?")
        assert street is not None
        self.assertIn("chưa có số nhà", street["answer"])

    def test_hours_and_prices_only_answer_what_was_asked(self):
        zoo = fast.LANDMARK_BY_ID["thaocamvien"]
        palace = fast.LANDMARK_BY_ID["dinhdoclap"]
        self.assertIsNone(knowledge.answer_practical_local(zoo, "Mấy giờ có buổi biểu diễn chim?"))
        self.assertIsNotNone(knowledge.answer_practical_local(zoo, "Thảo Cầm Viên mở cửa mấy giờ?"))
        self.assertIsNone(knowledge.answer_practical_local(palace, "Gửi xe máy ở dinh có mất phí không?"))
        self.assertIsNotNone(knowledge.answer_practical_local(palace, "Giá vé xe điện tham quan dinh bao nhiêu?"))


if __name__ == "__main__":
    unittest.main()


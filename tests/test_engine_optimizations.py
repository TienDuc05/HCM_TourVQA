"""Offline behavioral regressions; models and external requests are mocked."""

import io
import unittest
from contextlib import ExitStack
from unittest.mock import patch

import numpy as np
from PIL import Image

import ai_engine as engine
import open_world_engine as ow
import web_app as web
import visual_qa as visual


class RecognitionCacheTests(unittest.TestCase):
    def setUp(self):
        engine.clear_recognition_cache()
        self.addCleanup(engine.clear_recognition_cache)
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.object(engine, "RECOGNITION_CACHE_SIZE", 64))
        self.stack.enter_context(patch.object(engine, "RECOGNITION_CACHE_TTL", 300.0))
        self.index = self.stack.enter_context(patch.object(engine, "load_image_index", return_value=None))
        self.clock = self.stack.enter_context(patch.object(engine.time, "monotonic", return_value=100.0))
        self.extract = self.stack.enter_context(patch.object(
            engine, "recognition_features", side_effect=lambda image: {
                "z": np.array([0.3, 0.1]), "sims": np.array([0.6, 0.2])}))

    def image(self, value=0):
        return Image.new("RGB", (16, 16), (value, 0, 0))

    def test_equal_pixels_reuse_features_without_sharing_mutable_arrays(self):
        first = engine.cached_recognition_features(self.image())
        first["z"][0] = 99
        first["sims"][0] = 99
        second = engine.cached_recognition_features(self.image())
        np.testing.assert_allclose(second["z"], [0.3, 0.1])
        np.testing.assert_allclose(second["sims"], [0.6, 0.2])
        second["z"][0] = 88
        third = engine.cached_recognition_features(self.image())
        np.testing.assert_allclose(third["z"], [0.3, 0.1])
        self.assertFalse(np.shares_memory(second["z"], third["z"]))
        self.assertEqual(self.extract.call_count, 1)

    def test_pixels_and_dimensions_distinguish_different_images(self):
        engine.cached_recognition_features(self.image(0))
        engine.cached_recognition_features(self.image(1))
        engine.cached_recognition_features(Image.new("RGB", (8, 32)))
        self.assertEqual(self.extract.call_count, 3)

    def test_cache_respects_limit_and_evicts_least_recently_used_image(self):
        with patch.object(engine, "RECOGNITION_CACHE_SIZE", 2):
            engine.cached_recognition_features(self.image(1))
            engine.cached_recognition_features(self.image(2))
            engine.cached_recognition_features(self.image(1))
            engine.cached_recognition_features(self.image(3))
            self.assertEqual(engine.recognition_cache_info()["size"], 2)
            self.assertEqual(self.extract.call_count, 3)
            engine.cached_recognition_features(self.image(2))
            self.assertEqual(self.extract.call_count, 4)
            self.assertEqual(engine.recognition_cache_info()["size"], 2)

    def test_ttl_expires_features_instead_of_refreshing_on_each_hit(self):
        engine.cached_recognition_features(self.image())
        self.clock.return_value = 399.0
        engine.cached_recognition_features(self.image())
        self.assertEqual(self.extract.call_count, 1)
        self.clock.return_value = 400.0
        engine.cached_recognition_features(self.image())
        self.assertEqual(self.extract.call_count, 2)

    def test_replacing_index_or_model_invalidates_same_image(self):
        engine.cached_recognition_features(self.image())
        self.index.return_value = object()
        engine.cached_recognition_features(self.image())
        self.assertEqual(self.extract.call_count, 2)
        with patch.object(engine, "RETRIEVAL_MODEL_ID", "changed/model"):
            engine.cached_recognition_features(self.image())
        self.assertEqual(self.extract.call_count, 3)

    def test_disabled_cache_never_retains_features(self):
        for attribute in ("RECOGNITION_CACHE_SIZE", "RECOGNITION_CACHE_TTL"):
            with patch.object(engine, attribute, 0):
                engine.cached_recognition_features(self.image())
                engine.cached_recognition_features(self.image())
                self.assertEqual(engine.recognition_cache_info()["size"], 0)
        self.assertEqual(self.extract.call_count, 4)

    def test_new_thresholds_apply_to_cached_features(self):
        z = np.zeros(len(engine.LANDMARKS))
        z[0], z[1] = 0.3, 0.1
        self.extract.side_effect = lambda image: {"z": z.copy(), "sims": None}
        thresholds = {**engine.RECOG_THRESHOLDS, "zero_shot_score": 0.245,
                      "zero_shot_margin": 0.01}
        with patch.object(engine, "RECOG_THRESHOLDS", thresholds):
            first = engine.recognize_open_set(self.image())
            self.assertTrue(first["known"])
            thresholds["zero_shot_score"] = 0.31
            second = engine.recognize_open_set(self.image())
            self.assertFalse(second["known"])
        self.assertEqual(self.extract.call_count, 1)

    def test_question_mentions_do_not_change_next_questions_image_ranking(self):
        z = np.zeros(len(engine.LANDMARKS))
        z[0], z[1] = 0.3, 0.29
        self.extract.side_effect = lambda image: {"z": z.copy(), "sims": None}
        thresholds = {**engine.RECOG_THRESHOLDS, "zero_shot_score": 0.2,
                      "zero_shot_margin": 0.005}
        with patch.object(engine, "RECOG_THRESHOLDS", thresholds):
            baseline = engine.recognize_open_set(self.image())
            mentioned = engine.apply_question_mention(baseline, engine.LANDMARKS[1]["landmark"])
            next_question = engine.recognize_open_set(self.image())
        self.assertEqual(mentioned["topk"][0]["id"], engine.LANDMARKS[1]["id"])
        self.assertEqual(next_question["topk"][0]["id"], engine.LANDMARKS[0]["id"])
        self.assertEqual(self.extract.call_count, 1)


def jpeg_with_gps(size=(64, 32), lat_ref="N", lon_ref="E", latitude=10.0, orientation=6):
    exif = Image.Exif()
    exif[274] = orientation
    exif[34853] = {1: lat_ref, 2: (latitude, 46.0, 0.0),
                   3: lon_ref, 4: (106.0, 42.0, 0.0)}
    stream = io.BytesIO()
    Image.new("RGB", size, (12, 34, 56)).save(stream, format="JPEG", exif=exif)
    stream.seek(0)
    return stream


class UploadAndGPSTests(unittest.TestCase):
    def test_real_jpeg_gps_ifd_offset_and_orientation_survive_upload(self):
        for latitude_ref, longitude_ref, sign in (("N", "E", 1), ("S", "W", -1)):
            with jpeg_with_gps(lat_ref=latitude_ref, lon_ref=longitude_ref) as stream:
                image = engine.open_upload(stream)
                self.assertIsInstance(image.getexif()[34853], int)
                gps = engine.extract_gps(image)
                self.assertAlmostEqual(gps["lat"], sign * (10 + 46 / 60))
                self.assertAlmostEqual(gps["lon"], sign * (106 + 42 / 60))
                self.assertEqual(image.getexif()[274], 6)
                self.assertEqual(engine.prepare_image(image).size, (32, 64))

    def test_absent_and_out_of_range_gps_are_ignored(self):
        self.assertIsNone(engine.extract_gps(Image.new("RGB", (8, 8))))
        with jpeg_with_gps(latitude=100) as stream:
            self.assertIsNone(engine.extract_gps(engine.open_upload(stream)))

    def test_web_upload_decodes_large_jpeg_smaller_and_preserves_exif(self):
        with jpeg_with_gps(size=(4096, 2048)) as stream:
            with web.app.test_request_context("/api/answer", method="POST",
                                              data={"image": (stream, "photo.jpg")}):
                image = web._read_image()
                self.assertLess(max(image.size), 4096)
                self.assertEqual(image.getexif()[274], 6)
                self.assertIsNotNone(engine.extract_gps(image))
                upright = engine.prepare_image(image)
                self.assertLessEqual(max(upright.size), 768)
                self.assertGreater(upright.height, upright.width)


class OpenWorldSafetyTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.object(ow, "WIKI_LANGS", ("vi",)))
        self.search = self.stack.enter_context(patch.object(ow, "_wiki_search", return_value=[]))
        self.extract = self.stack.enter_context(patch.object(ow, "_wiki_extract", return_value=None))
        self.vlm = self.stack.enter_context(patch.object(ow, "_run_vlm", return_value={
            "available": True, "candidate_name": "Eiffel Tower", "confidence": "high",
            "city": "Paris", "country": "France", "answer_to_question": "MODEL ANSWER"}))
        self.stack.enter_context(patch.object(ow, "_load_model", side_effect=AssertionError("No model loading in offline tests")))

    def test_wrong_first_wikipedia_hit_is_skipped_for_matching_name(self):
        self.search.return_value = ["Statue of Liberty", "Eiffel Tower"]
        expected = {"title": "Eiffel Tower", "extract": "A landmark in Paris, France.", "lang": "vi"}
        self.extract.return_value = expected
        self.assertEqual(ow._find_wikipedia("Eiffel Tower", "Paris", "France"), expected)
        self.extract.assert_called_once_with("Eiffel Tower", lang="vi")

    def test_namesake_in_another_city_is_not_accepted(self):
        self.search.return_value = ["Notre Dame de Paris"]
        self.assertIsNone(ow._find_wikipedia("Notre Dame Cathedral, Saigon", "Ho Chi Minh City", "Vietnam"))
        self.extract.assert_not_called()

    def test_redirect_to_unrelated_final_page_is_rejected(self):
        self.search.return_value = ["Eiffel Tower"]
        self.extract.return_value = {"title": "Statue of Liberty", "extract": "Another landmark.", "lang": "vi"}
        self.assertIsNone(ow._find_wikipedia("Eiffel Tower"))

    def test_low_confidence_name_and_answer_cannot_resolve_the_image(self):
        self.vlm.return_value.update(confidence="low", answer_to_question="UNSUPPORTED CLAIM",
                                     visual_description="A building with a tower.")
        result = ow.run_open_world(Image.new("RGB", (8, 8)), "What place is this?")
        self.assertFalse(result["external_resolved"])
        self.assertEqual(result["candidate_name"], "")
        self.assertNotIn("UNSUPPORTED CLAIM", result["answer"])
        self.search.assert_not_called()

    def test_low_confidence_answer_is_not_reused_for_a_gps_supplied_name(self):
        self.vlm.return_value.update(confidence="low", answer_to_question="UNSUPPORTED CLAIM")
        result = ow.run_open_world(Image.new("RGB", (8, 8)), "What place is this?",
                                   geo={"name": "Louvre Museum"}, allow_external=False)
        self.assertEqual(result["candidate_name"], "Louvre Museum")
        self.assertNotIn("UNSUPPORTED CLAIM", result["answer"])

    def test_disabling_vlm_does_not_call_or_load_it(self):
        result = ow.run_open_world(Image.new("RGB", (8, 8)), "What place is this?", allow_vlm=False)
        self.vlm.assert_not_called()
        self.search.assert_not_called()
        self.assertFalse(result["external_resolved"])
        self.assertEqual(result["vlm"]["reason"], "disabled")

    def test_disabling_external_lookup_never_contacts_wikipedia(self):
        result = ow.run_open_world(Image.new("RGB", (8, 8)), "What place is this?", allow_external=False)
        self.search.assert_not_called()
        self.extract.assert_not_called()
        self.assertEqual(result["candidate_name"], "Eiffel Tower")

    def test_wikipedia_construction_fact_cannot_answer_restoration_question(self):
        page = {"title": "Nhà thờ Đức Bà Sài Gòn",
                "extract": "Nhà thờ Đức Bà khởi công năm 1877 và hoàn thành năm 1880."}
        self.assertIsNone(ow._answer_from_wiki(page, "Nhà thờ Đức Bà trùng tu năm nào?", page["title"]))


class VisualQuestionTests(unittest.TestCase):
    def test_persons_shirt_keeps_priority_over_surrounding_church(self):
        translated = visual.translate("Áo người đứng trước nhà thờ màu gì?")
        self.assertIn("shirt", translated)
        self.assertNotIn("building", translated)

    def test_vehicle_keeps_priority_over_surrounding_gate(self):
        translated = visual.translate("Chiếc xe trước cổng màu gì?")
        self.assertIn("vehicle", translated)
        self.assertNotIn("gate", translated)

    def test_unsupported_subject_returns_no_answer_without_loading_a_model(self):
        question = "Bông hoa trong ảnh màu gì?"
        with patch.object(visual, "get_model", side_effect=AssertionError("Unsupported subject must not load a model")) as load:
            self.assertIsNone(visual.translate(question))
            self.assertIsNone(visual.answer_visual(Image.new("RGB", (8, 8)), question))
            load.assert_not_called()

    def test_unsupported_foreground_subject_is_not_replaced_by_surrounding_building(self):
        self.assertIsNone(visual.translate("Bông hoa trước nhà thờ màu gì?"))


if __name__ == "__main__":
    unittest.main()

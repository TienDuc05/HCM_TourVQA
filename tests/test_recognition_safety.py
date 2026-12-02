import hashlib
import json
import os
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

import hcm_tourvqa
from hcm_tourvqa.recognition_core import decide_batch, index_fingerprint
from scripts import recog_common as rc
from scripts import split_dataset as splits


def prepare_one(image):
    return image


def prepare_two(image):
    return image.copy()


class RecognitionDecisionTests(unittest.TestCase):
    def test_missing_index_uses_zero_shot_score_and_margin(self):
        z = np.array([[0.30, 0.10], [0.24, 0.10], [0.30, 0.295]])
        thresholds = {"fusion_weight": 2, "accept_score": 0.8,
                      "accept_margin": 0.3, "require_agreement": True,
                      "zero_shot_score": 0.245, "zero_shot_margin": 0.01,
                      "background_margin": 0.9}
        absent = decide_batch(None, z, thresholds)
        empty = decide_batch(np.full_like(z, np.nan), z, thresholds)
        self.assertEqual(absent["known"].tolist(), [True, False, False])
        self.assertTrue(absent["no_index"].all())
        for key in ("known", "pred", "score", "margin", "reason"):
            np.testing.assert_array_equal(absent[key], empty[key])

    def test_indexed_decisions_keep_fusion_thresholds(self):
        result = decide_batch(np.array([[0.6, 0.2], [0.4, 0.3]]),
                              np.array([[0.3, 0.1], [0.3, 0.1]]),
                              {"fusion_weight": 1, "accept_score": 0.8,
                               "accept_margin": 0.3})
        self.assertEqual(result["known"].tolist(), [True, False])
        self.assertFalse(result["no_index"].any())
        np.testing.assert_allclose(result["score"], [0.9, 0.7])


class FeatureCacheTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.index = self.root / "image_index.npz"
        self.index.write_bytes(b"aaaa")
        self.meta = self.root / "image_index_meta.json"
        self.meta.write_text(json.dumps([{"landmark_id": "a", "file": "a.png"},
                                         {"landmark_id": "b", "file": "b.png"}]), encoding="utf-8")
        self.info = self.root / "image_index_info.json"
        self.info.write_text('{"retrieval_model":"clip+dino"}', encoding="utf-8")
        self.model = self.root / "dino"
        self.model.mkdir()
        self.weights = self.model / "model.safetensors"
        self.weights.write_bytes(b"aaaa")
        self.processor = self.model / "preprocessor_config.json"
        self.processor.write_text('{"side":768}', encoding="utf-8")
        self.engine = SimpleNamespace(
            ROOT=self.root, INDEX_PATH=self.index, INDEX_META_PATH=self.meta,
            INDEX_INFO_PATH=self.info, CLIP_MODEL="unused/test-model",
            RETRIEVAL_DINO_MODEL="dino", RETRIEVAL_MODEL_ID="clip+dino",
            LANDMARKS=[{"id": "a", "landmark": "A"}, {"id": "b", "landmark": "B"}],
            prepare_image=prepare_one)

    def fingerprint(self):
        return rc.feature_environment_fingerprint(self.engine)

    def test_index_contents_invalidate_even_with_identical_size_and_mtime(self):
        before = self.fingerprint()
        st = self.index.stat()
        self.index.write_bytes(b"bbbb")
        os.utime(self.index, ns=(st.st_atime_ns, st.st_mtime_ns))
        self.assertNotEqual(before, self.fingerprint())

    def test_metadata_order_invalidates_cache_but_preserves_calibration_fingerprint(self):
        before = self.fingerprint()
        calibration_fp = index_fingerprint(self.meta)
        rows = json.loads(self.meta.read_text(encoding="utf-8"))
        self.meta.write_text(json.dumps(rows[::-1]), encoding="utf-8")
        self.assertNotEqual(before, self.fingerprint())
        self.assertEqual(calibration_fp, index_fingerprint(self.meta))
        legacy = hashlib.sha1(b"a|a.png\nb|b.png").hexdigest()[:16]
        self.assertEqual(calibration_fp, legacy)

    def test_index_info_contents_invalidate_cache(self):
        before = self.fingerprint()
        self.info.write_text('{"retrieval_model":"clip+dino","views":["flip"]}', encoding="utf-8")
        self.assertNotEqual(before, self.fingerprint())

    def test_local_weights_changed_at_same_path_invalidate_cache(self):
        before = self.fingerprint()
        st = self.weights.stat()
        self.weights.write_bytes(b"bbbb")
        os.utime(self.weights, ns=(st.st_atime_ns, st.st_mtime_ns + 1000000))
        self.assertNotEqual(before, self.fingerprint())

    def test_processor_and_preparation_changes_invalidate_cache(self):
        before = self.fingerprint()
        st = self.processor.stat()
        self.processor.write_text('{"side":640}', encoding="utf-8")
        os.utime(self.processor, ns=(st.st_atime_ns, st.st_mtime_ns + 1000000))
        after_config = self.fingerprint()
        self.assertNotEqual(before, after_config)
        self.engine.prepare_image = prepare_two
        self.assertNotEqual(after_config, self.fingerprint())

    def test_class_prompt_changes_invalidate_cache(self):
        before = self.fingerprint()
        self.engine.LANDMARKS[0]["english_alias"] = "New landmark name"
        self.assertNotEqual(before, self.fingerprint())

    def test_path_nanoseconds_and_labels_prevent_key_collisions(self):
        first = self.root / "first" / "same.png"
        second = self.root / "second" / "same.png"
        for path in (first, second):
            path.parent.mkdir()
            path.write_bytes(b"image")
            os.utime(path, ns=(100000000000, 100000000000))
        key = rc._cache_key([first], "index", "model", "environment", labels=[0])
        self.assertNotEqual(key, rc._cache_key([second], "index", "model", "environment", labels=[0]))
        self.assertNotEqual(key, rc._cache_key([first], "index", "model", "environment", labels=[1]))
        os.utime(first, ns=(100000000000, 100010000000))
        self.assertNotEqual(key, rc._cache_key([first], "index", "model", "environment", labels=[0]))

    def test_extract_features_reuses_cache_and_recomputes_after_index_change(self):
        image = self.root / "query.png"
        Image.new("RGB", (8, 8)).save(image)
        self.engine.load_image_index = Mock(return_value=(np.zeros((2, 2)), [], np.array([0, 1])))
        self.engine.recognition_features = Mock(return_value={"z": np.array([0.3, 0.1]),
                                                            "sims": np.array([0.2, 0.4])})
        with patch.dict("sys.modules", {"hcm_tourvqa.ai_engine": self.engine}), \
                patch.object(hcm_tourvqa, "ai_engine", self.engine, create=True), \
                patch.object(rc, "ROOT", self.root), \
                patch.object(rc, "ARTIFACTS", self.root / "cache"):
            first = rc.extract_features([(0, image)], "fixture")
            cached = rc.extract_features([(0, image)], "fixture")
            np.testing.assert_array_equal(first["Z"], cached["Z"])
            self.assertEqual(self.engine.recognition_features.call_count, 1)
            self.index.write_bytes(b"bbbb")
            rc.extract_features([(0, image)], "fixture")
            self.assertEqual(self.engine.recognition_features.call_count, 2)


class GroupSplitTests(unittest.TestCase):
    def assert_groups_intact(self, groups, assigned):
        locations = {path: split for split, paths in assigned.items() for path in paths}
        for members in groups.values():
            self.assertEqual(len({locations[path] for path in members}), 1)
        self.assertEqual(sum(map(len, assigned.values())), sum(map(len, groups.values())))

    def test_one_source_with_five_images_is_never_spread_across_splits(self):
        groups = {"one-source": [f"photo-{i}.jpg" for i in range(5)]}
        for whole_groups in (True, False):
            assigned = splits.allocate_groups(groups, (0.7, 0.15, 0.15),
                                              random.Random(123), whole_groups=whole_groups)
            self.assert_groups_intact(groups, assigned)
            self.assertEqual(len([paths for paths in assigned.values() if paths]), 1)

    def test_small_whole_groups_fill_evaluation_splits_without_breaking_sources(self):
        groups = {"large": [f"large-{i}" for i in range(5)], "small-a": ["a"], "small-b": ["b"]}
        assigned = splits.allocate_groups(groups, (0.95, 0.025, 0.025), random.Random(0))
        self.assert_groups_intact(groups, assigned)
        self.assertTrue(assigned["validation"])
        self.assertTrue(assigned["test"])

    def test_source_groups_merge_all_shared_creators_transitively(self):
        groups = {"source-a": ["alice-1", "bob-1"],
                  "source-b": ["bob-2", "carol-1"],
                  "source-c": ["carol-2"], "independent": ["dave"]}
        creators = {"alice-1": "alice", "bob-1": "bob", "bob-2": "bob",
                    "carol-1": "carol", "carol-2": "carol", "dave": "dave"}
        with patch.object(splits, "CREATORS", creators):
            merged = splits.regroup_by_creator(groups)
        self.assertEqual(sorted(map(len, merged.values())), [1, 5])
        assigned = splits.allocate_groups(merged, (0.7, 0.15, 0.15), random.Random(42))
        self.assert_groups_intact(merged, assigned)

    def test_fresh_manifest_keeps_one_creator_from_different_sources_together(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            images = root / "images" / "fixture"
            images.mkdir(parents=True)
            rows = []
            for i in range(5):
                path = images / f"photo-{i}.jpg"
                path.write_bytes(b"fixture")
                rows.append({"local_file": path.relative_to(root).as_posix(),
                             "source_url": f"https://example.invalid/source-{i}",
                             "provider": "fixture", "creator": "One Photographer"})
            source_log = root / "sources.jsonl"
            source_log.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
            out = root / "split_manifest.json"
            with patch.object(splits, "ROOT", root), \
                    patch.object(splits, "IMAGES", root / "images"), \
                    patch.object(splits, "SOURCE_LOG", source_log), \
                    patch.object(splits, "OUT", out), \
                    patch.object(splits, "LANDMARKS", [{"id": "fixture", "landmark": "Fixture"}]), \
                    patch.object(splits, "CREATORS", {}), \
                    patch("sys.argv", ["split_dataset.py", "--fresh"]), \
                    patch("builtins.print"):
                splits.main()
            manifest = json.loads(out.read_text(encoding="utf-8"))
            assigned = {name: manifest["classes"]["fixture"][name]
                        for name in ("reference", "validation", "test")}
            self.assert_groups_intact({"one-creator": [row["local_file"] for row in rows]}, assigned)
            self.assertEqual(len([paths for paths in assigned.values() if paths]), 1)


class ImageQADatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from scripts import build_image_qa_dataset as image_qa
        cls.image_qa = image_qa
        cls.vi, cls.en, cls.problems = image_qa.build()

    def test_build_has_no_problems_and_matches_saved_files(self):
        self.assertEqual(self.problems, [])
        for path, items in ((self.image_qa.OUT_VI, self.vi), (self.image_qa.OUT_EN, self.en)):
            saved = json.loads(path.read_text(encoding="utf-8"))["items"]
            self.assertEqual(saved, items, path.name)

    def test_no_research_only_or_unsplit_images(self):
        meta = Path(hcm_tourvqa.__file__).resolve().parents[1] / "vqa_dataset/data/metadata"
        research_only = {r.get("local_file") for r in
                         json.loads((meta / "research_only_excluded.json").read_text(encoding="utf-8"))["files"]}
        split = json.loads((meta / "split_manifest.json").read_text(encoding="utf-8"))["classes"]
        split_of = {f: s for c in split.values() for s in ("reference", "validation", "test") for f in c[s]}
        for item in self.vi + self.en:
            self.assertNotIn(item["image"], research_only)
            self.assertEqual(split_of.get(item["image"]), item["split"], item["id"])

    def test_english_items_are_parallel_to_vietnamese(self):
        by_id = {i["id"]: i for i in self.vi}
        for item in self.en:
            source = by_id[item["parallel_id"]]
            self.assertEqual((source["image"], source["type"], source["qa_id"]),
                             (item["image"], item["type"], item["qa_id"]))
            self.assertLessEqual(self.image_qa.digits(source["answer"]), self.image_qa.digits(item["answer"]))
        self.assertTrue(900 <= len(self.vi) <= 1100 and 500 <= len(self.en) <= 650)


if __name__ == "__main__":
    unittest.main()


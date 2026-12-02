import json
import re
import unittest

from hcm_tourvqa import english_qa as EN
from hcm_tourvqa.project_data import META_ROOT, QA_DATA


def load(name):
    return json.loads((META_ROOT / name).read_text(encoding="utf-8"))


def digits(text):
    months = ("january february march april may june july august september october november december").split()
    low = (text or "").lower()
    return set(re.findall(r"\d+", low)) | {str(i) for i, m in enumerate(months, 1) if re.search(rf"\b{m}\b", low)}


class EnglishDetectionTests(unittest.TestCase):
    def test_no_vietnamese_question_is_taken_as_english(self):
        questions = [q["question"] for q in QA_DATA]
        for name, key in (("qa_dev_v521.json", "items"), ("qa_eval_heldout_v516.json", "items"),
                          ("qa_eval_paraphrase.json", "items"), ("qa_calib_out_of_kb_v516.json", "questions"),
                          ("qa_eval_out_of_kb.json", "questions"), ("vqa_image_qa_vi.json", "items")):
            questions += [x["question"] for x in load(name)[key]]
        questions += [q for v in load("qa_alt_questions.json")["items"].values() for q in v]
        questions += ["day la dau", "dinh doc lap xay nam nao", "do ai xay", "can ho o dau", "the nao"]
        wrong = [q for q in questions if EN.is_english_question(q)]
        self.assertEqual(wrong, [])

    def test_english_questions_are_detected(self):
        questions = [r["question"] for r in EN.english_rows()]
        questions += [a for r in EN.english_rows() for a in r["keys"][1:]]
        questions += [x["question"] for x in load("qa_dev_en.json")["items"] + load("qa_eval_heldout_en.json")["items"]]
        ookb = load("qa_out_of_kb_en.json")
        questions += [x["question"] for x in ookb["calib"] + ookb["eval"]]
        missed = [q for q in questions if not EN.is_english_question(q)]
        self.assertEqual(missed, [])


class EnglishDataTests(unittest.TestCase):
    def test_translations_cover_the_whole_kb_with_numbers(self):
        tr = {k: v for k, v in load("qa_translations_en.json").items() if k != "meta"}
        self.assertEqual(set(tr), {q["id"] for q in QA_DATA})
        for q in QA_DATA:
            self.assertLessEqual(digits(q["answer"]), digits(tr[q["id"]]["answer"]), q["id"])

    def test_alternate_questions_are_parallel(self):
        tr = load("qa_translations_en.json")
        for qa_id, alts in load("qa_alt_questions.json")["items"].items():
            self.assertEqual(len(tr[qa_id].get("alt_questions", [])), len(alts), qa_id)

    def test_eval_sets_keep_the_vietnamese_ids_and_gold(self):
        for en_name, vi_name in (("qa_dev_en.json", "qa_dev_v521.json"),
                                 ("qa_eval_heldout_en.json", "qa_eval_heldout_v516.json")):
            en = {x["id"]: x for x in load(en_name)["items"]}
            vi = {x["id"]: x for x in load(vi_name)["items"]}
            self.assertEqual(set(en), set(vi))
            for k, x in vi.items():
                self.assertEqual((en[k]["gold_qa_id"], en[k]["question_vi"]), (x["gold_qa_id"], x["question"]))


class EnglishRoutingTests(unittest.TestCase):
    def test_routes(self):
        cases = {
            "What is this place?": "identity", "Which pagoda is this?": "identity",
            "What is the name of this church?": "identity", "What is this lake called?": "identity",
            "What are the opening hours?": "hours_tickets", "How much is a ticket?": "hours_tickets",
            "Is there parking?": "practical", "Where are the toilets?": "practical",
            "How many people are in the photo?": "visual", "When was it built?": "knowledge",
            "Who designed the post office?": "knowledge", "Which park is this?": "identity",
            "How large is the park?": "knowledge", "When did the museum open?": "knowledge",
        }
        for q, route in cases.items():
            self.assertEqual(EN.route_english(q), route, q)

    def test_gates(self):
        good = {"score": 1.2, "support": 0.8, "unsupported": 0, "margin": 0.4, "key_support": 0.9}
        self.assertTrue(EN.passes_gates(good))
        self.assertFalse(EN.passes_gates({**good, "score": 0.5}))
        self.assertFalse(EN.passes_gates({**good, "support": 0.1, "unsupported": 3}))
        self.assertFalse(EN.passes_gates({**good, "margin": 0.05, "key_support": 0.3}))
        self.assertTrue(EN.passes_gates({**good, "margin": 0.05, "key_support": 0.8}))

    def test_calibrated_defaults_are_in_the_code(self):
        cal = json.loads((META_ROOT.parents[2] / "artifacts" / "english_qa_calibration.json").read_text(encoding="utf-8"))
        g = cal["selected"]
        self.assertEqual((EN.EN_SCORE_MIN, EN.EN_SUPPORT_MIN, EN.EN_UNSUPPORTED_MIN, EN.EN_MARGIN_MIN, EN.EN_KEY_SUPPORT_MIN),
                         (g["score"], g["support"], g["unsupported"], g["margin"], g["key"]))


if __name__ == "__main__":
    unittest.main()

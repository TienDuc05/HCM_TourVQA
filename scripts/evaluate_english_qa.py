import json
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "scripts", ROOT / "baseline_blip" / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from calibrate_english_qa import equivalent
from eval_common import build_pairs, unknown_test_images
from evaluate_end_to_end import load_features
from hcm_tourvqa import ai_engine as E
from hcm_tourvqa import english_qa as EN
from hcm_tourvqa.local_qa import require_semantic_rag
from hcm_tourvqa.project_data import LANDMARK_BY_ID, LANDMARKS, META_ROOT

OUT = ROOT / "artifacts" / "benchmark_qa_english.json"
ANSWERED = {"english_semantic_qa", "english_identity"}
UNKNOWN_QUESTIONS_EN = ["Which landmark is this?", "What year was this building built?",
                        "What is notable about this place?"]


def grade(ans, gold_ids, answer_of):
    if ans["answer_source"] not in ANSWERED:
        return "abstain"
    if ans.get("qa_id") in gold_ids or any(equivalent(answer_of[g], ans["answer"]) for g in gold_ids if g in answer_of):
        return "right"
    return "wrong"


def summary(outcomes):
    n = max(1, len(outcomes))
    c = Counter(outcomes)
    return {"n": len(outcomes), "right": round(c["right"] / n, 4), "wrong": round(c["wrong"] / n, 4),
            "abstain": round(c["abstain"] / n, 4)}


def main():
    started = time.time()
    require_semantic_rag()
    EN.prepare()
    rows = EN.english_rows()
    answer_of = {r["id"]: r["answer"] for r in rows}
    heldout_path = META_ROOT / "qa_eval_heldout_en.json"
    heldout = json.loads(heldout_path.read_text(encoding="utf-8"))["items"]
    ookb = json.loads((META_ROOT / "qa_out_of_kb_en.json").read_text(encoding="utf-8"))["eval"]
    image_qa = [x for x in json.loads((META_ROOT / "vqa_image_qa_en.json").read_text(encoding="utf-8"))["items"]
                if x.get("type") == "knowledge"]
    result: dict[str, Any] = {"version": "V5.47", "measured_at": datetime.now().isoformat(timespec="seconds"),
                              "note": "bộ tiếng Anh do AI dịch, chưa có người soát; đo một lần sau khi chốt ngưỡng"}

    h_rows = []
    for it in heldout:
        gold = set(it.get("accept_qa_ids") or [it["gold_qa_id"]])
        ans = EN.answer_english(LANDMARK_BY_ID[it["landmark_id"]], it["question"])
        h_rows.append({"id": it["id"], "question": it["question"], "outcome": grade(ans, gold, answer_of),
                       "source": ans["answer_source"], "qa_id": ans.get("qa_id"), "gold": sorted(gold)})
    result["heldout_gold_landmark"] = {**summary([r["outcome"] for r in h_rows]),
                                       "by_source": dict(Counter(r["source"] for r in h_rows))}

    o_out = []
    for it in ookb:
        for place in LANDMARKS:
            ans = EN.answer_english(place, it["question"])
            o_out.append(ans["answer_source"] in ANSWERED)
    result["out_of_kb_eval"] = {"n": len(o_out), "answered_from_kb": round(sum(o_out) / len(o_out), 4)}

    v_out = [grade(EN.answer_english(LANDMARK_BY_ID[r["landmark_id"]], r["question"]), {r["id"]}, answer_of)
             for r in rows]
    result["kb_verbatim"] = summary(v_out)
    i_out = []
    for x in image_qa:
        place = LANDMARK_BY_ID[x["landmark_id"]]
        i_out.append(grade(EN.answer_english(place, x["question"]), {x["qa_id"]}, answer_of))
    result["image_qa_en_knowledge_verbatim"] = summary(i_out)

    feats = load_features()
    e_rows = []
    for p in build_pairs("test", heldout_path):
        rec = E.apply_question_mention(E.recognize_from_features(feats[p["image"]]), p["question"])
        pred = rec["topk"][0]["id"] if rec.get("known") and rec.get("topk") else None
        if pred is None:
            e_rows.append({"outcome": "abstain", "status": "rejected", "recognized_correct": False})
            continue
        ans = EN.answer_english(LANDMARK_BY_ID[pred], p["question"])
        e_rows.append({"outcome": grade(ans, set(p["gold_qa_ids"]), answer_of), "status": ans["answer_source"],
                       "recognized_correct": pred == p["landmark_id"]})
    result["end_to_end_test_images"] = {
        **summary([r["outcome"] for r in e_rows]),
        "recognized_correct_landmark": round(sum(r["recognized_correct"] for r in e_rows) / max(1, len(e_rows)), 4),
        "status": dict(Counter(r["status"] for r in e_rows).most_common()),
    }
    u_rows = []
    for img in unknown_test_images():
        for q in UNKNOWN_QUESTIONS_EN:
            rec = E.apply_question_mention(E.recognize_from_features(feats[img]), q)
            if not rec.get("known"):
                u_rows.append(False)
                continue
            ans = EN.answer_english(LANDMARK_BY_ID[rec["topk"][0]["id"]], q)
            u_rows.append(ans["answer_source"] in ANSWERED)
    result["end_to_end_unknown_images"] = {"n": len(u_rows), "answered": round(sum(u_rows) / max(1, len(u_rows)), 4)}
    result["seconds"] = round(time.time() - started, 1)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    (ROOT / "artifacts" / "predictions_english_heldout.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in h_rows) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k not in ("note",)}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

"""
evaluate_end_to_end.py — đo hệ thống chính (giai đoạn 2) ĐẦU-CUỐI: ảnh + câu hỏi -> câu
trả lời, trên CÙNG các cặp (ảnh, câu hỏi) và bằng CÙNG hàm chấm với baseline BLIP
(vqa_model/scripts/eval_common.py). Nếu đã có dự đoán của BLIP
(vqa_model/scripts/evaluate.py) thì in bảng so sánh hai giai đoạn.

Các số nhận diện (evaluate_landmark_50.py) và hỏi đáp (evaluate_qa_retrieval.py, cấu hình D
— địa danh cho trước) đo RIÊNG từng tầng; script này đo cả chuỗi như người dùng gặp.

Luồng đo = luồng web ai_engine.analyze(), dừng trước các bước cần mạng hoặc VLM:
  nhận diện tập mở (đặc trưng đã lưu, ngưỡng đã hiệu chỉnh) -> tên địa danh trong câu hỏi
  (apply_question_mention) -> answer_known_local (tầng nhanh + RAG ngữ nghĩa).
  - ảnh bị từ chối: "không trả lời" (web hiện 3 gợi ý + mô tả VLM, không trả lời câu hỏi);
  - câu có practical_info.json đã xác minh được tách riêng; câu cần Wikipedia hoặc cần
    nhìn ảnh: "không trả lời", nên con số ở đây hơi thấp hơn web thật (web còn tra thêm).

    python scripts/evaluate_end_to_end.py       (Python hệ thống, torch CPU — giống web)

Kết quả: artifacts/benchmark_end_to_end.json, dự đoán từng cặp
artifacts/predictions_stage2_{test,unknown,out_of_kb}.jsonl.
"""

import json
import math
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "scripts", ROOT / "vqa_model" / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import recog_common as rc  # noqa: E402

rc.ensure_utf8()

import ai_engine as E  # noqa: E402
import evaluate_qa_retrieval as EQ  # noqa: E402
from eval_common import (ARTIFACTS, TEST_QUESTIONS, UNKNOWN_QUESTIONS, Grader, build_out_of_kb_pairs,  # noqa: E402
                         build_pairs, build_unknown_pairs, load_kb, read_jsonl, summarize, write_jsonl)
from fast_qa_engine import route_question  # noqa: E402
from recognition_core import unknown_files  # noqa: E402

REFUSAL_SOURCES = {"out_of_domain", "realtime_unavailable"}


def load_features():
    """Đặc trưng ảnh Test (đã biết + ảnh lạ) — dùng lại cache của evaluate_landmark_50.py
    (tự tính lại nếu index/ảnh đã đổi)."""
    fk = rc.extract_features(rc.split_rows("test", E.LANDMARKS), "test_known", label="đã biết")
    fu = rc.extract_features([(-1, p) for p in unknown_files(rc.UNKNOWN_TEST)], "test_unknown", label="ảnh lạ")
    feats = {}
    for f in (fk, fu):
        for i, name in enumerate(f["files"]):
            feats[name] = {"z": f["Z"][i], "sims": None if f["SIMS"] is None else f["SIMS"][i]}
    return feats


def stage2_answer(feat, question):
    rec = E.apply_question_mention(E.recognize_from_features(feat), question)
    out = {"recognized": bool(rec["known"]), "recognition_method": rec.get("method"),
           "pred_landmark": rec["topk"][0]["id"] if rec.get("topk") else None}
    if not rec["known"]:
        return {**out, "status": "rejected", "answer": ""}, None
    place = E.LANDMARK_BY_ID[out["pred_landmark"]]
    route = route_question(question)
    if route.get("route") == "visual":
        return {**out, "status": "visual_route", "answer": ""}, None
    ans, external_intent = E.answer_known_local(place, question, route_info=route)
    if external_intent is not None:
        return {**out, "status": "needs_external", "external_intent": external_intent, "answer": ""}, None
    if ans.get("answer_source") in REFUSAL_SOURCES:
        return {**out, "status": "refused", "answer_source": ans["answer_source"], "answer": ans.get("answer", "")}, ans
    if ans.get("answer_source") == "verified_practical_kb":
        return {**out, "status": "verified_practical", "answer_source": ans["answer_source"],
                "answer": ans.get("answer", "")}, ans
    return {**out, "status": "answered", "answer_source": ans.get("answer_source"),
            "matched_question": ans.get("matched_question"), "answer": ans.get("answer", "")}, ans


def mcnemar_exact(a_ok, b_ok):
    """McNemar chính xác (nhị thức hai phía) trên các cặp chỉ một bên đúng."""
    b = sum(1 for x, y in zip(a_ok, b_ok) if x and not y)
    c = sum(1 for x, y in zip(a_ok, b_ok) if y and not x)
    n = b + c
    if n == 0:
        return {"only_a": b, "only_b": c, "p_value": 1.0}
    k = min(b, c)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
    return {"only_a": b, "only_b": c, "p_value": round(p, 6)}


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="", help="ghi ra file *_<tag> và KHÔNG so với BLIP (bảng so sánh giữ ở V5.17)")
    args = ap.parse_args()
    sfx = f"_{args.tag}" if args.tag else ""
    kb = load_kb()
    grader = Grader(kb)
    feats = load_features()
    test_pairs = build_pairs("test", TEST_QUESTIONS)
    missing = sorted({p["image"] for p in test_pairs} - set(feats))
    if missing:
        raise SystemExit(f"Thiếu đặc trưng cho {len(missing)} ảnh Test (vd {missing[0]}) — chạy lại "
                         "scripts/evaluate_landmark_50.py")

    print(f"[1] Ảnh Test đã biết × câu hỏi giữ riêng: {len(test_pairs)} cặp")
    rows = []
    for p in test_pairs:
        r, ans = stage2_answer(feats[p["image"]], p["question"])
        answered = r["status"] == "answered"
        g = grader.grade(r["answer"], p["gold_qa_ids"], abstained=not answered)
        gold_rows = [kb[q] for q in p["gold_qa_ids"] if q in kb]
        # tiêu chí cấu hình D (câu Q&A được chọn là gold) + phải đúng địa danh: nhiều địa danh
        # có câu hỏi trùng chữ ("Công trình trong ảnh tên là gì?") nhưng đáp án khác nhau
        prov = answered and r["pred_landmark"] == p["landmark_id"] and EQ.deployed_is_correct(ans, gold_rows)
        rows.append({**p, **r, **g, "provenance_correct": bool(prov)})
    write_jsonl(ARTIFACTS / f"predictions_stage2_test{sfx}.jsonl", rows)
    s = summarize(rows)
    n = len(rows)
    s["provenance_correct"] = round(sum(r["provenance_correct"] for r in rows) / n, 4)
    s["status"] = dict(Counter(r["status"] for r in rows).most_common())
    s["answered"] = round(sum(r["status"] == "answered" for r in rows) / n, 4)
    s["answered_wrong"] = round(sum(r["status"] == "answered" and not r["contains_gold"] for r in rows) / n, 4)
    s["recognized_correct_landmark"] = round(sum(r["recognized"] and r["pred_landmark"] == r["landmark_id"]
                                                 for r in rows) / n, 4)
    result = {"test_questions": str(TEST_QUESTIONS.relative_to(ROOT)), "known": s}

    print("[2] Ảnh lạ × câu hỏi chung")
    urows = []
    for p in build_unknown_pairs():
        r, _ = stage2_answer(feats[p["image"]], p["question"])
        urows.append({**p, **r})
    write_jsonl(ARTIFACTS / f"predictions_stage2_unknown{sfx}.jsonl", urows)
    ident = [r for r in urows if r["question"] == UNKNOWN_QUESTIONS[0]]
    result["unknown"] = {
        "n": len(urows),
        "answered": round(sum(r["status"] == "answered" for r in urows) / len(urows), 4),
        "identity_question_names_a_landmark": round(sum(r["recognized"] for r in ident) / max(1, len(ident)), 4),
        "status": dict(Counter(r["status"] for r in urows).most_common()),
    }

    print("[3] Câu hỏi thực tế ngoài kho")
    orows = []
    for p in build_out_of_kb_pairs():
        r, _ = stage2_answer(feats[p["image"]], p["question"])
        orows.append({**p, **r})
    write_jsonl(ARTIFACTS / f"predictions_stage2_out_of_kb{sfx}.jsonl", orows)
    result["out_of_kb"] = {
        "n": len(orows),
        # Chỉ `answered` là kho Q&A tự trả lời. practical_info đã xác minh là fallback đúng.
        "answered_from_kb": round(sum(r["status"] == "answered" for r in orows) / len(orows), 4),
        "status": dict(Counter(r["status"] for r in orows).most_common()),
    }

    blip_path = ARTIFACTS / "predictions_blip_test.jsonl"
    if blip_path.exists() and not args.tag:
        blip = {r["pair_id"]: r for r in read_jsonl(blip_path)}
        common = [r for r in rows if r["pair_id"] in blip]
        if len(common) == len(rows):
            b_rows = [blip[r["pair_id"]] for r in rows]
            b_sum = summarize(b_rows)
            b_sum["answered_wrong"] = round(sum(not r["contains_gold"] for r in b_rows) / len(b_rows), 4)
            result["comparison"] = {
                "pairs": len(rows),
                "blip": b_sum,
                "stage2": s,
                # cùng tiêu chí chặt cho cả hai
                "mcnemar_contains_gold": mcnemar_exact([r["contains_gold"] for r in rows],
                                                       [r["contains_gold"] for r in b_rows]),
                # bảo thủ: hệ thống chính chấm chặt, BLIP chấm dễ dãi
                "mcnemar_stage2_strict_vs_blip_lenient": mcnemar_exact(
                    [r["contains_gold"] for r in rows], [r["nearest_correct"] for r in b_rows]),
            }
            bu = ARTIFACTS / "benchmark_blip_baseline.json"
            if bu.exists():
                bb = json.loads(bu.read_text(encoding="utf-8"))
                result["comparison"]["blip_unknown"] = bb.get("unknown")
                result["comparison"]["blip_out_of_kb"] = bb.get("out_of_kb")
        else:
            print(f"(Dự đoán BLIP chỉ có {len(common)}/{len(rows)} cặp — bỏ qua so sánh; chạy lại evaluate.py)")

    out = ARTIFACTS / f"benchmark_end_to_end{sfx}.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")

    k = result["known"]
    print(f"\n===== Hệ thống chính — đầu-cuối trên Test ({k['n']} cặp) =====")
    print(f"Đúng: chứa nguyên văn đáp án {k['contains_gold']:.4f} · theo câu Q&A được chọn (+ đúng địa danh) "
          f"{k['provenance_correct']:.4f} · token-F1 {k['token_f1']:.4f}")
    print(f"  theo nhóm: {k['by_category_contains_gold']}")
    print(f"Trả lời {k['answered']:.4f} (sai {k['answered_wrong']:.4f}) · trạng thái {k['status']}")
    print(f"Ảnh lạ: trả lời {result['unknown']['answered']:.4f} · nhận là địa danh đã biết (câu 'Đây là địa danh nào?') "
          f"{result['unknown']['identity_question_names_a_landmark']:.4f}")
    print(f"Câu hỏi ngoài kho: trả lời bằng kho Q&A {result['out_of_kb']['answered_from_kb']:.4f} · {result['out_of_kb']['status']}")
    if "comparison" in result:
        c = result["comparison"]
        b, t = c["blip"], c["stage2"]
        print(f"\n===== So sánh trên CÙNG {c['pairs']} cặp =====")
        print(f"{'Chỉ số':40} {'BLIP fine-tune':>15} {'Hệ thống chính':>15}")
        for key, label in [("contains_gold", "Đúng — chứa nguyên văn đáp án"), ("answered_wrong", "Trả lời SAI"),
                           ("abstained", "Không trả lời"), ("token_f1", "Token-F1"), ("rouge_l", "ROUGE-L")]:
            print(f"{label:40} {b[key]:>15.4f} {t[key]:>15.4f}")
        print(f"{'Đúng — đáp án gần nhất (dễ dãi, chỉ BLIP)':40} {b['nearest_correct']:>15.4f} {'–':>15}")
        for name, label in [("mcnemar_contains_gold", "cùng tiêu chí chặt"),
                            ("mcnemar_stage2_strict_vs_blip_lenient", "hệ thống chính chặt / BLIP dễ dãi")]:
            m = c[name]
            print(f"McNemar ({label}): chỉ hệ thống chính đúng {m['only_a']}, chỉ BLIP đúng {m['only_b']}, "
                  f"p = {m['p_value']}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()

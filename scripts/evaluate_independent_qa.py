"""
evaluate_independent_qa.py — Chấm tập QA ĐỘC LẬP (metadata/qa_test_independent.json).

Khác qa_eval_paraphrase.json (chấm theo gold_qa_id — người viết phải biết kho Q&A),
tập này chấm theo ĐÁP ÁN nên người viết không cần (và không được) xem kho:
  - answerable: đúng nếu mỗi nhóm keywords có ít nhất một biến thể trong câu trả lời;
  - abstain:    đúng nếu hệ thống nói chưa có thông tin (answer_source thuộc ABSTAIN).
Địa danh được cho sẵn (landmark_id) -> đo riêng tầng hỏi đáp; nhận diện ảnh đã đo ở
evaluate_open_set. Đi đúng đường của ai_engine.analyze() cho địa danh đã biết, trừ nhánh
câu hỏi thị giác (cần ảnh) và VLM (chế độ CPU không dùng VLM cho câu hỏi kiến thức).

    python scripts/evaluate_independent_qa.py            # chạy, ghi CSV để chấm tay
    python scripts/evaluate_independent_qa.py --summary  # tính lại từ CSV (cột manual_grade)
manual_grade: correct / wrong / abstained — để trống thì dùng auto_grade.
"""

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

TEST = ROOT / "vqa_dataset" / "data" / "metadata" / "qa_test_independent.json"
CSV_OUT = ROOT / "artifacts" / "independent_qa_results.csv"
JSON_OUT = ROOT / "artifacts" / "independent_qa_eval.json"  # V5.37: tóm tắt kèm phiên bản
ABSTAIN = {"practical_info_unavailable", "general_question_unresolved", "visual_qa_required",
           "realtime_unavailable"}
FIELDS = ["id", "landmark_id", "category", "type", "question", "expected", "system_answer",
          "answer_source", "auto_grade", "manual_grade"]


def answer(E, place, question):
    route = E.route_question(question)
    if route.get("route") == "visual":
        return "(câu hỏi thị giác — cần ảnh, không chấm ở đây)", "visual_qa_required"
    ans, ext = E.answer_known_local(place, question, route_info=route)
    if ext is None:
        return ans["answer"], ans["answer_source"]
    r = E.answer_external_landmark(place, question, intent=ext)
    if r:
        return r["answer"], r["answer_source"]
    if ext in E.TIME_SENSITIVE_INTENTS:
        return "chưa có nguồn đáng tin về giá vé / giờ mở cửa", "practical_info_unavailable"
    return "chưa có thông tin đủ chắc", "general_question_unresolved"


def auto_grade(item, text, source, norm):
    if source in ABSTAIN:
        return "abstained"
    if item["type"] == "abstain":
        return "wrong"
    t = norm(text)
    ok = all(any(norm(k) in t for k in group) for group in item.get("keywords", []))
    return "correct" if ok and item.get("keywords") else "wrong"


def summarize(rows):
    by_type = defaultdict(Counter)
    by_cat = defaultdict(Counter)
    for r in rows:
        g = r["manual_grade"].strip() or r["auto_grade"]
        by_type[r["type"]][g] += 1
        by_cat[r["category"]][g] += 1
    a, b = by_type["answerable"], by_type["abstain"]
    na, nb = sum(a.values()), sum(b.values())
    print(f"\nanswerable: {na} câu | đúng {a['correct']/max(na,1):.3f} | từ chối {a['abstained']/max(na,1):.3f}"
          f" | SAI {a['wrong']/max(na,1):.3f}")
    print(f"abstain:    {nb} câu | từ chối đúng {b['abstained']/max(nb,1):.3f} | bịa ra câu trả lời {b['wrong']/max(nb,1):.3f}")
    wrong = a["wrong"] + b["wrong"]
    print(f"Tỉ lệ trả lời SAI mà vẫn tự tin (cả tập): {wrong/max(na+nb,1):.3f} ({wrong}/{na+nb})")
    print("\nTheo nhóm (đúng/từ chối/sai):")
    for c, cnt in sorted(by_cat.items()):
        print(f"  {c:14s} {cnt['correct']:3d} / {cnt['abstained']:3d} / {cnt['wrong']:3d}")
    meta = ROOT / "vqa_dataset" / "data" / "metadata" / "new_landmarks_v534.json"
    new_ids = {x["id"] for x in json.loads(meta.read_text(encoding="utf-8"))["landmarks"]} if meta.exists() else set()
    by_group = defaultdict(Counter)
    for r in rows:
        if r["type"] == "answerable":
            by_group["new_v534" if r["landmark_id"] in new_ids else "old_50"][r["manual_grade"].strip() or r["auto_grade"]] += 1
    print("Câu trả lời được, theo nhóm địa danh (đúng/từ chối/sai): " + " · ".join(
        f"{g} {c['correct']}/{c['abstained']}/{c['wrong']}" for g, c in sorted(by_group.items())))
    return {"answerable": {"n": na, **{k: round(a[k] / max(na, 1), 4) for k in ("correct", "abstained", "wrong")}},
            "abstain": {"n": nb, **{k: round(b[k] / max(nb, 1), 4) for k in ("abstained", "wrong")}},
            "confident_wrong": {"count": wrong, "n": na + nb, "rate": round(wrong / max(na + nb, 1), 4)},
            "by_category": {c: dict(v) for c, v in sorted(by_cat.items())},
            "answerable_by_group": {g: dict(v) for g, v in sorted(by_group.items())},
            "manual_grades_used": sum(bool(r["manual_grade"].strip()) for r in rows)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", action="store_true", help="chỉ tính lại từ CSV đã chấm tay")
    args = ap.parse_args()
    if args.summary:
        with CSV_OUT.open(encoding="utf-8-sig") as f:
            res = summarize(list(csv.DictReader(f)))
        if JSON_OUT.exists():  # V5.37: giữ số chấm tự động, thêm số sau soát tay
            d = json.loads(JSON_OUT.read_text(encoding="utf-8"))
            d.setdefault("auto_only", {k: d[k] for k in res if k in d})
            d.update(res, grading=f"auto (từ khoá) + soát tay {res['manual_grades_used']} dòng (cột manual_grade)")
            JSON_OUT.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
        return

    data = json.loads(TEST.read_text(encoding="utf-8"))
    items = [x for x in data["items"] if not x.get("example")]
    if not items:
        raise SystemExit(f"{TEST.name} chưa có câu hỏi thật (chỉ có mục example).")
    if not data.get("frozen"):
        print("CẢNH BÁO: tập chưa khoá (frozen=false) — kết quả chỉ để thử, không dùng báo cáo.")
    if CSV_OUT.exists():
        print(f"CẢNH BÁO: đã có kết quả trước ({CSV_OUT.name}) — tập độc lập chỉ nên chạy một lần.")

    import ai_engine as E
    from general_knowledge_engine import norm
    places = {p["id"]: p for p in E.LANDMARKS}
    rows = []
    for it in items:
        text, source = answer(E, places[it["landmark_id"]], it["question"])
        rows.append({"id": it["id"], "landmark_id": it["landmark_id"], "category": it.get("category", ""),
                     "type": it["type"], "question": it["question"], "expected": it.get("expected", ""),
                     "system_answer": text, "answer_source": source,
                     "auto_grade": auto_grade(it, text, source, norm), "manual_grade": ""})
    CSV_OUT.parent.mkdir(exist_ok=True)
    with CSV_OUT.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"{datetime.now():%Y-%m-%d %H:%M} — {len(rows)} câu -> {CSV_OUT}")
    res = summarize(rows)
    vf = ROOT / "VERSION"
    JSON_OUT.write_text(json.dumps({
        "version": vf.read_text(encoding="utf-8").strip() if vf.exists() else "?",
        "run_at": datetime.now().isoformat(timespec="seconds"), "grading": "auto (từ khoá)",
        "set": {k: data.get(k) for k in ("author", "created", "frozen", "frozen_at", "description") if k in data},
        **res}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"-> {JSON_OUT}")
    print("\nChấm tay: mở CSV, điền manual_grade những dòng auto_grade chưa đúng, rồi chạy --summary.")


if __name__ == "__main__":
    main()

import argparse
import json
import re
import sys
import unicodedata
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
META = ROOT / "vqa_dataset/data/metadata"
KB_PATH = META / "vqa_dataset.json"
TRANSLATIONS_PATH = META / "qa_translations_en.json"
VISUAL_PATH = META / "visual_questions.json"
OUT_VI = META / "vqa_image_qa_vi.json"
OUT_EN = META / "vqa_image_qa_en.json"
CATEGORIES = ("nhan_dien", "mo_ta", "kien_thuc_nen")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def fold(text):
    text = unicodedata.normalize("NFD", (text or "").lower().replace("đ", "d"))
    return re.sub(r"\s+", " ", "".join(c for c in text if unicodedata.category(c) != "Mn")).strip()


def names_landmark(question, landmark):
    q = fold(question)
    full = fold(landmark)
    core = re.sub(r"^(nha tho|chua|cho|cau|cong vien|bao tang|ben|toa nha|khach san|ho|duong|pho|hoi quan|den|"
                  r"truong|ga|kenh|tuyen|thao cam vien|dinh|mieu|bung binh)\s+", "", full)
    return full in q or (len(core) >= 6 and core in q)


MONTHS = ("january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
          "november", "december")


def digits(text):
    low = (text or "").lower()
    return set(re.findall(r"\d+", low)) | {str(i) for i, m in enumerate(MONTHS, 1) if re.search(rf"\b{m}\b", low)}


def select_knowledge(kb_rows, landmark, test_imgs, val_imgs, ref_imgs=()):
    pool = {c: [r for r in kb_rows if r["category"] == c] for c in CATEGORIES}
    for c in CATEGORIES:
        pool[c].sort(key=lambda r: names_landmark(r["question"], landmark))
    cursor = {c: 0 for c in CATEGORIES}

    def take(cat):
        options = pool[cat] or [r for c in CATEGORIES for r in pool[c]]
        row = options[cursor[cat] % len(options)]
        cursor[cat] += 1
        return row

    picks = []
    for img, sp in [(f, "test") for f in test_imgs] + [(f, "reference") for f in ref_imgs]:
        for slot, cat in enumerate(CATEGORIES, 1):
            picks.append((img, sp, slot, take(cat)))
    for i, img in enumerate(val_imgs):
        for slot in (1, 2):
            picks.append((img, "validation", slot, take(CATEGORIES[(i + slot - 1) % 3])))
    return picks


def build():
    kb = load(KB_PATH)
    landmarks = load(META / "landmarks.json")
    split = load(META / "split_manifest.json")["classes"]
    research_only = {r.get("local_file") for r in load(META / "research_only_excluded.json").get("files", [])}
    translations = load(TRANSLATIONS_PATH) if TRANSLATIONS_PATH.exists() else {}
    visual = load(VISUAL_PATH)["items"] if VISUAL_PATH.exists() else []
    kb_by_name = {}
    for row in kb:
        kb_by_name.setdefault(row["landmark"], []).append(row)

    vi, en, problems = [], [], []
    split_of = {}
    for lm in landmarks:
        c = split[lm["id"]]
        for s in ("validation", "test"):
            for f in c[s]:
                split_of[f] = s
    first_val_done = set()

    def add(lang_items, prefix, **item):
        item = {"id": f"{prefix}_{len(lang_items) + 1:05d}", **item}
        lang_items.append(item)
        return item

    visual_by_image = {}
    for v in visual:
        visual_by_image.setdefault(v["image"], []).append(v)

    for lm in landmarks:
        lid, name = lm["id"], lm["landmark"]
        c = split[lid]
        test_imgs = sorted(f for f in c["test"] if f not in research_only)
        val_imgs = sorted(f for f in c["validation"] if f not in research_only)
        ref_imgs = [] if test_imgs or val_imgs else sorted(f for f in c["reference"] if f not in research_only)
        for f in ref_imgs:
            split_of[f] = "reference"
        order = {f: j for j, f in enumerate(test_imgs + ref_imgs)}
        for img, sp, slot, row in select_knowledge(kb_by_name[name], name, test_imgs, val_imgs, ref_imgs):
            item = add(vi, "vi", lang="vi", image=img, landmark_id=lid, landmark=name, split=sp, type="knowledge",
                       category=row["category"], question=row["question"], answer=row["answer"], qa_id=row["id"],
                       question_names_landmark=names_landmark(row["question"], name))
            wants_en = (sp in ("test", "reference") and slot - 1 != (order.get(img, 0) + 2) % 3) or (
                sp == "validation" and slot == 1 and lid not in first_val_done)
            if sp == "validation" and slot == 1:
                first_val_done.add(lid)
            if wants_en:
                t = translations.get(row["id"])
                if not t:
                    problems.append(("missing_translation", row["id"]))
                    continue
                if not digits(row["answer"]) <= digits(t["answer"]):
                    problems.append(("number_mismatch", row["id"]))
                add(en, "en", lang="en", image=img, landmark_id=lid, landmark=lm["english_alias"], split=sp,
                    type="knowledge", category=row["category"], question=t["question"], answer=t["answer"],
                    qa_id=row["id"], question_names_landmark=item["question_names_landmark"], parallel_id=item["id"],
                    translation="ai_claude")
        for img in test_imgs + val_imgs + ref_imgs:
            for v in visual_by_image.get(img, []):
                item = add(vi, "vi", lang="vi", image=img, landmark_id=lid, landmark=name, split=split_of[img],
                           type="visual", category=v["kind"], question=v["question_vi"], answer=v["answer_vi"],
                           qa_id=None, question_names_landmark=False)
                add(en, "en", lang="en", image=img, landmark_id=lid, landmark=lm["english_alias"], split=split_of[img],
                    type="visual", category=v["kind"], question=v["question_en"], answer=v["answer_en"], qa_id=None,
                    question_names_landmark=False, parallel_id=item["id"], translation="ai_claude")

    known_images = set(split_of)
    for v in visual:
        if v["image"] not in known_images or v["image"] in research_only:
            problems.append(("visual_image_not_eligible", v["image"]))
    for item in vi:
        if not (ROOT / item["image"]).exists():
            problems.append(("image_missing", item["image"]))
    return vi, en, problems


def summary(items):
    out: dict[str, object] = {"items": len(items), "images": len({i["image"] for i in items}),
                              "landmarks": len({i["landmark_id"] for i in items})}
    for key in ("split", "type", "category"):
        counts: dict[str, int] = {}
        for i in items:
            counts[i[key]] = counts.get(i[key], 0) + 1
        out[f"by_{key}"] = counts
    return out


def main():
    ap = argparse.ArgumentParser(description="Dựng bộ (ảnh, câu hỏi, đáp án) tiếng Việt và tiếng Anh từ ảnh Validation/Test.")
    ap.add_argument("--list-untranslated", action="store_true", help="in mã các cặp hỏi–đáp còn thiếu bản dịch")
    ap.add_argument("--check", action="store_true", help="chỉ kiểm tra, không ghi tệp")
    args = ap.parse_args()
    vi, en, problems = build()
    if args.list_untranslated:
        ids = sorted({p[1] for p in problems if p[0] == "missing_translation"})
        print(json.dumps(ids, ensure_ascii=False))
        return 0
    for p in problems:
        print("[LỖI]", *p)
    print(f"Tiếng Việt: {json.dumps(summary(vi), ensure_ascii=False)}")
    print(f"Tiếng Anh: {json.dumps(summary(en), ensure_ascii=False)}")
    if problems:
        return 1
    if args.check:
        return 0
    common = {
        "created": date.today().isoformat(),
        "images": "ảnh Validation và Test theo split_manifest.json (địa danh không có ảnh Validation/Test hợp lệ thì "
                  "dùng ảnh Reference); không có ảnh research-only",
        "knowledge_source": "câu hỏi và đáp án lấy nguyên văn từ vqa_dataset.json (qa_id)",
        "visual_source": "câu hỏi về nội dung nhìn thấy, do Claude soạn khi xem từng ảnh (visual_questions.json)",
        "note": "câu hỏi tri thức có trong kho của hệ thống chính, nên đây là bộ dữ liệu, không phải tập đánh giá độc lập",
    }
    OUT_VI.write_text(json.dumps({"meta": {**common, "lang": "vi", "summary": summary(vi)}, "items": vi},
                                 ensure_ascii=False, indent=1), encoding="utf-8")
    OUT_EN.write_text(json.dumps({"meta": {**common, "lang": "en", "summary": summary(en),
                                           "translation": "dịch bởi AI (Claude) từ bản tiếng Việt, mỗi mục trỏ về "
                                                          "mục tiếng Việt qua parallel_id; số liệu được kiểm tự động"},
                                  "items": en}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Đã ghi {OUT_VI.relative_to(ROOT)} và {OUT_EN.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

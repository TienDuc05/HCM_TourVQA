"""
add_landmarks_v534.py — Thêm 12 địa danh mới (V5.34, 8/10/2026): 50 -> 62 lớp.

Nguồn: vqa_dataset/data/metadata/new_landmarks_v534.json (soạn tay) + bài vi.wikipedia đã
lưu ở metadata/wiki_sources_v534/<id>.json (có revid). Trước khi ghi, script KIỂM TRA:
  - mỗi câu trích 'evidence' có NGUYÊN VĂN trong bài (chỉ chuẩn hoá khoảng trắng)
  - mọi con số trong câu trả lời đều có trong trích dẫn của nó; con số trong mô tả có trong bài
  - id / tên / danh mục Commons không trùng 50 địa danh cũ và không trùng tập ảnh lạ
    (unknown_validation/ + unknown_test/ — trùng sẽ làm rò rỉ đánh giá từ chối ảnh lạ)

    python scripts/add_landmarks_v534.py check      (chỉ kiểm tra)
    python scripts/add_landmarks_v534.py apply      (sao lưu artifacts/archive/before_v534/, rồi ghi)
    python scripts/add_landmarks_v534.py check --version v535   (V5.35: new_landmarks_v535.json,
                                                                 wiki_sources_v535/, before_v535/)

apply ghi thêm (không sửa mục cũ, chạy lại không nhân đôi): landmarks.json,
landmark_aliases.json, vqa_dataset.json, commons_categories.json; và đưa ảnh lớp nền ĐÃ DUYỆT
của các nơi được nâng thành địa danh (background_place_ids) vào _staging/ như ảnh chờ xem —
chúng đi cùng đường với ảnh Commons mới: sheets -> review -> promote.
V5.35: spec có thêm "extra_qa" = [{"id": <địa danh ĐÃ CÓ>, "qa": [...]}] — hỏi–đáp bổ sung, kiểm tra
trích dẫn y hệt (bài nguồn ở cùng thư mục wiki_sources), không trùng câu hỏi đã có của địa danh đó.
"""

import argparse
import json
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from collect_commons_category import (  # noqa: E402
    ROOT, META, STAGING, MANIFEST as STAGING_MANIFEST, SOURCE_LOG, load_jsonl, load_json,
)
import collect_background as BG  # noqa: E402
from collect_unknown_test import UNKNOWN_LANDMARKS, UNKNOWN_VALIDATION_ONLY  # noqa: E402

SPEC_PATH = META / "new_landmarks_v534.json"
WIKI_DIR = META / "wiki_sources_v534"
BACKUP = ROOT / "artifacts" / "archive" / "before_v534"
CATEGORIES = {"nhan_dien", "mo_ta", "kien_thuc_nen"}
NUM = re.compile(r"\d+(?:[.,]\d+)*")


def norm_ws(s):
    return re.sub(r"\s+", " ", s or "").strip()


def numbers(s):
    return set(NUM.findall(s or ""))


def load_spec():
    d = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
    return d["landmarks"], d.get("extra_qa", [])


def check_qa(lid, qas, text, errors, existing=()):
    seen_q = set(existing)
    for i, qa in enumerate(qas, 1):
        tag = f"{lid} câu {i}"
        if qa["category"] not in CATEGORIES:
            errors.append(f"{tag}: nhãn lạ {qa['category']}")
        if qa["question"] in seen_q:
            errors.append(f"{tag}: câu hỏi lặp")
        seen_q.add(qa["question"])
        ev = qa["evidence"] if isinstance(qa["evidence"], list) else [qa["evidence"]]
        for quote in ev:
            if norm_ws(quote) not in text:
                errors.append(f"{tag}: trích dẫn không có trong bài: {quote[:70]}")
        missing = numbers(qa["answer"]) - numbers(" ".join(ev))
        if missing:
            errors.append(f"{tag}: số trong câu trả lời không có trong trích dẫn: {sorted(missing)}")


def check_extra(extra, spec, errors):
    """V5.35: hỏi–đáp bổ sung cho địa danh đã có."""
    lms = {x["id"]: x for x in json.loads((META / "landmarks.json").read_text(encoding="utf-8"))}
    lms.update({x["id"]: x for x in spec})
    kb = json.loads((META / "vqa_dataset.json").read_text(encoding="utf-8"))
    pending = {(x["id"], q["question"]) for x in extra for q in x["qa"]}  # chạy lại sau apply
    for item in extra:
        lid = item["id"]
        if lid not in lms:
            errors.append(f"{lid}: không phải địa danh đã có")
            continue
        src = WIKI_DIR / f"{lid}.json"
        if not src.exists():
            errors.append(f"{lid}: thiếu bài nguồn {src.name}")
            continue
        existing = {r["question"] for r in kb if r["landmark"] == lms[lid]["landmark"]
                    and (lid, r["question"]) not in pending}
        text = norm_ws(json.loads(src.read_text(encoding="utf-8"))["text"])
        check_qa(lid, item["qa"], text, errors, existing)


def check(spec):
    """Trả về danh sách lỗi (rỗng = đạt)."""
    errors = []
    old = json.loads((META / "landmarks.json").read_text(encoding="utf-8"))
    new_ids = {x["id"] for x in spec}
    old = [x for x in old if x["id"] not in new_ids]  # chạy lại sau apply
    old_ids, old_names = {x["id"] for x in old}, {x["landmark"] for x in old}
    unknown_ids = {uid for uid, _ in UNKNOWN_LANDMARKS + UNKNOWN_VALIDATION_ONLY}
    unknown_cats = BG.unknown_categories()
    old_cats = {r["commons_category"] for r in json.loads(
        (META / "commons_categories.json").read_text(encoding="utf-8"))["landmarks"] if r["id"] not in new_ids}
    bg_pids = {pid for pid, _, _ in BG.PLACES} | {pid for pid, _ in BG.EXTRA_CATEGORIES}
    if len(new_ids) != len(spec):
        errors.append("trùng id trong new_landmarks_v534.json")
    for lm in spec:
        lid = lm["id"]
        if lid in old_ids or lm["landmark"] in old_names:
            errors.append(f"{lid}: trùng địa danh cũ")
        if lid in unknown_ids or lm["commons_category"] in unknown_cats:
            errors.append(f"{lid}: trùng tập ảnh lạ")
        if lm["commons_category"] in old_cats:
            errors.append(f"{lid}: danh mục Commons trùng địa danh cũ")
        for pid in lm["background_place_ids"]:
            if pid not in bg_pids:
                errors.append(f"{lid}: không có nơi lớp nền {pid}")
        src = WIKI_DIR / f"{lid}.json"
        if not src.exists():
            errors.append(f"{lid}: thiếu bài nguồn {src.name}")
            continue
        text = norm_ws(json.loads(src.read_text(encoding="utf-8"))["text"])
        missing = numbers(lm["description"]) - numbers(text)
        if missing:
            errors.append(f"{lid}: số trong mô tả không có trong bài: {sorted(missing)}")
        check_qa(lid, lm["qa"], text, errors)
    return errors


def background_rows(pids):
    """Ảnh lớp nền đã xem và không bị loại của các nơi pids (trước khi bị loại khỏi lớp nền)."""
    review = load_json(BG.REVIEW_PATH)
    ok = set(review.get("reviewed", [])) - set(review.get("rejected", []))
    return [r for r in load_jsonl(BG.MANIFEST)
            if r["place_id"] in pids and r["code"] in ok and (ROOT / r["file"]).exists()]


def apply(spec, extra=()):
    targets = ["landmarks.json", "landmark_aliases.json", "vqa_dataset.json", "commons_categories.json",
               "split_manifest.json"]
    BACKUP.mkdir(parents=True, exist_ok=True)
    for name in targets:
        if not (BACKUP / name).exists():  # giữ bản trước lần apply đầu tiên
            shutil.copy2(META / name, BACKUP / name)
    if STAGING_MANIFEST.exists() and not (BACKUP / "staging_manifest.jsonl").exists():
        shutil.copy2(STAGING_MANIFEST, BACKUP / "staging_manifest.jsonl")

    lms = json.loads((META / "landmarks.json").read_text(encoding="utf-8"))
    have = {x["id"] for x in lms}
    aliases = json.loads((META / "landmark_aliases.json").read_text(encoding="utf-8"))
    qa = json.loads((META / "vqa_dataset.json").read_text(encoding="utf-8"))
    qa_ids = {x["id"] for x in qa}
    cats = json.loads((META / "commons_categories.json").read_text(encoding="utf-8"))
    cat_ids = {x["id"] for x in cats["landmarks"]}
    n_lm = n_qa = 0
    for lm in spec:
        lid = lm["id"]
        src = json.loads((WIKI_DIR / f"{lid}.json").read_text(encoding="utf-8"))
        if lid not in have:
            lms.append({
                "id": lid, "landmark": lm["landmark"], "district": lm["district"],
                "category_group": lm["category_group"], "type": lm["type"], "description": lm["description"],
                "image_file": f"{lid}.jpg", "source": src["url"], "english_alias": lm["english_alias"],
                "visual_cues": lm["visual_cues"],
            })
            n_lm += 1
        aliases["aliases"].setdefault(lid, lm["aliases"])
        counter = {}
        for item in lm["qa"]:
            counter[item["category"]] = counter.get(item["category"], 0) + 1
            qid = f"{lid}_{item['category']}_{counter[item['category']]}"
            if qid in qa_ids:
                continue
            qa.append({"id": qid, "landmark": lm["landmark"], "image_file": f"{lid}.jpg",
                       "category": item["category"], "question": item["question"], "answer": item["answer"]})
            qa_ids.add(qid)
            n_qa += 1
        if lid not in cat_ids:
            cats["landmarks"].append({
                "id": lid, "landmark": lm["landmark"], "commons_category": lm["commons_category"],
                "files_upper_bound": None, "note": f"{SPEC_PATH.stem[-4:].upper()}: địa danh mới, chỉ danh mục chính",
                "include_subcats": [],
            })
    # V5.35: hỏi–đáp bổ sung cho địa danh đã có — đánh số tiếp theo từng nhãn
    name_of = {x["id"]: x["landmark"] for x in lms}
    n_extra = 0
    for item in extra:
        lid = item["id"]
        have_q = {r["question"] for r in qa if r["landmark"] == name_of[lid]}
        for q in item["qa"]:
            if q["question"] in have_q:
                continue
            prefix = f"{lid}_{q['category']}_"
            n = 1 + max([int(r["id"][len(prefix):]) for r in qa
                         if r["id"].startswith(prefix) and r["id"][len(prefix):].isdigit()], default=0)
            qa.append({"id": f"{prefix}{n}", "landmark": name_of[lid], "image_file": f"{lid}.jpg",
                       "category": q["category"], "question": q["question"], "answer": q["answer"]})
            have_q.add(q["question"])
            n_extra += 1
    n_qa += n_extra
    (META / "landmarks.json").write_text(json.dumps(lms, ensure_ascii=False, indent=2), encoding="utf-8")
    (META / "landmark_aliases.json").write_text(json.dumps(aliases, ensure_ascii=False, indent=1), encoding="utf-8")
    (META / "vqa_dataset.json").write_text(json.dumps(qa, ensure_ascii=False, indent=2), encoding="utf-8")
    (META / "commons_categories.json").write_text(json.dumps(cats, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"landmarks.json +{n_lm} (tổng {len(lms)}) | vqa_dataset.json +{n_qa} (tổng {len(qa)})")

    # Ảnh lớp nền -> _staging (chờ xem như ảnh Commons mới). Sao chép, không xoá ảnh lớp nền:
    # collect_background.PROMOTED_TO_KNOWN loại các nơi này khỏi lớp nền.
    staged = {r["title"] for r in load_jsonl(STAGING_MANIFEST)}
    in_dataset = {("File:" + r["title"]) if not str(r.get("title", "")).startswith("File:") else r["title"]
                  for r in load_jsonl(SOURCE_LOG) if r.get("title")}
    n_bg = 0
    with STAGING_MANIFEST.open("a", encoding="utf-8") as mf:
        for lm in spec:
            for r in background_rows(set(lm["background_place_ids"])):
                if r["title"] in staged or r["title"] in in_dataset:
                    continue
                dest = STAGING / lm["id"] / f"{r['code']}.jpg"
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(ROOT / r["file"], dest)
                mf.write(json.dumps({
                    "landmark_id": lm["id"], "landmark": lm["landmark"], "code": r["code"],
                    "staged_file": str(dest.relative_to(ROOT)).replace("\\", "/"),
                    "title": r["title"], "category": r["category"], "sha1": None, "pageid": None,
                    "source_url": r.get("source_url", ""), "image_url": r.get("image_url", ""),
                    "creator": r.get("creator", ""), "license": r.get("license", ""),
                    "license_url": r.get("license_url", ""), "description": "",
                    "downloaded_at": r.get("downloaded_at") or datetime.now(timezone.utc).isoformat(),
                    "from_background": r["place_id"],
                }, ensure_ascii=False) + "\n")
                staged.add(r["title"])
                n_bg += 1
    print(f"Ảnh lớp nền đưa vào _staging chờ xem: {n_bg}")
    print("Tiếp: python scripts/collect_commons_category.py collect --target 25 --only <id địa danh mới>")


def main():
    global SPEC_PATH, WIKI_DIR, BACKUP
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    ap = argparse.ArgumentParser(description="Thêm địa danh / hỏi–đáp có kiểm tra nguồn (V5.34, V5.35).")
    ap.add_argument("cmd", choices=["check", "apply"])
    ap.add_argument("--version", default="v534", help="v534 (mặc định) hoặc v535")
    args = ap.parse_args()
    SPEC_PATH = META / f"new_landmarks_{args.version}.json"
    WIKI_DIR = META / f"wiki_sources_{args.version}"
    BACKUP = ROOT / "artifacts" / "archive" / f"before_{args.version}"
    spec, extra = load_spec()
    errors = check(spec)
    check_extra(extra, spec, errors)
    allq = [q for x in spec + list(extra) for q in x["qa"]]
    print(f"{len(spec)} địa danh mới, {sum(len(x['qa']) for x in spec)} cặp hỏi-đáp mới + "
          f"{sum(len(x['qa']) for x in extra)} cặp bổ sung cho {len(extra)} địa danh đã có, "
          f"{sum(len(q['evidence']) if isinstance(q['evidence'], list) else 1 for q in allq)} trích dẫn")
    for e in errors:
        print("  LỖI", e)
    if errors:
        raise SystemExit(f"{len(errors)} lỗi — không ghi gì.")
    print("Kiểm tra: đạt.")
    if args.cmd == "apply":
        apply(spec, extra)


if __name__ == "__main__":
    main()

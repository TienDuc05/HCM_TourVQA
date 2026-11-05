import argparse
import hashlib
import json
import math
import random
import io
import sys
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageDraw

for _stream in (sys.stdout, sys.stderr):
    try:
        if isinstance(_stream, io.TextIOWrapper):
            _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "vqa_dataset" / "data"
VAL_DIR = DATA / "unknown_validation"
TEST_DIR = DATA / "unknown_test"
LANDMARKS_PATH = DATA / "metadata" / "landmarks.json"
SOURCES = DATA / "metadata" / "unknown_sources.jsonl"
REVIEW_PATH = DATA / "metadata" / "unknown_review.json"
QUARANTINE = DATA / "_quarantine"
SHEETS = DATA / "_unknown_sheets"
SEED = 20260926

UNKNOWN_LANDMARKS = [
    ("chuaphaphoa", "Chùa Pháp Hoa (Thành phố Hồ Chí Minh)"),
    ("chuahoangphap", "Chùa Hoằng Pháp"),
    ("chuaanquang", "Chùa Ấn Quang"),
    ("mieunoi", "Miếu Nổi"),
    ("chuacandaransi", "Chùa Chantarangsay"),
    ("nhathochoquan", "Nhà thờ Chợ Quán"),
    ("nhathongasau", "Nhà thờ Thánh Jeanne d'Arc"),
    ("choandong", "Chợ An Đông"),
    ("chobachieu", "Chợ Bà Chiểu"),
    ("saigoncentre", "Saigon Centre"),
    ("diamondplaza", "Diamond Plaza"),
    ("toanhaviettel", "Vietcombank Tower"),
    ("cauphumy", "Cầu Phú Mỹ"),
    ("cauthuthiem", "Cầu Thủ Thiêm"),
    ("causaigon", "Cầu Sài Gòn"),
    ("congvien23thang9", "Công viên 23 tháng 9"),
    ("congvienlevantam", "Công viên Lê Văn Tám"),
    ("sanbaytansonnhat", "Sân bay quốc tế Tân Sơn Nhất"),
    ("sanvandongthongnhat", "Sân vận động Thống Nhất"),
    ("buuvienthanhpho", "Nhà hát Hòa Bình"),
    ("chuabaoquang", "Chùa Bảo Quang"),
    ("chuakyquang", "Chùa Kỳ Quang"),
    ("chuadaigiac", "Chùa Đại Giác"),
    ("chualonghoa", "Chùa Long Hoa"),
    ("hoiquanhachuong", "Hội quán Hà Chương"),
    ("hoiquantamson", "Hội quán Tam Sơn"),
    ("hoiquanphuocan", "Hội quán Phước An"),
    ("hoiquanlechau", "Hội quán Lệ Châu"),
    ("thanhthatcaodai", "Thánh thất Cao Đài Sài Gòn"),
    ("hoiquanminhhuong", "Minh Hương Gia Thạnh hội quán"),
    ("dinhbinhdong", "Đình Bình Đông"),
    ("dinhchihoa", "Đình Chí Hòa"),
    ("daihocbachkhoa", "Trường Đại học Bách khoa Thành phố Hồ Chí Minh"),
    ("daihocsupham", "Trường Đại học Sư phạm Thành phố Hồ Chí Minh"),
    ("daihockhtn", "Trường Đại học Khoa học Tự nhiên Thành phố Hồ Chí Minh"),
    ("daihocxhnv", "Trường Đại học Khoa học Xã hội và Nhân văn Thành phố Hồ Chí Minh"),
    ("benhviennhidong2", "Bệnh viện Nhi Đồng 2"),
    ("benhvientudu", "Bệnh viện Từ Dũ"),
    ("thapnuocsaigon", "Tháp nước Sài Gòn"),
    ("thuvienkhth", "Thư viện Khoa học Tổng hợp Thành phố Hồ Chí Minh"),
    ("causatbinhloi", "Cầu sắt Bình Lợi"),
    ("caulogom", "Cầu Lò Gốm"),
]

UNKNOWN_VALIDATION_ONLY = [
    ("chuabaothang", "Chùa Bảo Thắng"),
    ("chuavanducthuduc", "Chùa Vạn Đức (Thủ Đức)"),
    ("chuaphapvan", "Chùa Pháp Vân"),
    ("chuaminhdangquang", "Chùa Minh Đăng Quang"),
    ("chuanghesi", "Chùa Nghệ Sĩ"),
    ("chuahiepgiac", "Chùa Hiệp Giác"),
    ("mieubanguhanh", "Miếu Bà Ngũ Hành Phú Lâm"),
    ("dinhtanan", "Đình Tân An"),
    ("dinhquanthanh", "Đình Quan Thánh Tân Phú"),
    ("dinhbinhthoi", "Đình Bình Thới"),
    ("dinhxuanhoa", "Đình Xuân Hòa"),
    ("truongnguyenthiminhkhai", "Trường THPT Nguyễn Thị Minh Khai"),
    ("congtyduongsat", "Trụ sở Công ty Vận tải Đường sắt Sài Gòn"),
    ("daihocsaigon", "Trường Đại học Sài Gòn"),
    ("toanha32hamnghi", "Toà nhà 32 Hàm Nghi"),
    ("truongtrandainghia", "Trường THPT chuyên Trần Đại Nghĩa"),
    ("truongmariecurie", "Trường THPT Marie Curie"),
    ("ducquan", "Nhà Đức (Deutsches Haus)"),
    ("daitruyenhinh", "Đài Truyền hình TP.HCM"),
    ("cauonglon", "Cầu Ông Lớn"),
    ("doanhtraicongHoa", "Doanh trại Cộng Hòa"),
]

UNKNOWN_CATEGORIES = {
    "chuaphaphoa": "Pháp Hoa Pagoda, Ho Chi Minh City",
    "chuabaoquang": "Chua Bao Quang",
    "chuakyquang": "Chùa Kỳ Quang",
    "chuadaigiac": "Chùa Đại Giác",
    "chualonghoa": "Long Hoa Temple",
    "hoiquanhachuong": "Ha Chuong Guildhall",
    "hoiquantamson": "Tam Son Guildhall",
    "hoiquanphuocan": "Phuoc An Guildhall",
    "hoiquanlechau": "Le Chau Guildhall",
    "thanhthatcaodai": "Cao Dai Temple of Saigon",
    "hoiquanminhhuong": "Minh Hương Gia Thạnh Hội Quán",
    "dinhbinhdong": "Communal House of Bình Đông",
    "dinhchihoa": "Communal House of Chí Hòa",
    "daihocbachkhoa": "Ho Chi Minh City University of Technology",
    "daihocsupham": "Ho Chi Minh City Pedagogical University",
    "daihockhtn": "Ho Chi Minh City University of Science",
    "daihocxhnv": "Ho Chi Minh City University of Social Sciences and Humanities",
    "benhviennhidong2": "Children's Hospital 2",
    "benhvientudu": "Từ Dũ Hospital",
    "thapnuocsaigon": "Château d'eau de Saigon",
    "thuvienkhth": "General Sciences Library of Ho Chi Minh City",
    "causatbinhloi": "Binh Loi railway bridge",
    "caulogom": "Lò Gốm Bridge",
    "chuabaothang": "Bảo Thắng Pagoda",
    "chuavanducthuduc": "Vạn Đức Pagoda, Thủ Đức",
    "chuaphapvan": "Pháp Vân Pagoda",
    "chuaminhdangquang": "Chua Minh Dang Quang",
    "chuanghesi": "Chua Nghe Si",
    "chuahiepgiac": "Hiep Giac Temple",
    "mieubanguhanh": "Miếu Bà Ngũ Hành, Phú Lâm",
    "dinhtanan": "Communal House of Tân An",
    "dinhquanthanh": "Đình Quan Thánh, Tân Phú",
    "dinhbinhthoi": "Communal House of Bình Thới",
    "dinhxuanhoa": "Communal House of Xuân Hòa",
    "truongnguyenthiminhkhai": "Nguyen Thi Minh Khai High School",
    "congtyduongsat": "Saigon Railways Transportation Company",
    "daihocsaigon": "Saigon University",
    "toanha32hamnghi": "32 Ham Nghi Boulevard",
    "truongtrandainghia": "Trần Đại Nghĩa High School for the Gifted",
    "truongmariecurie": "Marie Curie High School",
    "ducquan": "Deutsches Haus Ho Chi Minh Stadt",
    "daitruyenhinh": "Ho Chi Minh City Television Station",
    "cauonglon": "Ong Lon Bridge",
    "doanhtraicongHoa": "Cong Hoa Barracks",
}


def split_plan():
    plan = {uid: (VAL_DIR if i % 2 == 0 else TEST_DIR) for i, (uid, _) in enumerate(UNKNOWN_LANDMARKS)}
    plan.update({uid: VAL_DIR for uid, _ in UNKNOWN_VALIDATION_ONLY})
    return plan


def images_of(uid, folder):
    if not folder.exists():
        return []
    return sorted(p for p in folder.glob(f"{uid}_*") if p.is_file())


def count(d):
    return len([p for p in d.iterdir() if p.is_file() and not p.name.startswith(".")]) if d.exists() else 0


def load_review():
    return json.loads(REVIEW_PATH.read_text(encoding="utf-8")) if REVIEW_PATH.exists() else {}


def check_collisions():
    known = json.loads(LANDMARKS_PATH.read_text(encoding="utf-8"))
    known = known if isinstance(known, list) else known["landmarks"]
    known_ids = {k["id"] for k in known}
    known_names = {k["landmark"].strip().lower() for k in known}
    allp = UNKNOWN_LANDMARKS + UNKNOWN_VALIDATION_ONLY
    bad = [uid for uid, title in allp
           if uid in known_ids or title.split("(")[0].strip().lower() in known_names]
    if bad:
        raise SystemExit(f"[DỪNG] Trùng với tập 50 địa danh: {bad}")
    if len({uid for uid, _ in allp}) != len(allp):
        raise SystemExit("[DỪNG] Trùng id trong danh sách ảnh lạ")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from collect_background import EXTRA_CATEGORIES, PLACES
    bg_ids = {p[0] for p in PLACES} | {p[0] for p in EXTRA_CATEGORIES}
    bg_cats = {c for _, c in EXTRA_CATEGORIES}
    clash = [uid for uid, _ in allp if uid in bg_ids or UNKNOWN_CATEGORIES.get(uid) in bg_cats]
    if clash:
        raise SystemExit(f"[DỪNG] Trùng lớp nền: {clash}")


def quarantine_old():
    moved = 0
    for d in (VAL_DIR, TEST_DIR):
        if not d.exists():
            continue
        dest = QUARANTINE / "unknown_v57" / d.name
        dest.mkdir(parents=True, exist_ok=True)
        for p in d.iterdir():
            if p.is_file():
                p.replace(dest / p.name)
                moved += 1
    print(f"Đã cách ly {moved} ảnh lạ cũ -> {QUARANTINE / 'unknown_v57'}")


def _norm(s):
    import unicodedata
    s = unicodedata.normalize("NFD", (s or "").lower().replace("đ", "d"))
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    return " ".join("".join(c if c.isalnum() else " " for c in s).split())


_GENERIC = {"chua", "nha", "tho", "cho", "cau", "cong", "vien", "san", "thanh", "pho", "ho", "chi",
            "minh", "quoc", "te", "bay", "van", "dong", "hat", "mieu", "file", "jpg", "jpeg"}


def article_files(title, get):
    api = "https://vi.wikipedia.org/w/api.php"
    d = get({"action": "query", "prop": "pageimages|images", "piprop": "name", "titles": title,
             "imlimit": 100, "redirects": 1}, url=api)
    page = next(iter(d.get("query", {}).get("pages", {}).values()), {})
    words = {w for w in _norm(title.split("(")[0]).split() if w not in _GENERIC}
    out = []
    if page.get("pageimage"):
        out.append("File:" + page["pageimage"])
    for im in page.get("images", []):
        t = "File:" + im["title"].split(":", 1)[-1]
        tw = set(_norm(t).split())
        if words and len(words & tw) / len(words) >= 0.5 and t not in out:
            out.append(t)
    return [t for t in out if t.lower().endswith((".jpg", ".jpeg"))]


def cmd_collect(args):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from collect_background import commons_category
    from collect_commons_category import category_files, get, image_infos, load_jsonl, meta_value

    check_collisions()
    if args.rebuild:
        quarantine_old()
    plan = split_plan()
    taken = {r["title"] for r in load_jsonl(SOURCES)}
    rejected = set(load_review().get("rejected", []))
    downloaded, failed = 0, []
    targets = UNKNOWN_VALIDATION_ONLY if args.validation_extra_only else UNKNOWN_LANDMARKS + UNKNOWN_VALIDATION_ONLY
    with SOURCES.open("a", encoding="utf-8") as log:
        for uid, title in targets:
            out_dir = plan[uid]
            need = args.per_landmark - len(images_of(uid, out_dir))
            if need <= 0:
                continue
            if out_dir == TEST_DIR and not (args.allow_test_change or args.rebuild):
                print(f"[{uid}] bỏ qua: thuộc unknown_test/ — thêm ảnh sẽ đổi tập Test (--allow-test-change)")
                continue
            out_dir.mkdir(parents=True, exist_ok=True)
            try:
                qid, cat = (None, UNKNOWN_CATEGORIES[uid]) if uid in UNKNOWN_CATEGORIES \
                    else commons_category("vi", title)
            except Exception as exc:
                print(f"[{uid}] lỗi tra Wikidata: {exc}"[:200])
                failed.append(uid)
                continue
            if cat:
                files = [t for t in category_files(cat)
                         if t.lower().endswith((".jpg", ".jpeg")) and t not in taken]
            else:
                files = [t for t in article_files(title, get) if t not in taken]
                cat = f"(bài vi.wikipedia: {title})"
            if not files:
                print(f"[{uid}] không có ảnh ({title}, {qid})")
                failed.append(uid)
                continue
            random.Random(SEED + int(hashlib.md5(uid.encode()).hexdigest()[:8], 16)).shuffle(files)
            got = 0
            for i in range(0, len(files), 10):
                if got >= need:
                    break
                try:
                    infos = image_infos(files[i:i + 10])
                except Exception as exc:
                    print(f"    bỏ lô: {exc}"[:160])
                    continue
                for t in files[i:i + 10]:
                    info = infos.get(t)
                    if got >= need:
                        break
                    if not info or info.get("mime") != "image/jpeg":
                        continue
                    if min(info.get("width", 0), info.get("height", 0)) < 400:
                        continue
                    code = info["sha1"][:10]
                    dest = out_dir / f"{uid}_{code}.jpg"
                    if dest.name in rejected or dest.exists():
                        continue
                    try:
                        content = get(None, url=info.get("thumburl") or info["url"], raw=True).content
                        Image.open(BytesIO(content)).convert("RGB")
                    except Exception as exc:
                        print(f"    bỏ {t}: {exc}"[:160])
                        continue
                    dest.write_bytes(content)
                    log.write(json.dumps({
                        "uid": uid, "wiki_title": title, "category": cat, "file": dest.name,
                        "split": out_dir.name, "title": t, "source_url": info.get("descriptionurl", ""),
                        "image_url": info.get("thumburl") or info["url"],
                        "creator": meta_value(info, "Artist"), "license": meta_value(info, "LicenseShortName"),
                        "license_url": meta_value(info, "LicenseUrl"),
                        "downloaded_at": datetime.now(timezone.utc).isoformat(),
                    }, ensure_ascii=False) + "\n")
                    log.flush()
                    taken.add(t)
                    got += 1
            downloaded += got
            print(f"[{uid}] {cat}: {len(files)} file, tải {got} -> {out_dir.name}/", flush=True)

    print(f"\nHoàn tất. Tải mới {downloaded} ảnh.")
    print(f"  unknown_validation/: {count(VAL_DIR)} ảnh  (dùng để HIỆU CHỈNH ngưỡng)")
    print(f"  unknown_test/      : {count(TEST_DIR)} ảnh  (dùng để ĐÁNH GIÁ)")
    if failed:
        print(f"[CẢNH BÁO] {len(failed)} địa danh chưa lấy được ảnh: {failed}")
    print("Tiếp: xem lưới ảnh (sheets) và loại ảnh sai (review) TRƯỚC khi hiệu chỉnh.")
    return 0


def cmd_sheets(_args):
    seen = set(load_review().get("reviewed", []))
    files = [p for d in (VAL_DIR, TEST_DIR) if d.exists() for p in sorted(d.iterdir())
             if p.is_file() and p.name not in seen]
    SHEETS.mkdir(parents=True, exist_ok=True)
    for old in SHEETS.glob("*.jpg"):
        old.unlink()
    W, H, COLS, PER = 300, 225, 6, 36
    for s in range(0, len(files), PER):
        part = files[s:s + PER]
        sheet = Image.new("RGB", (COLS * W, math.ceil(len(part) / COLS) * (H + 20) + 10), "white")
        d = ImageDraw.Draw(sheet)
        for i, p in enumerate(part):
            im = Image.open(p).convert("RGB")
            im.thumbnail((W - 6, H))
            x, y = (i % COLS) * W, (i // COLS) * (H + 20) + 5
            sheet.paste(im, (x + 3, y + 16))
            d.text((x + 4, y + 2), p.stem[:40], fill="black")
        sheet.save(SHEETS / f"unknown_{s // PER + 1}.jpg", quality=80)
    (SHEETS / "shown.json").write_text(json.dumps([p.name for p in files]), encoding="utf-8")
    print(f"{math.ceil(len(files) / PER)} lưới ({len(files)} ảnh) -> {SHEETS}")
    return 0


def cmd_review(args):
    shown_path = SHEETS / "shown.json"
    shown = json.loads(shown_path.read_text(encoding="utf-8")) if shown_path.exists() else []
    names = {Path(x).stem for x in args.reject}
    rejected_files = [n for n in shown if Path(n).stem in names]
    missing = names - {Path(n).stem for n in rejected_files}
    if missing:
        raise SystemExit(f"Không có trên lưới gần nhất: {sorted(missing)}")
    dest = QUARANTINE / "unknown_rejected"
    dest.mkdir(parents=True, exist_ok=True)
    for n in rejected_files:
        for d in (VAL_DIR, TEST_DIR):
            if (d / n).exists():
                (d / n).replace(dest / n)
    review = load_review()
    review["reviewed"] = sorted(set(review.get("reviewed", [])) | set(shown))
    review["rejected"] = sorted(set(review.get("rejected", [])) | set(rejected_files))
    REVIEW_PATH.write_text(json.dumps(review, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"đã xem {len(review['reviewed'])}, loại {len(review['rejected'])} "
          f"(chuyển vào {dest}); còn {count(VAL_DIR)} + {count(TEST_DIR)} ảnh")
    return 0


def main():
    ap = argparse.ArgumentParser(description="Ảnh địa danh TP.HCM ngoài tập 50 (unknown).")
    ap.add_argument("cmd", nargs="?", default="collect", choices=["collect", "sheets", "review"])
    ap.add_argument("--per-landmark", type=int, default=6, help="Số ảnh mỗi địa danh (mặc định 6)")
    ap.add_argument("--rebuild", action="store_true", help="Cách ly bộ ảnh lạ cũ trước khi tải")
    ap.add_argument("--validation-extra-only", action="store_true",
                    help="(V5.22) chỉ tải cho UNKNOWN_VALIDATION_ONLY; không tải bù địa danh cũ (giữ Test)")
    ap.add_argument("--allow-test-change", action="store_true",
                    help="(V5.25) cho phép tải bù vào unknown_test/ — tập Test đổi, số liệu cũ không còn so được")
    ap.add_argument("--reject", nargs="*", default=[], help="(review) tên file bị loại")
    args = ap.parse_args()
    return {"collect": cmd_collect, "sheets": cmd_sheets, "review": cmd_review}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())


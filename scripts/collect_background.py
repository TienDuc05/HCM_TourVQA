"""
collect_background.py — Ảnh "lớp nền" cho nhận diện tập mở (V5.11).

Vấn đề (V5.10): 34% ảnh ngoài 50 địa danh vẫn bị nhận là một địa danh — ảnh
công trình TP.HCM khác luôn tìm được ảnh Reference "gần giống" (cùng kiểu chùa,
nhà thờ, cao ốc, cầu...). Cách xử lý: đưa ảnh của các công trình TP.HCM KHÁC vào
image index như một lớp "không thuộc 50 địa danh"; ảnh gần lớp nền hơn thì từ
chối (recognition_core, tham số background_margin — hiệu chỉnh trên Validation).

Chống rò rỉ đánh giá: danh sách công trình dưới đây KHÔNG trùng 50 địa danh và
KHÔNG trùng 20 địa danh của unknown_validation/ + unknown_test/
(collect_unknown_test.UNKNOWN_LANDMARKS) — script kiểm tra điều này khi chạy.
Ảnh lấy từ danh mục Commons chính thức (Wikidata P373), không dùng mô hình nào
để chọn; người xem lưới ảnh và loại ảnh có chụp một trong 50 địa danh (vd khách
sạn Rex nhìn ra UBND Thành phố) — ảnh như vậy sẽ làm địa danh đó bị từ chối oan.

    python scripts/collect_background.py collect [--per 6]
    python scripts/collect_background.py sheets          (lưới: background/_sheets/)
    python scripts/collect_background.py review <mã bị loại ...>
Chỉ ảnh ĐÃ XEM và không bị loại mới vào index (build_image_index.py).
"""

import argparse
import hashlib
import json
import math
import random
import sys
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from collect_commons_category import (  # noqa: E402
    ROOT, DATA, SOURCE_LOG, get, category_files, image_infos, meta_value, load_jsonl, load_json,
)
from collect_unknown_test import UNKNOWN_LANDMARKS, UNKNOWN_VALIDATION_ONLY  # noqa: E402

BG_DIR = DATA / "background"
MANIFEST = BG_DIR / "manifest.jsonl"
REVIEW_PATH = BG_DIR / "review.json"        # {"reviewed": [mã], "rejected": [mã]}
SHEETS = BG_DIR / "_sheets"
SHOWN_PATH = SHEETS / "shown.json"
SEED = 20260926

# (id, wiki, tên bài) — công trình TP.HCM KHÁC tập 50 và tập ảnh lạ, cùng loại
# với các địa danh dễ bị nhầm: chùa/đình/miếu, nhà thờ, chợ, khách sạn và công
# sở thời Pháp, cao ốc, cầu, công viên, công trình công cộng.
PLACES = [
    ("chuagiacvien", "vi", "Chùa Giác Viên"),
    ("chuaphungson", "vi", "Chùa Phụng Sơn"),
    ("chuavanhanh", "vi", "Chùa Vạn Hạnh"),
    ("chuahuenghiem", "vi", "Chùa Huê Nghiêm"),
    ("tinhxatrungtam", "vi", "Tịnh xá Trung Tâm"),
    ("dinhminhhuong", "vi", "Đình Minh Hương Gia Thạnh"),
    ("mieunhiphu", "vi", "Miếu Nhị Phủ"),
    ("denthotranhungdao", "vi", "Đền thờ Trần Hưng Đạo (Thành phố Hồ Chí Minh)"),
    ("thanhduongsaigon", "en", "Saigon Central Mosque"),
    ("thanhduongcholon", "en", "Cholon Mosque"),
    ("nhathodakao", "en", "Dakao Church"),
    ("nhathochodui", "vi", "Nhà thờ Chợ Đũi"),
    ("nhathothinghe", "vi", "Nhà thờ Thị Nghè"),
    ("nhathotinlanh", "vi", "Nhà thờ Tin Lành Sài Gòn"),
    ("chokimbien", "vi", "Chợ Kim Biên"),
    ("khachsanrex", "en", "Rex Hotel"),
    ("khachsancontinental", "en", "Hotel Continental Saigon"),
    ("khachsanmajestic", "en", "Hotel Majestic Saigon"),
    ("khachsancaravelle", "en", "Caravelle Hotel"),
    ("saigontradecenter", "en", "Saigon Trade Center"),
    ("sunwahtower", "en", "Sun Wah Tower"),
    ("vincomcenter", "en", "Vincom Center"),
    ("kumhoasiana", "en", "Kumho Asiana Plaza Saigon"),
    ("gasaigon", "vi", "Ga Sài Gòn"),
    ("benxemiendong", "vi", "Bến xe Miền Đông"),
    ("benhvienchoray", "vi", "Bệnh viện Chợ Rẫy"),
    ("vienpasteur", "vi", "Viện Pasteur Thành phố Hồ Chí Minh"),
    ("truonglehongphong", "vi", "Trường Trung học phổ thông chuyên Lê Hồng Phong, Thành phố Hồ Chí Minh"),
    ("truonglequydon", "vi", "Trường Trung học phổ thông Lê Quý Đôn, Thành phố Hồ Chí Minh"),
    ("nhavanhoathanhnien", "vi", "Nhà Văn hóa Thanh niên Thành phố Hồ Chí Minh"),
    ("toaanthanhpho", "en", "Palace of Justice, Ho Chi Minh City"),
    ("caukieu", "vi", "Cầu Kiệu"),
    ("caubong", "vi", "Cầu Bông"),
    ("caunguyenvancu", "vi", "Cầu Nguyễn Văn Cừ"),
    ("cauchuy", "vi", "Cầu chữ Y"),
    ("caubinhloi", "vi", "Cầu Bình Lợi"),
    ("congvientaodan", "vi", "Công viên Tao Đàn"),
    ("congvienlethirieng", "vi", "Công viên Lê Thị Riêng"),
    ("congvienhoangvanthu", "vi", "Công viên Hoàng Văn Thụ"),
    ("duongdongkhoi", "vi", "Đường Đồng Khởi"),
]

# Danh mục Commons lấy TRỰC TIẾP từ các danh mục cha "Churches / Buddhist temples /
# Markets / Bridges / Skyscrapers / Parks / Hotels / Museums / Mosques / Hindu
# temples in Ho Chi Minh City" (26/9). Đã bỏ: mọi danh mục thuộc 50 địa danh
# (Notre-Dame, Tân Định, Saint Philip = Huyện Sĩ, Saint Francis Xavier = Cha Tam,
# Bến Thành, Bình Tây, chợ Tân Định, Ánh Sao, Ba Son, Mống, Bitexco, Landmark 81,
# Bạch Đằng, Đầm Sen, Gia Định, Thảo Cầm Viên, các bảo tàng trong tập, Mariamman),
# mọi danh mục của tập ảnh lạ (Jeanne d'Arc, An Đông, Bà Chiểu, Phú Mỹ, cầu Sài Gòn,
# cầu Thủ Thiêm, Saigon Centre, Vietcombank Tower, Lê Văn Tám, 23/9), và công viên
# sát địa danh đã biết (30/4, Bách Tùng Diệp — ảnh lẫn Dinh Độc Lập).
EXTRA_CATEGORIES = [
    ("nhathosaintdominic", "Church of St Dominic, Phu Nhuan"),
    ("nhathosaintjoseph", "Saint Joseph Church (Ho Chi Minh City)"),
    ("chuabinhan", "Chùa Bình An"),
    ("chuavanphuoc", "Chùa Vạn Phước (Bình Tân)"),
    ("chuavanduc", "Chùa Vạn Đức (Bình Tân)"),
    ("chuaphatbao", "Phat Bao Buddhist Temple"),
    ("chuatunghiem", "Từ Nghiêm Pagoda"),
    ("chogovap", "Go Vap Market"),
    ("chohoabinh", "Hoa Binh Market, Ho Chi Minh City"),
    ("chothaibinh", "Thai Binh Market, Ho Chi Minh City"),
    ("caubinhtrieu", "Binh Trieu Bridge"),
    ("caucalmette", "Calmette Bridge"),
    ("cauchava", "Cha Va Bridge"),
    ("cauchanhhung", "Chanh Hung Bridge"),
    ("caukhanhhoi", "Khanh Hoi Bridge"),
    ("caukenhte", "Kênh Tẻ Bridge"),
    ("caunguyentriphuong", "Nguyen Tri Phuong Bridge"),
    ("caunhithienduong", "Nhi Thien Duong Bridge"),
    ("caurachchiec", "Rach Chiec Bridge"),
    ("cauthinghe", "Thi Nghe Bridge"),
    ("cautanthuan", "Tân Thuận Bridge"),
    ("cauonglanh", "Ông Lãnh Bridge"),
    ("ifconesaigon", "IFC One Saigon"),
    ("newworldhotel", "New World Hotel"),
    ("saigontimessquare", "Saigon Times Square"),
    ("sunwahtower2", "Sunwah Tower"),
    ("vincomdongkhoi", "Vincom Center Dong Khoi"),
    ("congvienchilang", "Chi Lăng Park"),
    ("congvienkenhnuocden", "Kenh Nuoc Den Park"),
    ("congvienvanthanh", "Van Thanh Park"),
    ("congvientaodan2", "Tao Dan Park"),
    ("binhquoi", "Bình Quới Tourist Village"),
    ("khachsangrand", "Grand Hotel, Saigon"),
    ("khachsanmajestic2", "Hotel Majestic, Saigon"),
    ("khachsanmetropole", "Hotel Metropole (Saigon)"),
    ("khachsansheraton", "Sheraton Saigon Hotel"),
    ("khachsansofitel", "Sofitel Saigon Plaza"),
    ("khachsanriverside", "Riverside Hotel Saigon"),
    ("baotangchiendich", "Museum of Ho Chi Minh Campaign"),
    ("baotangkhongquan", "Vietnamese Air Force Museum in Ho Chi Minh City"),
    ("baotangquankhu7", "Zone 7 Military Museum"),
    ("dentheday", "Sri Thenday Yutthapani Temple, Ho Chi Minh City"),
    ("densubramaniam", "Subramaniam Swamy Temple, Ho Chi Minh City"),
    ("thanhduongcholon2", "Cholon Jamial Mosque"),
    ("thanhduongmuslimin", "Jamiul Muslimin Mosque"),
    ("thanhduongislamiyah", "Thánh Đường Jamiul Islamiyah"),
]

# V5.34: các nơi này thành địa danh đã biết (add_landmarks_v534.py) -> không còn là lớp nền;
# ảnh đã duyệt của chúng được chép sang _staging/ của địa danh mới.
PROMOTED_TO_KNOWN = {
    "denthotranhungdao": "dentranhungdao", "congvientaodan": "congvientaodan",
    "congvientaodan2": "congvientaodan", "chuagiacvien": "chuagiacvien",
    "congvienlethirieng": "congvienlethirieng", "chuaphungson": "chuaphungson",
    "khachsancontinental": "khachsancontinental", "khachsanrex": "khachsanrex",
    "mieunhiphu": "hoiquannhiphu", "gasaigon": "gasaigon", "khachsancaravelle": "khachsancaravelle",
    # V5.35: 6 nơi thử nâng thành địa danh rồi bỏ (Validation / Test) -> vẫn là lớp nền
}
# V5.34: cầu bắc qua kênh Nhiêu Lộc – Thị Nghè (địa danh mới) — ảnh cầu chụp cả lòng kênh,
# để ở lớp nền sẽ dạy hệ thống từ chối chính địa danh đó. Không dùng ở lớp nào.
OVERLAPS_KNOWN = {"cauthinghe", "caukieu", "caubong"}
EXCLUDED = set(PROMOTED_TO_KNOWN) | OVERLAPS_KNOWN


def check_no_overlap():
    unknown_ids = {uid for uid, _ in UNKNOWN_LANDMARKS + UNKNOWN_VALIDATION_ONLY}
    known = json.loads((DATA / "metadata" / "landmarks.json").read_text(encoding="utf-8"))
    known = known if isinstance(known, list) else known["landmarks"]
    known_ids = {x["id"] for x in known}
    pids = [pid for pid, _, _ in PLACES if pid not in EXCLUDED] + \
           [pid for pid, _ in EXTRA_CATEGORIES if pid not in EXCLUDED]
    clash = [pid for pid in pids if pid in unknown_ids or pid in known_ids]
    if len(set(pids)) != len(pids):
        raise SystemExit("Trùng id công trình lớp nền")
    if clash:
        raise SystemExit(f"Lớp nền trùng địa danh đã biết / tập ảnh lạ: {clash}")


def commons_category(lang, title):
    """Tên bài -> Wikidata -> P373 (danh mục Commons). None nếu thiếu."""
    d = get({"action": "query", "prop": "pageprops", "titles": title, "redirects": 1},
            url=f"https://{lang}.wikipedia.org/w/api.php")
    pages = d.get("query", {}).get("pages", {})
    qid = next((p.get("pageprops", {}).get("wikibase_item") for p in pages.values()), None)
    if not qid:
        return None, None
    e = get({"action": "wbgetentities", "ids": qid, "props": "claims"},
            url="https://www.wikidata.org/w/api.php")
    claims = e.get("entities", {}).get(qid, {}).get("claims", {}).get("P373", [])
    if not claims:
        return qid, None
    return qid, claims[0]["mainsnak"]["datavalue"]["value"]


def cmd_collect(args):
    check_no_overlap()
    BG_DIR.mkdir(parents=True, exist_ok=True)
    known_titles = {r["title"] if str(r.get("title", "")).startswith("File:") else "File:" + r["title"]
                    for r in load_jsonl(SOURCE_LOG) if r.get("title")}
    have, taken = {}, set()
    for r in load_jsonl(MANIFEST):
        have.setdefault(r["place_id"], set()).add(r["title"])
        taken.add(r["title"])
    jobs = [(pid, (lambda l=lang, t=title: commons_category(l, t)), title) for pid, lang, title in PLACES]
    jobs += [(pid, (lambda c=cat: (None, c)), cat) for pid, cat in EXTRA_CATEGORIES]
    jobs = [j for j in jobs if j[0] not in EXCLUDED]
    if args.only:  # V5.23: chỉ tải bù cho các công trình được chọn (vd loại hay gây nhầm)
        only = {x.strip() for x in args.only.split(",") if x.strip()}
        unknown_ids = only - {pid for pid, _, _ in jobs}
        if unknown_ids:
            raise SystemExit(f"Không có công trình lớp nền: {sorted(unknown_ids)}")
        jobs = [j for j in jobs if j[0] in only]
    with MANIFEST.open("a", encoding="utf-8") as mf:
        for pid, resolve, title in jobs:
            lang = "commons"
            if len(have.get(pid, ())) >= args.per:
                continue
            try:
                qid, cat = resolve()
            except Exception as exc:
                print(f"[{pid}] lỗi tra Wikidata: {exc}"[:200], flush=True)
                continue
            if not cat:
                print(f"[{pid}] không có danh mục Commons ({lang}:{title}, {qid}) — bỏ", flush=True)
                continue
            if cat in unknown_categories():
                print(f"[{pid}] {cat} thuộc tập ảnh lạ — bỏ", flush=True)
                continue
            files = [t for t in category_files(cat) if t.lower().endswith((".jpg", ".jpeg"))
                     and t not in known_titles and t not in taken]
            rng = random.Random(SEED + int(hashlib.md5(pid.encode()).hexdigest()[:8], 16))
            rng.shuffle(files)
            want = args.per - len(have.get(pid, ()))
            got = 0
            # Lô 10 tên: tên file tiếng Việt dài, lô 50 bị 414 (URI Too Long)
            for i in range(0, len(files), 10):
                if got >= want:
                    break
                try:
                    infos = image_infos(files[i:i + 10])
                except Exception as exc:
                    print(f"    bỏ lô {i}: {exc}"[:200])
                    continue
                for t in files[i:i + 10]:
                    info = infos.get(t)
                    if got >= want:
                        break
                    if not info or info.get("mime") != "image/jpeg":
                        continue
                    if min(info.get("width", 0), info.get("height", 0)) < 400:
                        continue
                    try:
                        content = get(None, url=info.get("thumburl") or info["url"], raw=True).content
                        Image.open(BytesIO(content)).convert("RGB")
                    except Exception as exc:
                        print(f"    bỏ {t}: {exc}")
                        continue
                    code = info["sha1"][:10]
                    dest = BG_DIR / f"{pid}_{code}.jpg"
                    dest.write_bytes(content)
                    mf.write(json.dumps({
                        "place_id": pid, "wiki_title": title, "wikidata": qid, "category": cat,
                        "code": code, "file": str(dest.relative_to(ROOT)).replace("\\", "/"),
                        "title": t, "source_url": info.get("descriptionurl", ""),
                        "image_url": info.get("thumburl") or info["url"],
                        "creator": meta_value(info, "Artist"), "license": meta_value(info, "LicenseShortName"),
                        "license_url": meta_value(info, "LicenseUrl"),
                        "downloaded_at": datetime.now(timezone.utc).isoformat(),
                    }, ensure_ascii=False) + "\n")
                    mf.flush()
                    taken.add(t)
                    got += 1
            print(f"[{pid}] {cat}: {len(files)} file, tải {got}", flush=True)
    print("Xong. Tiếp: python scripts/collect_background.py sheets")


def cmd_sheets(args):
    review = load_json(REVIEW_PATH)
    seen = set(review.get("reviewed", []))
    rows = [r for r in load_jsonl(MANIFEST) if (ROOT / r["file"]).exists() and r["code"] not in seen]
    SHEETS.mkdir(parents=True, exist_ok=True)
    for old in SHEETS.glob("*.jpg"):
        old.unlink()
    W, H, COLS, PER = 300, 225, 6, 36
    for s in range(0, len(rows), PER):
        part = rows[s:s + PER]
        sheet = Image.new("RGB", (COLS * W, math.ceil(len(part) / COLS) * (H + 20) + 10), "white")
        d = ImageDraw.Draw(sheet)
        for i, r in enumerate(part):
            im = Image.open(ROOT / r["file"]).convert("RGB")
            im.thumbnail((W - 6, H))
            x, y = (i % COLS) * W, (i // COLS) * (H + 20) + 5
            sheet.paste(im, (x + 3, y + 16))
            d.text((x + 4, y + 2), f"{r['place_id'][:18]} {r['code']}", fill="black")
        sheet.save(SHEETS / f"background_{s // PER + 1}.jpg", quality=80)
    SHOWN_PATH.write_text(json.dumps([r["code"] for r in rows]), encoding="utf-8")
    print(f"{math.ceil(len(rows) / PER)} lưới ({len(rows)} ảnh) -> {SHEETS}")


def cmd_review(args):
    shown = json.loads(SHOWN_PATH.read_text(encoding="utf-8")) if SHOWN_PATH.exists() else []
    bad = set(args.codes) - set(shown)
    if bad:
        raise SystemExit(f"Mã không có trên lưới gần nhất: {sorted(bad)}")
    review = load_json(REVIEW_PATH)
    review["reviewed"] = sorted(set(review.get("reviewed", [])) | set(shown))
    review["rejected"] = sorted(set(review.get("rejected", [])) | set(args.codes))
    REVIEW_PATH.write_text(json.dumps(review, indent=1), encoding="utf-8")
    print(f"đã xem {len(review['reviewed'])}, loại {len(review['rejected'])}, "
          f"dùng {len(review['reviewed']) - len(review['rejected'])}")


def unknown_categories():
    """Danh mục Commons của các địa danh trong tập ảnh lạ (unknown_sources.jsonl)."""
    return {r["category"] for r in load_jsonl(DATA / "metadata" / "unknown_sources.jsonl")}


def accepted_background():
    """[(Path, place_id)] ảnh lớp nền đã xem, không bị loại, và KHÔNG thuộc danh
    mục của tập ảnh lạ (26/9: "Sacred Heart Church" là Nhà thờ Chợ Quán của
    unknown_test — lớp nền chứa nó sẽ làm rò rỉ tập Test). V5.34: bỏ nơi trong EXCLUDED."""
    review = load_json(REVIEW_PATH)
    ok = set(review.get("reviewed", [])) - set(review.get("rejected", []))
    banned = unknown_categories()
    return [(ROOT / r["file"], r["place_id"]) for r in load_jsonl(MANIFEST)
            if r["code"] in ok and r["category"] not in banned and r["place_id"] not in EXCLUDED
            and (ROOT / r["file"]).exists()]


def main():
    ap = argparse.ArgumentParser(description="Ảnh lớp nền (công trình TP.HCM khác) cho nhận diện tập mở.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--per", type=int, default=6, help="Số ảnh mỗi công trình")
    c.add_argument("--only", default="", help="(V5.23) id công trình, cách nhau dấu phẩy")
    sub.add_parser("sheets")
    v = sub.add_parser("review")
    v.add_argument("codes", nargs="*")
    args = ap.parse_args()
    {"collect": cmd_collect, "sheets": cmd_sheets, "review": cmd_review}[args.cmd](args)


if __name__ == "__main__":
    main()

"""
collect_commons_category.py — Thu ảnh theo DANH MỤC Commons chính thức (V5.9).

Vì sao thay bộ thu thập cũ: auto_collect_* tìm ảnh bằng tìm kiếm TOÀN VĂN trên
Commons (generator=search) nên kéo về mọi ảnh có mô tả chứa từ khoá — kiểm tra
25/9 thấy 56 ảnh sai nhãn (cáp quang ở Berlin trong "Bảo tàng Áo dài", ảnh chụp
ở Anh trong "Cầu Ánh Sao"...). Bộ cũ còn dùng CLIP để lọc ảnh, tức dữ liệu được
chọn bởi chính mô hình đang được đánh giá. Bộ này:
  - chỉ lấy file trong danh mục Commons của địa danh (Wikidata P373) và các danh
    mục con được liệt kê TƯỜNG MINH (include_subcats trong commons_categories.json)
  - KHÔNG dùng CLIP hay mô hình nào để chọn ảnh
  - tải vào vqa_dataset/data/_staging/ — người xem lưới ảnh rồi mới đưa vào dataset
  - bỏ file có mặt ở danh mục của từ 2 địa danh trở lên (nhãn mơ hồ) và file đã
    có trong dataset (so theo tên file Commons)

Các bước:
  python scripts/collect_commons_category.py collect [--target 50]
  python scripts/collect_commons_category.py sheets --new-only   (lưới ảnh: _staging/_sheets/)
  python scripts/collect_commons_category.py review <landmark_id> [mã bị loại ...]
  (lặp collect -> sheets -> review: collect tự tải bù phần bị loại)
  python scripts/collect_commons_category.py promote

Loại ảnh khi xem: không nhận ra địa danh (cận cảnh đồ vật/hiện vật, chân dung,
logo, tài liệu), chủ thể là địa danh KHÁC trong tập 50, và ảnh gần như trùng
cảnh nhau (giữ vài tấm) — ảnh cùng cảnh rơi vào cả Reference lẫn Test sẽ làm
độ chính xác cao giả. Kết quả xem lưu ở _staging/reviewed.json và
_staging/staging_reject.json.
Mỗi địa danh nhận tối đa (target − số ảnh sạch đang có) ảnh; "sạch" = không nằm
trong metadata/label_review.json. Sau promote: cách ly ảnh trong label_review.json
rồi chạy lại scripts/prepare_experiment.py.
"""

import argparse
import hashlib
import html
import json
import math
import random
import re
import sys
import time
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from urllib.parse import quote

import requests
from PIL import Image, ImageDraw

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "vqa_dataset" / "data"
IMAGES = DATA / "images"
META = DATA / "metadata"
STAGING = DATA / "_staging"
SHEETS = STAGING / "_sheets"
MANIFEST = STAGING / "manifest.jsonl"
REJECT_PATH = STAGING / "staging_reject.json"   # {lid: [mã bị loại]}
REVIEWED_PATH = STAGING / "reviewed.json"       # {lid: [mã đã xem]}
SHOWN_PATH = SHEETS / "shown.json"              # {lid: [mã trên lưới vẽ gần nhất]}
CATS_PATH = META / "commons_categories.json"
LABEL_REVIEW = META / "label_review.json"
SOURCE_LOG = META / "image_sources.jsonl"

API = "https://commons.wikimedia.org/w/api.php"
SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "TDTU-VQA-CommonsCategoryCollector/1.0 (student project)"})
VALID_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
# Cỡ thumbnail CHUẨN của Wikimedia (đã có sẵn trong cache). Cỡ lạ như 1024 buộc
# máy chủ render mới từng ảnh -> bị 429 gắt (25/9: vài ảnh mỗi 3 phút).
THUMB_WIDTH = 960
MIN_SIDE = 400
SEED = 20260925


# ----------------------------------------------------------------------
def get(params, url=API, raw=False):
    for attempt in range(6):
        r = SESSION.get(url, params=None if raw else {**params, "format": "json"}, timeout=60)
        if r.status_code == 429:
            retry_after = r.headers.get("Retry-After", "")
            wait = int(retry_after) if retry_after.isdigit() else 3 * 2 ** attempt
            print(f"    [429] chờ {wait}s...", flush=True)
            time.sleep(wait)
            continue
        r.raise_for_status()
        time.sleep(0.5 if not raw else 1.0)
        return r if raw else r.json()
    raise RuntimeError("Vẫn bị giới hạn tốc độ sau nhiều lần thử")


def category_files(cat):
    titles, cont = [], {}
    while True:
        d = get({"action": "query", "list": "categorymembers", "cmtitle": f"Category:{cat}",
                 "cmtype": "file", "cmlimit": 500, **cont})
        titles += [m["title"] for m in d["query"]["categorymembers"]]
        if "continue" not in d:
            return titles
        cont = d["continue"]


def image_infos(titles):
    out = {}
    # V5.34: chia lô theo độ dài URL — 50 tên file tiếng Việt dài vượt giới hạn (414 URI Too Long)
    batches, cur, size = [], [], 0
    for t in titles:
        n = len(quote(t)) + 3
        if cur and (len(cur) == 50 or size + n > 4000):
            batches.append(cur)
            cur, size = [], 0
        cur.append(t)
        size += n
    if cur:
        batches.append(cur)
    for batch in batches:
        d = get({"action": "query", "titles": "|".join(batch), "prop": "imageinfo",
                 "iiprop": "url|size|mime|sha1|extmetadata", "iiurlwidth": THUMB_WIDTH,
                 "iiextmetadatafilter": "LicenseShortName|LicenseUrl|Artist|ImageDescription"})
        for pg in d["query"]["pages"].values():
            if pg.get("imageinfo"):
                out[pg["title"]] = {**pg["imageinfo"][0], "pageid": pg.get("pageid")}
    return out


def strip_html(s):
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", s or ""))).strip()


def meta_value(info, key):
    return strip_html((info.get("extmetadata", {}).get(key) or {}).get("value", ""))


def load_jsonl(path):
    rows = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except Exception:
                    pass
    return rows


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def load_categories():
    return [r for r in json.loads(CATS_PATH.read_text(encoding="utf-8"))["landmarks"] if r.get("commons_category")]


def creator_tokens(s):
    """Tên tác giả -> tập từ (bỏ HTML, URL, phần "from <nơi>" kiểu Flickr, dấu tiếng Việt)."""
    import unicodedata
    s = re.sub(r"<[^>]+>|https?://\S+", " ", s or "")
    s = re.split(r"\bfrom\b", s, flags=re.I)[0]
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    return frozenset(t for t in re.findall(r"[a-z0-9]{2,}", s) if t not in {"user", "talk", "own", "work"})


def test_creators():
    """V5.29: {landmark_id: [tập từ tên tác giả của từng ảnh TEST]} — ảnh mới cùng tác giả với ảnh Test
    của cùng địa danh thường là cùng buổi chụp -> vào Reference làm Test dễ giả (V5.18: Gary Todd)."""
    split_path = DATA / "metadata" / "split_manifest.json"
    if not split_path.exists():
        return {}
    by_file = {r.get("local_file", "").replace("\\", "/"): r.get("creator", "") for r in load_jsonl(SOURCE_LOG)}
    split = json.loads(split_path.read_text(encoding="utf-8"))["classes"]
    return {lid: [t for t in (creator_tokens(by_file.get(f, "")) for f in c.get("test", [])) if t]
            for lid, c in split.items()}


def same_creator(tokens, test_sets):
    return bool(tokens) and any(tokens <= t or t <= tokens for t in test_sets)


def mislabeled_files():
    if not LABEL_REVIEW.exists():
        return set()
    return {r["file"] for r in json.loads(LABEL_REVIEW.read_text(encoding="utf-8"))["images"]}


def clean_count(lid, bad):
    folder = IMAGES / lid
    if not folder.exists():
        return 0
    return sum(1 for p in folder.iterdir()
               if p.suffix.lower() in VALID_EXT
               and str(p.relative_to(ROOT)).replace("\\", "/") not in bad)


# ----------------------------------------------------------------------
def cmd_collect(args):
    cats = load_categories()
    if args.only:
        keep = set(args.only.split(","))
        cats = [r for r in cats if r["id"] in keep]
    bad = mislabeled_files()
    known_titles = {("File:" + r["title"]) if not str(r.get("title", "")).startswith("File:") else r["title"]
                    for r in load_jsonl(SOURCE_LOG) if r.get("title")}
    staged = {r["title"]: r for r in load_jsonl(MANIFEST)}

    # 1) Ứng viên cho MỌI địa danh trước, để phát hiện file thuộc nhiều địa danh
    print("Liệt kê file trong danh mục...")
    cand = {}
    for r in load_categories():
        sources = [r["commons_category"]] + r.get("include_subcats", [])
        cand[r["id"]] = {src: [t for t in category_files(src) if t.lower().endswith((".jpg", ".jpeg"))]
                         for src in sources}
    owners = {}
    for lid, by_src in cand.items():
        for titles in by_src.values():
            for t in titles:
                owners.setdefault(t, set()).add(lid)
    shared = {t for t, o in owners.items() if len(o) > 1}
    print(f"  {len(owners)} file JPEG, {len(shared)} file thuộc từ 2 địa danh trở lên -> bỏ")

    rejected, reviewed = load_json(REJECT_PATH), load_json(REVIEWED_PATH)
    tcre = test_creators()
    STAGING.mkdir(parents=True, exist_ok=True)
    with MANIFEST.open("a", encoding="utf-8") as mf:
        for r in cats:
            lid = r["id"]
            have = clean_count(lid, bad)
            need = max(0, args.target - have)
            # Chỉ ảnh CÒN trong _staging/ — ảnh đã promote đã được tính trong "have"
            # (26/9: tính cả ảnh đã promote làm tải thiếu một nửa khi nâng mục tiêu)
            codes = [s["code"] for s in staged.values()
                     if s["landmark_id"] == lid and (ROOT / s["staged_file"]).exists()]
            kept = [c for c in codes if c in reviewed.get(lid, []) and c not in rejected.get(lid, [])]
            pending = [c for c in codes if c not in reviewed.get(lid, [])]
            # Tải bù sau khi xem: chỉ tải dư cho phần còn thiếu sau khi trừ ảnh đã giữ
            want = math.ceil(max(0, need - len(kept)) * args.overfetch) - len(pending)
            print(f"\n[{lid}] sạch hiện có {have}, cần {need}, đã giữ {len(kept)}, chờ xem {len(pending)}", flush=True)
            if want <= 0:
                continue

            # Xen kẽ các nguồn (danh mục chính, từng danh mục con) sau khi xáo
            # trộn cố định, để một danh mục con lớn không chiếm hết chỗ.
            rng = random.Random(SEED + int(hashlib.md5(lid.encode()).hexdigest()[:8], 16))
            queues = []
            for src, titles in cand[lid].items():
                pool = [t for t in titles if t not in shared and t not in known_titles and t not in staged]
                rng.shuffle(pool)
                queues.append([(src, t) for t in pool])
            order = []
            while any(queues):
                for q in queues:
                    if q:
                        order.append(q.pop(0))

            got, seen_sha1, skip_creator = 0, {s.get("sha1") for s in staged.values()}, 0
            for i in range(0, len(order), 50):
                if got >= want:
                    break
                chunk = order[i:i + 50]
                try:
                    infos = image_infos([t for _, t in chunk])
                except Exception as exc:  # một lô lỗi không làm hỏng cả lần tải
                    print(f"    bỏ lô {i}: {exc}"[:200], flush=True)
                    continue
                for src, title in chunk:
                    if got >= want:
                        break
                    info = infos.get(title)
                    if not info or info.get("mime") != "image/jpeg" or info.get("sha1") in seen_sha1:
                        continue
                    if min(info.get("width", 0), info.get("height", 0)) < MIN_SIDE:
                        continue
                    if same_creator(creator_tokens(meta_value(info, "Artist")), tcre.get(lid, [])):
                        skip_creator += 1  # V5.29: cùng tác giả với ảnh Test của địa danh này
                        continue
                    try:
                        content = get(None, url=info.get("thumburl") or info["url"], raw=True).content
                        Image.open(BytesIO(content)).convert("RGB")
                    except Exception as exc:
                        print(f"    bỏ {title}: {exc}")
                        continue
                    code = info["sha1"][:10]
                    dest = STAGING / lid / f"{code}.jpg"
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(content)
                    row = {
                        "landmark_id": lid, "landmark": r["landmark"], "code": code,
                        "staged_file": str(dest.relative_to(ROOT)).replace("\\", "/"),
                        "title": title, "category": src, "sha1": info["sha1"], "pageid": info.get("pageid"),
                        "source_url": info.get("descriptionurl", ""), "image_url": info.get("thumburl") or info["url"],
                        "creator": meta_value(info, "Artist"), "license": meta_value(info, "LicenseShortName"),
                        "license_url": meta_value(info, "LicenseUrl"),
                        "description": meta_value(info, "ImageDescription")[:500],
                        "downloaded_at": datetime.now(timezone.utc).isoformat(),
                    }
                    mf.write(json.dumps(row, ensure_ascii=False) + "\n")
                    mf.flush()
                    staged[title] = row
                    seen_sha1.add(info["sha1"])
                    got += 1
            print(f"    tải {got} ảnh" + ("" if got >= want else f" (hết ứng viên, thiếu {want - got})")
                  + (f" · bỏ {skip_creator} ảnh cùng tác giả với ảnh Test" if skip_creator else ""), flush=True)
    print("\nXong. Bước tiếp: python scripts/collect_commons_category.py sheets")


def cmd_review(args):
    """Ghi kết quả xem lưới ảnh: mọi ảnh ĐANG HIỆN trên lưới (chưa xem) của địa
    danh được đánh dấu đã xem; các mã liệt kê bị loại."""
    rejected, reviewed = load_json(REJECT_PATH), load_json(REVIEWED_PATH)
    # Chỉ đánh dấu ảnh ĐÃ HIỆN trên lưới lần vẽ gần nhất — collect có thể đang
    # tải thêm ảnh cho địa danh này mà người xem chưa thấy
    shown = load_json(SHOWN_PATH)
    if args.landmark_id not in shown:
        raise SystemExit(f"{args.landmark_id} không có trên lưới gần nhất — chạy sheets trước")
    codes = shown[args.landmark_id]
    unknown = set(args.codes) - set(codes)
    if unknown:
        raise SystemExit(f"Mã không có trong staging của {args.landmark_id}: {sorted(unknown)}")
    rejected[args.landmark_id] = sorted(set(rejected.get(args.landmark_id, [])) | set(args.codes))
    reviewed[args.landmark_id] = sorted(set(reviewed.get(args.landmark_id, [])) | set(codes))
    REJECT_PATH.write_text(json.dumps(rejected, indent=1), encoding="utf-8")
    REVIEWED_PATH.write_text(json.dumps(reviewed, indent=1), encoding="utf-8")
    n_rev, n_rej = len(reviewed[args.landmark_id]), len(rejected[args.landmark_id])
    print(f"{args.landmark_id}: đã xem {n_rev}, loại {n_rej}, giữ {n_rev - n_rej}")


def cmd_sheets(args):
    rows = load_jsonl(MANIFEST)
    reviewed = load_json(REVIEWED_PATH) if args.new_only else {}
    SHEETS.mkdir(parents=True, exist_ok=True)
    for old in SHEETS.glob("*.jpg"):
        old.unlink()
    by_lid = {}
    for r in rows:
        if (ROOT / r["staged_file"]).exists() and r["code"] not in reviewed.get(r["landmark_id"], []):
            by_lid.setdefault(r["landmark_id"], []).append(r)
    W, H, COLS, PER = 300, 225, 5, 30
    n_sheets = 0
    for lid, items in by_lid.items():
        for s in range(0, len(items), PER):
            part = items[s:s + PER]
            rows_n = math.ceil(len(part) / COLS)
            sheet = Image.new("RGB", (COLS * W, 30 + rows_n * (H + 20)), "white")
            d = ImageDraw.Draw(sheet)
            # Font mặc định của PIL không có dấu tiếng Việt -> chỉ in mã địa danh
            d.text((6, 8), f"{lid}  ({s + 1}-{s + len(part)}/{len(items)})", fill="black")
            for i, r in enumerate(part):
                im = Image.open(ROOT / r["staged_file"]).convert("RGB")
                im.thumbnail((W - 6, H))
                x, y = (i % COLS) * W, 30 + (i // COLS) * (H + 20)
                sheet.paste(im, (x + 3, y + 18))
                d.text((x + 4, y + 3), r["code"], fill="black")
            sheet.save(SHEETS / f"{lid}_{s // PER + 1}.jpg", quality=80)
            n_sheets += 1
    SHOWN_PATH.write_text(json.dumps({lid: [r["code"] for r in items] for lid, items in by_lid.items()},
                                     indent=1), encoding="utf-8")
    print(f"{n_sheets} lưới ảnh -> {SHEETS}")


def cmd_promote(args):
    reject = load_json(Path(args.reject)) if args.reject else load_json(REJECT_PATH)
    reviewed = load_json(REVIEWED_PATH)
    bad = mislabeled_files()
    rows = [r for r in load_jsonl(MANIFEST) if (ROOT / r["staged_file"]).exists()]
    if args.only:  # V5.34: chỉ các địa danh này (staging còn ảnh đã giữ của địa danh khác)
        keep = set(args.only.split(","))
        rows = [r for r in rows if r["landmark_id"] in keep]
    by_lid = {}
    for r in rows:
        by_lid.setdefault(r["landmark_id"], []).append(r)
    promoted_total = 0
    with SOURCE_LOG.open("a", encoding="utf-8") as log:
        for lid, items in by_lid.items():
            rejected = set(reject.get(lid, []))
            need = max(0, args.target - clean_count(lid, bad))
            # Chỉ nhận ảnh ĐÃ XEM và không bị loại
            accepted = [r for r in items
                        if r["code"] in reviewed.get(lid, []) and r["code"] not in rejected][:need]
            folder = IMAGES / lid
            folder.mkdir(parents=True, exist_ok=True)
            nums = [int(p.name[:4]) for p in folder.iterdir() if p.name[:4].isdigit()]
            n = max(nums, default=0)
            for r in accepted:
                n += 1
                dest = folder / f"{n:04d}_commcat_{r['code']}.jpg"
                (ROOT / r["staged_file"]).replace(dest)
                log.write(json.dumps({
                    "landmark_id": lid, "landmark": r["landmark"],
                    "local_file": str(dest.relative_to(ROOT)).replace("\\", "/"),
                    "provider": "wikimedia", "provider_id": str(r.get("pageid") or ""),
                    "source_name": "wikimedia_commons_category",
                    "candidate_source": f"commons_category:{r['category']}",
                    "query": "", "title": r["title"].split("File:", 1)[-1],
                    "source_url": r["source_url"], "image_url": r["image_url"],
                    "creator": r["creator"], "creator_url": "", "license": r["license"],
                    "license_version": "", "license_url": r["license_url"], "description": r["description"],
                    "collector": "commons_category_v1", "downloaded_at": r["downloaded_at"],
                    "review_status": "visually_reviewed", "license_review_status": "from_commons_metadata",
                }, ensure_ascii=False) + "\n")
            promoted_total += len(accepted)
            print(f"{lid:<22} nhận {len(accepted):>3} (loại {len(rejected & {r['code'] for r in items})}, cần {need})")
    print(f"\nĐã đưa {promoted_total} ảnh vào dataset. Ảnh còn lại vẫn nằm trong {STAGING}.")
    print("Tiếp: cách ly ảnh trong label_review.json, rồi python scripts/prepare_experiment.py")


def main():
    ap = argparse.ArgumentParser(description="Thu ảnh theo danh mục Commons chính thức.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--target", type=int, default=50, help="Tổng số ảnh sạch mong muốn mỗi địa danh")
    c.add_argument("--overfetch", type=float, default=1.4, help="Tải dư để bù ảnh bị loại khi xem")
    c.add_argument("--only", default="", help="Chỉ các id này, cách nhau dấu phẩy")
    s = sub.add_parser("sheets")
    s.add_argument("--new-only", action="store_true", help="Chỉ vẽ ảnh chưa xem")
    v = sub.add_parser("review")
    v.add_argument("landmark_id")
    v.add_argument("codes", nargs="*", help="Mã ảnh bị loại (in trên lưới)")
    p = sub.add_parser("promote")
    p.add_argument("--reject", default="", help=f"Mặc định {REJECT_PATH.name} trong _staging/")
    p.add_argument("--target", type=int, default=50)
    p.add_argument("--only", default="", help="(V5.34) Chỉ các id này, cách nhau dấu phẩy")
    args = ap.parse_args()
    {"collect": cmd_collect, "sheets": cmd_sheets, "review": cmd_review, "promote": cmd_promote}[args.cmd](args)


if __name__ == "__main__":
    main()

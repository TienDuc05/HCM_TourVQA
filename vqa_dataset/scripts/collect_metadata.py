import sys as _sys
for _stream in (_sys.stdout, _sys.stderr):  # Windows cp1252 không in được tiếng Việt
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace") # type: ignore
    except Exception:
        pass

import glob
import json
import os
import time
import requests

WIKI_API = "https://vi.wikipedia.org/w/api.php"
HEADERS = {"User-Agent": "TDTU-VQA-Dataset/1.0 (student project; contact: n/a)"}
MAX_RETRIES = 5
BASE_DELAY = 3  # giây, tăng dần theo cấp số nhân mỗi lần retry

# Danh sách địa danh du lịch tại TP. Hồ Chí Minh:
# (id, tên tra cứu Wikipedia, quận/khu vực, nhóm loại hình, loại công trình cụ thể)
LANDMARKS = [
    ("dinhdoclap",   "Dinh Độc Lập",                  "Quận 1",    "Di tích lịch sử",     "Di tích lịch sử cấp quốc gia đặc biệt"),
    ("nhatho",       "Nhà thờ Đức Bà Sài Gòn",         "Quận 1",    "Kiến trúc tôn giáo",  "Nhà thờ Công giáo"),
    ("buudien",      "Bưu điện trung tâm Sài Gòn",     "Quận 1",    "Kiến trúc thời Pháp", "Công trình kiến trúc Pháp cổ"),
    ("chobenthanh",  "Chợ Bến Thành",                  "Quận 1",    "Chợ truyền thống",    "Biểu tượng thương mại thành phố"),
    ("nguyenhue",    "Phố đi bộ Nguyễn Huệ",           "Quận 1",    "Không gian công cộng","Phố đi bộ trung tâm"),
    ("nhahat",       "Nhà hát Thành phố Hồ Chí Minh",  "Quận 1",    "Kiến trúc thời Pháp", "Nhà hát opera cổ"),
    ("bennharong",   "Bến Nhà Rồng",                   "Quận 4",    "Di tích lịch sử",     "Bảo tàng Hồ Chí Minh"),
    ("baotangchungtich", "Bảo tàng Chứng tích Chiến tranh", "Quận 3", "Bảo tàng",           "Bảo tàng lịch sử chiến tranh"),
    ("landmark81",   "Landmark 81",                    "Bình Thạnh","Kiến trúc hiện đại",  "Toà nhà cao tầng biểu tượng"),
    ("bitexco",      "Bitexco Financial Tower",        "Quận 1",    "Kiến trúc hiện đại",  "Toà nhà văn phòng - Đài quan sát"),
    ("chuangochoang","Chùa Ngọc Hoàng",                "Quận 1",    "Kiến trúc tôn giáo",  "Chùa Đạo giáo cổ"),
    ("chuabathienhau","Chùa Bà Thiên Hậu",             "Quận 5",    "Kiến trúc tôn giáo",  "Chùa người Hoa cổ"),
    ("thaocamvien",  "Thảo Cầm Viên Sài Gòn",          "Quận 1",    "Công viên - Sở thú",  "Vườn thú và thực vật lâu đời"),
    ("diadaocuchi",  "Địa đạo Củ Chi",                 "Huyện Củ Chi", "Di tích lịch sử",  "Di tích lịch sử chiến tranh"),
    ("baotanglichsu","Bảo tàng Lịch sử Thành phố Hồ Chí Minh", "Quận 1", "Bảo tàng",        "Bảo tàng lịch sử - văn hoá"),
]

OUT_META = os.path.join(os.path.dirname(__file__), "..", "data", "metadata", "landmarks.json")
OUT_IMG_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "images")


def request_with_retry(params):
    """Gọi Wikipedia API, tự retry với backoff nếu bị 429 (rate limit)."""
    for attempt in range(1, MAX_RETRIES + 1):
        r = requests.get(WIKI_API, params=params, headers=HEADERS, timeout=15)
        if r.status_code == 429:
            wait = BASE_DELAY * (2 ** (attempt - 1))
            print(f"    [429] Bị giới hạn tốc độ, chờ {wait}s rồi thử lại ({attempt}/{MAX_RETRIES})...")
            time.sleep(wait)
            continue
        r.raise_for_status()
        return r
    raise RuntimeError(f"Vẫn bị 429 sau {MAX_RETRIES} lần thử — Wikipedia đang giới hạn IP của bạn, hãy đợi vài phút rồi chạy lại.")


def get_summary(title: str) -> str:
    """Lấy đoạn tóm tắt đầu bài viết Wikipedia (dùng làm mô tả ngắn)."""
    params = {
        "action": "query", "prop": "extracts", "exintro": True,
        "explaintext": True, "titles": title, "format": "json", "redirects": 1,
    }
    r = request_with_retry(params)
    pages = r.json()["query"]["pages"]
    page = next(iter(pages.values()))
    extract = page.get("extract", "")
    sentences = extract.split(". ")
    return ". ".join(sentences[:3]).strip()


def get_lead_image_url(title: str) -> str:
    """Lấy URL ảnh THUMBNAIL (không phải ảnh gốc full-size) của bài viết.
    Wikimedia giới hạn tốc độ tải ảnh gốc rất chặt và khuyến nghị dùng
    thumbnail cho các use-case như thế này — xem thông báo lỗi 429 gốc:
    "... instead use thumbnail images in sizes listed on https://w.wiki/GHai"
    Ảnh 500px là quá đủ cho việc huấn luyện VQA."""
    params = {
        "action": "query", "prop": "pageimages", "piprop": "thumbnail",
        "pithumbsize": 500, "titles": title, "format": "json", "redirects": 1,
    }
    r = request_with_retry(params)
    pages = r.json()["query"]["pages"]
    page = next(iter(pages.values()))
    thumb = page.get("thumbnail")
    return thumb["source"] if thumb else None


def download_image(url: str, dest_path: str):
    r = requests.get(url, headers=HEADERS, timeout=20)
    r.raise_for_status()
    with open(dest_path, "wb") as f:
        f.write(r.content)


def existing_image_for(lid: str):
    """Trả về tên file ảnh đã có sẵn trên đĩa cho id này (nếu có), để bỏ
    qua tải lại khi chạy script nhiều lần do bị rate-limit giữa chừng."""
    matches = glob.glob(os.path.join(OUT_IMG_DIR, f"{lid}.*"))
    return os.path.basename(matches[0]) if matches else None


def main():
    os.makedirs(OUT_IMG_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(OUT_META), exist_ok=True)

    # Đọc kết quả cũ (nếu có) để giữ lại mô tả đã lấy từ lần chạy trước.
    old_results = {}
    if os.path.exists(OUT_META):
        try:
            with open(OUT_META, "r", encoding="utf-8") as f:
                for item in json.load(f):
                    old_results[item["id"]] = item
        except Exception:
            pass

    results = []
    failed = []

    for lid, title, district, category_group, ltype in LANDMARKS:
        # Chỉ cần TÌM THẤY file ảnh trên đĩa (bất kể phần mở rộng hoa/thường)
        # là bỏ qua tải lại — không so sánh chuỗi tên file (dễ lệch hoa/thường
        # giữa các lần chạy, ví dụ "x.jpg" vs "x.JPG", khiến logic bỏ qua
        # không hoạt động và lãng phí quota gọi API không cần thiết).
        existing_img = existing_image_for(lid)
        if existing_img:
            print(f"[=] Bỏ qua '{title}' — đã có ảnh {existing_img} trên đĩa.")
            old_entry = old_results.get(lid, {})
            results.append({
                "id": lid, "landmark": title, "district": district,
                "category_group": category_group, "type": ltype,
                "description": old_entry.get("description", ""),
                "image_file": existing_img,
                "source": f"https://vi.wikipedia.org/wiki/{title.replace(' ', '_')}",
            })
            continue

        print(f"[+] Đang xử lý: {title}")
        try:
            desc = get_summary(title)
            time.sleep(2.5)  # nghỉ giữa 2 request để tránh bị rate-limit
            img_url = get_lead_image_url(title)
        except Exception as e:
            print(f"    Lỗi khi lấy dữ liệu cho '{title}': {e}")
            failed.append(title)
            continue

        img_filename = None
        if img_url:
            ext = os.path.splitext(img_url)[1].split("?")[0] or ".jpg"
            img_filename = f"{lid}{ext}"
            try:
                download_image(img_url, os.path.join(OUT_IMG_DIR, img_filename))
            except Exception as e:
                print(f"    Không tải được ảnh cho '{title}': {e}")
                img_filename = None
                failed.append(title)

        results.append({
            "id": lid,
            "landmark": title,
            "district": district,
            "category_group": category_group,
            "type": ltype,
            "description": desc,
            "image_file": img_filename,
            "source": f"https://vi.wikipedia.org/wiki/{title.replace(' ', '_')}",
        })

        time.sleep(3)  # nghỉ giữa các địa danh để tránh bị rate-limit

    with open(OUT_META, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\nHoàn tất. Đã lưu metadata cho {len(results)}/{len(LANDMARKS)} địa danh vào {OUT_META}")
    if failed:
        print(f"\n[CẢNH BÁO] {len(failed)} địa danh chưa lấy được dữ liệu: {failed}")
        print("Chạy lại script này (python collect_metadata.py) để thử tải nốt phần còn thiếu —")
        print("các địa danh đã thành công sẽ được giữ nguyên, không tải lại.")


if __name__ == "__main__":
    # V5.25: script này GHI ĐÈ landmarks.json (mô tả 50 địa danh) — dữ liệu đã soạn tay / sửa nhiều lần sau đó (README).
    # Dự án không có git: chạy nhầm là mất. Chỉ chạy khi cố ý, sau khi sao lưu.
    import os as _os
    if _os.environ.get("HCM_ALLOW_DATA_REWRITE") != "1":
        print("[DỪNG] Script này ghi đè landmarks.json (mô tả 50 địa danh) (dữ liệu hiện hành, đã sửa tay sau khi\n"
            "script được viết). Sao lưu trước, rồi đặt HCM_ALLOW_DATA_REWRITE=1 nếu thật sự muốn chạy.")
        raise SystemExit(2)
    main()


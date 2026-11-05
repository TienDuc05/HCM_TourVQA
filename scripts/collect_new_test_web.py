import argparse
import hashlib
import io
import json
import re
import sys
import time
import unicodedata
from datetime import datetime
from html import unescape
from pathlib import Path
from urllib.parse import urljoin, urlparse
from urllib.robotparser import RobotFileParser

for _stream in (sys.stdout, sys.stderr):
    try:
        if isinstance(_stream, io.TextIOWrapper):
            _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import requests
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from audit_duplicates import dhash

META = ROOT / "vqa_dataset" / "data" / "metadata"
NEW_TEST = ROOT / "vqa_dataset" / "data" / "new_test"
MANIFEST = ROOT / "artifacts" / "new_test_sources.jsonl"
DATASET_DIRS = [ROOT / "vqa_dataset" / "data" / d for d in ("images", "background", "unknown_validation", "unknown_test")]
API = "https://api.openverse.org/v1/images/"
UA = {"User-Agent": "HCM-TourVQA-thesis/1.0 (evaluation set, read-only)"}
GENERIC = {"saigon", "ho", "chi", "minh", "city", "hcmc", "vietnam", "viet", "nam", "the", "of", "in", "and"}
PER_LANDMARK = 3
MIN_SIDE = 500
MAX_SIDE = 1600
DUP_HAMMING = 4
MAX_QUERIES = 3
RULE = ("openverse source=flickr, q=english_alias then unaccented name/aliases (at most 3 queries) until full, API order; "
        "title/tags contain an alias or every distinctive word of english_alias; 1 photo per creator per landmark; "
        "not in image_sources.jsonl; dHash > 4 from dataset and picks; short side >= 500 px; at most 3 per landmark")

OFFICIAL_SITES = {
    "suoitien": "https://suoitien.vn/",
    "damsen": "https://damsenpark.vn/",
    "thaocamvien": "https://saigonzoo.vn/",
    "baotangtphcm": "https://hcmc-museum.edu.vn/",
    "baotangtonducthang": "https://baotangtonducthang.vn/",
    "baotanglichsu": "http://www.baotanglichsutphcm.com.vn/",
    "diadaocuchi": "http://diadaocuchi.com.vn/",
    "chuaxaloi": "https://chuaxaloi.vn/",
    "rungsaccangio": "https://cangiotourist.com.vn/",
    "landmark81": "https://vincom.com.vn/vincom-center-landmark-81/gioi-thieu",
    "bitexco": "http://www.bitexcofinancialtower.com/",
    "khachsanrex": "https://www.rexhotelsaigon.com/",
    "khachsancontinental": "https://continentalsaigon.com/",
    "khachsancaravelle": "https://www.caravellehotel.com/",
}
OFFICIAL_UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) HCM-TourVQA-thesis/1.0 (evaluation set, read-only)"}
SUBPAGE_HINT = re.compile(r"gioi-thieu|thu-vien|hinh-anh|gallery|photo|album|about|tham-quan|kham-pha|kien-truc|lich-su", re.I)
SKIP_IMAGE = re.compile(r"logo|icon|favicon|avatar|flag|sprite|qr|placeholder|loading|button|partner|payment|"
                        r"facebook|zalo|youtube|tripadvisor|award|certificate|map", re.I)
MAX_SUBPAGES = 4
MAX_ASPECT = 2.2
MAX_TRIES = 40
OFFICIAL_POOL = 10
OFFICIAL_RULE = ("official site of the landmark: home page then up to 4 same-site pages whose link mentions "
                 "gioi-thieu/thu-vien/hinh-anh/gallery/photo/album/about/tham-quan/kham-pha/kien-truc/lich-su; "
                 "img/srcset/og:image/inline background in page order; robots.txt respected; skip logo/icon/banner-like "
                 "names; short side >= 500 px, aspect <= 2.2; dHash > 4 from dataset and picks; save up to 10 "
                 "candidates in page order, then after the label check keep the first passing ones to fill 3 per landmark")


def norm(text):
    text = unicodedata.normalize("NFD", str(text or "")).replace("đ", "d").replace("Đ", "D")
    text = "".join(c for c in text if unicodedata.category(c) != "Mn").lower()
    return " ".join(re.findall(r"[a-z0-9]+", text))


def get_json(params, tries=4):
    for attempt in range(tries):
        try:
            r = requests.get(API, params=params, headers=UA, timeout=120)
            if r.status_code == 200:
                return r.json()
        except (requests.RequestException, ValueError):
            pass
        time.sleep(15 * (attempt + 1))
    return None


def matches(result, phrases, required):
    tags = " ".join(t.get("name", "") for t in result.get("tags") or [] if isinstance(t, dict))
    text = f" {norm(result.get('title'))} {norm(tags)} "
    words = set(text.split())
    return any(f" {p} " in text for p in phrases) or (bool(required) and required <= words)


def dataset_hashes():
    hashes = []
    for folder in DATASET_DIRS:
        for p in folder.rglob("*"):
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
                try:
                    hashes.append(dhash(p))
                except OSError:
                    continue
    return hashes


def is_duplicate(h, hashes):
    return any(bin(h ^ other).count("1") <= DUP_HAMMING for other in hashes)


def save_image(raw, dest, hashes, picked_hashes, max_aspect=None):
    try:
        im = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
    except Exception:
        return False
    if min(im.size) < MIN_SIDE or (max_aspect and max(im.size) / min(im.size) > max_aspect):
        return False
    im.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
    im.save(dest, "JPEG", quality=90)
    h = dhash(dest)
    if is_duplicate(h, hashes) or is_duplicate(h, picked_hashes):
        dest.unlink()
        return False
    picked_hashes.append(h)
    return True


def append_manifest(row):
    with MANIFEST.open("a", encoding="utf-8") as f:
        f.write(json.dumps({**row, "collected_at": datetime.now().isoformat(timespec="seconds")}, ensure_ascii=False) + "\n")


def collect_openverse(lm, aliases, have, folder, ctx, fallback_only):
    phrases = {norm(a) for a in aliases.get(lm["id"], []) + [lm["landmark"], lm["english_alias"]] if len(norm(a)) >= 6}
    required = {w for w in norm(lm["english_alias"]).split() if w not in GENERIC}
    queries = [lm["english_alias"]]
    for name in [lm["landmark"]] + aliases.get(lm["id"], []):
        q = " ".join(w.capitalize() for w in norm(name).split())
        if len(q) >= 6 and q.lower() not in {x.lower() for x in queries}:
            queries.append(q)
    queries = queries[1 if fallback_only else 0:MAX_QUERIES]
    creators, added = set(), 0
    for query in queries:
        if have + added >= PER_LANDMARK:
            break
        data = get_json({"q": query, "page_size": 20, "source": "flickr"})
        if data is None:
            print(f"  {lm['id']}: Openverse không trả lời với '{query}'")
            continue
        for res in data.get("results", []):
            if have + added >= PER_LANDMARK:
                break
            creator = res.get("creator") or ""
            landing = res.get("foreign_landing_url") or ""
            if (creator in creators or landing in ctx["used_urls"] or res.get("url") in ctx["used_urls"]
                    or res.get("id") in ctx["seen"]):
                continue
            if not matches(res, phrases, required):
                continue
            dest = folder / f"ov_{res['id'][:12]}.jpg"
            if dest.exists():
                continue
            try:
                raw = requests.get(res["url"], headers=UA, timeout=60).content
            except requests.RequestException:
                continue
            if not save_image(raw, dest, ctx["hashes"], ctx["picked"]):
                continue
            creators.add(creator)
            added += 1
            append_manifest({"landmark_id": lm["id"], "file": dest.relative_to(ROOT).as_posix(),
                             "openverse_id": res["id"], "title": res.get("title"), "creator": creator,
                             "license": res.get("license"), "license_version": res.get("license_version"),
                             "landing_url": landing, "query": query, "rule": RULE})
        time.sleep(2)
    return added


def fetch_html(url, tries=3):
    for attempt in range(tries):
        try:
            r = requests.get(url, headers=OFFICIAL_UA, timeout=40)
        except requests.RequestException:
            time.sleep(10 * (attempt + 1))
            continue
        if r.status_code != 200 or "html" not in r.headers.get("content-type", ""):
            return None
        if r.encoding in (None, "ISO-8859-1"):
            r.encoding = r.apparent_encoding
        return r.text
    return None


def robots_for(url):
    parts = urlparse(url)
    rp = RobotFileParser()
    try:
        r = requests.get(f"{parts.scheme}://{parts.netloc}/robots.txt", headers=OFFICIAL_UA, timeout=20)
        rp.parse(r.text.splitlines() if r.status_code == 200 else [])
    except requests.RequestException:
        rp.parse([])
    return rp


def page_images(html, base):
    found = []
    for m in re.finditer(r"<meta[^>]+property=[\"']og:image[\"'][^>]+content=[\"']([^\"']+)", html, re.I):
        found.append(m.group(1))
    for tag in re.finditer(r"<img\b[^>]*>", html, re.I):
        attrs = dict((k.lower(), v) for k, v in re.findall(r"([\w-]+)\s*=\s*[\"']([^\"']*)[\"']", tag.group(0)))
        srcset = attrs.get("data-srcset") or attrs.get("srcset")
        if srcset:
            found.append(srcset.split(",")[-1].strip().split(" ")[0])
        found += [attrs[k] for k in ("data-lazy-src", "data-src", "data-original", "src") if attrs.get(k)]
    found += re.findall(r"url\(\s*[\"']?([^\"')]+\.(?:jpe?g|png|webp))", html, re.I)
    out = []
    for src in found:
        u = urljoin(base, unescape(src.strip()))
        if (u.startswith("http") and re.search(r"\.(?:jpe?g|png|webp)(?:$|\?)", urlparse(u).path + "?", re.I)
                and not SKIP_IMAGE.search(urlparse(u).path) and u not in out):
            out.append(u)
    return out


def subpages(html, base):
    host = urlparse(base).netloc
    links = []
    for href in re.findall(r"<a\b[^>]+href=[\"']([^\"'#]+)", html, re.I):
        u = urljoin(base, unescape(href))
        if urlparse(u).netloc == host and SUBPAGE_HINT.search(urlparse(u).path) and u not in links and u != base:
            links.append(u)
    return links[:MAX_SUBPAGES]


def collect_official(lm, have, folder, ctx):
    home = OFFICIAL_SITES.get(lm["id"])
    if not home:
        return 0
    rp = robots_for(home)
    html = fetch_html(home) if rp.can_fetch(OFFICIAL_UA["User-Agent"], home) else None
    if html is None:
        print(f"  {lm['id']}: không đọc được {home}")
        return 0
    pages = [(home, html)]
    for link in subpages(html, home):
        if rp.can_fetch(OFFICIAL_UA["User-Agent"], link):
            sub = fetch_html(link)
            if sub:
                pages.append((link, sub))
        time.sleep(1)
    added, tries = 0, 0
    for page_url, page_html in pages:
        for img_url in page_images(page_html, page_url):
            if added >= OFFICIAL_POOL or tries >= MAX_TRIES:
                return added
            if img_url in ctx["seen"] or img_url in ctx["used_urls"]:
                continue
            dest = folder / f"os_{hashlib.sha1(img_url.encode()).hexdigest()[:12]}.jpg"
            if dest.exists():
                continue
            tries += 1
            try:
                raw = requests.get(img_url, headers=OFFICIAL_UA, timeout=60).content
            except requests.RequestException:
                continue
            if not save_image(raw, dest, ctx["hashes"], ctx["picked"], MAX_ASPECT):
                continue
            ctx["seen"].add(img_url)
            added += 1
            append_manifest({"landmark_id": lm["id"], "file": dest.relative_to(ROOT).as_posix(),
                             "source": "official_site", "page_url": page_url, "image_url": img_url,
                             "license": "official site, all rights reserved; local evaluation only, not redistributed",
                             "rule": OFFICIAL_RULE})
            time.sleep(1)
    return added


def main():
    ap = argparse.ArgumentParser(description="Lấy ảnh Flickr CC (qua Openverse) hoặc ảnh trang chính thức làm tập Test mới theo quy tắc cố định.")
    ap.add_argument("--only", nargs="*", default=None, help="chỉ các mã địa danh này")
    ap.add_argument("--keep-awake", action="store_true")
    ap.add_argument("--fallback-only", action="store_true", help="bỏ truy vấn english_alias (đã chạy ở lượt trước)")
    ap.add_argument("--official", action="store_true", help="lấy từ trang chính thức của địa danh thay cho Openverse")
    args = ap.parse_args()
    if args.keep_awake and sys.platform == "win32":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)

    landmarks = json.loads((META / "landmarks.json").read_text(encoding="utf-8"))
    aliases = json.loads((META / "landmark_aliases.json").read_text(encoding="utf-8")).get("aliases", {})
    used_urls = set()
    for line in (META / "image_sources.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            used_urls |= {str(row.get(k)) for k in ("source_url", "image_url") if row.get(k)}
    seen = set()
    if MANIFEST.exists():
        for line in MANIFEST.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                seen |= {str(row.get(k)) for k in ("openverse_id", "image_url") if row.get(k)}
    print("Đang tính dHash ảnh dataset ...")
    ctx = {"used_urls": used_urls, "seen": seen, "hashes": dataset_hashes(),
           "picked": [dhash(p) for p in NEW_TEST.rglob("*.jpg")]}

    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    for lm in landmarks:
        if args.only and lm["id"] not in args.only:
            continue
        if args.official and lm["id"] not in OFFICIAL_SITES:
            continue
        folder = NEW_TEST / lm["id"]
        folder.mkdir(parents=True, exist_ok=True)
        have = len(list(folder.glob("*.jpg")))
        if have >= PER_LANDMARK:
            continue
        if args.official:
            added = collect_official(lm, have, folder, ctx)
        else:
            added = collect_openverse(lm, aliases, have, folder, ctx, args.fallback_only)
        total += added
        note = f"{added} ứng viên, chờ kiểm nhãn" if args.official else f"có {have + added}/{PER_LANDMARK}"
        print(f"  {lm['id']}: +{added} ({note})", flush=True)
    print(f"Xong: thêm {total} ảnh -> {NEW_TEST.relative_to(ROOT).as_posix()}, nguồn ghi ở {MANIFEST.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()

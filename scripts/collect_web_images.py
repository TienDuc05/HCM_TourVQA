"""
collect_web_images.py — Ảnh cho các địa danh Commons KHÔNG có ảnh (V5.16, 27/9).

Nguồn, theo thứ tự ưu tiên:
  1. Ảnh giấy phép mở (Flickr CC qua Openverse, Wikimedia) — ghi giấy phép gốc.
  2. Ảnh minh hoạ trong bài báo / trang chính thức của địa danh — bản quyền thuộc
     tác giả/toà soạn: CHỈ dùng nội bộ cho nghiên cứu (license = "research-only"),
     KHÔNG phân phối lại cùng dataset. Ghi URL trang nguồn để trích dẫn.
Không dùng mô hình nào để chọn ảnh: người xem lưới ảnh rồi loại ảnh sai.

    python scripts/collect_web_images.py add <candidates.json>   # [{landmark_id, image_url, page_url, license, creator, title}]
        (V5.18: image_url có thể là đường dẫn file trên máy — ảnh tự chụp, ghi license "own")
    python scripts/collect_web_images.py sheets
    python scripts/collect_web_images.py review <landmark_id> <mã bị loại ...>
    python scripts/collect_web_images.py promote
Sau promote: python scripts/audit_duplicates.py && python scripts/prepare_experiment.py --skip-unknown-download
"""

import argparse
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path

import requests
from PIL import Image, ImageDraw

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "vqa_dataset" / "data"
IMAGES = DATA / "images"
STAGING = DATA / "_staging_web"
MANIFEST = STAGING / "manifest.jsonl"
REVIEW = STAGING / "review.json"          # {lid: {"reviewed": [...], "rejected": [...]}}
SHEETS = STAGING / "_sheets"
SOURCE_LOG = DATA / "metadata" / "image_sources.jsonl"
HEADERS = {"User-Agent": "Mozilla/5.0 (TDTU-VQA student project; research use)"}
MIN_SIDE = 400


def load_jsonl(p):
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()] if p.exists() else []


def load_review():
    return json.loads(REVIEW.read_text(encoding="utf-8")) if REVIEW.exists() else {}


def cmd_add(args):
    cands = json.loads(Path(args.candidates).read_text(encoding="utf-8"))
    rows = load_jsonl(MANIFEST)
    have_url = {r["image_url"] for r in rows}
    have_sha = {r["sha1"] for r in rows}
    STAGING.mkdir(parents=True, exist_ok=True)
    added = 0
    with MANIFEST.open("a", encoding="utf-8") as mf:
        for c in cands:
            if c["image_url"] in have_url:
                continue
            try:
                local = Path(c["image_url"])
                if local.is_file():  # ảnh tự chụp: image_url là đường dẫn file trên máy
                    content = local.read_bytes()
                else:
                    r = requests.get(c["image_url"], headers=HEADERS, timeout=40)
                    r.raise_for_status()
                    content = r.content
                img = Image.open(BytesIO(content)).convert("RGB")
            except Exception as exc:
                print(f"  bỏ {c['image_url'][:80]}: {exc}"[:160])
                continue
            if min(img.size) < MIN_SIDE:
                print(f"  bỏ (nhỏ {img.size}) {c['image_url'][:80]}")
                continue
            sha = hashlib.sha1(content).hexdigest()
            if sha in have_sha:
                continue
            code = sha[:10]
            dest = STAGING / c["landmark_id"] / f"{code}.jpg"
            dest.parent.mkdir(parents=True, exist_ok=True)
            img.thumbnail((1280, 1280))
            img.save(dest, quality=92)
            row = {**c, "code": code, "sha1": sha, "staged_file": str(dest.relative_to(ROOT)).replace("\\", "/"),
                   "downloaded_at": datetime.now(timezone.utc).isoformat()}
            mf.write(json.dumps(row, ensure_ascii=False) + "\n")
            mf.flush()
            have_url.add(c["image_url"]); have_sha.add(sha)
            added += 1
    print(f"Đã tải {added} ảnh vào {STAGING}")


def cmd_sheets(args):
    rev = load_review()
    rows = [r for r in load_jsonl(MANIFEST) if (ROOT / r["staged_file"]).exists()
            and r["code"] not in rev.get(r["landmark_id"], {}).get("reviewed", [])]
    SHEETS.mkdir(parents=True, exist_ok=True)
    for old in SHEETS.glob("*.jpg"):
        old.unlink()
    by = {}
    for r in rows:
        by.setdefault(r["landmark_id"], []).append(r)
    W, H, COLS = 300, 225, 5
    for lid, items in by.items():
        sheet = Image.new("RGB", (COLS * W, 30 + math.ceil(len(items) / COLS) * (H + 20)), "white")
        d = ImageDraw.Draw(sheet)
        d.text((6, 8), f"{lid} ({len(items)})", fill="black")
        for i, r in enumerate(items):
            im = Image.open(ROOT / r["staged_file"]).convert("RGB")
            im.thumbnail((W - 6, H))
            x, y = (i % COLS) * W, 30 + (i // COLS) * (H + 20)
            sheet.paste(im, (x + 3, y + 18))
            d.text((x + 4, y + 3), r["code"], fill="black")
        sheet.save(SHEETS / f"{lid}.jpg", quality=80)
    (SHEETS / "shown.json").write_text(json.dumps({k: [r["code"] for r in v] for k, v in by.items()}), encoding="utf-8")
    print(f"{len(by)} lưới -> {SHEETS}")


def cmd_review(args):
    shown = json.loads((SHEETS / "shown.json").read_text(encoding="utf-8")).get(args.landmark_id, [])
    bad = set(args.codes) - set(shown)
    if bad:
        raise SystemExit(f"Mã không có trên lưới: {sorted(bad)}")
    rev = load_review()
    e = rev.setdefault(args.landmark_id, {"reviewed": [], "rejected": []})
    e["reviewed"] = sorted(set(e["reviewed"]) | set(shown))
    e["rejected"] = sorted(set(e["rejected"]) | set(args.codes))
    REVIEW.write_text(json.dumps(rev, indent=1), encoding="utf-8")
    print(f"{args.landmark_id}: đã xem {len(e['reviewed'])}, loại {len(e['rejected'])}, giữ {len(e['reviewed']) - len(e['rejected'])}")


def cmd_promote(args):
    rev = load_review()
    n_total = 0
    with SOURCE_LOG.open("a", encoding="utf-8") as log:
        for r in load_jsonl(MANIFEST):
            e = rev.get(r["landmark_id"], {})
            src = ROOT / r["staged_file"]
            if not src.exists() or r["code"] not in e.get("reviewed", []) or r["code"] in e.get("rejected", []):
                continue
            folder = IMAGES / r["landmark_id"]
            folder.mkdir(parents=True, exist_ok=True)
            n = max([int(p.name[:4]) for p in folder.iterdir() if p.name[:4].isdigit()], default=0) + 1
            dest = folder / f"{n:04d}_webimg_{r['code']}.jpg"
            src.replace(dest)
            log.write(json.dumps({
                "landmark_id": r["landmark_id"], "local_file": str(dest.relative_to(ROOT)).replace("\\", "/"),
                "provider": r.get("provider", "web"), "source_name": r.get("provider", "web"),
                "source_url": r.get("page_url", ""), "image_url": r["image_url"], "title": r.get("title", ""),
                "creator": r.get("creator", ""), "license": r.get("license", "research-only"),
                "collector": "web_images_v1", "downloaded_at": r["downloaded_at"],
                "review_status": "visually_reviewed",
            }, ensure_ascii=False) + "\n")
            n_total += 1
    print(f"Đã đưa {n_total} ảnh vào dataset.")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add"); a.add_argument("candidates")
    sub.add_parser("sheets")
    v = sub.add_parser("review"); v.add_argument("landmark_id"); v.add_argument("codes", nargs="*")
    sub.add_parser("promote")
    args = ap.parse_args()
    {"add": cmd_add, "sheets": cmd_sheets, "review": cmd_review, "promote": cmd_promote}[args.cmd](args)


if __name__ == "__main__":
    main()

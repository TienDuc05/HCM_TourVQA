"""
fetch_wiki_sources.py — Lưu bài vi.wikipedia (văn bản thuần + revid) làm nguồn cho hỏi–đáp có trích dẫn.

    python scripts/fetch_wiki_sources.py <thư mục ra> <id>=<tên bài> [<id>=<tên bài> ...]
    python scripts/fetch_wiki_sources.py <thư mục ra> --from-landmarks <id> [<id> ...]   (lấy tên bài từ landmarks.json "source")

Mỗi bài -> <thư mục ra>/<id>.json {id, title, url, revid, rev_timestamp, retrieved, text}. Bài đã có thì bỏ qua
(giữ đúng bản đã dùng để soạn câu hỏi). Kiểm tra trích dẫn: add_landmarks_v534.py / add_qa_v535.py.
"""

import json
import sys
import time
from datetime import date
from pathlib import Path
from urllib.parse import unquote

import requests

ROOT = Path(__file__).resolve().parents[1]
API = "https://vi.wikipedia.org/w/api.php"
HEADERS = {"User-Agent": "HCM-TourVQA-AcademicProject/1.0 (thesis; research use)"}


def get(params):
    for k in range(6):
        r = requests.get(API, params={**params, "format": "json"}, headers=HEADERS, timeout=60)
        if r.status_code == 429:
            time.sleep(20 * (k + 1))
            continue
        r.raise_for_status()
        return r.json()
    raise RuntimeError("Vẫn bị giới hạn tốc độ (429)")


def fetch(title):
    d = get({"action": "query", "prop": "extracts|revisions|info", "explaintext": 1, "exsectionformat": "plain",
             "rvprop": "ids|timestamp", "inprop": "url", "titles": title, "redirects": 1})
    pg = next(iter(d["query"]["pages"].values()))
    if "missing" in pg:
        raise SystemExit(f"Không có bài: {title}")
    rev = pg["revisions"][0]
    return {"title": pg["title"], "url": unquote(pg["fullurl"]), "revid": rev["revid"],
            "rev_timestamp": rev["timestamp"], "retrieved": date.today().isoformat(), "text": pg["extract"]}


def main():
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    out = Path(sys.argv[1])
    out = out if out.is_absolute() else ROOT / out
    out.mkdir(parents=True, exist_ok=True)
    args = sys.argv[2:]
    if args and args[0] == "--from-landmarks":
        lms = {x["id"]: x for x in json.loads(
            (ROOT / "vqa_dataset" / "data" / "metadata" / "landmarks.json").read_text(encoding="utf-8"))}
        pairs = [(lid, unquote(lms[lid]["source"].rsplit("/wiki/", 1)[-1]).replace("_", " ")) for lid in args[1:]]
    else:
        pairs = [a.split("=", 1) for a in args]
    for lid, title in pairs:
        dest = out / f"{lid}.json"
        if dest.exists():
            print(f"{lid:22} đã có — bỏ qua")
            continue
        rec = {"id": lid, **fetch(title)}
        dest.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"{lid:22} {rec['title'][:50]:50} {len(rec['text']):6} ký tự, revid {rec['revid']}")
        time.sleep(0.5)


if __name__ == "__main__":
    main()

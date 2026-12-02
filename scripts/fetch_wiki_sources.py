import json
import io
import re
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


META = ROOT / "vqa_dataset" / "data" / "metadata"
LEAD_SKIP = {"hobannguyet"}
LEAD_SENTENCES: dict[str, list[int]] = {
    "bitexco": [0, 3], "landmark81": [1], "nguyenhue": [0, 1], "phodongy": [0, 1], "thaocamvien": [0, 2],
    "dinhdoclap": [0, 1], "nhatho": [0, 1], "diadaocuchi": [0, 1],
}
LEAD_FIXES = {"baotangtphcm": [("Việt Nam, lạc tại", "Việt Nam, tọa lạc tại")]}
LEAD_MAX_WORDS = 55
VN_LETTERS = "àáảãạăằắẳẵặâầấẩẫậđèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵ"


def intro_sentences(text):
    lines = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("==") or (len(line) < 60 and line[-1] not in ".!?:;)\""):
            break
        lines.append(line)
    intro = re.sub(r"\s+", " ", " ".join(lines))
    return [s for s in re.split(r"(?<=[.!?])\s+", intro) if s]


def drop_foreign_parens(sentence):
    def repl(m):
        inner = m.group(1)
        if re.search(r"[㐀-鿿]", inner) or re.search(r"tiếng (Anh|Pháp|Latinh|Trung|Hoa)|chữ Hán|Hán-Việt", inner, re.I):
            return ""
        if not any(c in VN_LETTERS for c in inner.lower()) and re.search(r"[A-Za-z]", inner):
            return ""
        return m.group(0)
    sentence = re.sub(r"\s*\(([^()]*)\)", repl, sentence)
    return re.sub(r"\s+([,.;:])", r"\1", sentence).strip()


def build_leads(write):
    sources = {}
    for f in sorted(META.glob("wiki_sources_v5*/*.json")):
        rec = json.loads(f.read_text(encoding="utf-8"))
        if rec["id"] not in sources or rec.get("retrieved", "") >= sources[rec["id"]].get("retrieved", ""):
            sources[rec["id"]] = rec
    kb = {x["landmark"] for x in json.loads((META / "vqa_dataset.json").read_text(encoding="utf-8"))}
    landmarks = json.loads((META / "landmarks.json").read_text(encoding="utf-8"))
    made = 0
    for place in landmarks:
        lid = place["id"]
        if place["landmark"] not in kb or lid in LEAD_SKIP or lid not in sources:
            place.pop("wiki_lead", None)
            print(f"{lid:22} — giữ câu trả lời cũ")
            continue
        rec = sources[lid]
        sents = intro_sentences(rec["text"])
        picks = LEAD_SENTENCES.get(lid)
        if picks is None:
            picks = [0, 1] if len(sents) > 1 and len((sents[0] + " " + sents[1]).split()) <= LEAD_MAX_WORDS else [0]
        chosen = [sents[i] for i in picks if i < len(sents)]
        if not all(s in rec["text"].replace("\n", " ") or s in re.sub(r"\s+", " ", rec["text"]) for s in chosen):
            raise SystemExit(f"{lid}: câu chọn không khớp nguyên văn nguồn")
        text = " ".join(drop_foreign_parens(s) for s in chosen)
        for old, new in LEAD_FIXES.get(lid, []):
            if old not in text:
                raise SystemExit(f"{lid}: không thấy đoạn cần sửa '{old}'")
            text = text.replace(old, new)
        place["wiki_lead"] = {"text": text, "url": rec["url"], "revid": rec["revid"], "sentences": picks}
        made += 1
        print(f"{lid:22} [{','.join(map(str, picks))}] {len(text.split()):3} từ | {text}")
    print(f"\n{made} địa danh có câu mở đầu Wikipedia.")
    if write:
        (META / "landmarks.json").write_text(json.dumps(landmarks, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("Đã ghi landmarks.json")


def main():
    for s in (sys.stdout, sys.stderr):
        try:
            if isinstance(s, io.TextIOWrapper):
                s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    if sys.argv[1:2] == ["--leads"]:
        return build_leads("--write" in sys.argv[2:])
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


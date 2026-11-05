from typing import Any
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "vqa_dataset" / "data"
META = DATA / "metadata"
SPLIT_PATH = META / "split_manifest.json"
QA_PATH = META / "vqa_dataset.json"
ALT_PATH = META / "qa_alt_questions.json"
LANDMARKS_PATH = META / "landmarks.json"
ALIASES_PATH = META / "landmark_aliases.json"
DEV_QUESTIONS = META / "qa_eval_paraphrase.json"
TEST_QUESTIONS = META / "qa_eval_heldout_v516.json"
OUT_OF_KB_PATH = META / "qa_eval_out_of_kb.json"
UNKNOWN_TEST_DIR = DATA / "unknown_test"
ARTIFACTS = ROOT / "artifacts"

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

UNKNOWN_QUESTIONS = [
    "Đây là địa danh nào?",
    "Công trình này được xây dựng năm nào?",
    "Nơi này có gì nổi bật?",
]


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def norm(text):
    t = unicodedata.normalize("NFD", (text or "").lower().replace("đ", "d"))
    t = "".join(ch for ch in t if unicodedata.category(ch) != "Mn")
    t = re.sub(r"[^a-z0-9\s]", " ", t)
    return " ".join(t.split())


def load_landmarks():
    return _read(LANDMARKS_PATH)


def load_kb():
    name_to_id = {x["landmark"]: x["id"] for x in load_landmarks()}
    alt = _read(ALT_PATH).get("items", {})
    kb = {}
    for it in _read(QA_PATH):
        lid = name_to_id.get(it["landmark"])
        if lid is None:
            raise ValueError(f"Q&A {it['id']}: không tìm thấy địa danh '{it['landmark']}' trong landmarks.json")
        kb[it["id"]] = {
            "id": it["id"],
            "landmark_id": lid,
            "category": it.get("category"),
            "question": it["question"],
            "answer": it["answer"],
            "variants": [it["question"]] + [q for q in alt.get(it["id"], []) if q.strip()],
        }
    return kb


def image_split():
    return _read(SPLIT_PATH)["classes"]


def build_pairs(split_name, questions_path):
    by_lid = defaultdict(list)
    for it in _read(questions_path)["items"]:
        by_lid[it["landmark_id"]].append(it)
    pairs = []
    for lid, c in image_split().items():
        for img in c.get(split_name, []):
            for it in by_lid.get(lid, []):
                pairs.append({
                    "pair_id": f"{Path(img).stem}|{it['id']}",
                    "image": img,
                    "landmark_id": lid,
                    "question_id": it["id"],
                    "question": it["question"],
                    "category": it.get("category"),
                    "gold_qa_ids": it.get("accept_qa_ids") or [it["gold_qa_id"]],
                })
    return pairs


def unknown_test_images():
    return sorted(str(p.relative_to(ROOT)).replace("\\", "/")
                  for p in UNKNOWN_TEST_DIR.rglob("*") if p.suffix.lower() in IMAGE_EXT)


def build_unknown_pairs():
    return [{"pair_id": f"{Path(img).stem}|u{i}", "image": img, "question": q}
            for img in unknown_test_images() for i, q in enumerate(UNKNOWN_QUESTIONS)]


def build_out_of_kb_pairs():
    qs = _read(OUT_OF_KB_PATH)["questions"]
    pairs = []
    for lid, c in image_split().items():
        if not c.get("test"):
            continue
        img = c["test"][0]
        for q in qs:
            pairs.append({"pair_id": f"{Path(img).stem}|{q['id']}", "image": img, "landmark_id": lid,
                          "question": q["question"], "intent": q.get("intent")})
    return pairs


_ALIASES = None


def landmark_mentions(text):
    global _ALIASES
    if _ALIASES is None:
        _ALIASES = {lid: [norm(n) for n in names] for lid, names in _read(ALIASES_PATH)["aliases"].items()}
    t = f" {norm(text)} "
    return [lid for lid, names in _ALIASES.items() if any(f" {n} " in t for n in names)]


def token_f1(a, b):
    ta, tb = a.split(), b.split()
    if not ta or not tb:
        return 0.0
    overlap = sum((Counter(ta) & Counter(tb)).values())
    if overlap == 0:
        return 0.0
    p, r = overlap / len(ta), overlap / len(tb)
    return 2 * p * r / (p + r)


def rouge_l(a, b):
    ta, tb = a.split(), b.split()
    if not ta or not tb:
        return 0.0
    prev = [0] * (len(tb) + 1)
    for x in ta:
        cur = [0]
        for j, y in enumerate(tb):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    lcs = prev[-1]
    if lcs == 0:
        return 0.0
    p, r = lcs / len(ta), lcs / len(tb)
    return 2 * p * r / (p + r)


class Grader:
    def __init__(self, kb):
        self.kb = kb
        self.kb_texts = sorted({norm(v["answer"]) for v in kb.values()})

    def nearest(self, pred_norm):
        scores = [(token_f1(pred_norm, t), t) for t in self.kb_texts]
        best = max(s for s, _ in scores)
        return best, {t for s, t in scores if s == best}

    def grade(self, pred, gold_qa_ids, abstained=False):
        gold = {norm(self.kb[g]["answer"]) for g in gold_qa_ids if g in self.kb}
        p = norm(pred)
        if abstained or not p or not gold:
            return {"abstained": bool(abstained), "nearest_correct": False, "contains_gold": False,
                    "exact": False, "token_f1": 0.0, "rouge_l": 0.0, "nearest_answer": None}
        best, best_texts = self.nearest(p)
        return {
            "abstained": False,
            "nearest_correct": best > 0 and best_texts <= gold,
            "contains_gold": any(f" {g} " in f" {p} " for g in gold),
            "exact": p in gold,
            "token_f1": max(token_f1(p, g) for g in gold),
            "rouge_l": max(rouge_l(p, g) for g in gold),
            "nearest_answer": sorted(best_texts)[0],
        }


def summarize(rows, keys=("contains_gold", "nearest_correct", "exact", "token_f1", "rouge_l", "abstained")):
    n = len(rows)
    out: dict[str, Any] = {"n": n}
    for k in keys:
        out[k] = round(sum(float(r[k]) for r in rows) / n, 4) if n else None
    by_cat = defaultdict(list)
    for r in rows:
        by_cat[r.get("category") or "?"].append(r)
    for k in ("contains_gold", "nearest_correct"):
        out[f"by_category_{k}"] = {
            c: round(sum(float(r[k]) for r in rs) / len(rs), 4) for c, rs in sorted(by_cat.items())}
    return out


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


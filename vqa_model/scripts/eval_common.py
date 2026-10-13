"""
eval_common.py — dữ liệu và cách chấm DÙNG CHUNG cho baseline BLIP (giai đoạn 1)
và hệ thống chính (giai đoạn 2), để hai bên được đo trên CÙNG cặp (ảnh, câu hỏi)
và chấm bằng CÙNG một hàm.

Chia dữ liệu (giống hệt hệ thống chính — vqa_dataset/data/metadata/split_manifest.json):
  - Huấn luyện : ảnh Reference của 50 địa danh × câu hỏi trong kho Q&A
                 (vqa_dataset.json + cách hỏi khác qa_alt_questions.json — hệ thống
                 chính cũng dùng đúng hai nguồn này làm khoá tra cứu).
  - Chọn mô hình (dev): ảnh Validation × qa_eval_paraphrase.json (212 câu diễn đạt lại).
  - Báo cáo (test)    : ảnh Test × qa_eval_heldout_v516.json (100 câu giữ riêng) — chạy
                        MỘT lần với checkpoint đã chọn, không dùng để chỉnh gì.

Vì sao KHÔNG chia theo địa danh như bản baseline cũ (split_dataset.py): câu hỏi ở đây
là kiến thức riêng của từng địa danh ("Chợ Bến Thành xây năm nào?"). Địa danh không có
trong tập huấn luyện thì không mô hình nào trả lời được — kết quả ≈ 0 do cách chia,
không nói gì về mô hình. Hệ thống chính cũng "biết" cả 50 địa danh (ảnh Reference +
kho Q&A), nên so sánh công bằng là: cùng biết 50 địa danh, cùng thử trên ẢNH CHƯA THẤY
và CÂU HỎI DIỄN ĐẠT KHÁC.

Cách chấm (mọi so sánh đều không dấu, không phân biệt hoa thường, bỏ dấu câu — tokenizer
tiếng Anh của BLIP bỏ dấu tiếng Việt nên câu sinh ra không có dấu):
  - contains_gold   : câu trả lời chứa NGUYÊN VĂN đáp án gold. ĐỘ ĐO CHUNG cho cả hai hệ
                      thống (chặt, đối xứng).
  - nearest_correct : câu trả lời được quy về đáp án GẦN NHẤT trong 303 đáp án của kho
                      (token-F1); đúng nếu đáp án gần nhất là đáp án gold. CHỈ dùng cho BLIP
                      (câu sinh ngắn, một ý) — mức chấm DỄ DÃI với baseline: không cần chép
                      đúng nguyên văn. Không áp dụng được cho hệ thống chính: nó trả đáp án
                      trong kho KÈM ngữ cảnh (trung vị 41 từ, vd "Quận 1." -> "Dinh Độc Lập nằm
                      tại Quận 1, … do kiến trúc sư Ngô Viết Thụ thiết kế."), nên đáp án "gần
                      nhất" theo token-F1 thường là một câu khác trùng phần ngữ cảnh.
  - token_f1, rouge_l : độ trùng từ với đáp án gold (mềm, tham khảo; phạt câu dài).
Hệ thống chính còn được chấm theo tiêu chí của scripts/evaluate_qa_retrieval.py (cấu hình
D): câu Q&A được chọn là gold (và đúng địa danh).
"""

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

# Câu hỏi chung cho ảnh NGOÀI 50 địa danh (không có đáp án đúng — hành vi đúng là từ chối).
UNKNOWN_QUESTIONS = [
    "Đây là địa danh nào?",
    "Công trình này được xây dựng năm nào?",
    "Nơi này có gì nổi bật?",
]


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def norm(text):
    """Không dấu, chữ thường, bỏ dấu câu ('đ' -> 'd'). Dùng cho MỌI phép so sánh."""
    t = unicodedata.normalize("NFD", (text or "").lower().replace("đ", "d"))
    t = "".join(ch for ch in t if unicodedata.category(ch) != "Mn")
    t = re.sub(r"[^a-z0-9\s]", " ", t)
    return " ".join(t.split())


# ---------------------------------------------------------------------------
# Kho Q&A, ảnh, cặp (ảnh, câu hỏi)
# ---------------------------------------------------------------------------

def load_landmarks():
    return _read(LANDMARKS_PATH)


def load_kb():
    """qa_id -> {landmark_id, question, answer, category, variants}. variants = câu hỏi
    gốc + các cách hỏi khác (qa_alt_questions.json)."""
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
    """landmark_id -> {"reference": [...], "validation": [...], "test": [...]} (đường dẫn tương đối ROOT)."""
    return _read(SPLIT_PATH)["classes"]


def build_pairs(split_name, questions_path):
    """Mỗi ảnh của tập `split_name` ghép với MỌI câu hỏi (của file questions_path) thuộc
    cùng địa danh. Thứ tự cố định để hai hệ thống chạy trên cùng danh sách."""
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
    """14 câu hỏi thực tế (vé, gửi xe, quy định...) mà kho không có đáp án × ảnh Test ĐẦU
    TIÊN của mỗi địa danh có ảnh Test. Hành vi đúng: không tự trả lời bằng kho Q&A."""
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
    """Các địa danh (trong 50) được nhắc tên trong câu trả lời (không dấu, theo ranh giới từ)."""
    global _ALIASES
    if _ALIASES is None:
        _ALIASES = {lid: [norm(n) for n in names] for lid, names in _read(ALIASES_PATH)["aliases"].items()}
    t = f" {norm(text)} "
    return [lid for lid, names in _ALIASES.items() if any(f" {n} " in t for n in names)]


# ---------------------------------------------------------------------------
# Chấm điểm
# ---------------------------------------------------------------------------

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
            # đáp án gần nhất phải là gold, và không hoà với đáp án KHÁC gold
            "nearest_correct": best > 0 and best_texts <= gold,
            "contains_gold": any(f" {g} " in f" {p} " for g in gold),
            "exact": p in gold,
            "token_f1": max(token_f1(p, g) for g in gold),
            "rouge_l": max(rouge_l(p, g) for g in gold),
            "nearest_answer": sorted(best_texts)[0],
        }


def summarize(rows, keys=("contains_gold", "nearest_correct", "exact", "token_f1", "rouge_l", "abstained")):
    n = len(rows)
    out = {"n": n}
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

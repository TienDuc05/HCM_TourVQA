"""
evaluate_qa_retrieval.py — Đánh giá TẦNG HỎI ĐÁP trên tập paraphrase.

Vì sao cần script này: scripts/evaluate_landmark_50.py chỉ đo phần NHẬN DIỆN
ẢNH (top-1/top-5 accuracy). Nhưng đề tài là hệ thống HỎI ĐÁP — cần đo thêm:
khi đã biết đúng địa danh, hệ thống có tìm đúng câu trả lời không?

Cách đo trung thực: dùng tập câu hỏi được DIỄN ĐẠT LẠI
(qa_eval_paraphrase.json). Nếu hỏi lại đúng câu đã có trong dữ liệu thì
kết quả luôn 100% và không nói lên điều gì.

Script chạy 3 cấu hình để tạo bảng so sánh (ablation study) cho báo cáo:
  A. Lexical      — chỉ so khớp từ vựng (baseline hiện tại)
  B. Semantic     — chỉ dùng embedding ngữ nghĩa
  C. Hybrid (RRF) — kết hợp cả hai bằng Reciprocal Rank Fusion
và thêm:
  D. Hệ thống triển khai — gọi ĐÚNG hàm web đang dùng
     (ai_engine.answer_known_local: luật/từ vựng trước, RAG ngữ nghĩa dự
     phòng). A/B/C chỉ là các bộ xếp hạng rời; D mới là con số người dùng
     thực sự nhận được. D không xếp hạng nên chỉ có Hit@1 (câu trả lời trả
     về có đúng không); câu nào phải tra mạng hoặc cần nhìn ảnh tính là sai.

Độ đo: Hit@1, Hit@3, MRR — tính riêng cho từng nhóm câu hỏi.

Ngoài ra đo TỈ LỆ TRẢ LỜI NHẦM của D trên qa_eval_out_of_kb.json: các câu
hỏi hợp lệ (giá vé, gửi xe, quy định...) mà kho cục bộ không có đáp án, hỏi
cho cả 50 địa danh. Tầng cục bộ tự trả lời những câu này là trả lời bừa —
đúng ra phải chuyển sang practical_info.json/Wikipedia. Hit@1 cao mà tỉ lệ
này cũng cao nghĩa là hệ thống "cái gì cũng trả lời", không đáng tin.

Cách chạy:
    python scripts/evaluate_qa_retrieval.py

Cấu hình B và C cần sentence-transformers. Nếu chưa cài, script vẫn chạy
và chỉ báo cáo cấu hình A.
"""

import sys as _sys
for _stream in (_sys.stdout, _sys.stderr):  # Windows cp1252 không in được tiếng Việt
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fast_qa_engine import question_similarity, norm, route_question  # noqa: E402

META = ROOT / "vqa_dataset" / "data" / "metadata"
# V5.16: QA_EVAL_FILE / QA_EVAL_OUT để chạy tập giữ riêng mà không ghi đè báo cáo chính
EVAL_PATH = ROOT / (os.getenv("QA_EVAL_FILE") or META / "qa_eval_paraphrase.json")
OUT_OF_KB_PATH = META / "qa_eval_out_of_kb.json"
QA_PATH = META / "vqa_dataset.json"
OUT_PATH = ROOT / (os.getenv("QA_EVAL_OUT") or ROOT / "artifacts" / "benchmark_qa_retrieval.json")

RAG_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
RRF_K = 60


# ----------------------------------------------------------------------
# Các độ đo
# ----------------------------------------------------------------------
def rank_of_gold(ranked_ids, gold_ids):
    """Trả về thứ hạng (từ 1) của đáp án đúng ĐẦU TIÊN tìm được.

    gold_ids là danh sách vì một số câu có nhiều đáp án hợp lệ: trong dữ
    liệu gốc, câu "giới thiệu ngắn gọn" và "có gì nổi bật" ở nhiều địa danh
    có đáp án giống hệt nhau, nên trả về ID nào cũng phải tính là đúng.
    """
    for i, qid in enumerate(ranked_ids, start=1):
        if qid in gold_ids:
            return i
    return None


def summarize(ranks, total):
    """Tính Hit@1, Hit@3, MRR từ danh sách thứ hạng."""
    hit1 = sum(1 for r in ranks if r == 1)
    hit3 = sum(1 for r in ranks if r is not None and r <= 3)
    mrr = sum(1.0 / r for r in ranks if r is not None)
    n = max(1, total)
    return {
        "hit@1": round(hit1 / n, 4),
        "hit@3": round(hit3 / n, 4),
        "mrr": round(mrr / n, 4),
        "n": total,
    }


# ----------------------------------------------------------------------
# Ba chiến lược xếp hạng
# ----------------------------------------------------------------------
def rank_lexical(question, candidates):
    """Cấu hình A: xếp hạng bằng độ tương đồng từ vựng (baseline)."""
    scored = [(question_similarity(question, c["question"]), c["id"]) for c in candidates]
    scored.sort(key=lambda x: x[0], reverse=True)
    return [qid for _, qid in scored]


def rank_semantic(question, candidates, model, cache):
    """Cấu hình B: xếp hạng bằng độ tương đồng ngữ nghĩa (embedding)."""
    import numpy as np

    texts = [c["question"] for c in candidates]
    key = tuple(c["id"] for c in candidates)
    if key not in cache:
        cache[key] = model.encode(
            texts, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False
        )
    doc_emb = cache[key]

    q_emb = model.encode(
        [question], convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False
    )[0]
    sims = doc_emb @ q_emb
    order = np.argsort(sims)[::-1]
    return [candidates[i]["id"] for i in order]


def rank_hybrid(ranked_a, ranked_b, k=RRF_K):
    """Cấu hình C: hợp nhất hai bảng xếp hạng bằng Reciprocal Rank Fusion.

    RRF chỉ dùng THỨ HẠNG nên không cần chuẩn hoá điểm số giữa hai hệ
    thống vốn có thang đo hoàn toàn khác nhau.
    """
    scores = defaultdict(float)
    for ranked in (ranked_a, ranked_b):
        for rank, qid in enumerate(ranked, start=1):
            scores[qid] += 1.0 / (k + rank)
    return sorted(scores, key=scores.get, reverse=True)


# ----------------------------------------------------------------------
# Cấu hình D: luồng triển khai thật
# ----------------------------------------------------------------------
def run_deployed(engine, landmark_id, question):
    """Gọi đúng hàm analyze() dùng cho địa danh đã nhận diện, dừng trước bước
    tra mạng. Trả về (ans, nguồn); ans=None nếu web sẽ phải tra ngoài hoặc
    cần nhìn ảnh (Visual QA) — tức tầng cục bộ không tự trả lời."""
    place = engine.LANDMARK_BY_ID[landmark_id]
    route = route_question(question)
    if route.get("route") == "visual":
        return None, "visual_route"
    ans, external_intent = engine.answer_known_local(place, question, route_info=route)
    if external_intent is not None:
        return None, "needs_external"
    return ans, ans.get("answer_source", "")


def deployed_is_correct(ans, gold_rows):
    """Đúng nếu câu Q&A được chọn là đáp án gold; với câu trả lời không gắn
    câu Q&A nào (vd fast_direct_fact "Đây là Dinh Độc Lập.") thì đúng nếu
    chứa nguyên văn đáp án gold."""
    if ans is None:
        return False
    matched = ans.get("matched_question")
    if matched:
        # V5.16: câu Q&A khác nhưng đáp án TRÙNG NGUYÊN VĂN gold cũng là trả lời đúng
        # (so bằng, không so "chứa" để câu tóm tắt dài không được tính đúng nhờ may).
        return (norm(matched) in {norm(r["question"]) for r in gold_rows}
                or norm(ans.get("answer") or "") in {norm(r["answer"]) for r in gold_rows})
    text = norm(ans.get("answer") or "")
    return any(norm(r["answer"]) and norm(r["answer"]) in text for r in gold_rows)


def evaluate_out_of_kb(engine):
    """Tỉ lệ kho Q&A tự trả lời câu hỏi mà kho không có đáp án.

    `verified_practical_kb` là tầng practical_info.json có nguồn và ngày xác
    minh. Đây chính là đích fallback đúng được mô tả trong tập kiểm thử, không
    phải một câu trả lời suy đoán từ vqa_dataset.json.
    """
    data = json.loads(OUT_OF_KB_PATH.read_text(encoding="utf-8"))
    sources = Counter()
    wrong_by_question = {}
    for q in data["questions"]:
        wrong = 0
        for place in engine.LANDMARKS:
            ans, src = run_deployed(engine, place["id"], q["question"])
            sources[src] += 1
            if ans is not None and src not in (
                    "out_of_domain", "realtime_unavailable", "verified_practical_kb"):
                wrong += 1
        wrong_by_question[q["id"]] = {"question": q["question"], "false_answers": wrong}
    total = len(data["questions"]) * len(engine.LANDMARKS)
    false_answers = sum(v["false_answers"] for v in wrong_by_question.values())
    return {
        "test_set": str(OUT_OF_KB_PATH.relative_to(ROOT)),
        "num_questions": len(data["questions"]),
        "num_landmarks": len(engine.LANDMARKS),
        "n": total,
        "false_answers": false_answers,
        "false_answer_rate": round(false_answers / max(1, total), 4),
        "by_source": dict(sources.most_common()),
        "by_question": wrong_by_question,
    }


# ----------------------------------------------------------------------
def main():
    if not EVAL_PATH.exists():
        print(f"[LỖI] Không tìm thấy {EVAL_PATH}")
        return 1

    eval_data = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
    items = eval_data["items"]
    qa_all = json.loads(QA_PATH.read_text(encoding="utf-8"))

    # Gom Q&A theo landmark_id (suy ra từ tiền tố của qa id)
    lm_ids = sorted({it["landmark_id"] for it in items}, key=len, reverse=True)
    by_landmark = defaultdict(list)
    for qa in qa_all:
        for lid in lm_ids:
            if qa["id"].startswith(lid + "_"):
                by_landmark[lid].append(qa)
                break

    # Thử nạp mô hình ngữ nghĩa
    model, cache = None, {}
    try:
        from sentence_transformers import SentenceTransformer
        print(f"Đang nạp mô hình embedding: {RAG_MODEL} ...")
        model = SentenceTransformer(RAG_MODEL)
        print("Nạp mô hình thành công — sẽ chạy đủ 3 cấu hình.\n")
    except Exception as exc:
        print(f"[CẢNH BÁO] Không nạp được sentence-transformers ({type(exc).__name__}).")
        print("           Chỉ chạy cấu hình A (lexical). Cài đặt để có bảng so sánh đầy đủ:")
        print("           pip install sentence-transformers\n")

    # Cấu hình D: import đúng module web dùng (tự nạp mô hình RAG của nó)
    engine = None
    try:
        import ai_engine as engine
        if not engine._get_rag():
            print("[CẢNH BÁO] ai_engine không nạp được RAG — cấu hình D chạy thiếu tầng ngữ nghĩa.\n")
    except Exception as exc:
        print(f"[CẢNH BÁO] Không import được ai_engine ({type(exc).__name__}: {exc}) — bỏ cấu hình D.\n")
        engine = None

    qa_by_id = {qa["id"]: qa for qa in qa_all}
    deployed_sources = Counter()

    configs = ["lexical"] + (["semantic", "hybrid"] if model else []) + (["deployed"] if engine else [])
    ranks = {c: [] for c in configs}
    ranks_by_cat = {c: defaultdict(list) for c in configs}
    per_item = []

    for it in items:
        candidates = by_landmark.get(it["landmark_id"], [])
        if not candidates:
            continue

        gold_ids = set(it.get("accept_qa_ids") or [it["gold_qa_id"]])
        row = {"id": it["id"], "question": it["question"], "gold": sorted(gold_ids)}

        r_lex = rank_lexical(it["question"], candidates)
        rank_lex = rank_of_gold(r_lex, gold_ids)
        ranks["lexical"].append(rank_lex)
        ranks_by_cat["lexical"][it["category"]].append(rank_lex)
        row["rank_lexical"] = rank_lex

        if model:
            r_sem = rank_semantic(it["question"], candidates, model, cache)
            rank_sem = rank_of_gold(r_sem, gold_ids)
            ranks["semantic"].append(rank_sem)
            ranks_by_cat["semantic"][it["category"]].append(rank_sem)
            row["rank_semantic"] = rank_sem

            r_hyb = rank_hybrid(r_lex, r_sem)
            rank_hyb = rank_of_gold(r_hyb, gold_ids)
            ranks["hybrid"].append(rank_hyb)
            ranks_by_cat["hybrid"][it["category"]].append(rank_hyb)
            row["rank_hybrid"] = rank_hyb

        if engine:
            ans, src = run_deployed(engine, it["landmark_id"], it["question"])
            ok = deployed_is_correct(ans, [qa_by_id[g] for g in gold_ids if g in qa_by_id])
            ranks["deployed"].append(1 if ok else None)
            ranks_by_cat["deployed"][it["category"]].append(1 if ok else None)
            deployed_sources[src] += 1
            row["deployed_source"] = src
            row["deployed_correct"] = ok
            row["deployed_matched_question"] = (ans or {}).get("matched_question")

        per_item.append(row)

    def summarize_config(c, rs, n):
        m = summarize(rs, n)
        if c == "deployed":  # trả về 1 đáp án, không xếp hạng -> chỉ Hit@1 có nghĩa
            m["hit@3"] = m["mrr"] = None
        return m

    total = len(per_item)
    report = {
        "test_set": str(EVAL_PATH.relative_to(ROOT)),
        "num_questions": total,
        "num_landmarks": len({it["landmark_id"] for it in items}),
        "overall": {c: summarize_config(c, ranks[c], total) for c in configs},
        "by_category": {
            c: {cat: summarize_config(c, rs, len(rs)) for cat, rs in ranks_by_cat[c].items()}
            for c in configs
        },
        "per_item": per_item,
    }
    if engine:
        report["deployed_sources"] = dict(deployed_sources.most_common())
        if OUT_OF_KB_PATH.exists():
            report["out_of_kb"] = evaluate_out_of_kb(engine)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---------------- In bảng kết quả ----------------
    names = {
        "lexical": "A. Lexical (baseline)",
        "semantic": "B. Semantic RAG",
        "hybrid": "C. Hybrid (RRF)",
        "deployed": "D. Triển khai (web)",
    }

    def fmt(v, width):
        return f"{v:>{width}.4f}" if v is not None else f"{'-':>{width}}"

    print("=" * 72)
    print("ĐÁNH GIÁ TẦNG HỎI ĐÁP • TẬP CÂU HỎI DIỄN ĐẠT LẠI (PARAPHRASE)")
    print("=" * 72)
    print(f"Số câu hỏi: {total}   |   Số địa danh: {report['num_landmarks']}\n")

    print(f"{'Cấu hình':<24}{'Hit@1':>10}{'Hit@3':>10}{'MRR':>10}")
    print("-" * 54)
    for c in configs:
        m = report["overall"][c]
        print(f"{names[c]:<24}{fmt(m['hit@1'], 10)}{fmt(m['hit@3'], 10)}{fmt(m['mrr'], 10)}")

    print("\nChi tiết theo nhóm câu hỏi (Hit@1):")
    cats = ["nhan_dien", "mo_ta", "kien_thuc_nen"]
    label = {"nhan_dien": "Nhận diện", "mo_ta": "Mô tả", "kien_thuc_nen": "Kiến thức nền"}
    header = f"{'Cấu hình':<24}" + "".join(f"{label[c]:>16}" for c in cats)
    print(header)
    print("-" * len(header))
    for c in configs:
        line = f"{names[c]:<24}"
        for cat in cats:
            m = report["by_category"][c].get(cat)
            line += f"{m['hit@1']:>16.4f}" if m else f"{'-':>16}"
        print(line)

    if engine:
        print("\nD — câu trả lời đến từ đâu (212 câu):")
        for src, n in deployed_sources.most_common():
            print(f"  {src:<26}{n:>5}")
        ook = report.get("out_of_kb")
        if ook:
            print(f"\nD — câu hỏi NGOÀI kho kiến thức ({ook['num_questions']} câu x "
                  f"{ook['num_landmarks']} địa danh = {ook['n']} lượt):")
            print(f"  Tỉ lệ trả lời nhầm (tầng cục bộ tự trả lời): {ook['false_answer_rate']:.4f} "
                  f"({ook['false_answers']}/{ook['n']})  — càng thấp càng tốt")

    print(f"\nBáo cáo chi tiết: {OUT_PATH}")
    print("=" * 72)
    if not model:
        print("LƯU Ý: mới có cấu hình A. Cài sentence-transformers để có bảng so sánh đầy đủ.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

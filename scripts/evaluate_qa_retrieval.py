import io
import sys as _sys
for _stream in (_sys.stdout, _sys.stderr):
    try:
        if isinstance(_stream, io.TextIOWrapper):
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

from hcm_tourvqa.fast_qa_engine import question_similarity, norm, route_question

META = ROOT / "vqa_dataset" / "data" / "metadata"
EVAL_PATH = ROOT / (os.getenv("QA_EVAL_FILE") or META / "qa_eval_paraphrase.json")
OUT_OF_KB_PATH = META / "qa_eval_out_of_kb.json"
QA_PATH = META / "vqa_dataset.json"
OUT_PATH = ROOT / (os.getenv("QA_EVAL_OUT") or ROOT / "artifacts" / "benchmark_qa_retrieval.json")

RAG_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
RRF_K = 60


def rank_of_gold(ranked_ids, gold_ids):
    for i, qid in enumerate(ranked_ids, start=1):
        if qid in gold_ids:
            return i
    return None


def summarize(ranks, total):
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


def rank_lexical(question, candidates):
    scored = [(question_similarity(question, c["question"]), c["id"]) for c in candidates]
    scored.sort(key=lambda x: x[0], reverse=True)
    return [qid for _, qid in scored]


def rank_semantic(question, candidates, model, cache):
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
    scores = defaultdict(float)
    for ranked in (ranked_a, ranked_b):
        for rank, qid in enumerate(ranked, start=1):
            scores[qid] += 1.0 / (k + rank)
    return sorted(scores, key=lambda q: scores[q], reverse=True)


def run_deployed(engine, landmark_id, question):
    place = engine.LANDMARK_BY_ID[landmark_id]
    route = route_question(question)
    if route.get("route") == "visual":
        return None, "visual_route"
    ans, external_intent = engine.answer_known_local(place, question, route_info=route)
    if external_intent is not None:
        return None, "needs_external"
    return ans, ans.get("answer_source", "")


def deployed_is_correct(ans, gold_rows):
    if ans is None:
        return False
    matched = ans.get("matched_question")
    if matched:
        return (norm(matched) in {norm(r["question"]) for r in gold_rows}
                or norm(ans.get("answer") or "") in {norm(r["answer"]) for r in gold_rows})
    text = norm(ans.get("answer") or "")
    return any(norm(r["answer"]) and norm(r["answer"]) in text for r in gold_rows)


def evaluate_out_of_kb(engine):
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


def main():
    if not EVAL_PATH.exists():
        print(f"[LỖI] Không tìm thấy {EVAL_PATH}")
        return 1

    eval_data = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
    items = eval_data["items"]
    qa_all = json.loads(QA_PATH.read_text(encoding="utf-8"))

    lm_ids = sorted({it["landmark_id"] for it in items}, key=len, reverse=True)
    by_landmark = defaultdict(list)
    for qa in qa_all:
        for lid in lm_ids:
            if qa["id"].startswith(lid + "_"):
                by_landmark[lid].append(qa)
                break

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

    engine = None
    try:
        from hcm_tourvqa import ai_engine as engine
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
        if c == "deployed":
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


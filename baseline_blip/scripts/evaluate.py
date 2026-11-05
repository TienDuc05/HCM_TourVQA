import argparse
import json
import time

import blip_utils as B
import torch

from dataset import ImageCache
from eval_common import (ARTIFACTS, ROOT, TEST_QUESTIONS, UNKNOWN_QUESTIONS, Grader, build_out_of_kb_pairs,
                         build_pairs, build_unknown_pairs, landmark_mentions, load_kb, norm, summarize,
                         write_jsonl)

KB_LIKE_F1 = 0.5


def kb_like(pred, grader):
    best, _ = grader.nearest(norm(pred))
    return best >= KB_LIKE_F1


def run_known(model, processor, cache, pairs, grader, bs):
    preds = B.predict_pairs(model, processor, cache, pairs, batch_size=bs, log=print)
    rows = []
    for p, pred in zip(pairs, preds):
        g = grader.grade(pred, p["gold_qa_ids"])
        rows.append({**p, "prediction": pred, **g,
                     "landmark_named": landmark_mentions(pred)})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", default=str(ROOT / "baseline_blip" / "checkpoints" / "best_model"))
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--skip_pretrained", action="store_true", help="bỏ hàng đối chứng BLIP gốc")
    args = ap.parse_args()

    kb = load_kb()
    grader = Grader(kb)
    test_pairs = build_pairs("test", TEST_QUESTIONS)
    unknown_pairs = build_unknown_pairs()
    ookb_pairs = build_out_of_kb_pairs()
    cache = ImageCache()
    cache.preload([p["image"] for p in test_pairs + unknown_pairs + ookb_pairs])
    dev = B.device()
    result = {"model_dir": args.model_dir, "decoding": "greedy",
              "test_questions": str(TEST_QUESTIONS.relative_to(ROOT)), "counts": {
                  "test_pairs": len(test_pairs), "test_images": len({p["image"] for p in test_pairs}),
                  "unknown_pairs": len(unknown_pairs), "out_of_kb_pairs": len(ookb_pairs)}}

    if not args.skip_pretrained:
        print("[0] BLIP gốc (chưa fine-tune) trên 214 cặp Test...")
        model, processor = B.load(B.MODEL_NAME, dev)
        rows = run_known(model, processor, cache, test_pairs, grader, args.batch_size)
        result["pretrained_known"] = summarize(rows)
        result["pretrained_examples"] = [{k: r[k] for k in ("question", "prediction")} for r in rows[:5]]
        del model
        torch.cuda.empty_cache()

    print("[1] BLIP fine-tune — ảnh Test đã biết × câu hỏi giữ riêng...")
    t0 = time.time()
    model, processor = B.load(args.model_dir, dev)
    rows = run_known(model, processor, cache, test_pairs, grader, args.batch_size)
    sec = time.time() - t0
    write_jsonl(ARTIFACTS / "predictions_blip_test.jsonl", rows)
    s = summarize(rows)
    named = [r for r in rows if r["landmark_named"]]
    s["answers_naming_a_landmark"] = len(named)
    s["named_landmark_correct"] = round(sum(r["landmark_id"] in r["landmark_named"] for r in named)
                                        / max(1, len(named)), 4)
    s["seconds_per_pair"] = round(sec / max(1, len(rows)), 3)
    result["finetuned_known"] = s

    print("[2] Ảnh lạ × câu hỏi chung...")
    preds = B.predict_pairs(model, processor, cache, unknown_pairs, batch_size=args.batch_size)
    urows = [{**p, "prediction": pr, "landmark_named": landmark_mentions(pr), "kb_like": kb_like(pr, grader)}
             for p, pr in zip(unknown_pairs, preds)]
    write_jsonl(ARTIFACTS / "predictions_blip_unknown.jsonl", urows)
    ident = [r for r in urows if r["question"] == UNKNOWN_QUESTIONS[0]]
    result["unknown"] = {
        "n": len(urows),
        "answered": round(sum(bool(norm(r["prediction"])) for r in urows) / len(urows), 4),
        "identity_question_names_a_landmark": round(sum(bool(r["landmark_named"]) for r in ident) / max(1, len(ident)), 4),
        "kb_like_answer": round(sum(r["kb_like"] for r in urows) / len(urows), 4),
        "examples": [{k: r[k] for k in ("image", "question", "prediction")} for r in urows[:6]],
    }

    print("[3] Câu hỏi thực tế ngoài kho...")
    preds = B.predict_pairs(model, processor, cache, ookb_pairs, batch_size=args.batch_size)
    orows = [{**p, "prediction": pr, "kb_like": kb_like(pr, grader)} for p, pr in zip(ookb_pairs, preds)]
    write_jsonl(ARTIFACTS / "predictions_blip_out_of_kb.jsonl", orows)
    result["out_of_kb"] = {
        "n": len(orows),
        "answered": round(sum(bool(norm(r["prediction"])) for r in orows) / len(orows), 4),
        "kb_like_answer": round(sum(r["kb_like"] for r in orows) / len(orows), 4),
        "examples": [{k: r[k] for k in ("landmark_id", "question", "prediction")} for r in orows[:: max(1, len(orows) // 8)]],
    }

    out = ARTIFACTS / "benchmark_blip_baseline.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")

    k = result["finetuned_known"]
    print("\n===== BLIP fine-tune — Test =====")
    print(f"Ảnh đã biết ({k['n']} cặp): đúng — chứa nguyên văn đáp án {k['contains_gold']:.4f} · đáp án gần "
          f"nhất (dễ dãi) {k['nearest_correct']:.4f} · token-F1 {k['token_f1']:.4f} · ROUGE-L {k['rouge_l']:.4f}")
    print(f"  theo nhóm (chứa nguyên văn): {k['by_category_contains_gold']}")
    print(f"  câu trả lời có nêu tên địa danh: {k['answers_naming_a_landmark']} — đúng địa danh "
          f"{k['named_landmark_correct']:.4f}")
    if "pretrained_known" in result:
        p = result["pretrained_known"]
        print(f"  (BLIP gốc chưa fine-tune: chứa nguyên văn {p['contains_gold']:.4f}, gần nhất "
              f"{p['nearest_correct']:.4f}, F1 {p['token_f1']:.4f})")
    u = result["unknown"]
    print(f"Ảnh lạ ({u['n']} cặp): trả lời {u['answered']:.0%} · gọi tên một trong 50 địa danh (câu 'Đây là địa "
          f"danh nào?') {u['identity_question_names_a_landmark']:.0%} · trả lời y như đáp án trong kho {u['kb_like_answer']:.0%}")
    o = result["out_of_kb"]
    print(f"Câu hỏi ngoài kho ({o['n']} cặp): trả lời {o['answered']:.0%} · bằng một đáp án trong kho {o['kb_like_answer']:.0%}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()


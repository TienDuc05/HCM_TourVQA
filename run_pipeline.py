"""
run_pipeline.py — TÁI LẬP toàn bộ số liệu hiện hành bằng 1 lệnh (V5.23, 6/10/2026).

    python run_pipeline.py                 # ~7–15 phút trên CPU (dùng cache đặc trưng nếu còn hợp lệ)
    python run_pipeline.py --with-blip     # thêm đo baseline BLIP (cần .venv_gpu + GPU)
    python run_pipeline.py --summary-only  # chỉ in lại bảng số liệu từ kết quả đã có

Các bước (log từng bước: artifacts/pipeline_logs/):
  1. scripts/audit_duplicates.py          ảnh trùng / rò rỉ giữa các bộ ảnh — có vấn đề thì DỪNG
  2. scripts/prepare_experiment.py --skip-unknown-download --max-fpr 0.20
                                          nhận diện: GIỮ split, index, hiệu chỉnh ngưỡng trên
                                          Validation (ảnh lạ bị nhận nhầm <= 20%), đo Test
  3. scripts/evaluate_question_mention.py tên địa danh trong câu hỏi
  4. scripts/evaluate_qa_retrieval.py     hỏi đáp (địa danh cho trước): tập 212 câu, tập phát
                                          triển qa_dev_v521, tập GIỮ RIÊNG qa_eval_heldout_v516,
                                          và 14 câu ngoài kho × mọi địa danh
  5. scripts/test_paraphrases.py          kiểm thử hồi quy
  6. scripts/evaluate_end_to_end.py --tag current
                                          đầu-cuối: ảnh + câu hỏi -> câu trả lời
  7. (--with-blip) vqa_model/scripts/evaluate.py bằng .venv_gpu
Cuối cùng in bảng tóm tắt và ghi artifacts/pipeline_summary.json.

KHÔNG tải dữ liệu từ mạng, KHÔNG cài thư viện, KHÔNG chia lại tập (split giữ nguyên — xem
README "Tái lập số liệu"). Benchmark Test đã tham gia chọn phiên bản ở V5.30/V5.35;
tập giữ riêng QA đã dùng để sửa ở V5.37. Giữ rõ giới hạn đó khi báo cáo số liệu.

Bản cũ (giai đoạn đầu: giải nén project.zip, tải ảnh Wikipedia, cài thư viện, fine-tune BLIP
chia train/test theo địa danh) lưu ở artifacts/legacy/run_pipeline_v1.py — không chạy được với
dataset hiện tại (ảnh nằm trong images/<id>/, các script đã đổi tham số).
"""

import argparse
import io
import json
import os
import re
import subprocess
import sys
import time
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any, cast

for _stream in (sys.stdout, sys.stderr):  # Windows cp1252 không in được tiếng Việt
    if isinstance(_stream, io.TextIOWrapper):  # None khi chạy bằng pythonw; chỉ TextIOWrapper có reconfigure
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except (OSError, ValueError):
            pass

ROOT = Path(__file__).resolve().parent
ART = ROOT / "artifacts"
META = ROOT / "vqa_dataset" / "data" / "metadata"
LOGS = ART / "pipeline_logs"
PY = sys.executable
VENV_GPU = ROOT / ".venv_gpu" / "Scripts" / "python.exe"


def child_env(extra: dict[str, str] | None = None, online: bool = False) -> dict[str, str]:
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8",
           "HF_HOME": str(ROOT / ".hf_home"), "HF_HUB_DISABLE_SYMLINKS_WARNING": "1"}
    if not online:
        env["HF_HUB_OFFLINE"] = "1"  # chỉ dùng mô hình đã có trong .hf_home
    env.update(extra or {})
    return env


def run_step(n: int | str, name: str, cmd: Sequence[str | Path], env: dict[str, str],
             allow_fail: bool = False) -> tuple[int, Path]:
    LOGS.mkdir(parents=True, exist_ok=True)
    log = LOGS / f"{n}_{name}.log"
    print(f"[{n}] {name} ...", end=" ", flush=True)
    t0 = time.time()
    with log.open("w", encoding="utf-8") as f:
        code = subprocess.call([str(c) for c in cmd], cwd=str(ROOT), env=env, stdout=f, stderr=subprocess.STDOUT)
    sec = time.time() - t0
    print(f"{'xong' if code == 0 else f'LỖI (mã {code})'} sau {sec:.0f}s — log: {log.relative_to(ROOT)}")
    if code != 0 and not allow_fail:
        tail = log.read_text(encoding="utf-8", errors="replace").splitlines()[-25:]
        print("    " + "\n    ".join(tail))
        raise SystemExit(f"[DỪNG] Bước {n} ({name}) thất bại.")
    return code, log


def sub(d: dict[str, Any], key: str) -> dict[str, Any]:
    """d[key] nếu là dict, ngược lại dict rỗng (kết quả JSON có thể thiếu mục)."""
    return d.get(key) or {}


def load(path: str) -> dict[str, Any]:
    """Kết quả JSON trong artifacts/ (rỗng nếu chưa có)."""
    p = ART / path
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def evaluation_coverage() -> dict[str, dict[str, Any]]:
    """Đếm phạm vi từ metadata, không chạy mô hình hoặc sửa bộ đánh giá."""
    def read_meta(name: str) -> Any:
        path = META / name
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    landmarks: list[dict[str, Any]] = read_meta("landmarks.json") or []
    class_ids = {str(x["id"]) for x in landmarks}
    split = read_meta("split_manifest.json").get("classes", {})
    heldout = read_meta("qa_eval_heldout_v516.json")
    heldout_items = heldout.get("items", [])
    qa_ids = {x["landmark_id"] for x in heldout_items if x.get("landmark_id") in class_ids}
    test_ids = {lid for lid, row in split.items() if row.get("test") and lid in class_ids}
    e2e_ids = test_ids & qa_ids
    excluded_ids = test_ids - qa_ids
    independent = read_meta("qa_test_independent.json")
    independent_items = [x for x in independent.get("items", []) if not x.get("example")]
    independent_ids = {x["landmark_id"] for x in independent_items if x.get("landmark_id") in class_ids}
    return {
        "recognition": {"configured_classes": len(class_ids), "classes_with_test_images": len(test_ids),
                        "classes_without_test_images": sorted(class_ids - test_ids)},
        "qa_heldout": {"classes": len(qa_ids), "questions": len(heldout_items),
                       "used_for_development": True},
        "end_to_end": {"classes": len(e2e_ids),
                       "known_test_images": sum(len(split[lid]["test"]) for lid in e2e_ids),
                       "excluded_test_images": sum(len(split[lid]["test"]) for lid in excluded_ids),
                       "excluded_landmark_ids": sorted(excluded_ids)},
        "qa_independent": {"classes": len(independent_ids), "questions": len(independent_items),
                           "frozen": bool(independent.get("frozen")),
                           "placeholder": not independent_items,
                           "author": independent.get("author"), "created": independent.get("created")},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Tái lập toàn bộ số liệu hiện hành (offline).")
    ap.add_argument("--with-blip", action="store_true", help="thêm đo baseline BLIP bằng .venv_gpu (cần GPU)")
    ap.add_argument("--online", action="store_true", help="cho phép tải mô hình từ Hugging Face nếu thiếu")
    ap.add_argument("--summary-only", action="store_true", help="chỉ in bảng tóm tắt từ kết quả đã có, không chạy lại")
    ap.add_argument("--allow-missing-images", action="store_true",
                    help="(V5.37) vẫn chạy khi thiếu ảnh trong split — số liệu sẽ khác báo cáo")
    ap.add_argument("--recognition-max-fpr", type=float, default=0.20,
                    help="giới hạn FPR trên Validation khi hiệu chỉnh nhận diện (V5.39: 0.20)")
    args = ap.parse_args()
    env = child_env(online=args.online)
    started = time.time()
    version = (ROOT / "VERSION").read_text(encoding="utf-8").strip() if (ROOT / "VERSION").exists() else "?"
    print(f"HCM TourVQA {version} — tái lập số liệu ({datetime.now():%Y-%m-%d %H:%M})\n")
    if not args.summary_only:
        # V5.37: bản nộp không kèm 58 ảnh báo chí (giấy phép chỉ nghiên cứu nội bộ). Thiếu ảnh thì bước
        # chia tập sẽ dựng lại split không có chúng -> số liệu KHÁC báo cáo. Dừng và giải thích thay vì
        # âm thầm cho số khác.
        split = json.loads((META / "split_manifest.json").read_text(encoding="utf-8"))["classes"]
        missing = [f for c in split.values() for sp in ("reference", "validation", "test")
                   for f in c.get(sp, []) if not (ROOT / f).exists()]
        if missing and not args.allow_missing_images:
            raise SystemExit(
                f"[DỪNG] Thiếu {len(missing)} ảnh trong split (vd {missing[0]}). Bản nộp không kèm ảnh báo chí "
                "giấy phép 'chỉ nghiên cứu nội bộ' (danh sách: vqa_dataset/data/metadata/research_only_excluded.json). "
                "Web vẫn chạy đúng vì index đã chứa đặc trưng của chúng; tái lập ĐÚNG số liệu cần bộ ảnh đầy đủ. "
                "Thêm --allow-missing-images để vẫn chạy trên phần còn lại (số sẽ khác báo cáo).")

    qa_runs: dict[str, tuple[dict[str, str], str]] = {
        "212": ({}, "benchmark_qa_retrieval.json"),
        "dev": ({"QA_EVAL_FILE": "vqa_dataset/data/metadata/qa_dev_v521.json",
                 "QA_EVAL_OUT": "artifacts/benchmark_qa_dev_current.json"}, "benchmark_qa_dev_current.json"),
        "heldout": ({"QA_EVAL_FILE": "vqa_dataset/data/metadata/qa_eval_heldout_v516.json",
                     "QA_EVAL_OUT": "artifacts/benchmark_qa_heldout_current.json"}, "benchmark_qa_heldout_current.json"),
    }
    if not args.summary_only:
        # 1. Dữ liệu sạch trước đã: ảnh trùng khác nhãn / rò rỉ giữa các tập làm mọi số liệu sai.
        run_step(1, "audit_duplicates", [PY, "scripts/audit_duplicates.py"], env)
        audit = load("duplicate_audit.json") or {}
        problems = {k: len(audit.get(k) or ()) for k in ("cross_class", "cross_split_same_class", "cross_set")}
        if any(problems.values()):
            raise SystemExit(f"[DỪNG] Kiểm tra ảnh trùng phát hiện vấn đề {problems} — xem "
                             "artifacts/duplicate_audit.json, xử lý (audit_duplicates.py --quarantine) rồi chạy lại.")

        run_step(2, "recognition", [PY, "scripts/prepare_experiment.py", "--skip-unknown-download",
                                     "--max-fpr", str(args.recognition_max_fpr)], env)
        run_step(3, "question_mention", [PY, "scripts/evaluate_question_mention.py"], env)
        for i, (name, (extra, _)) in enumerate(qa_runs.items()):
            run_step(f"4{'abc'[i]}", f"qa_{name}", [PY, "scripts/evaluate_qa_retrieval.py"],
                     child_env(extra, online=args.online))
        run_step(5, "test_paraphrases", [PY, "scripts/test_paraphrases.py"], env)
        run_step(6, "end_to_end", [PY, "scripts/evaluate_end_to_end.py", "--tag", "current"], env)
        if args.with_blip:
            if VENV_GPU.exists():
                run_step(7, "blip_baseline", [VENV_GPU, "vqa_model/scripts/evaluate.py"], env, allow_fail=True)
            else:
                print("[7] bỏ qua BLIP: chưa có .venv_gpu (xem vqa_model/README.md)")

    audit = load("duplicate_audit.json") or {}
    tlog = LOGS / "5_test_paraphrases.log"
    m = re.search(r"Passed (\d+)/(\d+)", tlog.read_text(encoding="utf-8", errors="replace")) if tlog.exists() else None
    tests = f"{m.group(1)}/{m.group(2)}" if m else "chưa chạy"

    # ---------------- tóm tắt ----------------
    rec = load("benchmark_landmark_50.json") or {}
    cal = load("threshold_calibration.json") or {}
    men = load("question_mention_eval.json") or {}
    qa = {k: load(f) or {} for k, (_, f) in qa_runs.items()}
    e2e = load("benchmark_end_to_end_current.json") or {}
    blip = load("benchmark_blip_baseline.json") or {}
    independent = load("independent_qa_eval.json") or {}
    previous_summary = load("pipeline_summary.json") or {}
    coverage = evaluation_coverage()
    recorded_version = previous_summary.get("metrics_version") or previous_summary.get("version") or "không ghi phiên bản"
    if not m and args.summary_only:
        # V5.39: bản nộp không kèm artifacts/pipeline_logs/ -> giữ kết quả hồi quy đã ghi, không ghi đè "chưa chạy"
        tests = previous_summary.get("regression_tests") or tests

    def d_hit(r: dict[str, Any]) -> Any:
        return sub(sub(r, "overall"), "deployed").get("hit@1")

    s: dict[str, Any] = {
        "version": version,
        "metrics_version": recorded_version if args.summary_only else version,
        "metrics_recomputed": not args.summary_only,
        # V5.39: phần đã đo lại riêng (khi không chạy được toàn bộ) — giữ qua các lần --summary-only
        "partial_remeasure": previous_summary.get("partial_remeasure") if args.summary_only else None,
        "coverage": coverage,
        "evaluation_notes": {
            "recognition_test_used_for_version_selection": True,
            "qa_heldout_used_for_development": True,
            "independent_qa_measured_version": independent.get("version"),
            "independent_qa_is_image_question_evaluation": False,
        },
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "minutes": round((time.time() - started) / 60, 1),
        "data": {"known_images": audit.get("total_images"), "set_counts": audit.get("set_counts")},
        "recognition_test": {k: rec.get(k) for k in (
            "known_test_images", "unknown_test_images", "top1_known_accuracy", "top1_known_accuracy_ci95",
            "closed_set_top1", "top5_recall", "known_rejected_rate", "known_misidentified_rate",
            "unknown_false_positive_rate", "unknown_false_positive_rate_ci95", "auroc_score", "auroc_margin",
            "auto_or_suggest_top3", "auto_or_suggest_top5")},
        "thresholds": cal.get("decision"),
        "question_mention": {"known_with_correct_name": sub(men, "known_accuracy").get("question_with_correct_name"),
                             "unknown_with_random_name": sub(men, "unknown_false_accept").get("question_names_random_landmark")},
        "qa_deployed_hit1": {k: d_hit(v) for k, v in qa.items()},
        "qa_out_of_kb_false_rate": sub(qa["212"], "out_of_kb").get("false_answer_rate"),
        "regression_tests": tests,
        "end_to_end": {
            "pairs": sub(e2e, "known").get("n"),
            "correct": sub(e2e, "known").get("contains_gold"),
            "answered_wrong": sub(e2e, "known").get("answered_wrong"),
            "not_answered": sub(e2e, "known").get("abstained"),
            "unknown_images_answered": sub(e2e, "unknown").get("answered"),
            "out_of_kb_answered_from_kb": sub(e2e, "out_of_kb").get("answered_from_kb"),
        },
        "blip_baseline_test_correct": sub(blip, "finetuned_known").get("contains_gold"),
        "independent_qa": {"measured_version": independent.get("version"),
                           "answerable": independent.get("answerable"), "abstain": independent.get("abstain")},
    }
    (ART / "pipeline_summary.json").write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")

    def f(x: Any, nd: int = 3) -> str:
        if x is None:
            return "–"
        if isinstance(x, (list, tuple)):  # khoảng tin cậy
            vals = cast("Sequence[Any]", x)
            return "[" + "–".join(f"{v:.2f}" for v in vals) + "]"
        return f"{x:.{nd}f}" if isinstance(x, float) else str(x)

    r, e = s["recognition_test"], s["end_to_end"]
    print("\n" + "=" * 72)
    print("SỐ LIỆU HIỆN HÀNH")
    print("=" * 72)
    n_lm = len(json.loads((META / "landmarks.json").read_text(encoding="utf-8")))
    print(f"Phiên bản {version} · dữ liệu: {s['data']['known_images']} ảnh {n_lm} địa danh · các bộ: {s['data']['set_counts']}")
    if args.summary_only:
        if s["metrics_version"] == version:
            print(f"Dùng kết quả đã lưu của {version}; --summary-only không chạy lại mô hình.")
        else:
            print(f"Kết quả đã lưu của {s['metrics_version']} — chưa đo lại mã {version}.")
        pr = s["partial_remeasure"]
        if pr:
            print(f"  Riêng {', '.join(pr['parts'])}: đo lại trên {pr['version']} ({pr['date']}; {pr['how']}).")
    print("Test nhận diện đã dùng để chọn phiên bản (V5.30/V5.35); số liệu cần Test mới để xác nhận.")
    print(f"Phạm vi: nhận diện {coverage['recognition']['configured_classes']} lớp, "
          f"{coverage['recognition']['classes_with_test_images']} lớp có ảnh Test; "
          f"QA giữ riêng {coverage['qa_heldout']['classes']} lớp / {coverage['qa_heldout']['questions']} câu.")
    print(f"Nhận diện (Test {f(r['known_test_images'])} ảnh đã biết + {f(r['unknown_test_images'])} ảnh lạ):")
    print(f"  nhận đúng {f(r['top1_known_accuracy'])} {f(r['top1_known_accuracy_ci95'])} · top-1 closed-set "
          f"{f(r['closed_set_top1'])} · top-5 {f(r['top5_recall'])}")
    print(f"  từ chối oan {f(r['known_rejected_rate'])} · nhận sai địa danh {f(r['known_misidentified_rate'])} · "
          f"ảnh lạ bị nhận nhầm {f(r['unknown_false_positive_rate'])} {f(r['unknown_false_positive_rate_ci95'])}")
    print(f"  tự nhận đúng HOẶC đúng nằm trong 5 nút gợi ý khi bị từ chối: {f(r['auto_or_suggest_top5'])} "
          f"(3 nút: {f(r['auto_or_suggest_top3'])})")
    print(f"  AUROC điểm / margin {f(r['auroc_score'])} / {f(r['auroc_margin'])} · ngưỡng {s['thresholds']}")
    print(f"  câu hỏi nêu đúng tên: {f(s['question_mention']['known_with_correct_name'])} · ảnh lạ + tên ngẫu "
          f"nhiên: {f(s['question_mention']['unknown_with_random_name'])}")
    q = s["qa_deployed_hit1"]
    print(f"Hỏi đáp (luồng web, địa danh cho trước) Hit@1: tập giữ riêng {f(q['heldout'])} · tập phát triển "
          f"{f(q['dev'])} · tập 212 câu {f(q['212'])} (cả ba đã dùng để sửa nên lạc quan; "
          "bộ độc lập gốc cũng đã dùng từ V5.37, cần bộ mới để đánh giá khách quan)")
    print(f"  trả lời nhầm câu ngoài kho {f(s['qa_out_of_kb_false_rate'], 4)} · kiểm thử hồi quy {tests}")
    print(f"Đầu-cuối ({f(e['pairs'])} cặp, {coverage['end_to_end']['known_test_images']} ảnh / "
          f"{coverage['end_to_end']['classes']} lớp cũ × câu giữ riêng): đúng {f(e['correct'])} · sai "
          f"{f(e['answered_wrong'])} · không trả lời {f(e['not_answered'])}")
    print(f"  chưa chấm {coverage['end_to_end']['excluded_test_images']} ảnh Test của "
          f"{len(coverage['end_to_end']['excluded_landmark_ids'])} lớp không có câu giữ riêng.")
    print(f"  ảnh lạ bị trả lời {f(e['unknown_images_answered'])} · câu ngoài kho trả lời bằng kho "
          f"{f(e['out_of_kb_answered_from_kb'], 4)}")
    if s["blip_baseline_test_correct"] is not None:
        print(f"Baseline BLIP (giai đoạn 1, đo 2/10 trên index V5.17): đúng {f(s['blip_baseline_test_correct'])}")
    iq = coverage["qa_independent"]
    print(f"QA độc lập: {iq['questions']} câu / {iq['classes']} lớp · frozen={iq['frozen']} · "
          f"phiên bản đã đo {independent.get('version') or 'chưa có kết quả'} (địa danh cho trước).")
    print(f"\nXong sau {s['minutes']} phút -> artifacts/pipeline_summary.json")


if __name__ == "__main__":
    main()

"""
calibrate_recognition_thresholds.py — Hiệu chỉnh ngưỡng nhận diện tập mở (V5.7).

CHỈ dùng tập Validation:
  - ảnh đã biết: phần 'validation' trong split_manifest.json
  - ảnh ngoài phạm vi: vqa_dataset/data/unknown_validation/

Sửa 3 lỗi của bản V5.6:
  1. Bản cũ dò các ngưỡng mà recognize_open_set() gần như không dùng. Bản
     này dò đúng 4 tham số của luật đang chạy (recognition_core.decide_batch).
  2. Bản cũ chỉ IN lệnh $env:... ra màn hình -> evaluate/web không bao giờ
     dùng ngưỡng đã dò. Bản này GHI artifacts/threshold_calibration.json và
     ai_engine tự nạp.
  3. Bản cũ vẫn chạy khi không có ảnh unknown — khi đó thuật toán chỉ tối ưu
     độ chính xác trên ảnh đã biết và chọn ngưỡng dễ dãi nhất (nguyên nhân
     FPR 84,6%). Bản này DỪNG, trừ khi cố ý cho phép bằng --allow-no-unknown.

Cách chạy:
    python scripts/calibrate_recognition_thresholds.py
    python scripts/calibrate_recognition_thresholds.py --max-fpr 0.2
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import recog_common as rc  # noqa: E402

rc.ensure_utf8()

from recognition_core import (  # noqa: E402
    CALIBRATION_VERSION,
    auroc,
    decide_batch,
    index_fingerprint,
    save_calibration,
    sweep,
    unknown_files,
)


def main():
    ap = argparse.ArgumentParser(description="Hiệu chỉnh ngưỡng nhận diện tập mở trên Validation.")
    ap.add_argument("--max-fpr", type=float, default=None,
                    help="Giới hạn tỉ lệ nhận nhầm ảnh lạ (vd 0.2). Mặc định: tối đa điểm cân bằng.")
    ap.add_argument("--allow-no-unknown", action="store_true",
                    help="Vẫn hiệu chỉnh khi không có ảnh unknown (KHÔNG khuyến nghị).")
    ap.add_argument("--no-cache", action="store_true", help="Bỏ qua cache đặc trưng, chạy lại CLIP.")
    args = ap.parse_args()

    import ai_engine

    print("=" * 78)
    print(f"THRESHOLD CALIBRATION V{CALIBRATION_VERSION} • CHỈ DÙNG VALIDATION")
    print("=" * 78)

    known_rows = rc.split_rows("validation", ai_engine.LANDMARKS)
    un = rc.unknown_split_report()
    print(f"Ảnh Validation đã biết      : {len(known_rows)}")
    print(f"Ảnh Validation ngoài phạm vi: {un['validation_images']} "
          f"({un['validation_landmarks']} địa danh)")

    if not known_rows:
        print("\n[DỪNG] Chưa có ảnh Validation. Chạy scripts/split_dataset.py trước.")
        return 2
    if ai_engine.load_image_index() is None:
        print("\n[DỪNG] Chưa có image index. Chạy scripts/build_image_index.py trước.")
        return 2
    if un["overlap"]:
        print("\n[DỪNG] Rò rỉ dữ liệu: các địa danh sau có ảnh ở CẢ unknown_validation/ "
              f"và unknown_test/: {un['overlap']}")
        print("Chạy lại: python scripts/collect_unknown_test.py  (script tự dọn về đúng tập)")
        return 2
    if un["validation_images"] == 0 and not args.allow_no_unknown:
        print("\n[DỪNG] unknown_validation/ đang rỗng.")
        print("Không có ảnh lạ thì điểm cân bằng suy biến thành chỉ còn độ chính xác trên ảnh")
        print("đã biết -> ngưỡng dễ dãi nhất luôn thắng (chính là lỗi FPR 84,6% ngày 15/9).")
        print("Chạy trước: python scripts/collect_unknown_test.py")
        return 2

    print("\nTrích đặc trưng CLIP (mỗi ảnh chạy CLIP đúng 1 lần)...")
    fk = rc.extract_features(known_rows, "validation_known", use_cache=not args.no_cache, label="đã biết")
    unk_items = [(-1, p) for p in unknown_files(rc.UNKNOWN_VAL)]
    fu =rc.extract_features(unk_items, "validation_unknown", use_cache=not args.no_cache, label="ngoài phạm vi") \
        if unk_items else None
    for f in (fk, fu):
        for e in (f or {}).get("errors", []):
            print(f"  BỎ QUA {e['file']}: {e['error']}")

    Rk, Zk, yk = rc.retrieval_R(fk), fk["Z"], fk["y"]
    Ru = rc.retrieval_R(fu) if fu else None
    Zu = fu["Z"] if fu else None

    best, ranked = sweep(Rk, Zk, yk, Ru, Zu, max_fpr=args.max_fpr)

    # Bảng ablation theo trọng số hợp nhất w (w=0: chỉ truy hồi ảnh).
    print("\nCấu hình tốt nhất theo từng trọng số zero-shot w (trên Validation):")
    print(f"  {'w':>4} {'đồng thuận':>10} {'T':>7} {'M':>7} {'đúng&nhận':>10} {'từ chối lạ':>10} {'cân bằng':>9}")
    seen = set()
    per_w = []
    for c in ranked:
        k = (c["fusion_weight"], c["require_agreement"])
        if k in seen:
            continue
        seen.add(k)
        per_w.append(c)
    for c in sorted(per_w, key=lambda c: (c["fusion_weight"], c["require_agreement"])):
        print(f"  {c['fusion_weight']:>4.1f} {('có' if c['require_agreement'] else 'không'):>10} "
              f"{c['accept_score']:>7.4f} {c['accept_margin']:>7.4f} {c['known_acc']:>10.4f} "
              f"{c['unknown_reject']:>10.4f} {c['balanced']:>9.4f}")

    # Độ đo không phụ thuộc ngưỡng với w đã chọn.
    dk = decide_batch(Rk, Zk, {**best, "accept_score": -np.inf, "accept_margin": -np.inf})
    du = decide_batch(Ru, Zu, {**best, "accept_score": -np.inf, "accept_margin": -np.inf}) if fu else None
    closed_top1 = float((dk["pred"] == yk).mean())
    au_score = auroc(dk["score"], du["score"]) if du else None
    au_margin = auroc(dk["margin"], du["margin"]) if du else None

    metrics = {
        "objective": f"max known_acc với FPR <= {args.max_fpr}" if args.max_fpr is not None else "max balanced",
        "known_acc": best["known_acc"],
        "unknown_reject": best["unknown_reject"],
        "fpr": best["fpr"],
        "balanced": best["balanced"],
        "closed_set_top1": closed_top1,
        "auroc_score": au_score,
        "auroc_margin": au_margin,
        "plateau_size": best.get("plateau_size"),
        "per_fusion_weight": per_w,
    }
    counts = {"known_validation": int(len(yk)),
              "unknown_validation": int(0 if Zu is None else len(Zu)),
              "unknown_validation_landmarks": un["validation_landmarks"]}
    out = rc.ARTIFACTS / "threshold_calibration.json"
    save_calibration(out, best, metrics, counts,
                     index_fingerprint(ai_engine.INDEX_META_PATH), ai_engine.RETRIEVAL_MODEL_ID)

    print("\n" + "-" * 78)
    print("NGƯỠNG ĐƯỢC CHỌN (luật V5.7: s = r + w·z; nhận khi s ≥ T và s1 − s2 ≥ M)")
    print(f"  w (trọng số zero-shot)  = {best['fusion_weight']}")
    print(f"  T (điểm tối thiểu)      = {best['accept_score']:.4f}")
    print(f"  M (margin tối thiểu)    = {best['accept_margin']:.4f}")
    print(f"  đòi hai tín hiệu trùng  = {'có' if best['require_agreement'] else 'không'}")
    b = best.get("background_margin")
    print(f"  B (cách lớp nền, V5.11) = {'tắt' if b is None else f'{b:.4f}'}")
    print(f"Trên Validation: nhận đúng {best['known_acc']:.4f} | từ chối ảnh lạ "
          f"{best['unknown_reject']:.4f} | cân bằng {best['balanced']:.4f}")
    if au_score is not None:
        print(f"AUROC (không phụ thuộc ngưỡng): điểm {au_score:.4f} | margin {au_margin:.4f}")
    if counts["unknown_validation"] and counts["unknown_validation"] < 20:
        print(f"[LƯU Ý] Chỉ có {counts['unknown_validation']} ảnh lạ để hiệu chỉnh — nên tải thêm "
              "(--per-landmark 3 hoặc 4) để ngưỡng ổn định hơn.")
    print(f"\nĐã ghi: {out}")
    print("ai_engine tự nạp file này — KHÔNG cần đặt biến môi trường.")
    print("Không dùng Test để chọn ngưỡng. Tiếp theo: python scripts/evaluate_landmark_50.py")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

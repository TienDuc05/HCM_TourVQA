"""
prepare_experiment.py — Chạy TRỌN thực nghiệm nhận diện bằng 1 lệnh (V5.7).

    python scripts/prepare_experiment.py

Mặc định an toàn: GIỮ split hiện có (V5.19; --fresh-split để chia lại từ đầu), KHÔNG tải ảnh lạ
(V5.25; --download-unknown để tải bù), hiệu chỉnh tối đa nhận đúng với ảnh lạ bị nhận nhầm <= 20%
trên Validation (V5.20; --balanced = mục tiêu cũ). Lệnh trơn tái lập đúng số liệu hiện hành.

Các bước (bước nào đã xong và dữ liệu không đổi thì tự bỏ qua):
  0. Tải/sắp xếp ảnh địa danh NGOÀI phạm vi vào unknown_validation/ và
     unknown_test/ (chia theo địa danh, không chồng lấn)
  1. Chia Reference / Validation / Test cho 50 địa danh
  2. Build index từ Reference + Validation (V5.28; --reference-only-index = chỉ Reference), không có Test
  3. Hiệu chỉnh ngưỡng CHỈ trên Validation -> artifacts/threshold_calibration.json
  4. Benchmark trên Test, so sánh luật V5.6 cũ và V5.7 mới

Không cần đặt $env:PYTHONUTF8 — script tự bật UTF-8 cho mọi bước con.
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

ROOT = Path(__file__).resolve().parents[1]
CHILD_ENV = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}


def run(args, required=True, label=""):
    print("\n>", " ".join(str(x) for x in args), flush=True)
    code = subprocess.call([str(x) for x in args], cwd=str(ROOT), env=CHILD_ENV)
    if required and code != 0:
        print(f"\n[DỪNG] Bước '{label}' thất bại (mã {code}). Đọc thông báo ngay phía trên.")
        raise SystemExit(code)
    return code


def count_images(folder):
    exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    return sum(1 for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in exts) if folder.exists() else 0


def main():
    ap = argparse.ArgumentParser(description="Chạy thực nghiệm nhận diện tập mở không rò rỉ dữ liệu.")
    ap.add_argument("--seed", type=int, default=20260828)
    ap.add_argument("--unknown-per-landmark", type=int, default=3,
                    help="Số ảnh mỗi địa danh ngoài phạm vi (mặc định 3)")
    # V5.25: KHÔNG tải ảnh lạ là mặc định — tải bù (chưa xem) vào unknown_test/ làm đổi tập Test.
    ap.add_argument("--skip-unknown-download", action="store_true",
                    help="(mặc định từ V5.25, giữ để lệnh cũ vẫn chạy) Không tải ảnh ngoài phạm vi")
    ap.add_argument("--download-unknown", action="store_true",
                    help="Tải bù ảnh ngoài phạm vi (chỉ vào Validation trừ khi collect_unknown_test.py "
                         "được gọi với --allow-test-change); ảnh mới phải được XEM trước khi hiệu chỉnh")
    # V5.20: mặc định ưu tiên NHẬN ĐÚNG ảnh đã biết với ảnh lạ bị nhận nhầm <= 10% trên Validation
    # (yêu cầu người dùng 5/10). --balanced: mục tiêu cũ (V5.7–V5.19) = (nhận đúng + từ chối ảnh lạ)/2.
    ap.add_argument("--max-fpr", type=float, default=0.20,
                    help="Giới hạn tỉ lệ nhận nhầm ảnh lạ trên Validation khi hiệu chỉnh (V5.39: 0.20)")
    ap.add_argument("--balanced", action="store_true",
                    help="Hiệu chỉnh theo điểm cân bằng như V5.7–V5.19 (bỏ qua --max-fpr)")
    ap.add_argument("--rebuild-index", action="store_true", help="Build lại index dù còn mới")
    # V5.28: index mặc định gồm cả ảnh Validation (hiệu chỉnh chấm chéo 5 phần)
    ap.add_argument("--reference-only-index", action="store_true",
                    help="Index chỉ Reference + lớp nền như V5.7–V5.27 (tái lập số liệu cũ)")
    ap.add_argument("--no-index-views", action="store_true",
                    help="Không lưu góc nhìn lật / ô giữa trong index (như V5.29 trở về trước)")
    # V5.19: GIỮ split là mặc định. Split hiện tại được tạo dần qua nhiều đợt --keep-existing
    # (gom nhóm ảnh cùng nguồn về Reference để chặn rò rỉ); chia lại từ đầu (thử 5/10) đổi
    # 24/107 ảnh Test và có thể đưa lại ảnh cùng bài báo vào Test -> số liệu không tái lập được.
    ap.add_argument("--keep-split", action="store_true",
                    help="(mặc định từ V5.19, giữ để lệnh cũ vẫn chạy) Giữ Validation/Test; ảnh mới vào Reference")
    ap.add_argument("--fresh-split", action="store_true",
                    help="Chia lại Reference/Validation/Test TỪ ĐẦU — đổi tập Test, số liệu cũ không còn so được")
    ap.add_argument("--no-cache", action="store_true", help="Chạy lại CLIP, bỏ qua cache đặc trưng")
    args = ap.parse_args()

    py = sys.executable
    S = ROOT / "scripts"
    data = ROOT / "vqa_dataset" / "data"

    run([py, S / "check_dataset_balance.py"], required=False, label="kiểm tra cân bằng")
    run([py, S / "audit_duplicates.py"], required=False, label="kiểm tra ảnh trùng")

    print("\n[0/4] Ảnh địa danh NGOÀI phạm vi (unknown_validation/ + unknown_test/)...")
    if not args.download_unknown:
        print("Không tải ảnh lạ (mặc định; tải bù: --download-unknown).")
    else:
        run([py, S / "collect_unknown_test.py", "--per-landmark", args.unknown_per_landmark],
            required=False, label="tải ảnh ngoài phạm vi")
    n_uv = count_images(data / "unknown_validation")
    n_ut = count_images(data / "unknown_test")
    print(f"unknown_validation: {n_uv} ảnh | unknown_test: {n_ut} ảnh")
    if n_uv == 0:
        print("\n[DỪNG] unknown_validation/ rỗng -> không hiệu chỉnh được khả năng từ chối ảnh lạ.")
        print("Kiểm tra mạng rồi chạy lại lệnh này (ảnh đã tải sẽ được giữ, không tải lại).")
        raise SystemExit(2)
    # V5.11: ảnh lạ phải được người xem trước — bộ V5.7 chứa ảnh Dinh Độc Lập / Bến
    # Thành lặp 26 lần mà không ai phát hiện vì không có bước xem.
    review_path = data / "metadata" / "unknown_review.json"
    seen = set(json.loads(review_path.read_text(encoding="utf-8")).get("reviewed", [])) \
        if review_path.exists() else set()
    unseen = [p.name for d in (data / "unknown_validation", data / "unknown_test") if d.exists()
              for p in d.iterdir() if p.is_file() and p.name not in seen]
    if unseen:
        print(f"\n[DỪNG] {len(unseen)} ảnh lạ CHƯA được xem (vd {unseen[0]}). Chạy:")
        print("  python scripts/collect_unknown_test.py sheets")
        print("  python scripts/collect_unknown_test.py review --reject <tên file sai ...>")
        raise SystemExit(2)

    print("\n[1/4] Chia Reference/Validation/Test...")
    if args.fresh_split:
        print("CHÚ Ý (--fresh-split): chia lại từ đầu -> tập Test đổi, số liệu trong README không còn so được.")
    else:
        print("Giữ Validation/Test hiện có; ảnh mới vào Reference (chia lại từ đầu: --fresh-split).")
    run([py, S / "split_dataset.py", "--seed", args.seed] + (["--fresh"] if args.fresh_split else ["--keep-existing"]),
        label="chia tập")

    print("\n[2/4] Build index từ Reference" + ("" if args.reference_only_index else " + Validation (V5.28)")
          + " — KHÔNG có ảnh Test...")
    run([py, S / "build_image_index.py"] + (["--force"] if args.rebuild_index else [])
        + (["--reference-only"] if args.reference_only_index else [])
        + (["--no-views"] if args.no_index_views else []), label="build index")

    print("\n[3/4] Hiệu chỉnh ngưỡng CHỈ trên Validation...")
    cal = [py, S / "calibrate_recognition_thresholds.py"]
    if args.max_fpr is not None and not args.balanced:
        cal += ["--max-fpr", args.max_fpr]
    if args.no_cache:
        cal += ["--no-cache"]
    run(cal, label="hiệu chỉnh")

    print("\n[4/4] Benchmark trên Test (chưa từng dùng ở các bước trên)...")
    run([py, S / "evaluate_landmark_50.py"] + (["--no-cache"] if args.no_cache else []), label="đánh giá")

    print("\n" + "=" * 78)
    print("HOÀN TẤT THỰC NGHIỆM")
    print("Split manifest : vqa_dataset/data/metadata/split_manifest.json")
    print("Reference index: artifacts/image_index.npz")
    print("Ngưỡng         : artifacts/threshold_calibration.json  (web tự nạp)")
    print("Benchmark      : artifacts/benchmark_landmark_50.json")
    print("=" * 78)


if __name__ == "__main__":
    main()

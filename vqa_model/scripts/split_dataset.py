"""
split_dataset.py — KHÔNG CÒN DÙNG từ V5.17 (giữ lại để đối chiếu thiết kế cũ).

Chia theo địa danh khiến địa danh ở tập test chưa từng được học, trong khi câu hỏi là kiến
thức riêng của từng địa danh -> độ chính xác ≈ 0 do cách chia, không đo được gì. Baseline
nay dùng chung split ẢNH của hệ thống chính (split_manifest.json), xem eval_common.py.

split_dataset.py
-----------------
Chia danh sách landmark id thành 3 tập train/val/test theo tỉ lệ 70/15/15.
QUAN TRỌNG: chia theo ĐỊA DANH chứ không theo từng cặp Q&A riêng lẻ, để
tránh việc cùng một địa danh vừa xuất hiện ở train vừa ở test (rò rỉ dữ liệu
-> đánh giá không phản ánh đúng khả năng tổng quát hoá của mô hình).

Cách chạy:
    python split_dataset.py --metadata ../../vqa_dataset/data/metadata/landmarks.json
"""

import sys as _sys
for _stream in (_sys.stdout, _sys.stderr):  # Windows cp1252 không in được tiếng Việt
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import argparse
import json
import random


def split_ids(landmark_ids, train_ratio=0.7, val_ratio=0.15, seed=42):
    ids = list(landmark_ids)
    random.Random(seed).shuffle(ids)

    n = len(ids)
    n_train = max(1, int(n * train_ratio))
    n_val = max(1, int(n * val_ratio))

    train_ids = ids[:n_train]
    val_ids = ids[n_train:n_train + n_val]
    test_ids = ids[n_train + n_val:]

    # Đảm bảo test không rỗng khi tổng số địa danh nhỏ
    if not test_ids:
        test_ids = [val_ids.pop()] if val_ids else [train_ids.pop()]

    return {"train": train_ids, "val": val_ids, "test": test_ids}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", required=True, help="Đường dẫn tới landmarks.json")
    parser.add_argument("--out", default="split_ids.json")
    args = parser.parse_args()

    with open(args.metadata, "r", encoding="utf-8") as f:
        landmarks = json.load(f)

    ids = [lm["id"] for lm in landmarks]
    splits = split_ids(ids)

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(splits, f, ensure_ascii=False, indent=2)

    print("Số địa danh mỗi tập:")
    for k, v in splits.items():
        print(f"  {k}: {len(v)} địa danh -> {v}")
    print(f"\nĐã lưu {args.out}")


if __name__ == "__main__":
    main()

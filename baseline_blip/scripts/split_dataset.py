import io
import sys as _sys
for _stream in (_sys.stdout, _sys.stderr):
    try:
        if isinstance(_stream, io.TextIOWrapper):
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


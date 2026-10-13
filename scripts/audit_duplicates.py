"""
audit_duplicates.py — Kiểm tra ảnh trùng lặp trong bộ dữ liệu 50 địa danh.

Phát hiện (25/9) trên index thật: 24/331 ảnh Reference là BẢN SAO Y HỆT của
ảnh thuộc địa danh KHÁC (vd cùng một file Wikimedia nằm ở cả baotangchungtich/
và baotangtphcm/). Bộ thu thập đa nguồn đã tải cùng một ảnh cho nhiều địa
danh khi kết quả tìm kiếm trùng nhau. Hậu quả:
  - Trùng KHÁC lớp: ảnh bị gán nhãn sai -> index nhiễu; nếu một bản nằm ở
    Test, bản kia ở Reference thì ảnh Test gần như chắc chắn bị nhận SAI lớp.
  - Trùng CÙNG lớp nhưng khác tập (Reference/Validation/Test): rò rỉ dữ liệu,
    làm độ chính xác cao giả.

Ba cách nhận diện trùng (gộp bằng union-find):
  1. MD5 nội dung file giống hệt
  2. dHash (hash cảm quan 64 bit) lệch <= --hamming bit: bắt ảnh cùng nội dung
     nhưng khác kích thước/nén lại
  3. Cùng mã băm URL ở cuối tên file (NNNN_nguồn_<10 hex>.jpg)

Mặc định CHỈ BÁO CÁO, không đổi dữ liệu. Với --quarantine: chuyển MỌI bản của
nhóm trùng KHÁC lớp vào vqa_dataset/data/_quarantine/ (không xoá, không biết
bản nào đúng nhãn nên loại cả nhóm). Hoàn tác bằng --restore.
Sau khi cách ly phải chạy lại: python scripts/prepare_experiment.py

Cách chạy:
    python scripts/audit_duplicates.py
    python scripts/audit_duplicates.py --quarantine
    python scripts/audit_duplicates.py --restore
"""

import argparse
import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "vqa_dataset" / "data"
IMAGES = DATA / "images"
QUARANTINE = DATA / "_quarantine"
Q_LOG = QUARANTINE / "quarantine_log.json"
SPLIT_PATH = DATA / "metadata" / "split_manifest.json"
REPORT = ROOT / "artifacts" / "duplicate_audit.json"
VALID = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
URL_HASH = re.compile(r"^\d{4}_[A-Za-z0-9]+_([0-9a-f]{10})$")


def rel(p):
    return str(p.relative_to(ROOT)).replace("\\", "/")


def dhash(path, size=8):
    with Image.open(path) as im:
        g = im.convert("L").resize((size + 1, size), Image.Resampling.LANCZOS)
        px = list(g.tobytes())
    bits = 0
    for r in range(size):
        row = px[r * (size + 1):(r + 1) * (size + 1)]
        for c in range(size):
            bits = (bits << 1) | (1 if row[c] > row[c + 1] else 0)
    return bits


class UF:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.p[b] = a


def split_of():
    if not SPLIT_PATH.exists():
        return {}
    data = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
    out = {}
    for row in data.get("classes", {}).values():
        for s in ("reference", "validation", "test"):
            for r in row.get(s, []):
                out[r] = s
    return out


def audit(hamming):
    files = sorted(p for p in IMAGES.rglob("*") if p.is_file() and p.suffix.lower() in VALID)
    labels = [p.relative_to(IMAGES).parts[0] for p in files]
    md5s, dh, bad = [], [], []
    for p in files:
        md5s.append(hashlib.md5(p.read_bytes()).hexdigest())
        try:
            dh.append(dhash(p))
        except Exception as exc:
            dh.append(None)
            bad.append({"file": rel(p), "error": str(exc)})

    uf = UF(len(files))
    first = {}
    for i, h in enumerate(md5s):
        if h in first:
            uf.union(first[h], i)
        else:
            first[h] = i
    by_url = defaultdict(list)
    for i, p in enumerate(files):
        m = URL_HASH.match(p.stem)
        if m:
            by_url[m.group(1)].append(i)
    for idxs in by_url.values():
        for j in idxs[1:]:
            uf.union(idxs[0], j)
    # dHash của ảnh gần như trơn (trắng, đen, placeholder) suy biến về toàn 0
    # hoặc toàn 1 -> mọi ảnh trơn "trùng" nhau và union-find nối chuỗi tất cả
    # thành một nhóm. Chỉ so dHash khi ảnh đủ chi tiết.
    def informative(h):
        return h is not None and 8 <= bin(h).count("1") <= 56

    for i in range(len(files)):
        if not informative(dh[i]):
            continue
        for j in range(i + 1, len(files)):
            if informative(dh[j]) and bin(dh[i] ^ dh[j]).count("1") <= hamming:
                uf.union(i, j)

    groups = defaultdict(list)
    for i in range(len(files)):
        groups[uf.find(i)].append(i)
    groups = [g for g in groups.values() if len(g) > 1]

    splits = split_of()
    cross, leak = [], []
    for g in groups:
        members = [{"file": rel(files[i]), "landmark_id": labels[i],
                    "split": splits.get(rel(files[i]), "chưa chia")} for i in g]
        if len({m["landmark_id"] for m in members}) > 1:
            cross.append(members)
        elif len({m["split"] for m in members}) > 1:
            leak.append(members)
    return files, cross, leak, groups, bad


def audit_external(hamming):
    """V5.11: trùng GIỮA các bộ ảnh — dataset 50 địa danh, ảnh lạ Validation/Test,
    lớp nền. Bản V5.7–V5.10 chỉ quét images/ nên bỏ sót việc tập ảnh lạ chứa cùng
    một ảnh Dinh Độc Lập 14 lần (dưới 14 tên địa danh, ở cả hai tập)."""
    sets = [("known", IMAGES), ("unknown_validation", DATA / "unknown_validation"),
            ("unknown_test", DATA / "unknown_test"), ("background", DATA / "background")]
    try:  # V5.34: nơi lớp nền đã thành địa danh / chụp trúng địa danh — không vào index, bỏ khỏi kiểm tra
        from collect_background import EXCLUDED as bg_excluded
    except Exception:
        bg_excluded = set()
    files, tags = [], []
    for name, folder in sets:
        if not folder.exists():
            continue
        for p in sorted(folder.rglob("*")):
            if p.is_file() and p.suffix.lower() in VALID and not any(x.startswith("_") for x in p.relative_to(folder).parts):
                grp = p.relative_to(IMAGES).parts[0] if name == "known" else p.stem.rsplit("_", 1)[0]
                if name == "background" and grp in bg_excluded:
                    continue
                files.append(p)
                tags.append((name, grp))
    md5s = [hashlib.md5(p.read_bytes()).hexdigest() for p in files]
    dh = []
    for p in files:
        try:
            dh.append(dhash(p))
        except Exception:
            dh.append(None)
    uf = UF(len(files))
    first = {}
    for i, h in enumerate(md5s):
        if h in first:
            uf.union(first[h], i)
        else:
            first[h] = i
    ok = [h is not None and 8 <= bin(h).count("1") <= 56 for h in dh]
    for i in range(len(files)):
        if not ok[i]:
            continue
        for j in range(i + 1, len(files)):
            if ok[j] and tags[i] != tags[j] and bin(dh[i] ^ dh[j]).count("1") <= hamming:
                uf.union(i, j)
    groups = defaultdict(list)
    for i in range(len(files)):
        groups[uf.find(i)].append(i)
    bad = [[{"set": tags[i][0], "group": tags[i][1], "file": rel(files[i])} for i in g]
           for g in groups.values() if len({tags[i] for i in g}) > 1]
    counts = {name: sum(1 for t in tags if t[0] == name) for name, _ in sets}
    return counts, bad


def main():
    ap = argparse.ArgumentParser(description="Kiểm tra ảnh trùng lặp giữa các địa danh / các tập.")
    ap.add_argument("--hamming", type=int, default=4, help="Ngưỡng lệch dHash coi là trùng (mặc định 4)")
    ap.add_argument("--quarantine", action="store_true", help="Cách ly nhóm trùng KHÁC lớp")
    ap.add_argument("--restore", action="store_true", help="Trả ảnh đã cách ly về chỗ cũ")
    ap.add_argument("--quarantine-review", action="store_true",
                    help="Cách ly ảnh sai nhãn đã xác nhận trong metadata/label_review.json")
    args = ap.parse_args()

    if args.quarantine_review:
        # label_review.json (25/9, ảnh sai nhãn) + image_quality_review.json (26/9, xem lại
        # từng ảnh gốc: không nhận ra địa danh / gần trùng / sai nhãn)
        rows = []
        for name in ("label_review.json", "image_quality_review.json"):
            path = DATA / "metadata" / name
            if path.exists():
                rows += json.loads(path.read_text(encoding="utf-8"))["images"]
        moved_log = json.loads(Q_LOG.read_text(encoding="utf-8")) if Q_LOG.exists() else []
        moved = 0
        for row in rows:
            src = ROOT / row["file"]
            if not src.exists():
                continue
            dst = QUARANTINE / src.relative_to(IMAGES)
            dst.parent.mkdir(parents=True, exist_ok=True)
            src.replace(dst)
            moved_log.append({"original": row["file"], "quarantined": rel(dst), "reason": row["reason"]})
            moved += 1
        Q_LOG.write_text(json.dumps(moved_log, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Đã cách ly {moved} ảnh trong danh sách xem lại (hoàn tác: --restore). Chạy lại: python scripts/prepare_experiment.py")
        return 0

    if args.restore:
        if not Q_LOG.exists():
            print("Không có ảnh nào đang bị cách ly.")
            return 0
        log = json.loads(Q_LOG.read_text(encoding="utf-8"))
        n = 0
        for row in log:
            src, dst = ROOT / row["quarantined"], ROOT / row["original"]
            if src.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                src.replace(dst)
                n += 1
        Q_LOG.write_text("[]", encoding="utf-8")
        print(f"Đã trả {n} ảnh về chỗ cũ. Chạy lại: python scripts/prepare_experiment.py")
        return 0

    files, cross, leak, groups, bad = audit(args.hamming)
    n_cross_imgs = sum(len(g) for g in cross)
    print("=" * 78)
    print("KIỂM TRA ẢNH TRÙNG LẶP")
    print("=" * 78)
    print(f"Tổng ảnh             : {len(files)}")
    print(f"Nhóm trùng           : {len(groups)}")
    print(f"Trùng KHÁC địa danh  : {len(cross)} nhóm / {n_cross_imgs} ảnh  (nhãn mâu thuẫn)")
    print(f"Trùng cùng địa danh nhưng khác tập (rò rỉ): {len(leak)} nhóm")
    for g in cross[:15]:
        shown = "  ==  ".join(f"{m['landmark_id']}[{m['split']}]" for m in g[:6])
        more = f"  (+{len(g) - 6} ảnh)" if len(g) > 6 else ""
        print(f"  ✗ {shown}{more}   ({Path(g[0]['file']).name})")
    if len(cross) > 15:
        print(f"  ... và {len(cross) - 15} nhóm khác (xem report)")
    for g in leak[:10]:
        print("  ⚠ rò rỉ: " + "  ==  ".join(f"{Path(m['file']).name}[{m['split']}]" for m in g))
    if bad:
        print(f"Ảnh không mở được: {len(bad)} (xem report)")

    ext_counts, ext_bad = audit_external(args.hamming)
    print("Giữa các bộ ảnh     : " + ", ".join(f"{k} {v}" for k, v in ext_counts.items()))
    print(f"Trùng GIỮA bộ / giữa địa danh ảnh lạ: {len(ext_bad)} nhóm")
    for g in ext_bad[:15]:
        print("  ✗ " + "  ==  ".join(f"{m['set']}:{m['group']}" for m in g[:6])
              + (f"  (+{len(g) - 6})" if len(g) > 6 else "") + f"   ({Path(g[0]['file']).name})")

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps({"total_images": len(files), "cross_class": cross,
                                  "cross_split_same_class": leak, "unreadable": bad,
                                  "cross_set": ext_bad, "set_counts": ext_counts},
                                 ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Report: {REPORT}")

    if not args.quarantine:
        if cross or leak:
            print("\nChưa thay đổi gì. Để loại ảnh trùng khác lớp khỏi dữ liệu:")
            print("  python scripts/audit_duplicates.py --quarantine")
            print("  python scripts/prepare_experiment.py")
        return 0

    moved_log = json.loads(Q_LOG.read_text(encoding="utf-8")) if Q_LOG.exists() else []
    moved = 0
    to_move = {m["file"] for g in cross for m in g}
    # Nhóm rò rỉ cùng lớp: giữ 1 bản, cách ly các bản còn lại.
    for g in leak:
        for m in g[1:]:
            to_move.add(m["file"])
    for r in sorted(to_move):
        src = ROOT / r
        if not src.exists():
            continue
        dst = QUARANTINE / src.relative_to(IMAGES)
        dst.parent.mkdir(parents=True, exist_ok=True)
        src.replace(dst)
        moved_log.append({"original": r, "quarantined": rel(dst)})
        moved += 1
    QUARANTINE.mkdir(parents=True, exist_ok=True)
    Q_LOG.write_text(json.dumps(moved_log, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nĐã cách ly {moved} ảnh vào {QUARANTINE} (hoàn tác: --restore).")
    print("BẮT BUỘC chạy lại: python scripts/prepare_experiment.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

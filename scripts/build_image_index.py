"""
build_image_index.py — Build CLIP image index CHỈ từ tập Reference.

V5.7:
  - Tự bật UTF-8 (lỗi cp1252 ngày 14/9 làm script chết ở dòng print đầu tiên).
  - Nạp CLIP MỘT lần trước vòng lặp: nếu PyTorch bị chặn (Smart App Control)
    thì dừng ngay với hướng dẫn, thay vì in 331 dòng SKIP như trước.
  - Bỏ qua nếu index còn mới (cùng danh sách ảnh Reference, cùng model CLIP,
    không ảnh nào mới hơn index). Dùng --force để build lại.

V5.28: index gồm Reference + VALIDATION + lớp nền (thêm ảnh mẫu tăng nhận đúng rõ rệt — README mục 1,
V5.28). Hiệu chỉnh vẫn trên Validation nhưng chấm CHÉO 5 phần (recog_common.retrieval_R): mỗi ảnh
Validation được chấm với index bỏ phần của nó. Test không bao giờ vào index.
--reference-only: index chỉ Reference + lớp nền như V5.7–V5.27.
V5.30: có thể lưu thêm góc nhìn lật ngang + ô giữa 75% (ai_engine.INDEX_VIEWS) — đã thử, KHÔNG dùng, mặc định tắt.
"""

import argparse
import os
import json
import sys
import time
from pathlib import Path

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import ai_engine  # noqa: E402
from ai_engine import LANDMARKS, LANDMARK_BY_ID, retrieval_embedding  # noqa: E402

IMAGES_ROOT = ROOT / 'vqa_dataset' / 'data' / 'images'
SPLIT_PATH = ROOT / 'vqa_dataset' / 'data' / 'metadata' / 'split_manifest.json'
OUT_DIR = ROOT / 'artifacts'
INDEX_PATH = OUT_DIR / 'image_index.npz'
META_PATH = OUT_DIR / 'image_index_meta.json'
INFO_PATH = OUT_DIR / 'image_index_info.json'
VALID_EXT = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}


def rel(p):
    return str(p.relative_to(ROOT)).replace('\\', '/')


def iter_reference_images():
    # V5.6: if a split manifest exists, ONLY the reference split may enter the index.
    if SPLIT_PATH.exists():
        data = json.loads(SPLIT_PATH.read_text(encoding='utf-8'))
        for lid, row in data.get('classes', {}).items():
            item = LANDMARK_BY_ID.get(lid)
            if not item:
                continue
            for r in row.get('reference', []):
                p = ROOT / r
                if p.is_file() and p.suffix.lower() in VALID_EXT:
                    yield item, p
        return

    # Backward compatibility when the user has not created a split yet.
    for item in LANDMARKS:
        folder = IMAGES_ROOT / item['id']
        if folder.exists():
            for p in sorted(folder.rglob('*')):
                if p.is_file() and p.suffix.lower() in VALID_EXT:
                    yield item, p


def iter_validation_images():
    """V5.28: ảnh Validation cũng vào index (hiệu chỉnh chấm chéo — recog_common.retrieval_R)."""
    if not SPLIT_PATH.exists():
        return
    data = json.loads(SPLIT_PATH.read_text(encoding='utf-8'))
    for lid, row in data.get('classes', {}).items():
        item = LANDMARK_BY_ID.get(lid)
        if not item:
            continue
        for r in row.get('validation', []):
            p = ROOT / r
            if p.is_file() and p.suffix.lower() in VALID_EXT:
                yield {**item, '_split': 'validation'}, p


def iter_background_images():
    """V5.11: ảnh lớp nền đã xem (scripts/collect_background.py), nhãn BACKGROUND_ID.
    Đặt BACKGROUND_CLASS=0 để build index KHÔNG có lớp nền (đối chứng)."""
    if os.getenv('BACKGROUND_CLASS', '1') == '0':
        return
    sys.path.insert(0, str(ROOT / 'scripts'))
    from collect_background import accepted_background
    for p, place_id in accepted_background():
        if p.suffix.lower() in VALID_EXT:
            yield {'id': ai_engine.BACKGROUND_ID, 'landmark': f'Lớp nền: {place_id}',
                   '_split': 'background'}, p


def index_up_to_date(pairs, views):
    if not (INDEX_PATH.exists() and META_PATH.exists()):
        return False
    try:
        meta = json.loads(META_PATH.read_text(encoding='utf-8'))
        # Index build trước V5.7 chưa có file info: khi đó luôn là model mặc định.
        info = (json.loads(INFO_PATH.read_text(encoding='utf-8')) if INFO_PATH.exists()
                else {'clip_model': 'openai/clip-vit-base-patch32'})
    except Exception:
        return False
    if (info.get('retrieval_model') or info.get('clip_model')) != ai_engine.RETRIEVAL_MODEL_ID:
        return False
    have = [(m.get('landmark_id'), m.get('file'), m.get('view')) for m in meta]
    want = [(item['id'], rel(p), v) for item, p in pairs for v in (None,) + views]
    if have != want:
        return False
    newest = max(p.stat().st_mtime for _, p in pairs)
    return newest <= INDEX_PATH.stat().st_mtime


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--force', action='store_true', help='Build lại dù index còn mới')
    ap.add_argument('--reference-only', action='store_true',
                    help='Index chỉ Reference + lớp nền (như V5.7–V5.27), không thêm ảnh Validation')
    ap.add_argument('--no-views', action='store_true',
                    help='Không lưu thêm góc nhìn lật / ô giữa của mỗi ảnh (như V5.29 trở về trước)')
    args = ap.parse_args()
    views = () if args.no_views else tuple(ai_engine.INDEX_VIEWS)  # V5.30

    pairs = list(iter_reference_images())
    if not pairs:
        print('Không tìm thấy ảnh Reference để lập index.')
        print('Chạy: python scripts/split_dataset.py')
        return 0

    source_mode = 'REFERENCE SPLIT' if SPLIT_PATH.exists() else 'ALL IMAGES (legacy mode)'
    if SPLIT_PATH.exists() and not args.reference_only:
        val = list(iter_validation_images())
        pairs += val
        source_mode = f'REFERENCE + VALIDATION ({len(val)} ảnh, hiệu chỉnh chấm chéo)'
    print(f'Index mode: {source_mode}')
    background = list(iter_background_images())
    print(f'Lớp nền: {len(background)} ảnh')
    pairs += background

    if views:
        print(f'Góc nhìn thêm cho mỗi ảnh: {", ".join(views)} (V5.30; --no-views để tắt)')
    if not args.force and index_up_to_date(pairs, views):
        print(f'Index còn mới ({len(pairs)} ảnh Reference, model {ai_engine.RETRIEVAL_MODEL_ID}) — bỏ qua.')
        print('Dùng --force nếu muốn build lại.')
        return 0
    # V5.39: bản nộp không kèm ảnh research-only; index đã chứa đặc trưng của chúng. Build lại sẽ làm mất
    # chúng và lệch ngưỡng đã hiệu chỉnh -> giữ index (--force để vẫn build).
    ro_path = SPLIT_PATH.parent / 'research_only_excluded.json'
    if not args.force and META_PATH.exists() and ro_path.exists():
        ro = {r.get('local_file') for r in json.loads(ro_path.read_text(encoding='utf-8')).get('files', [])}
        gone = sorted({m.get('file') for m in json.loads(META_PATH.read_text(encoding='utf-8'))
                       if m.get('file') in ro and not (ROOT / m['file']).exists()})
        if gone:
            print(f'Index chứa {len(gone)} ảnh research-only không có trên máy này (vd {gone[0]}) — đây là bản nộp; '
                  'GIỮ NGUYÊN index đã build (build lại sẽ mất các ảnh đó). Dùng --force nếu thật sự muốn build lại.')
            return 0

    print(f'Tìm thấy {len(pairs)} ảnh. Nạp {ai_engine.RETRIEVAL_MODEL_ID}...')
    try:
        ai_engine.get_clip()
        ai_engine.get_dino()
    except RuntimeError as exc:
        print(f'\n[DỪNG] {exc}')
        return 1

    print('Bắt đầu tạo CLIP embedding...')
    embeddings = []
    meta = []
    skipped = 0
    for i, (item, path) in enumerate(pairs, 1):
        try:
            with Image.open(path) as img:
                embs = [(None, retrieval_embedding(img))]
                embs += [(v, retrieval_embedding(ai_engine.index_view(img, v))) for v in views]
        except RuntimeError as exc:
            print(f'\n[DỪNG] {exc}')
            return 1
        except Exception as exc:
            skipped += 1
            print(f'SKIP {path.name}: {exc}')
            continue
        for v, emb in embs:
            embeddings.append(emb.astype(np.float32))
            row = {
                'landmark_id': item['id'],
                'landmark': item['landmark'],
                'file': rel(path),
                'split': item.get('_split') or ('reference' if SPLIT_PATH.exists() else 'legacy'),
            }
            if v:
                row['view'] = v
            meta.append(row)
        if i % 20 == 0 or i == len(pairs):
            print(f'[{i}/{len(pairs)}] indexed')

    if not embeddings:
        print('Không có ảnh hợp lệ.')
        return 1

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(INDEX_PATH, embeddings=np.stack(embeddings))
    META_PATH.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')
    INFO_PATH.write_text(json.dumps({
        'clip_model': ai_engine.CLIP_MODEL,
        'retrieval_model': ai_engine.RETRIEVAL_MODEL_ID,
        'count': len(meta),
        'skipped': skipped,
        'views': list(views),
        'built_at': time.strftime('%Y-%m-%d %H:%M:%S'),
    }, ensure_ascii=False, indent=2), encoding='utf-8')

    print(f'Xong: {len(embeddings)} ảnh reference, bỏ qua {skipped}.')
    print(f'Index: {INDEX_PATH}')
    if skipped:
        print('[LƯU Ý] Có ảnh bị bỏ qua -> index không khớp manifest; kiểm tra các dòng SKIP ở trên.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

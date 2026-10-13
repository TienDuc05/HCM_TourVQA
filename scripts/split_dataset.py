import sys as _sys
for _stream in (_sys.stdout, _sys.stderr):  # Windows cp1252 không in được tiếng Việt
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'vqa_dataset' / 'data'
IMAGES = DATA / 'images'
META = DATA / 'metadata'
LANDMARKS_PATH = META / 'landmarks.json'
SOURCE_LOG = META / 'image_sources.jsonl'
OUT = META / 'split_manifest.json'
VALID_EXT = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}

with LANDMARKS_PATH.open('r', encoding='utf-8') as f:
    LANDMARKS = json.load(f)


def all_images_for(lid):
    folder = IMAGES / lid
    if not folder.exists():
        return []
    return sorted([
        p for p in folder.rglob('*')
        if p.is_file() and p.suffix.lower() in VALID_EXT
    ])


def load_source_groups():
    by_file = {}
    CREATORS.clear()
    if not SOURCE_LOG.exists():
        return by_file
    with SOURCE_LOG.open('r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except Exception:
                continue
            local = (row.get('local_file') or '').replace('\\', '/')
            if not local:
                continue
            # Group same landing/source URL together, so near-copies from one source
            # are less likely to leak across train/validation/test.
            source = row.get('source_url') or row.get('image_url') or row.get('provider_id') or local
            provider = row.get('provider') or 'unknown'
            group_key = f'{provider}|{source}'
            by_file[local] = group_key
            CREATORS[local] = creator_key(row.get('creator', ''))
    return by_file


CREATORS = {}


def creator_key(s):
    """Tên tác giả -> khoá so sánh (bỏ HTML, URL, phần "from <nơi>" kiểu Flickr, dấu tiếng Việt)."""
    import re
    import unicodedata
    s = re.sub(r'<[^>]+>|https?://\S+', ' ', s or '')
    s = re.split(r'\bfrom\b', s, flags=re.I)[0]
    s = unicodedata.normalize('NFKD', s).encode('ascii', 'ignore').decode().lower()
    toks = sorted(set(t for t in re.findall(r'[a-z0-9]{2,}', s) if t not in {'user', 'talk', 'own', 'work'}))
    return ' '.join(toks)


def regroup_by_creator(groups):
    """Merge whole source groups linked by any shared creator, including transitively."""
    parent = {key: key for key in groups}

    def find(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    creator_group = {}
    for key, members in groups.items():
        for who in {CREATORS.get(m, '') for m in members} - {''}:
            if who in creator_group:
                parent[find(key)] = find(creator_group[who])
            else:
                creator_group[who] = key
    merged = defaultdict(list)
    for key, members in groups.items():
        merged[find(key)].extend(members)
    return merged


def allocate_groups(groups, ratios, rng, whole_groups=True):
    # Greedy deterministic allocation by image counts.
    names = ['reference', 'validation', 'test']
    total = sum(len(v) for v in groups.values())
    targets = {
        'reference': total * ratios[0],
        'validation': total * ratios[1],
        'test': total * ratios[2],
    }
    assigned = {k: [] for k in names}
    owned = {k: [] for k in names}
    counts = {k: 0 for k in names}

    items = list(groups.items())
    rng.shuffle(items)
    items.sort(key=lambda kv: len(kv[1]), reverse=True)

    for _, files in items:
        # Prefer the split furthest below its target.
        deficits = {k: targets[k] - counts[k] for k in names}
        choice = max(names, key=lambda k: deficits[k])
        assigned[choice].extend(files)
        owned[choice].append(list(files))
        counts[choice] += len(files)

    # For classes with enough images, enforce at least 1 val/test sample.
    if total >= 5:
        for need in ['validation', 'test']:
            if assigned[need]:
                continue
            # Always move whole groups. The legacy argument remains accepted,
            # but an empty evaluation split is safer than leaking one source.
            donors = [k for k in names if k != need and len(owned[k]) >= 2]
            if donors:
                donor = max(donors, key=lambda k: len(assigned[k]))
                g = min(owned[donor], key=len)
                owned[donor].remove(g)
                owned[need].append(g)
                assigned[donor] = [f for f in assigned[donor] if f not in g]
                assigned[need].extend(g)

    return assigned


def main():
    ap = argparse.ArgumentParser(description='Create leakage-safe HCM TourVQA reference/validation/test split manifest.')
    ap.add_argument('--reference', type=float, default=0.70)
    ap.add_argument('--validation', type=float, default=0.15)
    ap.add_argument('--test', type=float, default=0.15)
    ap.add_argument('--seed', type=int, default=20260828)
    ap.add_argument('--min-images', type=int, default=5,
                    help='Warn when a class has fewer images than this.')
    ap.add_argument('--keep-existing', action='store_true',
                    help='V5.13: giữ nguyên tập của ảnh đã có trong manifest; ảnh MỚI vào Reference '
                         '(trừ khi cùng nhóm nguồn với ảnh Validation/Test) -> Test không đổi, '
                         'so sánh trước/sau trên cùng tập. Từ V5.25 đây là MẶC ĐỊNH.')
    # V5.25: chạy trực tiếp script này từng CHIA LẠI TỪ ĐẦU theo mặc định (đổi 24/107 ảnh Test, có thể
    # đưa ảnh cùng bài báo trở lại Test — README "Pipeline thực nghiệm"). Nay mặc định giữ split.
    ap.add_argument('--fresh', action='store_true',
                    help='chia lại TỪ ĐẦU (tập Test đổi — số liệu cũ không còn so được)')
    args = ap.parse_args()
    old_split = {}
    if not args.fresh and OUT.exists():
        old = json.loads(OUT.read_text(encoding='utf-8'))
        for row in old.get('classes', {}).values():
            for sp in ('reference', 'validation', 'test'):
                for r in row.get(sp, []):
                    old_split[r] = sp
    # V5.39: bản nộp không kèm ảnh research-only (metadata/research_only_excluded.json). Chia lại khi thiếu chúng
    # sẽ âm thầm bỏ chúng khỏi split -> đổi Validation/Test và mọi số liệu. Ảnh vắng vì bị cách ly (không có
    # trong danh sách đó) vẫn được bỏ khỏi split như trước.
    ro_path = META / 'research_only_excluded.json'
    if old_split and ro_path.exists():
        ro = {r.get('local_file') for r in json.loads(ro_path.read_text(encoding='utf-8')).get('files', [])}
        gone = [r for r in old_split if r in ro and not (ROOT / r).exists()]
        if gone:
            raise SystemExit(f'[DỪNG] Thiếu {len(gone)} ảnh research-only đang có trong split (vd {gone[0]}) — '
                             'bản nộp không kèm các ảnh này; chia lại sẽ đổi split và số liệu. '
                             'Giữ nguyên split_manifest.json (cần bộ ảnh đầy đủ để chạy bước này).')

    s = args.reference + args.validation + args.test
    if abs(s - 1.0) > 1e-6:
        raise SystemExit('reference + validation + test phải bằng 1.0')

    source_groups = load_source_groups()
    manifest = {
        'version': '5.6',
        'seed': args.seed,
        'ratios': {
            'reference': args.reference,
            'validation': args.validation,
            'test': args.test,
        },
        'classes': {},
        'summary': {},
    }

    totals = defaultdict(int)
    warnings = []
    leak_fixed = []

    for idx, lm in enumerate(LANDMARKS):
        lid = lm['id']
        files = all_images_for(lid)
        groups = defaultdict(list)

        for p in files:
            rel = str(p.relative_to(ROOT)).replace('\\', '/')
            group_key = source_groups.get(rel, rel)
            groups[group_key].append(rel)

        rng = random.Random(args.seed + idx * 1009)
        # Lớp CHƯA có ảnh nào trong manifest cũ (vd địa danh vừa có ảnh lần đầu) -> chia bình thường
        if old_split and any(m in old_split for ms in groups.values() for m in ms):
            assigned = {'reference': [], 'validation': [], 'test': []}
            for key, members in groups.items():
                known = {old_split[m] for m in members if m in old_split}
                if len(known) > 1:
                    # V5.16: nhóm nguồn (cùng một bài/trang) bị chia rải ở split cũ = rò rỉ
                    # (ảnh Test cùng buổi chụp với ảnh Reference) -> cả nhóm về Reference;
                    # địa danh đó tạm không có ảnh kiểm thử độc lập từ nguồn này.
                    sp = 'reference'
                    leak_fixed.append((lid, key, sorted(known), len(members)))
                elif known:
                    sp = known.pop()  # ảnh cũ giữ nguyên tập; ảnh mới cùng nhóm đi theo
                else:
                    sp = 'reference'  # nhóm mới hoàn toàn -> Reference (Test không đổi)
                assigned[sp].extend(members)
        else:
            # New allocations, including --fresh, keep both source and creator
            # groups intact. Existing manifest assignments above stay unchanged.
            groups = regroup_by_creator(groups)
            assigned = allocate_groups(
                groups,
                (args.reference, args.validation, args.test),
                rng,
                whole_groups=True,
            )

        manifest['classes'][lid] = {
            'landmark': lm['landmark'],
            'total': len(files),
            'reference': sorted(assigned['reference']),
            'validation': sorted(assigned['validation']),
            'test': sorted(assigned['test']),
        }

        for split in ['reference', 'validation', 'test']:
            totals[split] += len(assigned[split])

        if len(files) < args.min_images:
            warnings.append(f"{lid}: chỉ có {len(files)} ảnh")

    manifest['summary'] = {
        'total_images': sum(totals.values()),
        'reference_images': totals['reference'],
        'validation_images': totals['validation'],
        'test_images': totals['test'],
        'classes': len(LANDMARKS),
        'warnings': warnings,
        'leak_groups_moved_to_reference': [
            {'landmark_id': l, 'source_group': k, 'old_splits': s, 'images': n} for l, k, s, n in leak_fixed],
    }

    OUT.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    for l, k, s, n in leak_fixed:
        print(f'[RÒ RỈ ĐÃ SỬA] {l}: {n} ảnh cùng nguồn {k[:70]} từng nằm ở {s} -> Reference')

    print('=' * 84)
    print('HCM TourVQA • LEAKAGE-SAFE DATA SPLIT')
    print('=' * 84)
    print('Classes     :', len(LANDMARKS))
    print('Total images:', manifest['summary']['total_images'])
    print('Reference   :', totals['reference'])
    print('Validation  :', totals['validation'])
    print('Test        :', totals['test'])
    print('Manifest    :', OUT)
    print('Warnings    :', len(warnings))
    if warnings:
        print('\nMột số class còn quá ít ảnh:')
        for x in warnings[:15]:
            print(' -', x)
        if len(warnings) > 15:
            print(f' ... và {len(warnings)-15} class khác')
    print('=' * 84)
    print('Reference -> build CLIP index')
    print('Validation -> calibrate thresholds')
    print('Test -> benchmark cuối cùng')


if __name__ == '__main__':
    main()

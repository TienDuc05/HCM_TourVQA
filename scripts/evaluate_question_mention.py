import json
import random
import io
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
for _s in (sys.stdout, sys.stderr):
    try:
        if isinstance(_s, io.TextIOWrapper):
            _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from hcm_tourvqa import ai_engine as E

META = ROOT / "vqa_dataset" / "data" / "metadata"
OUT = ROOT / "artifacts" / "question_mention_eval.json"


def main():
    split = json.loads((META / "split_manifest.json").read_text(encoding="utf-8"))["classes"]
    aliases = json.loads((META / "landmark_aliases.json").read_text(encoding="utf-8"))["aliases"]
    name = {lid: (aliases.get(lid) or [E.LANDMARK_BY_ID[lid]["landmark"]])[0] for lid in E.LANDMARK_BY_ID}
    known = [(lid, ROOT / f) for lid, c in split.items() for f in c.get("test", [])]
    unknown = sorted(p for p in (ROOT / "vqa_dataset" / "data" / "unknown_test").rglob("*")
                     if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
    rng = random.Random(0)
    ids = sorted(E.LANDMARK_BY_ID)

    k_base = k_mention = k_none = 0
    k_rows = []
    for lid, f in known:
        rec = E.recognize_from_features(E.recognition_features(Image.open(f).convert("RGB")))
        base = rec["known"] and rec["topk"][0]["id"] == lid
        none = E.apply_question_mention(rec, "Nơi này được xây dựng năm nào?")
        men = E.apply_question_mention(rec, f"{name[lid]} được xây dựng năm nào?")
        ok_none = none["known"] and none["topk"][0]["id"] == lid
        ok_men = men["known"] and men["topk"][0]["id"] == lid
        k_base += base; k_none += ok_none; k_mention += ok_men
        k_rows.append({"file": str(f.relative_to(ROOT)), "gold": lid, "image_known": rec["known"],
                       "image_top1": rec["topk"][0]["id"], "base_ok": base, "mention_ok": ok_men})

    u_base = u_top1 = u_rand = 0
    for f in unknown:
        rec = E.recognize_from_features(E.recognition_features(Image.open(f).convert("RGB")))
        u_base += rec["known"]
        u_top1 += E.apply_question_mention(rec, f"{name[rec['topk'][0]['id']]} có gì đặc biệt?")["known"]
        u_rand += E.apply_question_mention(rec, f"{name[rng.choice(ids)]} có gì đặc biệt?")["known"]

    nk, nu = len(known), len(unknown)
    res = {
        "known_test_images": nk, "unknown_test_images": nu,
        "known_accuracy": {"image_only": k_base / nk, "question_without_name": k_none / nk,
                           "question_with_correct_name": k_mention / nk},
        "unknown_false_accept": {"image_only": u_base / nu, "question_names_image_top1": u_top1 / nu,
                                 "question_names_random_landmark": u_rand / nu},
        "known_rows": k_rows,
    }
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Ảnh đã biết (Test, {nk} ảnh) — nhận đúng địa danh:")
    print(f"  chỉ ảnh                      {k_base/nk:.4f} ({k_base}/{nk})")
    print(f"  câu hỏi không nêu tên        {k_none/nk:.4f} ({k_none}/{nk})")
    print(f"  câu hỏi nêu đúng tên         {k_mention/nk:.4f} ({k_mention}/{nk})")
    print(f"Ảnh lạ (Test, {nu} ảnh) — bị nhận là địa danh đã biết:")
    print(f"  chỉ ảnh                      {u_base/nu:.4f} ({u_base}/{nu})")
    print(f"  nêu tên lớp top-1 của ảnh    {u_top1/nu:.4f} ({u_top1}/{nu})   <- trường hợp xấu nhất")
    print(f"  nêu tên ngẫu nhiên           {u_rand/nu:.4f} ({u_rand}/{nu})")
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()


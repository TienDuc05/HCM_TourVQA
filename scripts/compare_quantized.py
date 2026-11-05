import copy
import json
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import torch
import torch.nn.functional as F

from hcm_tourvqa import ai_engine as E
from finetune_dino import dino_embed, evaluate, landmarks, load_thumb
from hcm_tourvqa.recognition_core import unknown_files

MAX_FPR = 0.10
MAX_DROP = 0.01
OUT = ROOT / "artifacts" / "compare_quantized.json"


@torch.no_grad()
def clip_embed(vision, proj, proc, images, bs=32):
    out = []
    for i in range(0, len(images), bs):
        x = proc(images=images[i:i + bs], return_tensors="pt")["pixel_values"]
        out.append(F.normalize(proj(vision(pixel_values=x).pooler_output).float(), dim=-1).numpy())
    return np.concatenate(out).astype(np.float64)


def main():
    warnings.filterwarnings("ignore")
    L = landmarks()
    n = len(L)
    cls_of = {x["id"]: i for i, x in enumerate(L)}
    cls_of["__background__"] = n
    meta = json.loads((ROOT / "artifacts/image_index_meta.json").read_text(encoding="utf-8"))
    meta = [m for m in meta if m.get("split") != "validation" and not m.get("view")]
    idx_files = [m["file"] for m in meta]
    idx_y = np.array([cls_of[m["landmark_id"]] for m in meta])
    fk = np.load(ROOT / "artifacts/features_validation_known.npz")
    fu = np.load(ROOT / "artifacts/features_validation_unknown.npz")
    val_y = fk["y"].astype(int)
    val_order, unk_order = [str(x) for x in fk["files"]], [str(x) for x in fu["files"]]
    assert sorted(unk_order) == sorted(str(p.relative_to(ROOT)).replace("\\", "/")
                                       for p in unknown_files(ROOT / "vqa_dataset/data/unknown_validation"))
    imgs = {f: load_thumb(f) for f in idx_files + val_order + unk_order}
    parts = [[imgs[f] for f in fs] for fs in (idx_files, val_order, unk_order)]

    cm, cp, _, _ = E.get_clip()
    dino = E.get_dino()
    if dino is None:
        raise SystemExit("Cần DINOv2 (RETRIEVAL_DINO_MODEL không được để trống).")
    dm, dp, _, _ = dino
    protos = E.clip_landmark_prototypes()
    models = {
        "fp32": (cm.vision_model, dm),
        "int8": (torch.ao.quantization.quantize_dynamic(copy.deepcopy(cm.vision_model), {torch.nn.Linear}, dtype=torch.qint8),
                 torch.ao.quantization.quantize_dynamic(copy.deepcopy(dm), {torch.nn.Linear}, dtype=torch.qint8)),
    }
    res = {}
    for name, (vision, dino) in models.items():
        t = time.time()
        clip = [clip_embed(vision, cm.visual_projection, cp, p) for p in parts]
        dino_p = [dino_embed(dino, dp, p, torch.device("cpu")) for p in parts]
        Zk, Zu = clip[1] @ protos.T.astype(np.float64), clip[2] @ protos.T.astype(np.float64)
        res[name] = evaluate(dino_p, clip, idx_y, val_y, Zk, Zu, n, MAX_FPR)
        if name == "fp32":
            res[name]["z_gap_vs_cache"] = round(float(np.abs(Zk - fk["Z"]).max()), 6)
        print(f"{name}: nhận đúng {res[name]['known_acc']} · FPR {res[name]['fpr']} · "
              f"AUROC margin {res[name]['auroc_margin']} ({time.time() - t:.0f}s)")
    drop = res["fp32"]["known_acc"] - res["int8"]["known_acc"]
    adopt = drop <= MAX_DROP + 1e-9 and res["int8"]["fpr"] <= MAX_FPR + 1e-9
    OUT.write_text(json.dumps({
        "validation": res, "known_acc_drop": round(drop, 4),
        "rule": f"dùng int8 khi nhận đúng Validation (FPR <= {MAX_FPR}) giảm <= {MAX_DROP}",
        "adopt": adopt, "dino_model": E.RETRIEVAL_DINO_MODEL,
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nGiảm {drop:+.4f} -> {'DÙNG' if adopt else 'KHÔNG dùng'} int8 theo quy tắc đặt trước. Báo cáo: {OUT}")


if __name__ == "__main__":
    main()


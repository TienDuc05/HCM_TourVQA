import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import recog_common as rc

rc.ensure_utf8()

from hcm_tourvqa import ai_engine as E
from hcm_tourvqa.recognition_core import decide_batch, retrieval_class_scores, sweep, unknown_files

MAX_FPR = 0.20
ADOPT_MIN_GAIN = 0.02
NEW_TEST = ROOT / "vqa_dataset" / "data" / "new_test"
OUT = rc.ARTIFACTS / "rerank_comparison.json"
VARIANTS = ([{"name": "hiện tại (kNN)", "kind": "base"}]
            + [{"name": f"QE k={k} a={a}", "kind": "qe", "k": k, "alpha": a} for k in (1, 3, 5, 10) for a in (1, 3)]
            + [{"name": f"DBA k={k}", "kind": "dba", "k": k} for k in (2, 3, 5)]
            + [{"name": f"kNN + prototype b={b}", "kind": "proto", "beta": b} for b in (0.25, 0.5)])


class Reranker:
    def __init__(self):
        idx = E.load_image_index()
        if idx is None:
            raise SystemExit("Chưa có image index. Chạy scripts/build_image_index.py trước.")
        emb, self.meta, self.labels = idx
        emb = emb.astype(np.float64)
        self.G = emb @ emb.T
        self.n_cols = len(E.LANDMARKS) + 1
        self._dba = {}

    def keep_masks(self, feats):
        masks: list[np.ndarray | None] = [None] * len(feats["files"])
        meta, labels = self.meta, self.labels
        col_of = {m["file"]: c for c, m in enumerate(meta) if m.get("split") == "validation" and not m.get("view")}
        all_cols = {}
        for c, m in enumerate(meta):
            if m.get("split") == "validation":
                all_cols.setdefault(m["file"], []).append(c)
        rows = [i for i, f in enumerate(feats["files"]) if f in col_of]
        if not rows:
            return masks
        cols = [col_of[feats["files"][i]] for i in rows]
        val_cols = np.array(sorted(col_of.values()))
        pos = {c: k for k, c in enumerate(val_cols)}
        file_at = {c: m["file"] for c, m in enumerate(meta)}
        sims_vv = np.full((len(val_cols), len(val_cols)), -1.0)
        for i, c in zip(rows, cols):
            sims_vv[pos[c]] = feats["SIMS"][i, val_cols]
        fold = rc.crossfit_folds(np.maximum(sims_vv, sims_vv.T), labels[val_cols])
        for i, c in zip(rows, cols):
            keep = np.ones(len(labels), dtype=bool)
            for vc in val_cols[fold == fold[pos[c]]]:
                keep[all_cols[file_at[vc]]] = False
            masks[i] = keep
        return masks

    def dba_matrix(self, keep, k):
        key = (None if keep is None else keep.tobytes(), k)
        if key not in self._dba:
            K = np.arange(len(self.labels)) if keep is None else np.flatnonzero(keep)
            g = self.G[np.ix_(K, K)]
            top = np.argsort(-g, axis=1)[:, :k]
            rows = np.arange(len(K))[:, None]
            W = np.zeros_like(g)
            W[rows, top] = np.maximum(g[rows, top], 0.0) ** 3
            W /= np.sqrt(np.einsum("ij,jk,ik->i", W, g, W))[:, None]
            self._dba[key] = (K, W)
        return self._dba[key]

    def class_scores(self, s, keep, v):
        G, labels = self.G, self.labels
        K = np.arange(len(labels)) if keep is None else np.flatnonzero(keep)
        lab = labels[K]
        if v["kind"] == "dba":
            K2, W = self.dba_matrix(keep, v["k"])
            s_k = W @ s[K2]
        else:
            s_k = s[K]
        if v["kind"] == "qe":
            top = np.argsort(-s_k)[:v["k"]]
            w = np.maximum(s_k[top], 0.0) ** v["alpha"]
            norm = np.sqrt(1.0 + 2.0 * w @ s_k[top] + w @ G[np.ix_(K[top], K[top])] @ w)
            s_k = (s_k + w @ G[np.ix_(K[top], K)]) / norm
        r, _, _ = retrieval_class_scores(s_k, lab, self.n_cols)
        if v["kind"] == "proto":
            p = np.full(self.n_cols, np.nan)
            for c in range(self.n_cols):
                idx = K[lab == c]
                if idx.size:
                    p[c] = s[idx].mean() / np.sqrt(G[np.ix_(idx, idx)].mean())
            r = (1 - v["beta"]) * r + v["beta"] * p
        return r

    def R(self, feats, v, masks=None):
        masks = masks or [None] * len(feats["files"])
        return np.stack([self.class_scores(feats["SIMS"][i], masks[i], v) for i in range(len(feats["files"]))])


def rates(R, Z, y, th):
    d = decide_batch(R, Z, th)
    return {"auto_correct": round(float((d["known"] & (d["pred"] == y)).mean()), 4),
            "wrong_landmark": round(float((d["known"] & (d["pred"] != y)).mean()), 4),
            "rejected": round(float((~d["known"]).mean()), 4)}


def main():
    fk = rc.extract_features(rc.split_rows("validation", E.LANDMARKS), "validation_known", label="Validation")
    fu = rc.extract_features([(-1, p) for p in unknown_files(rc.UNKNOWN_VAL)], "validation_unknown", label="Validation lạ")
    tk = rc.extract_features(rc.split_rows("test", E.LANDMARKS), "test_known", label="Test")
    tu = rc.extract_features([(-1, p) for p in unknown_files(rc.UNKNOWN_TEST)], "test_unknown", label="Test lạ")
    items = [(E.LANDMARK_INDEX[d.name], p) for d in sorted(NEW_TEST.iterdir()) if d.name in E.LANDMARK_INDEX
             for p in sorted(d.glob("*.jpg"))] if NEW_TEST.is_dir() else []
    nt = rc.extract_features(items, "new_test_known", label="Test mới") if items else None

    rr = Reranker()
    m_fk, m_fu = rr.keep_masks(fk), rr.keep_masks(fu)
    rows = []
    for v in VARIANTS:
        best, _ = sweep(rr.R(fk, v, m_fk), fk["Z"], fk["y"], rr.R(fu, v, m_fu), fu["Z"], max_fpr=MAX_FPR)
        th = {k: best[k] for k in ("fusion_weight", "accept_score", "accept_margin", "require_agreement",
                                   "background_margin")}
        row = {"variant": v["name"], "params": {k: v[k] for k in v if k not in ("name", "kind")}, "thresholds": th,
               "validation": {"known_acc": round(best["known_acc"], 4), "fpr": round(best["fpr"], 4)},
               "test": {**rates(rr.R(tk, v), tk["Z"], tk["y"], th),
                        "unknown_fpr": round(float(decide_batch(rr.R(tu, v), tu["Z"], th)["known"].mean()), 4)},
               "new_test": rates(rr.R(nt, v), nt["Z"], nt["y"], th) if nt else None}
        rows.append(row)
        new = row["new_test"] or {}
        print(f"  {v['name']:24s} Validation {row['validation']['known_acc']:.3f} (FPR {row['validation']['fpr']:.3f})"
              f" | Test {row['test']['auto_correct']:.3f} sai {row['test']['wrong_landmark']:.3f}"
              f" FPR {row['test']['unknown_fpr']:.3f} | Test mới {new.get('auto_correct', float('nan')):.3f}"
              f" sai {new.get('wrong_landmark', float('nan')):.3f}", flush=True)

    base = rows[0]["validation"]["known_acc"]
    best_row = max(rows[1:], key=lambda r: r["validation"]["known_acc"])
    gain = round(best_row["validation"]["known_acc"] - base, 4)
    summary = {"measured_at": datetime.now().isoformat(timespec="seconds"),
               "rule": f"chọn theo Validation (nhận đúng lớn nhất với FPR <= {MAX_FPR}); chỉ dùng nếu hơn bản hiện tại "
                       f">= {ADOPT_MIN_GAIN}; Test cũ và Test mới chỉ báo cáo",
               "best_variant": best_row["variant"], "validation_gain": gain, "adopted": gain >= ADOPT_MIN_GAIN,
               "variants": rows}
    OUT.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nTốt nhất trên Validation: {best_row['variant']} ({gain:+.3f}) -> "
          f"{'dùng' if summary['adopted'] else 'không dùng, giữ bản hiện tại'}")
    print(f"-> {OUT.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()

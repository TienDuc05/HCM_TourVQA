"""
recognition_core.py — Luật quyết định nhận diện tập mở (V5.7).

MỘT hàm quyết định duy nhất, dùng CHUNG cho cả ba nơi:
  - ai_engine.recognize_open_set()            (web đang chạy)
  - scripts/calibrate_recognition_thresholds  (dò ngưỡng trên Validation)
  - scripts/evaluate_landmark_50              (đo trên Test)

Vì sao phải tách ra file riêng: ở V5.6, script hiệu chỉnh dò một bộ ngưỡng
(RETRIEVAL_MIN, ZERO_SHOT_MIN...) nhưng recognize_open_set() lại quyết định
chủ yếu bằng các luật "bootstrap" có ngưỡng cố định — hiệu chỉnh một đằng,
chạy một nẻo. Ngưỡng dò xong cũng chỉ được IN ra màn hình dưới dạng lệnh
$env:..., không được ghi lại ở đâu nên evaluate luôn chạy với ngưỡng mặc
định. Từ V5.7, hiệu chỉnh và vận hành đi qua cùng một hàm decide_batch(),
ngưỡng được ghi vào artifacts/threshold_calibration.json và tự nạp.

File này chỉ dùng numpy (không cần torch) để có thể kiểm thử và hiệu chỉnh
lại offline từ đặc trưng đã lưu, không phải chạy lại CLIP.

LUẬT V5.7
---------
Với mỗi ảnh, tính hai vector điểm trên 50 lớp:
  r[c] = điểm truy hồi ảnh (so với ảnh Reference của lớp c)
  z[c] = điểm zero-shot CLIP (so với prompt văn bản của lớp c)
Điểm hợp nhất:  s[c] = r[c] + w * z[c]
Dự đoán:        c* = argmax s
Chấp nhận khi:  s[c*] >= T  VÀ  s[c*] - s[c_2] >= M
                (tuỳ chọn) VÀ argmax r == argmax z
Bốn tham số (w, T, M, require_agreement) đều được DÒ trên Validation có cả
ảnh đã biết lẫn ảnh ngoài phạm vi. w = 0 nằm trong lưới dò, nên nếu zero-shot
không giúp ích thì hiệu chỉnh tự bỏ nó — không có rủi ro làm kết quả tệ đi.

V5.11 — LỚP NỀN
---------------
Image index có thể chứa ảnh Reference nhãn = n_classes: công trình TP.HCM KHÁC
50 địa danh (scripts/collect_background.py). Khi đó R có thêm một cột cuối
bg = điểm truy hồi của lớp nền, và luật có thêm điều kiện
                r[c*] - bg >= B          (B = background_margin)
tức ảnh phải giống địa danh dự đoán hơn giống "công trình khác" ít nhất B.
B = None (tắt) nằm trong lưới dò, nên nếu lớp nền không giúp trên Validation thì
hiệu chỉnh tự bỏ nó.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
import numpy.typing as npt

# R, Z, S… là ký hiệu toán học trong docstring ở trên (ma trận điểm truy hồi / zero-shot), được chuẩn hoá lại
# ngay trong hàm — giữ tên cho dễ đối chiếu công thức, nên tắt quy tắc "hằng số viết hoa bị gán lại" cho file này.
# pyright: reportConstantRedefinition=false

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
BoolArray = npt.NDArray[np.bool_]
PathLike = str | os.PathLike[str]

CALIBRATION_VERSION = "5.7"

# Cách gộp nhiều ảnh Reference của cùng một lớp thành một điểm (giữ nguyên
# như V5.6 để số liệu hai phiên bản so sánh được với nhau).
AGG_TOPK = 5
AGG_MAX_WEIGHT = 0.58

# Ngưỡng mặc định khi CHƯA hiệu chỉnh. Chọn từ mô phỏng leave-one-class-out
# trên 331 embedding Reference thật (điểm cân bằng cao nhất ở T≈0.71,
# M≈0.04 khi chỉ dùng truy hồi ảnh). Chỉ là điểm khởi đầu — số liệu đưa vào
# báo cáo phải chạy với ngưỡng đã hiệu chỉnh.
DEFAULT_THRESHOLDS: dict[str, Any] = {
    "fusion_weight": 0.0,
    "accept_score": 0.72,
    "accept_margin": 0.040,
    "require_agreement": False,
    # Dùng khi KHÔNG có image index (chỉ còn zero-shot).
    "zero_shot_score": 0.245,
    "zero_shot_margin": 0.010,
    # V5.11: r[c*] - điểm lớp nền >= B; None = không dùng lớp nền.
    "background_margin": None,
}

ENV_OVERRIDES: dict[str, tuple[str, Callable[[str], Any]]] = {
    "fusion_weight": ("RECOG_FUSION_WEIGHT", float),
    "accept_score": ("RECOG_ACCEPT_SCORE", float),
    "accept_margin": ("RECOG_ACCEPT_MARGIN", float),
    "require_agreement": ("RECOG_REQUIRE_AGREEMENT", lambda s: s.strip() in {"1", "true", "True"}),
    "zero_shot_score": ("ZERO_SHOT_MIN", float),
    "zero_shot_margin": ("ZERO_SHOT_MARGIN", float),
    "background_margin": ("RECOG_BACKGROUND_MARGIN", float),
}

FUSION_WEIGHT_GRID = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0)


# ---------------------------------------------------------------------------
# Điểm truy hồi theo lớp
# ---------------------------------------------------------------------------

def retrieval_class_scores(sims: npt.ArrayLike, ref_labels: npt.ArrayLike, n_classes: int,
                           topk: int = AGG_TOPK) -> tuple[FloatArray, IntArray, FloatArray]:
    """Gộp độ tương đồng với từng ảnh Reference thành điểm theo lớp.

    sims:       (N_ref,) cosine giữa ảnh truy vấn và từng ảnh Reference
    ref_labels: (N_ref,) chỉ số lớp của từng ảnh Reference
    Trả về (scores, support, best), mỗi mảng dài n_classes. Lớp không có ảnh
    Reference nào nhận NaN.
    """
    sims_a = np.asarray(sims, dtype=np.float64)
    labels_a = np.asarray(ref_labels, dtype=np.int64)
    scores = np.full(n_classes, np.nan)
    support = np.zeros(n_classes, dtype=np.int64)
    best = np.full(n_classes, np.nan)
    if sims_a.size == 0:
        return scores, support, best

    order = np.argsort(-sims_a, kind="stable")
    buckets: list[list[float]] = [[] for _ in range(n_classes)]
    for i in order:
        c = int(labels_a[i])
        if len(buckets[c]) < topk:
            buckets[c].append(float(sims_a[i]))
    for c, vals in enumerate(buckets):
        if vals:
            v = np.asarray(vals)
            scores[c] = AGG_MAX_WEIGHT * v.max() + (1.0 - AGG_MAX_WEIGHT) * v.mean()
            support[c] = len(vals)
            best[c] = v.max()
    return scores, support, best


def retrieval_matrix(sims_matrix: npt.ArrayLike, ref_labels: npt.ArrayLike,
                     n_classes: int) -> tuple[FloatArray, IntArray, FloatArray]:
    """Áp retrieval_class_scores cho từng hàng. Trả về (R, SUPPORT, BEST)."""
    sims_m = np.atleast_2d(np.asarray(sims_matrix, dtype=np.float64))
    n = sims_m.shape[0]
    R = np.full((n, n_classes), np.nan)
    SUP = np.zeros((n, n_classes), dtype=np.int64)
    BEST = np.full((n, n_classes), np.nan)
    for i in range(n):
        R[i], SUP[i], BEST[i] = retrieval_class_scores(sims_m[i], ref_labels, n_classes)
    return R, SUP, BEST


# ---------------------------------------------------------------------------
# Hàm quyết định dùng chung
# ---------------------------------------------------------------------------

def _fill_missing(R: npt.ArrayLike) -> FloatArray:
    """Lớp chưa có ảnh Reference: lấy điểm thấp nhất của hàng đó, để lớp này
    vẫn có thể thắng nhờ zero-shot nhưng không được ưu tiên vô cớ."""
    R = np.array(R, dtype=np.float64, copy=True)
    for i in range(R.shape[0]):
        row = R[i]
        mask = np.isnan(row)
        if mask.all():
            continue
        row[mask] = np.nanmin(row)
    return R


def fused_scores(R: npt.ArrayLike | None, Z: npt.ArrayLike, weight: float) -> tuple[FloatArray, BoolArray]:
    """Điểm hợp nhất s = r + w*z cho cả lô. R có thể là None (không có index)."""
    Z = np.atleast_2d(np.asarray(Z, dtype=np.float64))
    if R is None:
        return Z.copy(), np.ones(int(Z.shape[0]), dtype=np.bool_)
    R = np.atleast_2d(np.asarray(R, dtype=np.float64))
    no_index: BoolArray = np.asarray(np.isnan(R).all(axis=1), dtype=np.bool_)
    S = _fill_missing(R) + weight * Z
    S[no_index] = Z[no_index]
    return S, no_index


def top2(S: FloatArray) -> tuple[IntArray, FloatArray, FloatArray, IntArray]:
    """Chỉ số lớp đứng đầu, điểm đứng đầu và khoảng cách với lớp thứ hai."""
    order = np.argsort(-S, axis=1, kind="stable")
    pred = order[:, 0]
    rows: IntArray = np.arange(int(S.shape[0]))
    score = S[rows, pred]
    second = S[rows, order[:, 1]] if S.shape[1] > 1 else np.zeros_like(score)
    return pred, score, score - second, order


def split_background(R: npt.ArrayLike | None, n_classes: int) -> tuple[FloatArray | None, FloatArray | None]:
    """Tách cột điểm lớp nền (nếu R có n_classes + 1 cột). Trả về (R, bg)."""
    if R is None:
        return None, None
    R = np.atleast_2d(np.asarray(R, dtype=np.float64))
    if R.shape[1] == n_classes + 1:
        return R[:, :-1], R[:, -1]
    return R, None


def decide_batch(R: npt.ArrayLike | None, Z: npt.ArrayLike, th: Mapping[str, Any] | None) -> dict[str, Any]:
    """Luật quyết định V5.7 (+ lớp nền V5.11) cho cả lô ảnh.

    Trả về dict các mảng: pred, known, score (điểm hợp nhất), margin,
    agree (argmax r == argmax z), bg_gap (r[c*] - điểm lớp nền; +inf nếu
    không có lớp nền), order (xếp hạng đầy đủ), reason.
    """
    th = {**DEFAULT_THRESHOLDS, **(th or {})}
    Z = np.atleast_2d(np.asarray(Z, dtype=np.float64))
    R, bg = split_background(R, Z.shape[1])
    S, no_index = fused_scores(R, Z, float(th["fusion_weight"]))
    pred, score, margin, order = top2(S)

    z_top = np.argmax(Z, axis=1)
    agree: BoolArray
    if R is None:
        agree = np.ones(int(Z.shape[0]), dtype=np.bool_)
    else:
        Rf = _fill_missing(np.atleast_2d(np.asarray(R, dtype=np.float64)))
        r_top = cast(IntArray, np.where(no_index, z_top, np.argmax(np.nan_to_num(Rf, nan=-np.inf), axis=1)))
        agree = r_top == z_top

    T = cast(FloatArray, np.where(no_index, th["zero_shot_score"], th["accept_score"]))
    M = cast(FloatArray, np.where(no_index, th["zero_shot_margin"], th["accept_margin"]))
    ok_score: BoolArray = score >= T
    ok_margin: BoolArray = margin >= M
    ok_agree: BoolArray = agree | (not bool(th["require_agreement"])) | no_index

    rows: IntArray = np.arange(int(Z.shape[0]))
    if bg is None:
        bg_gap = np.full(int(Z.shape[0]), np.inf)
    else:
        r_pred = _fill_missing(R if R is not None else Z)[rows, pred]
        bg_gap = np.where(np.isnan(bg), np.inf, r_pred - bg)
    B = th.get("background_margin")
    ok_bg = np.ones(int(Z.shape[0]), dtype=np.bool_) if B is None else ((bg_gap >= float(B)) | no_index)
    known: BoolArray = ok_score & ok_margin & ok_agree & ok_bg

    reason = np.where(
        known, "accepted",
        np.where(~ok_score, "score_below_threshold",
                 np.where(~ok_margin, "margin_too_small",
                          np.where(~ok_agree, "retrieval_zero_shot_disagree", "closer_to_background"))),
    )
    return {
        "pred": pred, "known": known, "score": score, "margin": margin,
        "agree": agree, "bg_gap": bg_gap, "order": order, "reason": reason, "no_index": no_index,
        "fused": S,
    }


# ---------------------------------------------------------------------------
# Luật V5.6 (tái hiện CHÍNH XÁC để làm ablation trước/sau trên cùng tập Test)
# ---------------------------------------------------------------------------

V56: dict[str, float] = {
    "RETRIEVAL_STRONG": 0.72, "RETRIEVAL_MIN": 0.60, "RETRIEVAL_MARGIN": 0.035,
    "ZERO_SHOT_MIN": 0.245, "ZERO_SHOT_MARGIN": 0.010,
    "BOOTSTRAP_DIRECT_ACCEPT": 0.80, "BOOTSTRAP_AGREEMENT_ACCEPT": 0.58,
    "BOOTSTRAP_MIN_BEST_IMAGE": 0.80,
}


def legacy_v56_decide(sims: npt.ArrayLike, z: npt.ArrayLike, ref_labels: npt.ArrayLike, n_classes: int,
                      p: Mapping[str, float] = V56,
                      class_ids: Sequence[str] | None = None) -> tuple[int, bool, list[int]]:
    """Tái hiện nguyên văn recognize_open_set() của V5.6 (kể cả việc chỉ xét
    100 ảnh gần nhất). CHỈ dùng để đo đối chứng, không dùng khi vận hành.
    Trả về (pred, known, top5_ids)."""
    sims_a = np.asarray(sims, dtype=np.float64)
    z_a = np.asarray(z, dtype=np.float64)
    labels_a = np.asarray(ref_labels, dtype=np.int64)

    z_order = np.argsort(-z_a, kind="stable")[:5]
    z_score = z_a[z_order[0]]
    z_margin = z_score - z_a[z_order[1]]
    z_known = z_score >= p["ZERO_SHOT_MIN"] and z_margin >= p["ZERO_SHOT_MARGIN"]
    zid = int(z_order[0])

    if sims_a.size == 0:
        return zid, bool(z_known), [int(x) for x in z_order]

    indexed_counts = np.bincount(labels_a, minlength=n_classes)
    coverage = (indexed_counts > 0).sum() / max(1, n_classes)

    # Giữ đúng kiểu argsort mặc định như V5.6: khi có ảnh trùng (điểm hoà ở
    # ranh giới 100 ảnh), kiểu sắp khác sẽ chọn tập 100 ảnh khác.
    order = np.argsort(-sims_a.astype(np.float32))[: min(100, sims_a.size)]
    per: dict[int, list[float]] = {}
    for i in order:
        per.setdefault(int(labels_a[i]), []).append(float(sims_a[i]))
    places: list[tuple[float, int, float, int]] = []
    for lid, vals in per.items():
        b = sorted(vals, reverse=True)[:5]
        agg = 0.58 * max(b) + 0.42 * (sum(b) / len(b))
        places.append((agg, lid, max(b), len(b)))
    # V5.6 sắp tuple (agg, landmark_id dạng CHUỖI, max, support, ref_count)
    # giảm dần -> khi hoà điểm, id chuỗi lớn hơn đứng trước. Tái hiện y hệt.
    ids = class_ids if class_ids is not None else [str(i) for i in range(n_classes)]
    places.sort(key=lambda t: (t[0], ids[t[1]], t[2], t[3], int(indexed_counts[t[1]])), reverse=True)
    top = places[:5]
    r_score, rid, r_best, r_support = top[0]
    r_margin = r_score - (top[1][0] if len(top) > 1 else 0.0)
    r_known = (r_score >= p["RETRIEVAL_STRONG"] and r_support >= 2) or (
        r_score >= p["RETRIEVAL_MIN"] and r_margin >= p["RETRIEVAL_MARGIN"] and r_support >= 2)
    r_ids = [t[1] for t in top]
    r_ref_count = int(indexed_counts[rid])

    if r_ref_count >= 1 and r_score >= p["BOOTSTRAP_DIRECT_ACCEPT"] and r_best >= p["BOOTSTRAP_MIN_BEST_IMAGE"]:
        return rid, True, r_ids

    if rid == zid:
        agree_ok = r_score >= p["BOOTSTRAP_AGREEMENT_ACCEPT"] or (
            r_support >= 2 and r_score >= max(0.54, p["RETRIEVAL_MIN"] - 0.04))
        return rid, bool(r_known or agree_ok), r_ids

    if coverage < 0.60:
        zero_ref_count = int(indexed_counts[zid])
        zero_strong = (z_known and z_score >= p["ZERO_SHOT_MIN"] + 0.020
                       and z_margin >= p["ZERO_SHOT_MARGIN"] + 0.006)
        if zero_strong and zero_ref_count < 3:
            return zid, True, [int(x) for x in z_order]
        if (r_score >= p["RETRIEVAL_STRONG"] + 0.035 and r_margin >= p["RETRIEVAL_MARGIN"]
                and r_support >= 3):
            return rid, True, r_ids
        return rid, False, r_ids

    if r_score >= p["RETRIEVAL_STRONG"] + 0.04 and r_margin >= p["RETRIEVAL_MARGIN"] and r_support >= 3:
        return rid, True, r_ids
    return rid, False, r_ids


# ---------------------------------------------------------------------------
# Hiệu chỉnh (dò lưới) — dùng decide_batch() nên khớp tuyệt đối với vận hành
# ---------------------------------------------------------------------------

def _grid(values: npt.ArrayLike, n: int, lo_q: float = 0.0, hi_q: float = 1.0) -> FloatArray:
    vals = np.asarray(values, dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return np.array([0.0])
    qs = np.quantile(vals, np.linspace(lo_q, hi_q, n))
    return np.unique(np.round(qs, 6))


def sweep(R_known: npt.ArrayLike | None, Z_known: npt.ArrayLike, y_known: npt.ArrayLike,
          R_unknown: npt.ArrayLike | None, Z_unknown: npt.ArrayLike | None,
          weights: Iterable[float] = FUSION_WEIGHT_GRID, n_score: int = 41, n_margin: int = 25,
          max_fpr: float | None = None, base: Mapping[str, Any] | None = None,
          n_bg: int = 15) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Dò (w, T, M, require_agreement) để tối đa điểm cân bằng
        balanced = ( known_acc + unknown_reject ) / 2
    trong đó known_acc = tỉ lệ ảnh đã biết được CHẤP NHẬN VÀ đúng lớp.
    Nếu có max_fpr: chỉ xét cấu hình có FPR <= max_fpr, rồi tối đa known_acc.

    Hoà điểm: ưu tiên từ chối ảnh lạ tốt hơn, rồi w nhỏ hơn, rồi không đòi
    đồng thuận (mô hình đơn giản hơn ít rủi ro quá khớp tập Validation nhỏ).
    """
    base = {**DEFAULT_THRESHOLDS, **(base or {})}
    y_k = np.asarray(y_known)
    n_k = len(y_k)
    n_u = 0 if Z_unknown is None else np.atleast_2d(Z_unknown).shape[0]
    if n_k == 0:
        raise ValueError("Không có ảnh Validation đã biết để hiệu chỉnh.")

    candidates: list[dict[str, Any]] = []
    for w in weights:
        for req in (False, True):
            th: dict[str, Any] = {**base, "fusion_weight": w, "require_agreement": req,
                  "accept_score": -np.inf, "accept_margin": -np.inf, "background_margin": None}
            dk = decide_batch(R_known, Z_known, th)
            du = decide_batch(R_unknown, Z_unknown, th) if Z_unknown is not None and n_u else None
            all_scores = np.concatenate([dk["score"], du["score"]]) if du is not None else dk["score"]
            all_margins = np.concatenate([dk["margin"], du["margin"]]) if du is not None else dk["margin"]
            T_grid = _grid(all_scores, n_score)
            M_grid = np.unique(np.concatenate([[0.0], _grid(all_margins, n_margin, 0.0, 0.95)]))
            # V5.11: lưới cho background_margin; -inf = tắt (lưu là None)
            all_gaps = np.concatenate([dk["bg_gap"], du["bg_gap"]]) if du is not None else dk["bg_gap"]
            finite = all_gaps[np.isfinite(all_gaps)]
            B_grid = np.concatenate([[-np.inf], _grid(finite, n_bg, 0.0, 0.9) if finite.size else []])

            k_correct = dk["pred"] == y_k
            k_agree = dk["agree"] | (not req)
            # (n, |T|, |M|, |B|)
            k_acc = ((dk["score"][:, None, None, None] >= T_grid[None, :, None, None])
                     & (dk["margin"][:, None, None, None] >= M_grid[None, None, :, None])
                     & (dk["bg_gap"][:, None, None, None] >= B_grid[None, None, None, :])
                     & (k_correct & k_agree)[:, None, None, None]).mean(axis=0)
            if du is not None:
                u_agree = du["agree"] | (not req)
                u_accept = ((du["score"][:, None, None, None] >= T_grid[None, :, None, None])
                            & (du["margin"][:, None, None, None] >= M_grid[None, None, :, None])
                            & (du["bg_gap"][:, None, None, None] >= B_grid[None, None, None, :])
                            & u_agree[:, None, None, None]).mean(axis=0)
                u_rej = 1.0 - u_accept
            else:
                u_rej = np.zeros_like(k_acc)

            for ti, T in enumerate(T_grid):
                for mi, M in enumerate(M_grid):
                    for bi, B in enumerate(B_grid):
                        ka, ur = float(k_acc[ti, mi, bi]), float(u_rej[ti, mi, bi])
                        candidates.append({
                            "fusion_weight": float(w), "require_agreement": bool(req),
                            "accept_score": float(T), "accept_margin": float(M),
                            "background_margin": None if not np.isfinite(B) else float(B),
                            "known_acc": ka, "unknown_reject": ur,
                            "fpr": (1.0 - ur) if n_u else None,
                            "balanced": (ka + ur) / 2.0 if n_u else ka,
                        })

    pool = candidates
    if max_fpr is not None and n_u:
        pool = [c for c in candidates if c["fpr"] <= max_fpr + 1e-12] or candidates

    def key(c: dict[str, Any]) -> tuple[Any, ...]:
        main = c["known_acc"] if (max_fpr is not None and n_u) else c["balanced"]
        return (round(main, 12), round(c["unknown_reject"], 12), -c["fusion_weight"],
                not c["require_agreement"], c["background_margin"] is None)

    top_key = max(key(c) for c in pool)
    plateau = [c for c in pool if key(c) == top_key]
    # Lớp nền đang bật: chọn B ở giữa vùng hoà, rồi (T, M) ở giữa vùng hoà với B đó.
    b_vals = sorted({c["background_margin"] for c in plateau if c["background_margin"] is not None})
    if b_vals:
        b_mid = b_vals[len(b_vals) // 2]
        plateau = [c for c in plateau if c["background_margin"] == b_mid]
    # Nhiều cặp (T, M) cho CÙNG kết quả trên Validation. Chọn điểm giữa vùng
    # hoà thay vì mép vùng: ngưỡng nằm sát một mẫu Validation dễ lật kết quả
    # khi gặp ảnh mới, điểm giữa ổn định hơn.
    t_vals = np.array([c["accept_score"] for c in plateau])
    m_vals = np.array([c["accept_margin"] for c in plateau])
    t_c, m_c = float(np.median(t_vals)), float(np.median(m_vals))
    t_span = max(1e-9, float(t_vals.max() - t_vals.min()))
    m_span = max(1e-9, float(m_vals.max() - m_vals.min()))
    closest = min(plateau, key=lambda c: ((c["accept_score"] - t_c) / t_span) ** 2
                  + ((c["accept_margin"] - m_c) / m_span) ** 2)
    best: dict[str, Any] = {**closest, "plateau_size": len(plateau)}
    ranked = sorted(pool, key=key, reverse=True)
    return best, ranked


# ---------------------------------------------------------------------------
# Độ đo
# ---------------------------------------------------------------------------

def wilson_ci(k: float, n: int, z: float = 1.96) -> tuple[float | None, float | None]:
    """Khoảng tin cậy 95% Wilson cho tỉ lệ k/n (ổn định hơn xấp xỉ chuẩn khi n nhỏ)."""
    if n == 0:
        return (None, None)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def auroc(pos: npt.ArrayLike, neg: npt.ArrayLike) -> float | None:
    """AUROC: xác suất một ảnh đã biết có điểm cao hơn một ảnh lạ (hoà tính 0,5).
    Độ đo KHÔNG phụ thuộc ngưỡng — phản ánh khả năng tách hai nhóm của điểm số."""
    pos_a = np.asarray(pos, dtype=np.float64)
    neg_a = np.asarray(neg, dtype=np.float64)
    if pos_a.size == 0 or neg_a.size == 0:
        return None
    gt = (pos_a[:, None] > neg_a[None, :]).mean()
    eq = (pos_a[:, None] == neg_a[None, :]).mean()
    return float(gt + 0.5 * eq)


# ---------------------------------------------------------------------------
# Nạp / ghi ngưỡng
# ---------------------------------------------------------------------------

def index_fingerprint(meta_path: PathLike) -> str | None:
    """Dấu vân tay của image index = hash danh sách ảnh Reference. Dùng để
    phát hiện ngưỡng được hiệu chỉnh cho một index KHÁC index đang chạy."""
    mp = Path(meta_path)
    if not mp.exists():
        return None
    try:
        meta: list[dict[str, Any]] = json.loads(mp.read_text(encoding="utf-8"))
        files = sorted(f"{m.get('landmark_id')}|{m.get('file')}" for m in meta)
    except Exception:
        return None
    return hashlib.sha1("\n".join(files).encode("utf-8")).hexdigest()[:16]


def load_thresholds(calib_path: str | os.PathLike[str], index_meta_path: str | os.PathLike[str] | None = None,
                    environ: Mapping[str, str] | None = None, model_id: str | None = None
                    ) -> tuple[dict[str, Any], dict[str, Any]]:
    """Trả về (thresholds, info). info['source'] ∈ {'default','calibrated'};
    info['warnings'] liệt kê lý do nếu file hiệu chỉnh bị bỏ qua/không khớp."""
    environ = os.environ if environ is None else environ
    th: dict[str, Any] = dict(DEFAULT_THRESHOLDS)
    warnings: list[str] = []
    overrides: list[str] = []
    info: dict[str, Any] = {"source": "default", "warnings": warnings, "env_overrides": overrides,
                            "path": str(calib_path)}

    p = Path(calib_path)
    if p.exists():
        data: dict[str, Any] | None
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:
            data = None
            warnings.append(f"Không đọc được {p.name}: {exc}")
        if data is not None:
            if str(data.get("version")) != CALIBRATION_VERSION or "decision" not in data:
                warnings.append(
                    f"{p.name} là định dạng cũ (V5.6) — bỏ qua. Chạy lại "
                    "scripts/calibrate_recognition_thresholds.py.")
            elif model_id and data.get("clip_model") and data["clip_model"] != model_id:
                # Ngưỡng của model khác (vd CLIP-only V5.9 khi web chạy CLIP+DINOv2):
                # thang điểm khác hẳn -> dùng ngưỡng mặc định thay vì ngưỡng sai.
                warnings.append(
                    f"{p.name} được hiệu chỉnh cho model {data['clip_model']}, còn index "
                    f"dùng {model_id} — bỏ qua. Chạy python scripts/prepare_experiment.py.")
            else:
                for k in DEFAULT_THRESHOLDS:
                    if k in data["decision"]:
                        th[k] = data["decision"][k]
                info["source"] = "calibrated"
                info["calibrated_at"] = data.get("created_at")
                info["unknown_validation"] = data.get("counts", {}).get("unknown_validation")
                if not info["unknown_validation"]:
                    warnings.append(
                        "Ngưỡng được hiệu chỉnh KHÔNG có ảnh ngoài phạm vi — khả năng "
                        "từ chối ảnh lạ chưa được kiểm soát.")
                fp_now = index_fingerprint(index_meta_path) if index_meta_path else None
                fp_cal = data.get("index_fingerprint")
                if fp_now and fp_cal and fp_now != fp_cal:
                    warnings.append(
                        "Image index đã được build lại sau khi hiệu chỉnh — nên chạy lại "
                        "calibrate để ngưỡng khớp với index hiện tại.")

    for key, (env, convert) in ENV_OVERRIDES.items():
        raw = environ.get(env)
        if raw not in (None, ""):
            try:
                th[key] = convert(raw)
                overrides.append(env)
            except Exception:
                warnings.append(f"Bỏ qua {env}={raw!r}: không đúng định dạng.")
    return th, info


def save_calibration(path: PathLike, decision: Mapping[str, Any], metrics: Mapping[str, Any],
                     counts: Mapping[str, Any], index_fp: str | None, clip_model: str,
                     extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "version": CALIBRATION_VERSION,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "decision": {k: decision[k] for k in DEFAULT_THRESHOLDS if k in decision},
        "validation_metrics": metrics,
        "counts": counts,
        "index_fingerprint": index_fp,
        "clip_model": clip_model,
    }
    if extra:
        payload.update(extra)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(out)
    return payload


# ---------------------------------------------------------------------------
# Kiểm tra rò rỉ tập ảnh ngoài phạm vi
# ---------------------------------------------------------------------------

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def unknown_files(folder: PathLike) -> list[Path]:
    root = Path(folder)
    if not root.exists():
        return []
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXT)


def unknown_group(path: PathLike) -> str:
    """Ảnh unknown đặt tên <uid>_<số>.<đuôi> — uid là địa danh gốc."""
    stem = Path(path).stem
    return stem.rsplit("_", 1)[0] if "_" in stem else stem


def unknown_overlap(val_dir: PathLike, test_dir: PathLike) -> list[str]:
    """Địa danh nằm ở CẢ hai tập unknown (phải rỗng, nếu không là rò rỉ)."""
    a = {unknown_group(p) for p in unknown_files(val_dir)}
    b = {unknown_group(p) for p in unknown_files(test_dir)}
    return sorted(a & b)

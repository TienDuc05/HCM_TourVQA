import argparse
import io
import itertools
import json
import os
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
for _s in (sys.stdout, sys.stderr):
    try:
        if isinstance(_s, io.TextIOWrapper):
            _s.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError, OSError):
        pass

import numpy as np

OUT = ROOT / "artifacts" / "qa_abstention_calibration.json"
GATES = ("SEM_SUPPORT_MIN", "SEM_UNSUPPORTED_MIN", "SEM_MARGIN_MIN", "SEM_KEY_SUPPORT_MIN", "LEX_SEMANTIC_MIN")
OFF = {"SEM_SUPPORT_MIN": 0.0, "SEM_UNSUPPORTED_MIN": 1.0, "SEM_MARGIN_MIN": -9.0, "SEM_KEY_SUPPORT_MIN": 0.0,
       "LEX_SEMANTIC_MIN": -0.999}
NEVER = 9.0
REJECT_SEMANTIC = {"SEM_SUPPORT_MIN": NEVER, "SEM_UNSUPPORTED_MIN": 0.0}
REJECT_LEXICAL = {"LEX_SEMANTIC_MIN": NEVER}
GRID = {
    "SEM_SUPPORT_MIN": [0.0, 0.2, 0.25, 0.3, 0.34, 0.4, 0.5, 0.6],
    "SEM_UNSUPPORTED_MIN": [1.0, 2.0, 3.0],
    "SEM_MARGIN_MIN": [0.05, 0.10, 0.15, 0.20, 0.25, NEVER],
    "SEM_KEY_SUPPORT_MIN": [0.5, 0.6, 0.66, 0.75, 1.0, NEVER],
    "LEX_SEMANTIC_MIN": [-9.0, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9],
}
CAPS = (0.10, 0.15, 0.20, 0.25, 0.30)
LEX = "fast_lexical_qa"
ABSTAIN, WRONG, RIGHT, OTHER = 0, 1, 2, 3
ABSTAIN_SOURCES = {"out_of_domain", "realtime_unavailable"}
OTHER_SOURCES = {"verified_practical_kb", "fast_direct_fact"}
_STOP = set("la gi nao dau the a vay ha nhi khong co cua o tai trong ngoai nay do kia day duoc bi da dang se va "
            "voi cho ve tu den bao nhieu may ai sao thi ma nhung cac mot nhu hay hoac vi nen ra vao len xuong "
            "lai con cung rat qua lam khi luc nam".split())


def equivalent(gold: str, text: str, norm) -> bool:
    g, t = norm(gold), norm(text)
    if g and g in t:
        return True
    have = set(t.split())
    numbers = [x for x in g.split() if x.isdigit() and len(x) >= 2]
    if numbers and all(x in have for x in numbers):
        return True
    words = [x for x in g.split() if x not in _STOP and len(x) > 1]
    return len(words) >= 2 and sum(x in have for x in words) / len(words) >= 0.8


def classify(ans, ext, row, norm) -> int:
    if ext is not None or ans.get("answer_source") in ABSTAIN_SOURCES:
        return ABSTAIN
    if ans.get("answer_source") in OTHER_SOURCES:
        return OTHER
    if ans.get("matched_question") == row.get("question") or equivalent(row.get("answer", ""), ans.get("answer", ""), norm):
        return RIGHT
    return WRONG


def set_gates(local_qa, values) -> None:
    for name, value in values.items():
        setattr(local_qa, name, value)


def loo_pass(E, fast, local_qa, transform=lambda q: q):
    norm = fast.norm
    rag = local_qa._get_rag()
    assert rag
    model, docs, emb = rag
    qa_full = local_qa.QA_DATA
    probes = []
    semantic_tier = local_qa.answer_via_semantic_rag
    proposed: list[dict | None] = [None]

    def spy(place, question):
        proposed[0] = semantic_tier(place, question)
        return proposed[0]

    def ask(kind, place, row, question):
        proposed[0] = None
        ans, ext = local_qa.answer_known_local(place, transform(question))
        sem = proposed[0] or {}
        probes.append({
            "kind": kind, "landmark_id": place["id"], "qa_id": row.get("id"), "question": question,
            "outcome": classify(ans, ext, row, norm),
            "source": ans.get("answer_source") if ext is None else "needs_external",
            "semantic_proposed": proposed[0] is not None,
            "identity": bool(sem.get("identity_answer")),
            "support": sem.get("support"), "unsupported": sem.get("unsupported"),
            "key_support": sem.get("key_support"), "margin": sem.get("rag_margin"),
            "agreement": ans.get("semantic_agreement"),
        })

    local_qa.answer_via_semantic_rag = spy
    try:
        for place in E.LANDMARKS:
            name = place["landmark"]
            rows = fast.QA_INDEX.get(name, [])
            doc_idx = [i for i, d in enumerate(docs) if d.get("landmark_id") == place["id"] and d.get("kind") == "qa"]
            for r in rows:
                fast.QA_INDEX[name] = [x for x in rows if x is not r]
                local_qa.QA_DATA = [q for q in qa_full if q.get("id") != r.get("id")]
                drop = {i for i in doc_idx if docs[i].get("question") == r.get("question")}
                keep = [i for i in range(len(docs)) if i not in drop]
                local_qa._rag_cache = (model, [docs[i] for i in keep], emb[keep])
                fast._cached_answer.cache_clear()
                for key in r["_keys"]:
                    ask("neg", place, r, key)
                fast.QA_INDEX[name] = rows
                local_qa.QA_DATA = qa_full
                for key in r["_keys"][1:]:
                    keys = [x for x in r["_keys"] if x != key]
                    r2 = {**r, "_keys": keys, "_norm_keys": {norm(x) for x in keys},
                          "_intents": {fast.detect_intent(x) for x in keys}}
                    fast.QA_INDEX[name] = [r2 if x is r else x for x in rows]
                    drop = {i for i in doc_idx if docs[i].get("question") == r.get("question")
                            and docs[i].get("embed_text") == key}
                    keep = [i for i in range(len(docs)) if i not in drop]
                    kept_docs = [({**docs[i], "keys": keys} if docs[i].get("question") == r.get("question")
                                  and docs[i].get("landmark_id") == place["id"] else docs[i]) for i in keep]
                    local_qa._rag_cache = (model, kept_docs, emb[keep])
                    fast._cached_answer.cache_clear()
                    ask("pos", place, r, key)
                fast.QA_INDEX[name] = rows
    finally:
        local_qa.answer_via_semantic_rag = semantic_tier
        local_qa.QA_DATA = qa_full
        local_qa._rag_cache = (model, docs, emb)
        fast._cached_answer.cache_clear()
    return probes


def column(probes, key, fill=np.nan):
    return np.array([fill if p[key] is None else p[key] for p in probes], dtype=float)


class Traces:

    def __init__(self, t0, t1, t2, t3, landmark_order):
        self.n = len(t0)
        self.kind_neg = np.array([p["kind"] == "neg" for p in t0])
        self.out = [np.array([p["outcome"] for p in t]) for t in (t0, t1, t2, t3)]
        self.lex0 = np.array([p["source"] == LEX and p["agreement"] is not None for p in t0])
        self.sem = [np.array([p["semantic_proposed"] for p in t]) for t in (t0, t1)]
        self.agree0 = column(t0, "agreement")
        self.ident = [np.array([p["identity"] for p in t]) for t in (t0, t1)]
        self.sup = [column(t, "support", 0.0) for t in (t0, t1)]
        self.uns = [column(t, "unsupported", 0.0) for t in (t0, t1)]
        self.key = [column(t, "key_support", 0.0) for t in (t0, t1)]
        self.mar = [column(t, "margin", 0.0) for t in (t0, t1)]
        fold_of = {lid: i % 5 for i, lid in enumerate(landmark_order)}
        self.fold = np.array([fold_of[p["landmark_id"]] for p in t0])
        self.unanswerable = self.kind_neg & np.isin(self.out[0], (WRONG, ABSTAIN))
        self.pos = ~self.kind_neg

    def outcomes(self, g):
        a, u, m, k, c = (g[name] for name in GATES)
        lex_rejected = self.lex0 & (self.agree0 < c)
        ok = [self.ident[i] | (~((self.sup[i] < a) & (self.uns[i] >= u))
                               & ~((self.mar[i] < m) & (self.key[i] < k))) for i in (0, 1)]
        sem0_rejected = ~lex_rejected & self.sem[0] & ~ok[0]
        sem1_rejected = lex_rejected & self.sem[1] & ~ok[1]
        return np.where(sem1_rejected, self.out[3],
                        np.where(lex_rejected, self.out[1], np.where(sem0_rejected, self.out[2], self.out[0])))

    def metrics(self, g, select=None):
        out = self.outcomes(g)
        sel = np.ones(self.n, bool) if select is None else select
        un, pos = self.unanswerable & sel, self.pos & sel
        return {
            "false_answer": float(((out == WRONG) & un).sum() / max(1, un.sum())),
            "recall": float(((out == RIGHT) & pos).sum() / max(1, pos.sum())),
            "paraphrase_wrong": float(((out == WRONG) & pos).sum() / max(1, pos.sum())),
        }


def grid_configs():
    names = list(GRID)
    return [dict(zip(names, values)) for values in itertools.product(*(GRID[n] for n in names))]


def choose(traces, configs, cap, select=None):
    best = lowest = None
    for g in configs:
        m = traces.metrics(g, select)
        low = (-m["false_answer"], m["recall"])
        if lowest is None or low > lowest[0]:
            lowest = (low, g, m)
        if m["false_answer"] > cap + 1e-9:
            continue
        rank = (m["recall"], -m["false_answer"], -m["paraphrase_wrong"])
        if best is None or rank > best[0]:
            best = (rank, g, m)
    if best is None:
        assert lowest is not None
        return lowest[1], lowest[2], False
    return best[1], best[2], True


def by_source(probes, out):
    table = {}
    for p, o in zip(probes, out):
        row = table.setdefault(p["source"], Counter())
        row[("neg_" if p["kind"] == "neg" else "pos_") + ("abstain", "wrong", "right", "other")[int(o)]] += 1
    return {k: dict(v) for k, v in sorted(table.items())}


def fmt(m):
    return f"bịa {m['false_answer']:.3f} · phủ {m['recall']:.3f} · sai trên câu diễn đạt lại {m['paraphrase_wrong']:.3f}"


def show(g):
    return ", ".join(f"{n}={'tắt' if abs(v) >= NEVER else v}" for n, v in g.items())


def main():
    ap = argparse.ArgumentParser(description="Hiệu chỉnh ngưỡng từ chối của hỏi đáp bằng leave-one-out trên kho.")
    ap.add_argument("--max-false", type=float, default=0.25, help="giới hạn tỉ lệ trả lời bịa (mặc định 0.25)")
    ap.add_argument("--no-write", action="store_true", help="chỉ in bảng, không ghi artifacts")
    args = ap.parse_args()

    for name in ("ALLOW_EXTERNAL_LOOKUP", "ENABLE_VLM", "ENABLE_OCR"):
        os.environ.setdefault(name, "0")
    from hcm_tourvqa import ai_engine as E, fast_qa_engine as fast, local_qa
    local_qa.require_semantic_rag()
    deployed = {name: float(getattr(local_qa, name)) for name in GATES}
    local_qa.QUESTION_CACHE_SIZE = max(local_qa.QUESTION_CACHE_SIZE, 4096)
    started = time.time()
    passes = []
    try:
        for label, extra in (("tắt kiểm chứng", {}), ("ép từ chối tầng từ khoá", REJECT_LEXICAL),
                             ("ép từ chối tầng ngữ nghĩa", REJECT_SEMANTIC),
                             ("ép từ chối cả hai", {**REJECT_LEXICAL, **REJECT_SEMANTIC})):
            set_gates(local_qa, {**OFF, **extra})
            t = time.time()
            passes.append(loo_pass(E, fast, local_qa))
            print(f"[lượt] {label}: {len(passes[-1])} câu thử, {time.time() - t:.0f}s")
        off_pass, lexical_pass, semantic_pass, both_pass = passes
        traces = Traces(off_pass, lexical_pass, semantic_pass, both_pass, [x["id"] for x in E.LANDMARKS])
        configs = grid_configs()
        chosen, chosen_m, feasible = choose(traces, configs, args.max_false)
        if not feasible:
            raise SystemExit(f"Không cấu hình nào trong lưới đạt tỉ lệ trả lời bịa <= {args.max_false}; "
                             f"thấp nhất là {chosen_m['false_answer']:.3f}.")

        set_gates(local_qa, chosen)
        actual_probes = loo_pass(E, fast, local_qa)
        actual = np.array([p["outcome"] for p in actual_probes])
        mismatch = int((actual != traces.outcomes(chosen)).sum())

        plain = {}
        for label, gates in (("gates_off", OFF), ("selected", chosen)):
            set_gates(local_qa, gates)
            plain[label] = np.array([p["outcome"] for p in loo_pass(E, fast, local_qa, transform=fast.norm)])
    finally:
        set_gates(local_qa, deployed)

    n_neg, n_pos = int(traces.kind_neg.sum()), int(traces.pos.sum())
    print(f"\nKho: {len(local_qa.QA_DATA)} cặp hỏi–đáp, {n_pos} cách hỏi phụ, {len(E.LANDMARKS)} địa danh")
    print(f"Câu thử: {n_neg} câu bỏ-cả-cặp (trong đó {int(traces.unanswerable.sum())} câu kho thật sự không còn đáp án) "
          f"+ {n_pos} câu diễn đạt lại")
    off_m = traces.metrics(OFF)
    dep_m = traces.metrics(deployed)
    print(f"\nTắt kiểm chứng (cách làm trước đây): {fmt(off_m)}")
    print(f"Ngưỡng đang đặt trong local_qa.py:   {fmt(dep_m)}   [{show(deployed)}]")

    tradeoff = []
    print("\nGiới hạn bịa | ngưỡng chọn -> trên toàn bộ câu thử | ước lượng chéo 5 phần theo địa danh")
    for cap in sorted(set(CAPS) | {args.max_false}):
        g, m, reachable = choose(traces, configs, cap)
        cv = []
        for f in range(5):
            gf, _, _ = choose(traces, configs, cap, traces.fold != f)
            cv.append(traces.metrics(gf, traces.fold == f))
        cv_mean = {k: float(np.mean([x[k] for x in cv])) for k in cv[0]}
        cv_std = {k: float(np.std([x[k] for x in cv])) for k in cv[0]}
        tradeoff.append({"max_false": cap, "reachable": reachable, "thresholds": g, "loo": m,
                         "cv_mean": cv_mean, "cv_std": cv_std})
        mark = " <== chọn" if abs(cap - args.max_false) < 1e-9 else ""
        if not reachable:
            mark += " (lưới không đạt mức này; đây là cấu hình bịa ít nhất)"
        print(f"  <= {cap:.2f} | {show(g)}\n          -> {fmt(m)}\n          chéo: {fmt(cv_mean)}{mark}")

    plain_un = traces.kind_neg & np.isin(plain["gates_off"], (WRONG, ABSTAIN))
    plain_report = {label: {
        "false_answer": float(((out == WRONG) & plain_un).sum() / max(1, plain_un.sum())),
        "recall": float(((out == RIGHT) & traces.pos).sum() / max(1, traces.pos.sum())),
        "paraphrase_wrong": float(((out == WRONG) & traces.pos).sum() / max(1, traces.pos.sum())),
    } for label, out in plain.items()}
    print(f"\nCùng các câu thử nhưng gõ KHÔNG DẤU (chỉ để báo cáo): trước {fmt(plain_report['gates_off'])}")
    print(f"                                                     sau   {fmt(plain_report['selected'])}")
    print(f"\nChạy thật với ngưỡng đã chọn: {mismatch} câu lệch so với kết quả tính từ bốn lượt (phải bằng 0).")
    same = all(abs(chosen[n] - deployed[n]) < 1e-9 or (abs(chosen[n]) >= NEVER and abs(deployed[n]) >= NEVER)
               for n in GATES)
    print("Ngưỡng trong local_qa.py " + ("TRÙNG với ngưỡng được chọn." if same else
          f"KHÁC ngưỡng được chọn — sửa mặc định trong hcm_tourvqa/local_qa.py thành: {show(chosen)}"))

    if not args.no_write:
        version_file = ROOT / "VERSION"
        OUT.write_text(json.dumps({
            "version": version_file.read_text(encoding="utf-8").strip() if version_file.exists() else "?",
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "method": "leave-one-out trên kho hỏi–đáp; không dùng bộ đánh giá",
            "rule": f"độ phủ câu diễn đạt lại cao nhất với tỉ lệ trả lời bịa <= {args.max_false}",
            "kb": {"qa_pairs": len(local_qa.QA_DATA), "alt_questions": n_pos, "landmarks": len(E.LANDMARKS)},
            "probes": {"remove_pair": n_neg, "unanswerable": int(traces.unanswerable.sum()),
                       "remove_alt_question": n_pos},
            "grid": GRID,
            "max_false": args.max_false,
            "selected": chosen,
            "selected_loo": chosen_m,
            "selected_matches_code_defaults": same,
            "code_defaults": deployed,
            "code_defaults_loo": dep_m,
            "gates_off_loo": off_m,
            "tradeoff": tradeoff,
            "by_source_gates_off": by_source(passes[0], traces.out[0]),
            "by_source_selected": by_source(actual_probes, actual),
            "unaccented_questions": plain_report,
            "simulation_mismatches": mismatch,
            "seconds": round(time.time() - started, 1),
        }, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"-> {OUT.relative_to(ROOT)}")
    if mismatch:
        raise SystemExit("[DỪNG] Kết quả tính từ bốn lượt không khớp chạy thật — kiểm tra lại script trước khi dùng ngưỡng.")


if __name__ == "__main__":
    main()

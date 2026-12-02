import itertools
import json
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from hcm_tourvqa import english_qa as EN
from hcm_tourvqa.local_qa import require_semantic_rag
from hcm_tourvqa.project_data import LANDMARK_BY_ID, LANDMARKS, META_ROOT

for _s in (sys.stdout, sys.stderr):
    reconfigure = getattr(_s, "reconfigure", None)
    if reconfigure is not None:
        reconfigure(encoding="utf-8", errors="replace")

OUT = ROOT / "artifacts" / "english_qa_calibration.json"
MAX_FALSE = 0.25
CAPS = (0.10, 0.15, 0.20, 0.25, 0.30)
GRID = {
    "score": [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1],
    "support": [0.0, 0.2, 0.25, 0.3, 0.4, 0.5],
    "unsupported": [1.0, 2.0, 3.0],
    "margin": [0.03, 0.05, 0.10, 0.15, 0.20, 9.0],
    "key": [0.5, 0.6, 0.75, 1.0, 9.0],
}
OFF = {"score": -9.0, "support": 0.0, "unsupported": 99.0, "margin": -9.0, "key": 0.0}
ABSTAIN, WRONG, RIGHT = 0, 1, 2


def equivalent(gold: str, text: str) -> bool:
    g, t = EN._normalize(gold), EN._normalize(text)
    if g and g in t:
        return True
    have = set(t.split())
    numbers = [x for x in g.split() if x.isdigit() and len(x) >= 2]
    if numbers and all(x in have for x in numbers):
        return True
    words = EN.content_tokens(gold)
    have_stem = {EN._stem(x) for x in have}
    return len(words) >= 2 and sum(w in have_stem for w in words) / len(words) >= 0.8


def probe(place, question, gold_answers, gold_ids, exclude=()):
    route = EN.route_english(question)
    rec = {"route": route, "fixed": -1, "has": False, "score": 0.0, "support": 0.0, "unsupported": 0.0,
           "margin": 0.0, "key": 0.0, "out_if": WRONG, "practical": route in ("hours_tickets", "practical")}
    if route == "visual":
        rec["fixed"] = ABSTAIN
        return rec
    if route == "identity":
        ans = EN.identity_answer(place)
        rec["fixed"] = RIGHT if any(equivalent(g, ans) for g in gold_answers) else WRONG
        return rec
    c = EN.semantic_candidate(place, question, exclude)
    if c is None:
        return rec
    ok = c["qa_id"] in gold_ids or any(equivalent(g, c["answer"]) for g in gold_answers)
    rec.update(has=True, score=c["score"], support=c["support"], unsupported=float(c["unsupported"]),
               margin=c["margin"], key=c["key_support"], out_if=RIGHT if ok else WRONG)
    return rec


class Probes:
    def __init__(self, recs):
        self.n = len(recs)
        self.fixed = np.array([r["fixed"] for r in recs])
        self.has = np.array([r["has"] for r in recs])
        self.practical = np.array([r["practical"] for r in recs])
        self.out_if = np.array([r["out_if"] for r in recs])
        self.score = np.array([r["score"] for r in recs], dtype=float)
        self.support = np.array([r["support"] for r in recs], dtype=float)
        self.unsupported = np.array([r["unsupported"] for r in recs], dtype=float)
        self.margin = np.array([r["margin"] for r in recs], dtype=float)
        self.key = np.array([r["key"] for r in recs], dtype=float)

    def outcomes(self, g):
        answered = (self.has & (self.score >= g["score"])
                    & ~((self.support < g["support"]) & (self.unsupported >= g["unsupported"]))
                    & ~((self.margin < g["margin"]) & (self.key < g["key"]))
                    & (~self.practical | (self.score >= EN.EN_PRACTICAL_KB_MIN)))
        return np.where(self.fixed >= 0, self.fixed, np.where(answered, self.out_if, ABSTAIN))


def rates(out, mask=None):
    m = np.ones(len(out), bool) if mask is None else mask
    n = max(1, int(m.sum()))
    return {"right": round(float(((out == RIGHT) & m).sum() / n), 4),
            "wrong": round(float(((out == WRONG) & m).sum() / n), 4),
            "abstain": round(float(((out == ABSTAIN) & m).sum() / n), 4), "n": int(m.sum())}


def main():
    started = time.time()
    require_semantic_rag()
    if not EN.prepare():
        raise SystemExit("Không nạp được mô hình ngữ nghĩa cho nhánh tiếng Anh.")
    rows = EN.english_rows()
    dev = json.loads((META_ROOT / "qa_dev_en.json").read_text(encoding="utf-8"))["items"]
    ookb = json.loads((META_ROOT / "qa_out_of_kb_en.json").read_text(encoding="utf-8"))["calib"]
    answer_of = {r["id"]: r["answer"] for r in rows}

    dev_recs = []
    for it in dev:
        gold_ids = set(it.get("accept_qa_ids") or [it["gold_qa_id"]])
        dev_recs.append(probe(LANDMARK_BY_ID[it["landmark_id"]], it["question"],
                              [answer_of[g] for g in gold_ids if g in answer_of], gold_ids))
    loo_recs = [probe(LANDMARK_BY_ID[r["landmark_id"]], r["question"], [r["answer"]], {r["id"]}, exclude={r["id"]})
                for r in rows]
    ookb_recs = [probe(place, it["question"], [], set()) for it in ookb for place in LANDMARKS]
    print(f"probe: dev {len(dev_recs)}, leave-one-out {len(loo_recs)}, ngoài kho {len(ookb_recs)} "
          f"({time.time() - started:.0f}s)", flush=True)

    D, L, O = Probes(dev_recs), Probes(loo_recs), Probes(ookb_recs)
    loo_unanswerable = L.outcomes(OFF) != RIGHT

    def metrics(g):
        d, lo, oo = D.outcomes(g), L.outcomes(g), O.outcomes(g)
        return {"dev": rates(d), "loo_false": round(float(((lo == WRONG) & loo_unanswerable).sum()
                                                         / max(1, loo_unanswerable.sum())), 4),
                "ookb_false": rates(oo)["wrong"]}

    configs = [dict(zip(GRID, v)) for v in itertools.product(*GRID.values())]
    scored = [(g, metrics(g)) for g in configs]

    def pick(cap):
        ok = [(g, m) for g, m in scored if m["loo_false"] <= cap + 1e-9 and m["ookb_false"] <= cap + 1e-9]
        if not ok:
            return None
        return max(ok, key=lambda gm: (gm[1]["dev"]["right"], -gm[1]["loo_false"], -gm[1]["dev"]["wrong"],
                                       -gm[1]["ookb_false"], gm[0]["score"], gm[0]["support"], gm[0]["margin"],
                                       gm[0]["key"], -gm[0]["unsupported"]))

    chosen = pick(MAX_FALSE)
    if chosen is None:
        raise SystemExit("Không có bộ ngưỡng nào đạt tỉ lệ trả lời bịa <= 0,25.")
    g, m = chosen
    defaults = {"score": EN.EN_SCORE_MIN, "support": EN.EN_SUPPORT_MIN, "unsupported": EN.EN_UNSUPPORTED_MIN,
                "margin": EN.EN_MARGIN_MIN, "key": EN.EN_KEY_SUPPORT_MIN}
    result = {
        "version": "V5.47",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "method": ("luật V5.40 cho nhánh tiếng Anh: độ phủ cao nhất trên bộ phát triển tiếng Anh (qa_dev_en.json) "
                   "với tỉ lệ trả lời bịa <= 0,25 trên câu không có đáp án, áp riêng cho leave-one-out trên kho tiếng "
                   "Anh và cho 26 câu ngoài kho (qa_out_of_kb_en.json, calib) hỏi ở mọi địa danh; không dùng bộ giữ "
                   "riêng"),
        "probes": {"dev": D.n, "leave_one_out": L.n, "loo_unanswerable": int(loo_unanswerable.sum()), "ookb": O.n},
        "routes": {
            "dev": {k: int(sum(r["route"] == k for r in dev_recs)) for k in sorted({r["route"] for r in dev_recs})},
            "ookb": {k: int(sum(r["route"] == k for r in ookb_recs)) for k in sorted({r["route"] for r in ookb_recs})},
        },
        "grid": GRID, "max_false": MAX_FALSE, "practical_kb_min": EN.EN_PRACTICAL_KB_MIN,
        "selected": g, "selected_metrics": m,
        "gates_off_metrics": metrics(OFF),
        "code_defaults": defaults, "code_defaults_metrics": metrics(defaults),
        "selected_matches_code_defaults": all(abs(g[k] - defaults[k]) < 1e-9 for k in g),
        "tradeoff": [{"max_false": c, **({"thresholds": p[0], "metrics": p[1]} if (p := pick(c)) else {"reachable": False})}
                     for c in CAPS],
        "seconds": round(time.time() - started, 1),
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print("chọn:", json.dumps(g), "|", json.dumps(m, ensure_ascii=False))
    print("tắt cổng:", json.dumps(result["gates_off_metrics"], ensure_ascii=False))
    print("mặc định trong mã:", json.dumps(defaults), "| trùng:", result["selected_matches_code_defaults"])
    for t in result["tradeoff"]:
        print("  giới hạn", t["max_false"], "->", json.dumps(t.get("metrics", "không đạt"), ensure_ascii=False))
    print("Đã ghi", OUT)


if __name__ == "__main__":
    main()

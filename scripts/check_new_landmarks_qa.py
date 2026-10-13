"""
check_new_landmarks_qa.py — Kiểm tra nhanh hỏi-đáp của 12 địa danh V5.34 qua đúng luồng web
(evaluate_qa_retrieval.run_deployed: luật/từ vựng -> RAG ngữ nghĩa, dừng trước tra mạng).

  (1) 168 câu hỏi NGUYÊN VĂN trong kho -> phải trả đúng câu trả lời (kiểm tra nạp dữ liệu)
  (2) 24 câu DIỄN ĐẠT LẠI (2/địa danh, viết 8/10 trước khi chạy). Người viết cũng là người soạn
      kho -> chỉ là phép thử nhanh, KHÔNG phải tập held-out độc lập như qa_eval_heldout_v516.

    python scripts/check_new_landmarks_qa.py
    python scripts/check_new_landmarks_qa.py --version v535   (6 địa danh V5.35 + hỏi–đáp bổ sung
                                                               cho 10 địa danh cũ; 18 câu diễn đạt lại)
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from evaluate_qa_retrieval import run_deployed, deployed_is_correct  # noqa: E402

META = Path(__file__).resolve().parents[1] / "vqa_dataset" / "data" / "metadata"

# (id địa danh, câu diễn đạt lại, câu hỏi gốc trong kho có đáp án đúng)
PARAPHRASES = [
    ("dentranhungdao", "Đền này xây năm bao nhiêu?", "Đền được xây dựng năm nào?"),
    ("dentranhungdao", "Tượng Đức Thánh Trần trong đền làm bằng gì, cao bao nhiêu?", "Tượng Trần Hưng Đạo trong đền như thế nào?"),
    ("congvientaodan", "Thời Pháp công viên này gọi là gì?", "Thời Pháp khu vườn có tên là gì?"),
    ("congvientaodan", "Công viên được bao quanh bởi các đường nào?", "Công viên giáp những con đường nào?"),
    ("chuagiacvien", "Chùa có tất cả bao nhiêu tượng?", "Chùa có bao nhiêu pho tượng?"),
    ("chuagiacvien", "Tên Hố Đất của chùa từ đâu mà có?", "Vì sao chùa còn gọi là chùa Hố Đất?"),
    ("congvienlethirieng", "Công viên có từ năm nào?", "Công viên khánh thành khi nào?"),
    ("congvienlethirieng", "Diện tích công viên là bao nhiêu?", "Công viên rộng bao nhiêu?"),
    ("chuaphungson", "Ai là người lập chùa Phụng Sơn?", "Ai lập ra chùa?"),
    ("chuaphungson", "Tại sao chùa lại tên là Phụng Sơn?", "Vì sao chùa có tên Phụng Sơn?"),
    ("khachsancontinental", "Khách sạn khánh thành năm nào?", "Khách sạn được xây khi nào?"),
    ("khachsancontinental", "Những người nổi tiếng nào từng ở khách sạn này?", "Khách sạn từng đón những nhân vật nổi tiếng nào?"),
    ("khachsanrex", "Khách sạn Rex có mấy phòng?", "Khách sạn có bao nhiêu phòng?"),
    ("khachsanrex", "Lúc đầu tòa nhà này được dùng vào việc gì?", "Ban đầu tòa nhà dùng để làm gì?"),
    ("hoiquannhiphu", "Hội quán thờ vị thần nào?", "Hội quán thờ ai?"),
    ("hoiquannhiphu", "Hội quán xây dựng vào khoảng năm nào?", "Hội quán được lập năm nào?"),
    ("gasaigon", "Trước đây ga này tên là gì?", "Ga Sài Gòn còn có tên cũ là gì?"),
    ("gasaigon", "Ga bắt đầu hoạt động từ năm nào?", "Ga chính thức hoạt động từ khi nào?"),
    ("khachsancaravelle", "Ai là kiến trúc sư của khách sạn?", "Ai thiết kế khách sạn?"),
    ("khachsancaravelle", "Tên Caravelle có ý nghĩa gì?", "Vì sao khách sạn tên là Caravelle?"),
    ("kenhnhieuloc", "Con kênh này dài mấy km?", "Kênh dài bao nhiêu?"),
    ("kenhnhieuloc", "Có tour đi thuyền trên kênh không?", "Có thể đi thuyền du lịch trên kênh không?"),
    ("rungsaccangio", "Rừng Sác được UNESCO công nhận năm nào?", "Khi nào UNESCO công nhận khu dự trữ sinh quyển này?"),
    ("rungsaccangio", "Ở rừng có những con vật gì nổi bật?", "Động vật nổi bật ở Rừng Sác là gì?"),
]

# V5.35 (viết 8/10 trước khi chạy): 2 câu/địa danh mới + 6 câu cho hỏi–đáp bổ sung của địa danh cũ
PARAPHRASES_V535 = [
    ("truonglehongphong", "Trường này có từ năm nào?", "Trường được thành lập năm nào?"),
    ("truonglehongphong", "Kiến trúc trường theo phong cách gì?", "Kiến trúc của trường có gì đặc biệt?"),
    ("truonglequydon", "Trường được xây xong năm nào?", "Trường được thành lập khi nào?"),
    ("truonglequydon", "Trường có từng mang tên Jean Jacques Rousseau không?", "Sau năm 1954 trường mang tên gì?"),
    ("cauchuy", "Tại sao cầu có tên Chữ Y?", "Vì sao gọi là cầu Chữ Y?"),
    ("cauchuy", "Cầu Chữ Y hoàn thành năm nào?", "Cầu được xây khi nào?"),
    ("diadaophuthohoa", "Địa đạo này có từ bao giờ?", "Địa đạo được đào khi nào?"),
    ("diadaophuthohoa", "Đường hầm cao bao nhiêu?", "Lòng địa đạo cao và rộng bao nhiêu?"),
    ("benhvienchoray", "Bệnh viện có từ khi nào?", "Bệnh viện được thành lập khi nào?"),
    ("benhvienchoray", "Bệnh viện có mấy khoa lâm sàng?", "Bệnh viện có bao nhiêu khoa?"),
    ("khachsangrand", "Khách sạn khánh thành năm nào?", "Khách sạn được xây khi nào?"),
    ("khachsangrand", "Ai là người lập ra khách sạn?", "Ai sáng lập khách sạn?"),
    ("dinhdoclap", "Dinh Độc Lập xây bắt đầu từ năm nào?", "Dinh Độc Lập được khởi công khi nào?"),
    ("nhatho", "Hai tháp chuông nhà thờ cao mấy mét?", "Tháp chuông nhà thờ cao bao nhiêu?"),
    ("chobenthanh", "Tên Bến Thành có nghĩa là gì?", "Vì sao chợ có tên là Bến Thành?"),
    ("landmark81", "Landmark 81 do công ty nào thiết kế?", "Ai thiết kế Landmark 81?"),
    # (bỏ 8/10: câu kho "Thảo Cầm Viên mở cửa cho công chúng khi nào?" bị loại khỏi kho)
    ("bennharong", "Tại sao có tên Nhà Rồng?", "Tên gọi Nhà Rồng bắt nguồn từ đâu?"),  # câu kho đổi chữ 8/10
]


# V5.36 (viết 9/10 trước khi chạy): 8 câu cho hỏi–đáp bổ sung của 8 địa danh V5.34
PARAPHRASES_V536 = [
    ("kenhnhieuloc", "Lưu vực kênh Nhiêu Lộc lớn cỡ nào?", "Lưu vực thoát nước của kênh Nhiêu Lộc gồm những gì?"),  # câu kho đổi chữ 9/10
    ("kenhnhieuloc", "Hồi xưa con kênh này dùng vào việc gì?", "Ngày xưa kênh dùng để làm gì?"),
    ("congvienlethirieng", "Bà Lê Thị Riêng mất như thế nào?", "Bà Lê Thị Riêng hy sinh thế nào?"),
    ("rungsaccangio", "Rừng Cần Giờ được ai khôi phục?", "Ai trồng lại rừng Cần Giờ?"),
    ("dentranhungdao", "Trước cổng đền có tượng con vật gì?", "Linh vật trước cổng đền là gì?"),
    ("chuaphungson", "Chùa Phụng Sơn có tượng nào quý?", "Chùa Phụng Sơn có những pho tượng quý nào?"),
    ("hoiquannhiphu", "Hội quán Nhị Phủ còn thờ thần nào khác?", "Ngoài ông Bổn, hội quán còn thờ những ai?"),
    ("khachsancaravelle", "Đại sứ quán nước nào từng ở trong Caravelle?", "Nước nào từng đặt đại sứ quán trong khách sạn Caravelle?"),
]

def main():
    import argparse
    import ai_engine as E
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="v534", help="v534 (mặc định), v535 hoặc v536")
    version = ap.parse_args().version
    doc = json.loads((META / f"new_landmarks_{version}.json").read_text(encoding="utf-8"))
    paraphrases = {"v534": PARAPHRASES, "v535": PARAPHRASES_V535, "v536": PARAPHRASES_V536}[version]
    name_of = {x["id"]: x["landmark"] for x in E.LANDMARKS}
    # hỏi–đáp bổ sung cho địa danh đã có được kiểm tra nguyên văn như địa danh mới
    spec = doc["landmarks"] + [{"id": x["id"], "qa": x["qa"]} for x in doc.get("extra_qa", [])]
    kb = json.loads((META / "vqa_dataset.json").read_text(encoding="utf-8"))
    rows_of = {}
    for r in kb:
        rows_of.setdefault(r["landmark"], []).append(r)

    def run(lid, question, gold_q):
        gold = [r for r in rows_of[name_of[lid]] if r["question"] == gold_q]
        assert gold, (lid, gold_q)
        ans, src = run_deployed(E, lid, question)
        return deployed_is_correct(ans, gold), src, (ans or {}).get("answer", "")

    ok1, fails = 0, []
    for lm in spec:
        for qa in lm["qa"]:
            good, src, got = run(lm["id"], qa["question"], qa["question"])
            ok1 += good
            if not good:
                fails.append((lm["id"], qa["question"], src, got[:90]))
    n1 = sum(len(x["qa"]) for x in spec)
    print(f"(1) Câu nguyên văn: {ok1}/{n1} đúng")
    for f in fails:
        print("    sai:", f)
    ok2 = 0
    # địa danh bị bỏ sau kiểm tra Validation (V5.35: truonglehongphong, khachsangrand) không còn trong kho
    paraphrases = [p for p in paraphrases if p[0] in name_of]
    for lid, q, gold_q in paraphrases:
        good, src, got = run(lid, q, gold_q)
        ok2 += good
        print(f"    {'đúng' if good else 'SAI '} [{lid}] {q} -> ({src}) {got[:80]}")
    print(f"(2) Câu diễn đạt lại: {ok2}/{len(paraphrases)} đúng")


if __name__ == "__main__":
    main()

"""
generate_qa.py
--------------
Sinh cặp câu hỏi - đáp án (Q&A) cho từng địa danh dựa trên metadata đã
thu thập ở collect_metadata.py, dùng Claude API. Mỗi địa danh sẽ có
câu hỏi thuộc 3 nhóm: nhận diện, mô tả trực quan, kiến thức nền.

Cách chạy:
    pip install anthropic
    export ANTHROPIC_API_KEY="sk-ant-..."
    python generate_qa.py

Kết quả:
    data/metadata/vqa_dataset.json  -> danh sách các cặp (ảnh, câu hỏi, câu trả lời, nhãn)
"""

import sys as _sys
for _stream in (_sys.stdout, _sys.stderr):  # Windows cp1252 không in được tiếng Việt
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import json
import os
import time
from anthropic import Anthropic

METADATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "metadata", "landmarks.json")
OUT_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "metadata", "vqa_dataset.json")

MODEL = "claude-sonnet-4-6"
QA_PER_CATEGORY = 2  # số câu hỏi sinh ra cho mỗi nhóm / mỗi địa danh

SYSTEM_PROMPT = """\
Bạn là trợ lý tạo dữ liệu huấn luyện cho bài toán Visual Question Answering (VQA)
tiếng Việt trong lĩnh vực du lịch tại TP. Hồ Chí Minh. Với thông tin về MỘT địa
danh được cung cấp,
hãy sinh các cặp câu hỏi - câu trả lời NGẮN GỌN, tự nhiên, như một du khách
đang hỏi về bức ảnh của địa danh đó.

Sinh đúng 3 nhóm câu hỏi, mỗi nhóm đúng {n} câu:
1. "nhan_dien": hỏi về việc nhận diện địa danh/công trình trong ảnh.
2. "mo_ta": hỏi về đặc điểm trực quan có thể thấy trong ảnh (kiến trúc, màu sắc, quang cảnh...).
3. "kien_thuc_nen": hỏi về thông tin nền liên quan (lịch sử, ý nghĩa, thời điểm xây dựng...).

Câu trả lời phải ngắn gọn (1 câu, tối đa ~20 từ), chính xác theo thông tin được cung cấp,
KHÔNG bịa thêm chi tiết không có trong metadata.

CHỈ trả về JSON hợp lệ theo đúng format sau, không thêm bất kỳ văn bản nào khác:
{{
  "qa_pairs": [
    {{"category": "nhan_dien", "question": "...", "answer": "..."}},
    ...
  ]
}}
""".format(n=QA_PER_CATEGORY)


def build_user_prompt(landmark: dict) -> str:
    return (
        f"Địa danh: {landmark['landmark']}\n"
        f"Khu vực: {landmark['district']}, TP. Hồ Chí Minh\n"
        f"Nhóm loại hình: {landmark['category_group']}\n"
        f"Loại công trình: {landmark['type']}\n"
        f"Mô tả: {landmark['description']}\n"
    )


def generate_for_landmark(client: Anthropic, landmark: dict) -> list:
    user_prompt = build_user_prompt(landmark)
    resp = client.messages.create(
        model=MODEL,
        max_tokens=800,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_prompt}],
    )
    raw_text = "".join(block.text for block in resp.content if block.type == "text")
    raw_text = raw_text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()

    try:
        parsed = json.loads(raw_text)
        qa_pairs = parsed.get("qa_pairs", [])
    except json.JSONDecodeError:
        print(f"    [!] Không parse được JSON cho '{landmark['landmark']}', bỏ qua.")
        return []

    enriched = []
    for qa in qa_pairs:
        enriched.append({
            "id": f"{landmark['id']}_{qa.get('category', 'unk')}_{len(enriched)+1}",
            "landmark": landmark["landmark"],
            "image_file": landmark["image_file"],
            "category": qa.get("category"),
            "question": qa.get("question"),
            "answer": qa.get("answer"),
        })
    return enriched


def main():
    if not os.path.exists(METADATA_PATH):
        raise SystemExit(f"Không tìm thấy {METADATA_PATH}. Hãy chạy collect_metadata.py trước.")

    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        landmarks = json.load(f)

    client = Anthropic()  # đọc API key từ biến môi trường ANTHROPIC_API_KEY
    all_qa = []

    for landmark in landmarks:
        if not landmark.get("image_file"):
            print(f"[!] Bỏ qua '{landmark['landmark']}' vì không có ảnh.")
            continue
        print(f"[+] Sinh Q&A cho: {landmark['landmark']}")
        qa_pairs = generate_for_landmark(client, landmark)
        all_qa.extend(qa_pairs)
        time.sleep(0.3)

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(all_qa, f, ensure_ascii=False, indent=2)

    print(f"\nHoàn tất. Đã sinh {len(all_qa)} cặp Q&A, lưu tại {OUT_PATH}")


if __name__ == "__main__":
    # V5.25: script này GHI ĐÈ vqa_dataset.json (303 câu Q&A) — dữ liệu đã soạn tay / sửa nhiều lần sau đó (README).
    # Dự án không có git: chạy nhầm là mất. Chỉ chạy khi cố ý, sau khi sao lưu.
    import os as _os
    if _os.environ.get("HCM_ALLOW_DATA_REWRITE") != "1":
        print("[DỪNG] Script này ghi đè vqa_dataset.json (303 câu Q&A) (dữ liệu hiện hành, đã sửa tay sau khi\n"
              "script được viết). Sao lưu trước, rồi đặt HCM_ALLOW_DATA_REWRITE=1 nếu thật sự muốn chạy.")
        raise SystemExit(2)
    main()

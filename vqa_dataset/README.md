# VQA Du lịch TP.HCM — Pipeline thu thập dữ liệu

Pipeline 2 bước để xây dựng bộ dữ liệu VQA (ảnh + câu hỏi + câu trả lời)
cho miền du lịch **TP. Hồ Chí Minh** (phạm vi đã điều chỉnh theo góp ý
của GVHD), dùng cho đề tài "Hệ thống hỏi đáp trực quan cho miền dữ liệu
du lịch tại Thành phố Hồ Chí Minh".

## Cấu trúc thư mục

```
vqa_dataset/
├── requirements.txt
├── scripts/
│   ├── collect_metadata.py   # Bước 1: lấy metadata + ảnh từ Wikipedia
│   └── generate_qa.py        # Bước 2: sinh câu hỏi - đáp án bằng Claude API
└── data/
    ├── images/                       # Ảnh tải về (sinh ra khi chạy bước 1)
    └── metadata/
        ├── landmarks.json            # Metadata thật (sinh ra khi chạy bước 1)
        ├── vqa_dataset.json           # Q&A thật (sinh ra khi chạy bước 2)
        ├── landmarks.sample.json      # Ví dụ minh hoạ định dạng (3 địa danh)
        └── vqa_dataset.sample.json    # Ví dụ minh hoạ Q&A đã sinh (10 cặp)
```

> **Tài liệu giai đoạn đầu.** Hai script dưới đây là pipeline ban đầu (15 địa
> danh). Số liệu, cách chạy và cách chia dữ liệu hiện hành xem
> [README.md gốc](../README.md) (ưu tiên khi mâu thuẫn) và
> [docs/NHAT_KY_PHAT_TRIEN.md](../docs/NHAT_KY_PHAT_TRIEN.md).

## Trạng thái dữ liệu hiện tại

`data/metadata/landmarks.json` (62 địa danh) và `data/metadata/vqa_dataset.json`
(605 cặp Q&A) là **dữ liệu hiện hành** của hệ thống — đã soạn tay, mở rộng và
sửa nhiều lần sau khi hai script được viết. Vì vậy cả hai script **dừng ngay**
trừ khi đặt `HCM_ALLOW_DATA_REWRITE=1`: `collect_metadata.py` ghi đè
`landmarks.json` chỉ bằng 15 địa danh trong `LANDMARKS`, còn `generate_qa.py`
ghi đè toàn bộ `vqa_dataset.json`. Hai file có trong git — chạy nhầm thì khôi
phục bằng `git checkout -- <file>` (phần sửa chưa commit sẽ mất).

## Cách chạy

### Bước 1 — Thu thập ảnh + metadata

```bash
pip install -r requirements.txt
python scripts/collect_metadata.py
```

Script sẽ lấy tóm tắt và ảnh đại diện của 15 địa danh tại TP.HCM (định nghĩa
sẵn trong `LANDMARKS` ở đầu file `collect_metadata.py`, trải đều các nhóm:
di tích lịch sử, kiến trúc tôn giáo, kiến trúc thời Pháp, kiến trúc hiện đại,
bảo tàng, chợ/không gian công cộng) từ Wikipedia tiếng Việt, lưu vào
`data/metadata/landmarks.json` và `data/images/`.

> Muốn thêm địa danh: chỉ cần thêm dòng vào danh sách `LANDMARKS`
> theo format `(id, tên_wikipedia, quận_khu_vực, nhóm_loại_hình, loại_công_trình)`.

### Bước 2 — Sinh câu hỏi - đáp án

```bash
export ANTHROPIC_API_KEY="sk-ant-..."
python scripts/generate_qa.py
```

Với mỗi địa danh, script gọi Claude API để sinh 6 cặp Q&A (2 câu/nhóm) theo
3 nhóm đã thiết kế: `nhan_dien`, `mo_ta`, `kien_thuc_nen`. Kết quả lưu vào
`data/metadata/vqa_dataset.json`.

Xem `data/metadata/vqa_dataset.sample.json` để biết định dạng đầu ra mong đợi.

## Bước tiếp theo sau khi có dữ liệu

1. **Kiểm duyệt thủ công**: đọc lại khoảng 20% số cặp Q&A để sửa lỗi sai
   thông tin hoặc câu hỏi/đáp án không tự nhiên.
2. **Chia tập train/val/test** theo địa danh (70/15/15) — xem mục 5.2 trong
   file đề cương (`De_cuong_VQA_Du_lich.docx`) để tránh rò rỉ dữ liệu.
3. **Fine-tune mô hình BLIP** trên tập đã chia, dùng `image_file` +
   `question` làm đầu vào, `answer` làm nhãn.

## Lưu ý

- Script gọi Wikipedia API công khai, không cần API key, nhưng nên chạy
  chậm rãi (đã có `time.sleep`) để tránh bị giới hạn tốc độ.
- Ảnh tải từ Wikipedia Commons thường có giấy phép mở (CC-BY-SA hoặc Public
  Domain) nhưng nên kiểm tra lại từng ảnh trước khi dùng chính thức trong
  báo cáo/đồ án, vì một số ảnh có yêu cầu ghi công (attribution) tác giả.
- Model dùng trong `generate_qa.py` là `claude-sonnet-4-6`; có thể đổi sang
  model khác nếu cần giảm chi phí.

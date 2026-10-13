# Tối ưu V5.38

Các thay đổi dưới đây cải thiện cách báo cáo và phân phối dự án. Chúng không đo lại mô hình và không
thay thế kết quả lịch sử trong các file benchmark.

## Mã nguồn và tốc độ

- Hỏi tiếp cùng ảnh dùng lại vector CLIP/DINO trong RAM (LRU tối đa 64 ảnh, hết hạn sau 300 giây).
  Không giữ điểm ảnh hay lưu ảnh tải lên. Mỗi câu vẫn tính lại quyết định theo ngưỡng hiện tại và
  tên địa danh trong câu hỏi. Có thể tắt bằng `RECOGNITION_CACHE_SIZE=0`; chỉnh thời gian bằng
  `RECOGNITION_CACHE_TTL` (giây). Đổi index đang nạp sẽ xoá bộ đệm.
- QA kiểm tra đúng sự kiện (khởi công, hoàn thành, trùng tu) và đối tượng (tượng, cổng, tháp),
  dùng cùng điều kiện trong luật, semantic retrieval, reranking và chọn câu Wikipedia.
  Câu hỏi tên địa danh có mô tả được ưu tiên đúng. Fact thực tế đã xác minh dùng được offline.
- Wikipedia kiểm tra tên riêng và địa điểm, không nhận bài đầu tiên chỉ vì có thứ hạng cao.
  VLM có độ tin cậy thấp không được dùng để xác định tên hoặc trả kiến thức về nơi GPS gợi ý.
- Đọc đúng GPS IFD và Orientation; JPEG lớn được giải mã ở độ phân giải phù hợp trước khi thu nhỏ.
- Giao diện giữ câu hỏi gốc cho từng nút gợi ý, bỏ kết quả chậm của ảnh cũ, hủy yêu cầu khi đổi ảnh,
  có thời hạn chờ và giải phóng URL ảnh xem trước. Chú thích nguồn không khẳng định mọi đáp án luật
  đều đã kiểm chứng.
- Cache benchmark kiểm tra nội dung index/config và dấu thời gian nanosecond của weights.
  Khi chia mới, nhóm nguồn/người chụp được giữ nguyên; manifest đang dùng không bị chia lại.

Kiểm tra hồi quy cục bộ (không tải model, không gọi mạng):

```powershell
python -B -m unittest discover -s tests -p "test_*.py"
python scripts/test_paraphrases.py
node --test tests/test_frontend.cjs
```

59 kiểm thử Python, 4 kiểm thử JavaScript bằng mô phỏng và 15 câu hồi quy đều qua; 605 câu QA gốc
giữ được đáp án exact. Mô phỏng giao diện kiểm tra các tình huống bất đồng bộ, chưa thay thế kiểm
tra trực quan trên trình duyệt. Pipeline dừng nếu bộ hồi quy thất bại.

Kết quả kiểm tra API trên ảnh thật và tốc độ hỏi lại được lưu riêng trong
`artifacts/optimization_check_v538.json`, nếu đã chạy. Đây là đo tốc độ trên một ảnh Test,
câu hỏi danh tính, CPU đã nạp mô hình, 5 lần mỗi chế độ; không phải đo lại độ chính xác toàn bộ
dataset hoặc tốc độ của mọi loại câu hỏi.

Lần kiểm tra cục bộ V5.38: trung vị yêu cầu cùng ảnh/câu danh tính giảm từ **0,225328 giây**
(tắt cache) xuống **0,035023 giây** (cache đã có), tương đương **6,43 lần**. Câu đầu tiên khi
cache trống mất 0,232215 giây; chi phí nạp mô hình không nằm trong phép đo này. API nhận đúng ba
ảnh Test Dinh Độc Lập, Nhà thờ Đức Bà và Chợ Bến Thành. Với ảnh Nhà thờ, câu hỏi trùng tu lấy fact
7/2017, còn câu hỏi kiến trúc sư của tượng được từ chối khi thiếu dữ kiện. Mạng, OCR và VLM tắt
trong phép kiểm tra; các lời gọi HTTP ra ngoài bị chặn để xác nhận chế độ offline.

## Phạm vi bộ đo

- 12/10: lần đầu Smart App Control chặn PyTorch (WinError 4551), nhưng sau đó môi trường Python hệ thống nạp lại
  được. Pipeline V5.39 đã chạy trọn vẹn trong 6 phút: nhận diện 0,745, QA giữ riêng 0,880, QA 212 câu 0,962 và
  đầu-cuối 0,710. Bộ QA độc lập gốc cũng đã dùng để sửa từ V5.37, nên lần chạy V5.39 chỉ là chẩn đoán; cần bộ
  độc lập mới cho kết luận khách quan.

- Nhận diện: 62 lớp; 55 lớp có ảnh Test, tổng 141 ảnh đã biết và 93 ảnh lạ. Ngưỡng hiệu chỉnh trên
  Validation. Test đã tham gia chọn phiên bản ở V5.30 và V5.35, nên cần Test mới cho kết luận cuối.
- QA giữ riêng: 100 câu của 50 lớp cũ; từ V5.37 đã dùng để sửa hệ thống. Số đo trên bộ này là kết quả
  phát triển, có thể lạc quan.
- Đầu-cuối hiện có: 214 cặp từ 107 ảnh Test của 45 lớp cũ × câu giữ riêng. Chưa chấm 34 ảnh Test
  của 10 lớp mới; việc có 62 lớp trong kho không đồng nghĩa đầu-cuối đã đánh giá đủ 62 lớp.
- QA độc lập gốc: 196 câu của 62 lớp, được AI riêng viết mù và đã khoá. Artifact hiện ghi lần chạy chẩn đoán
  V5.39; đây là QA với địa danh cho trước và bộ đã được dùng trong phát triển, chưa phải Test độc lập mới hay
  đánh giá ảnh + câu hỏi. Muốn tối ưu tiếp cần tạo một bộ độc lập mới để đánh giá lại.

`run_pipeline.py` bổ sung trường `coverage`, `metrics_version`, `metrics_recomputed`,
`evaluation_notes` và số QA độc lập đã lưu trong summary. `--summary-only` chỉ đọc số có sẵn,
không suy ra rằng mã mới đã đạt số cũ. Các chỉ số benchmark hiện có không được thay đổi bởi phần
đếm phạm vi này.

## Đóng gói

Dùng công cụ sẵn có, không cần cài thêm thư viện:

```powershell
python scripts/make_submission.py --dry-run
python scripts/make_submission.py
python scripts/make_submission.py --output <đường dẫn>.zip
python scripts/make_submission.py --mode source --dry-run
```

Chế độ `runtime` giữ mã nguồn, metadata, ảnh hợp lệ, kết quả nhỏ, index/ngưỡng và DINOv2 đã fine-tune.
Chế độ `source` giữ mã nguồn, metadata và kết quả nhỏ; cần bổ sung artifact runtime để chạy web.
Trước khi ghi ZIP, script thống kê tổng kích thước và kiểm tra các file bắt buộc. Giới hạn mặc định
1536 MiB trước nén; có thể chọn `--mode source` hoặc đặt `--max-size-mib` phù hợp sau khi xem thống kê.

Loại khỏi cả hai chế độ: `.venv_gpu`, `.hf_home`, `archive`, `__pycache__`, checkpoint BLIP, log,
cache đặc trưng, đặc trưng so sánh backbone, dữ liệu nháp/cách ly và ảnh có giấy phép research-only.
Việc đóng gói không sửa metadata gốc. Danh sách ảnh research-only được tạo bên trong ZIP; do thiếu
những ảnh này, muốn tái lập benchmark đầy đủ phải có bộ dữ liệu hợp lệ tương ứng. Web dùng index
đã lưu; các mô hình Hugging Face khác cần tải ở lần chạy đầu, theo README.md (mục "Chạy từ bản nộp
(ZIP)") — ZIP không kèm file hướng dẫn riêng.

`--dry-run` không tạo thư mục hoặc ZIP. Mặc định cập nhật ZIP gốc
`../project_WEB_50_LANDMARKS_V5_6_FIXED.zip`, không tạo thư mục `ban_nop` hoặc ZIP theo phiên bản.
Script ghi file tạm, kiểm tra đạt rồi mới thay ZIP đích. `--out <thư mục>` chọn thư mục khác;
`--output` chỉ định đường dẫn ZIP. Chế độ `source` dùng tên `project_WEB_50_LANDMARKS_V5_6_FIXED_source.zip`.
ZIP được kiểm tra CRC, file bắt buộc, ảnh bị loại và thư mục không được đóng gói sau khi ghi.

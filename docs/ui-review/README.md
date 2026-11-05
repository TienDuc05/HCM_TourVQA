# Kiểm tra giao diện — 26/10/2026

Giao diện giữ nền kem, đỏ đất, ảnh thật và góc vuông. Hai cột dùng chung hàng nhãn; ảnh xem trước giữ tỉ lệ. Câu trả lời dài có nút mở rộng, lịch sử nằm trước thông tin tham quan. Nút góp ý ở đầu trang, không che thao tác trên điện thoại.

Xử lý chọn ảnh được sửa để lựa chọn mới nhất luôn được giữ, khóa gửi trong lúc chuẩn bị ảnh và cho phép bỏ ảnh. Hủy/lỗi giữ lại câu trả lời trước; đóng góp ý trả lại focus. Không đổi AI, API, dữ liệu hay dependency của dự án.

Kiểm tra đạt:

- 75/75 Python: `python -m unittest discover -s tests -p "test_*.py"`.
- 24/24 frontend: `node --test tests/test_frontend.cjs`.
- `node --check web/app.js` và `git diff --check` cho các file đã chỉnh.
- 18 kiểm tra trình duyệt Edge; màn hình 320, 360, 390, 430, 768, 1024, 1280 và 1440 px; không tràn ngang, không lỗi JavaScript.
- Gửi ảnh thật tới API: Dinh Độc Lập, câu hỏi tiếp theo và ảnh ngoài danh sách. Kiểm tra lỗi/hủy/câu trả lời dài dùng phản hồi giả lập trong trình duyệt để tái hiện ổn định; góp ý cũng được chặn trong trình duyệt để không ghi dữ liệu thử.

Điện thoại được kiểm tra bằng mô phỏng viewport và cảm ứng trên Edge. Chưa kiểm tra camera hoặc bàn phím trên thiết bị thật.

Ảnh chụp: [máy tính](desktop-result.png), [điện thoại](mobile-result.png), [chưa chọn ảnh](desktop-empty.png), [đang xử lý](desktop-loading.png), [lịch sử](desktop-history.png), [lỗi](mobile-error.png), [ảnh lạ](mobile-unknown.png), [nền tối](desktop-dark.png).

Danh sách kiểm tra trình duyệt: [verification.json](verification.json).

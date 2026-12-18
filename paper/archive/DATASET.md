# Dữ liệu và checkpoint

Repository lưu code, notebook, tài liệu, báo cáo PDF và metadata chia tập. Ảnh gốc, ZIP dữ liệu, checkpoint huấn luyện và trọng số pretrained được giữ ngoài Git để tránh làm repository quá lớn.

## Dataset ảnh

Đặt dataset đã có ở máy hoặc gắn làm Input trên Kaggle:

```text
compressed_dataset/
  Japan/
  United States/
  Vietnam/
  ... 124 thư mục nhãn
```

Các notebook có biến đường dẫn Input và hướng dẫn tự tìm dataset. Không cần đưa ảnh vào GitHub để chạy notebook trên Kaggle. Không đổi tên thư mục nhãn hoặc file ảnh nếu muốn dùng lại split/checkpoint hiện tại.

## Split được lưu trong repository

`artifacts/baseline124/` chứa `manifest.csv`, `labels.json`, `class_support.csv`, `summary.json`, `duplicates.csv` và `image_errors.csv`. Đây là metadata, không chứa pixel ảnh.

Với dataset hiện tại: 49.997 ảnh gốc, loại một bản sao trùng byte, còn 49.996 ảnh; chia thành 34.997 train, 7.497 validation và 7.502 test. `.gitattributes` giữ nguyên byte của các file metadata để không làm thay đổi SHA-256 mà trainer kiểm tra.

`analysis/` có thống kê và danh sách hash phục vụ khảo sát. Các ảnh minh họa lấy từ dataset và bản sao bài báo tải về không được đưa vào Git.

## Checkpoint và progress

- EfficientNet: lưu `best.pt` và `last.pt` của cùng run trong Output hoặc dataset riêng trên Kaggle; xem `HUONG_DAN_RESUME_30_EPOCH.md`.
- Đánh giá Qwen: giữ toàn bộ thư mục progress hoặc `qwen_paper_results.zip` trong Output/dataset riêng trên Kaggle; xem `HUONG_DAN_QWEN_PAPER_EVAL.md`.
- Trọng số pretrained được tải theo notebook tương ứng. Không commit cache Hugging Face hoặc môi trường Python.

Không dùng GitHub làm nơi lưu bản sao chính của ảnh/checkpoint. Các file bị `.gitignore` bỏ qua vẫn còn nguyên ở máy; việc push code không tải chúng lên hoặc xóa chúng.

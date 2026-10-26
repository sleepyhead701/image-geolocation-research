# Tiếp tục từ last.pt đến tối đa 30 epoch trên Kaggle T4 × 2

Dùng `notebooks/kaggle_t4x2_resume.ipynb`. Đây là **30 epoch tổng cộng**, không phải train thêm 30 epoch. Nếu checkpoint đã hoàn thành epoch 17, notebook bắt đầu epoch 18/30. Nếu epoch 18 mới chạy xong train nhưng chưa lưu sau validation, epoch đó sẽ chạy lại.

Bản `notebooks/kaggle_t4x2_resume_phcthin701.ipynb` điền sẵn hai thư mục dataset `/kaggle/input/datasets/phcthin701/last-pt` và `/kaggle/input/datasets/phcthin701/best-pt` theo đường dẫn đã cung cấp. Các Input code/ảnh/split vẫn tự tìm như bản chung.

## Chạy trên Kaggle

1. Import notebook mới vào Kaggle.
2. Gắn lại Input chứa ảnh `compressed_dataset`, code baseline cũ, split cũ nếu có, và **`last.pt` + `best.pt` của cùng run**. Hai checkpoint có thể cùng thư mục, nằm trực tiếp ở gốc Input, hoặc được thêm thành hai Input riêng trên Kaggle. Không cần upload lại code ZIP: notebook có sẵn phần cập nhật trainer.
3. Chọn **GPU T4 × 2**, bật Internet, chọn **Save Version → Save & Run All**.

Notebook tự tìm Input nếu mỗi loại có một lựa chọn. Bạn không cần sửa đường dẫn khi chỉ gắn một bộ ảnh/code/split/checkpoint. Hai file checkpoint được tìm riêng biệt, không cần gom vào thư mục mới. Nếu có nhiều phiên bản, điền `CODE_SOURCE`, `DATA_ROOT`, `PREPARED_SOURCE` trong Cell 2; với checkpoint, đặt `LAST_PT` và `BEST_PT` là đường dẫn từng file trong Cell 3b, hoặc đặt `CHECKPOINT_DIR` nếu cả hai cùng một thư mục. Cell in đường dẫn checkpoint thực tế trước khi đọc. Code dạng thư mục và ZIP `geoguessr_baseline.zip` đều được hỗ trợ. Ảnh phải được giải nén thành thư mục chứa các thư mục nhãn.

Khuyên giữ `CODE_SOURCE = None`, `DATA_ROOT = None`, `PREPARED_SOURCE = None` trong Cell 2 để dùng kết quả tự tìm. Nếu đường dẫn nhập tay không tồn tại nhưng có đúng một Input phù hợp, notebook in thông báo và dùng Input đó. Nếu có nhiều lựa chọn, notebook yêu cầu chỉ định chính xác. Tên slug Kaggle phải giữ nguyên: `baseline-v2` khác `baseline_v2`.

Nên gắn split cũ chứa `manifest.csv`, `labels.json`, `summary.json`, `class_support.csv`, hoặc ZIP `baseline124_splits.zip`. Nếu không có, notebook chuẩn bị lại bằng chính sách mặc định và bắt buộc fingerprint phải khớp checkpoint trước khi train; không tự bỏ qua lỗi khác split.

Cell 2b ghi phần cập nhật vào bản code trong `/kaggle/working/geoguessr`. Cell 3b chép checkpoint vào `/kaggle/working/baseline124/run`. Các tệp trong `/kaggle/input` chỉ được đọc.

Nếu hai dataset checkpoint có đường dẫn riêng, Cell 3b nhận cả file hoặc thư mục, ví dụ:

```python
CHECKPOINT_DIR = None
LAST_PT = Path('/kaggle/input/datasets/phcthin701/last-pt')
BEST_PT = Path('/kaggle/input/datasets/phcthin701/best-pt')
```

Notebook quét `/kaggle/input` và `/kaggle/working`, theo symlink thư mục, tránh vòng lặp và gộp các alias cùng một file. Nó nhận tên không phân biệt hoa/thường, hậu tố upload như `last (1).pt`, và `.pth`/`.ckpt`. Với dataset riêng tên `last-pt`/`best-pt`, file `.pt` đổi tên vẫn có thể được nhận vai trò theo thư mục; cặp checkpoint vẫn phải qua kiểm tra config, nhãn, split và lịch sử. Khi chỉ định thư mục thủ công, chỉ chọn tự động nếu tìm được đúng một checkpoint phù hợp.

Cell 3b in danh sách checkpoint thực tế và ghi `/kaggle/working/baseline124/checkpoint_inventory.json` trước khi train. Nếu log vẫn báo 0 file, mở báo cáo này để xem file nào thực sự có trong phiên chạy. Việc thấy tên một nguồn trong sidebar chưa xác nhận tên và vị trí của file bên trong; cần kiểm tra nội dung và phiên bản dataset được gắn vào Save & Run All. Không đoán thêm slug khi chưa có danh sách file.

Nếu Input chứa `data.pkl`, `version`, `data/` (có thể nằm trong thư mục con `archive` hoặc `last.pt`), đó là cấu trúc một checkpoint ZIP của PyTorch đã được giải nén. Notebook phát hiện cấu trúc này và ghép lại thành file trong `working/baseline124/_checkpoint_rebuilt`, giữ các record serialization, rồi bắt buộc `torch.load(..., weights_only=True)` thành công và đủ trạng thái huấn luyện trước khi resume. Không dùng lại file ghép nếu thiếu tensor hoặc thiếu optimizer/scheduler. Dữ liệu Input chỉ được đọc.

Bản `notebooks/kaggle_t4x2_resume_archive_fix.ipynb` có cùng hai thư mục preset của bạn và in `Resume loader: extracted-archive-v1` để xác nhận đang dùng đúng bản hỗ trợ checkpoint đã giải nén. Đây là cơ chế phát hiện có điều kiện; log chỉ báo 0 `.pt` chưa đủ để khẳng định Kaggle đã giải nén checkpoint. Nếu không nhận dạng được cấu trúc, notebook in inventory thực tế trước khi dừng.

## Những gì được khôi phục

- Model, AdamW và các moment của optimizer, AMP GradScaler.
- Epoch đã hoàn thành, lịch sử metric, best validation Macro-F1 và checkpoint tốt nhất cũ.
- Batch size, accumulation, trọng số lớp, augmentation, preprocessing, split và hai GPU như run cũ.
- Bộ đếm số epoch liên tiếp không cải thiện; **không reset về 0** khi resume.

Giới hạn mới là `MAX_EPOCHS = 30`, `PATIENCE = 5` trong Cell 3b. Trainer vẫn đọc nguyên config checkpoint để kiểm tra trước, rồi áp dụng hai thay đổi này qua `--extend-epochs 30 --resume-patience 5`. Không sửa thủ công các trường khác trong config.

## Lịch learning rate

Lần đầu tăng giới hạn từ 20 lên 30, lịch cosine mới bắt đầu ở **LR cho epoch kế tiếp đã nằm trong optimizer checkpoint**, rồi giảm dần về 0 sau epoch 30. Không quay lại LR lớn của epoch đầu; hai nhóm backbone/head giữ tỷ lệ LR đang có. Trạng thái AdamW được giữ nguyên.

Ví dụ checkpoint hoàn thành epoch 17 thì còn 13 epoch, từ 18 đến 30. Nếu optimizer chứa LR head khoảng `5.45e-5`, epoch 18 dùng chính mức đó. Các epoch tiếp theo giảm theo cosine.

Nếu checkpoint đã hoàn thành lịch cũ và LR bằng 0, dùng **1% LR gốc cho nhóm đó**: mặc định backbone `1e-6`, head `1e-5`. Đây là lựa chọn khởi đầu thận trọng, không bảo đảm điểm số sẽ tăng. Mọi mức LR khởi đầu và lý do khôi phục đều được ghi trong `run/resume_plan.json` và log.

Nếu lần chạy sau tiếp tục từ checkpoint đã có giới hạn 30, notebook **khôi phục nguyên scheduler đang lưu**, không bắt đầu lại đường cosine. Nếu lại hết giờ, tải bản `last.pt` và `best.pt` mới nhất lên Input để tiếp tục; checkpoint Input cũ không tự cập nhật.

## Dừng sớm, đánh giá và tải kết quả

Một epoch cải thiện khi validation Macro-F1 lớn hơn mức tốt nhất đã ghi nhận. Sau 5 epoch liên tiếp không cải thiện, trainer dừng. Nếu checkpoint đã có bộ đếm bằng 5, notebook chuyển sang đánh giá mà không huấn luyện thêm. Giới hạn 30 không buộc phải chạy đủ 30 epoch.

Sau train, Cell 5 đánh giá `best.pt` trên test. Best có thể vẫn thuộc một epoch trước khi kéo dài nếu điểm validation mới không tốt hơn. Nếu thư mục test đã có kết quả trong cùng session, cell tạo thư mục `test_2`, `test_3`, ... và in đường dẫn đang dùng.

Cell 6 tạo `/kaggle/working/baseline124_results.zip`. Tải ZIP từ Output của phiên bản đã chạy; bên trong có checkpoint, prepared, history, kế hoạch resume và báo cáo test. Không dùng điểm test để quyết định kéo dài huấn luyện lần nữa.

## Kiểm tra đã thực hiện

Đã kiểm tra logic lịch LR, khôi phục liên tiếp, giữ moment AdamW, fallback khi LR=0, giữ best cũ, kiểm tra Input/split và giới hạn epoch/patience qua trainer trên CPU với mô hình nhỏ. Notebook đã kiểm tra cú pháp và cấu trúc. Chưa chạy bản notebook này trên Kaggle T4 × 2 hoặc với checkpoint thực của bạn tại workspace.

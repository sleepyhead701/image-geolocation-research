# OSV fine tuning with StreetCLIP settings transferred from GeoGuessr

Mục tiêu là kiểm tra cấu hình `xai_dense` đạt Macro-F1 64,93% trong các thử nghiệm
GeoGuessr trên OSV. Chỉ chuyển kiến trúc, siêu tham số và cách tổng hợp đặc trưng.
Encoder khởi tạo từ checkpoint StreetCLIP chính thức đã ghim revision; LoRA và
mọi classifier đều học mới từ OSV. Không nạp checkpoint, embedding hay heatmap
đã học trên GeoGuessr. Mức 64,93% là kết quả quan sát trên test GeoGuessr, không
phải bằng chứng cấu hình đó tối ưu cho OSV.

Giữ nguyên phân hoạch OSV đã khóa của job 81245: 100.000 train, 10.000 validation
theo địa điểm và 10.000 ảnh official test riêng. Kiểm tra SHA256 metadata và
ID ảnh không giao nhau; không chọn lại tập test hoặc tải lại dữ liệu đã có.

## Những khác biệt với bản OSV 64,17%

| Thành phần | Job 81245 | Thử nghiệm mới |
|---|---|---|
| Khởi tạo | StreetCLIP gốc, LoRA/head mới | Giữ nguyên nguyên tắc |
| Ảnh toàn cảnh | Letterbox 672 × 294 | Giữ nguyên |
| Che ảnh | Che footer OSV nhưng helper tiếp tục che vùng UI GeoGuessr | Chỉ che footer OSV 14/224 chiều cao; giữ cảnh ở các góc |
| Warmup head | Tối đa 40 epoch, LR 0,003 | Cấu hình GeoGuessr: 100 epoch, LR 0,001 |
| LoRA | Tối đa 10 epoch, LR 0,00002 cho LoRA và 0,0002 cho head | Cấu hình GeoGuessr: 6 epoch, LR 0,0001 cho cả hai, batch hiệu dụng 32 |
| LoRA và loss | Q/V hai block cuối, r=8, alpha=16; cosine scale 25, LA tau=0,5 | Giữ nguyên |
| Nhánh crop | Bốn góc 65% mỗi chiều, canvas 336, log-mean-exp theo lớp | Giữ nguyên; huấn luyện head 60 epoch, LR 0,001 |
| Dense XAI | Chưa có | Thêm Finer-CAM theo Top-5 dự đoán và value-path dense pooling |

Tất cả lớp có count train bằng 0 dùng prior floor bằng 1, được ghi rõ trong
protocol. Không tạo ảnh hoặc nhãn train giả cho lớp thiếu dữ liệu.

## Bốn cấu hình được đo trong cùng một job

1. `global`: toàn ảnh, là đối chứng cho pipeline mới.
2. `e2_rerank`: toàn ảnh cộng bốn crop.
3. `uniform_dense`: thêm dense pooling với trọng số đều, làm đối chứng cho XAI.
4. `xai_dense`: thêm dense pooling với trọng số Finer-CAM, là cấu hình chính
   được ấn định trước khi chạy OSV test.

Finer-CAM dùng Top-5 của head toàn ảnh OSV và margin giữa từng ứng viên với
trung bình bốn ứng viên còn lại. Không dùng nhãn thật để chọn vùng hay đặc trưng.
Patch đệm và footer đã che không được đưa vào pooling. Encoder, head toàn ảnh
và reranker crop được cố định khi học các head dense.

Mỗi head chọn epoch và lambda bằng validation. Có lambda 0 và epoch 0 để giữ
được đối chứng khi nhánh bổ sung không hữu ích. Cả ba seed 406/407/408 phải hoàn
tất và khóa lựa chọn trước khi bắt đầu trích đặc trưng hoặc tính điểm test.
Mọi rerank giữ nguyên tập Top-5 của head toàn ảnh.

## Lưu và đọc kết quả

Một GPU H200 MIG 2g.35gb, RAM host 48 GB, 4 CPU; ba seed chạy lần lượt trong
một job. Job mới có dependency `afterany` trên hai job Qwen còn đang chạy, nhằm
không tranh thêm suất chạy ngay. Không tự nộp lại các benchmark đã hủy.

Nếu gần hết giới hạn thời gian, batch nhận USR1, kết thúc tiến trình con rồi
requeue đúng job của mình. Checkpoint optimizer, scheduler, RNG theo epoch,
offset train và progress cache cho phép tiếp tục; không tạo job ID mới.

Kết quả nằm riêng trong thư mục `runs/osv_best_settings_<timestamp>`:

- `test_mean_std.csv`: năm chỉ số qua ba seed cho bốn cấu hình.
- `comparison_five_metrics.csv`: chênh lệch so với `e2_rerank` mới.
- `vs_previous_osv_6417.csv`: so với OSV 64,17% trước đó.
- `seed_<seed>/inference.pt`: LoRA và các head mới, tham chiếu StreetCLIP gốc.
- `all_selections_sealed_before_test.json`: bằng chứng khóa lựa chọn trước test.

Nhóm 1–19 và 20–99 trong bảng tương thích cũ được tính theo số ảnh lớp ở
GeoGuessr, chỉ là metadata phân nhóm; không được gọi đó là độ hiếm trên OSV.
Đổi preprocessing và lịch học đồng thời có nghĩa chênh lệch với job 81245
không thể quy hoàn toàn cho XAI. So sánh `e2_rerank`, `uniform_dense` và
`xai_dense` mới trên cùng encoder để đánh giá phần đóng góp của dense/XAI.
OSV test đã được báo cáo ở lần chạy trước; đây là một benchmark cố định được
tái sử dụng, không phải tập kiểm chứng mù mới.

Suy luận ảnh mới sau khi có checkpoint:

```bash
python -m geofusion.osv_best_predict --checkpoint PATH/seed_406/inference.pt \
  --models-root PATH/models/foundation_v3 --image PATH/photo.jpg
```

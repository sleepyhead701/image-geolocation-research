# Fine-tune LoRA 672 + rerank trên OSV train

## Bản đang dùng sau sửa lỗi tải ảnh — GPU job 81245

- Tối 20/11, job dữ liệu 76768 lỗi sau 4 giờ 29 phút 58 giây do `urllib3.exceptions.ReadTimeoutError` từ CDN; job 77504 bị hủy theo dependency, chưa train.
- Đã sửa HTTP Range reader để retry cả lỗi đọc raw của urllib3, thử lại tối đa 9 lần với backoff và không cache byte tải dở. Qua 20 kiểm thử mục tiêu trên máy và 32 kiểm thử toàn pipeline trên HPC.
- Chuỗi thay thế: **81243** (CPU tải tiếp/lọc/chia dữ liệu) → **81245** (một MIG 35GB, ba seed và tổng hợp). Giữ nguyên sampling/candidate metadata và test 10.000 ảnh; **126.702 JPEG đã tải** được giữ làm cache để kiểm tra CRC và dùng tiếp, không tải lại từ đầu.
- Model vẫn chỉ khởi tạo bằng StreetCLIP pretrained gốc; không nạp checkpoint GeoGuessr. Bộ dữ liệu vẫn đúng 100.000 train / 10.000 validation / 10.000 test sau lọc.
- Output mới: `/datastore/binhvp/DinhThienPhuc/runs/osv_native_repair_20261120_212429`; metadata chia tập: `/datastore/binhvp/DinhThienPhuc/runs/osv100k_data_repair_20261120_212429`. Ảnh cache vẫn ở `/datastore/binhvp/DinhThienPhuc/data/osv100k_images_20261120_140609`.
- Biên nhận sửa: `artifacts/osv_native_download_repair.json`; biên nhận hiện hành: `artifacts/osv_pretrained_deployment.json`. Các run lỗi được giữ nguyên; không theo dõi tiến trình sau khi nộp lại.

## Thiết lập StreetCLIP pretrained gốc ban đầu — job 77504 (đã thay thế)

- Thay nguồn khởi tạo theo yêu cầu ngày 20/11/2026: chỉ nạp `geolocal/StreetCLIP`, revision `e3561ba2ad9bf14c9efd6b0092607b8497efbfea`, tại `/datastore/binhvp/DinhThienPhuc/models/foundation_v3/streetclip_e3561ba2ad9b`. Đã xác minh SHA các file gốc và kiểm tra forward giữ nguyên khi gắn LoRA mới có residual bằng 0.
- Không nạp checkpoint fine-tune GeoGuessr. Classifier cosine được khởi tạo mới và warmup bằng đặc trưng OSV (tối đa 40 epoch, patience 5), rồi mới fine-tune LoRA. Nhánh crop/rerank cũng khởi tạo mới và học từ OSV.
- Giữ đúng bộ chia đã nộp: **100.000 train / 10.000 validation / 10.000 test OSV**, 124 đầu ra. Job **76768** tiếp tục chuẩn bị dữ liệu; GPU tự chờ `afterok:76768`.
- **Chỉ một job GPU mới 77504**, một MIG 35GB, chạy lần lượt ba seed 406/407/408 và tự tổng hợp sau cùng. Đã hủy trainer cũ **76770** và summary **76772**; không hủy job dữ liệu 76768.
- Kết quả mới: `/datastore/binhvp/DinhThienPhuc/runs/osv_native_20261120_151611`. Bảng `test_mean_std.csv` báo global/rerank và đủ năm chỉ số; `global_vs_rerank_five_metrics.csv` báo chênh lệch trên cùng test. Checkpoint lưu trong từng `seed_*`.
- Entry point mới: `geofusion/osv_pretrained_train.py`; script Slurm: `hpc/train_osv_pretrained_35gb.sbatch`; biên nhận: `artifacts/osv_pretrained_deployment.json`.
- Đã qua 29 kiểm thử trên máy và 29 trên HPC. Quy trình chỉ chọn epoch/hệ số rerank bằng OSV validation; dữ liệu train cũ không được replay. Hai phần bên dưới lưu lịch sử các cấu hình trước.

## Run 100.000 train / 10.000 test — 20/11/2026

- Job **76768** chuẩn bị đúng **100.000 ảnh OSV train**, **10.000 validation** và **10.000 official test**, lấy mẫu cân bằng theo quốc gia trong tập 124 nhãn đã có. Tập test thực tế có 113 nhãn; mô hình giữ 124 đầu ra.
- Chia train/validation theo ô địa lý, loại sequence giao nhau; giữ vùng đệm 1 km giữa các tập. Kiểm tra ảnh trùng/gần trùng với dữ liệu cũ và OSV test trước khi chọn tập train cuối cùng.
- Array **76770** gồm seed **406/407/408**, dùng lần lượt một MIG 35GB. Fine-tune từ checkpoint LoRA 672 hiện có; lần cập nhật này chỉ dùng 100.000 ảnh OSV, **không replay train cũ**. Validation 10.000 ảnh dùng chọn epoch và hệ số rerank.
- Giới hạn global 10 epoch, early stopping 3; LR LoRA 2e-5 và head 2e-4, batch hiệu dụng 64. Trích lại embedding/crop bằng encoder đã chọn rồi huấn luyện local head. Tần suất LA dùng đúng train mới, đặt sàn prior bằng 1 cho nhãn thiếu ảnh OSV và báo rõ những nhãn đó.
- Job **76772** tổng hợp ba seed, đủ năm chỉ số cho global/rerank trước và sau fine-tune. Baseline lấy từ dự đoán đã lưu của 66808 trên **đúng 10.000 ảnh test mới**; không so trực tiếp Top-1 của tập cân bằng 10.000 ảnh với tập 167.048 ảnh có phân bố khác.
- Output: `/datastore/binhvp/DinhThienPhuc/runs/osv100k_20261120_140609`. Bảng chính: `test_mean_std.csv`, chênh lệch: `comparison_five_metrics.csv`. Dữ liệu chia tập: `/datastore/binhvp/DinhThienPhuc/runs/osv100k_data_20261120_140609`.
- Biên nhận: `artifacts/osv100k_deployment.json`. Đã qua 25 kiểm thử trên máy và 25 trên HPC, kiểm tra SHA/provenance, giới hạn QoS và cú pháp Slurm. Không theo dõi tiến trình sau khi nộp.

Phần bên dưới mô tả run pilot trước đó có replay; run 100k phía trên được lưu riêng.

## Phạm vi đã chốt

- Tối đa **1.000 ảnh OSV train/quốc gia** và **150 ảnh validation/quốc gia**, lấy mẫu cố định theo hash ID. Đây là giới hạn trên; một số quốc gia có ít ảnh hoặc không còn ảnh sau lọc.
- Giữ nguyên **124 đầu ra** và thứ tự nhãn của mô hình đạt **64,32% Macro-F1**. Warm-start riêng từng seed 406, 407, 408 từ adapter, global head và local head cũ.
- Replay toàn bộ **34.997 ảnh train cũ**, để duy trì các quốc gia thiếu ảnh OSV và hạn chế quên dữ liệu cũ. Không dùng validation/test cũ để huấn luyện hoặc chọn checkpoint.
- Code snapshot, ảnh mẫu, checkpoint và kết quả đều ở đường dẫn mới trong `/datastore/binhvp/DinhThienPhuc`; không ghi đè run cũ.

## Chia dữ liệu và lọc trùng

1. Metadata OSV-5M được ghim ở revision `cff33609b56b54d8743b7ee7a416eb8433e9a681`; xác minh SHA-256 của toàn bộ `train.csv`.
2. Chia không gian bằng ô 0,1 độ. Hash cố định gán khoảng 15% ô cho validation. Loại sequence đi qua cả ô train và validation, sequence có trong official test, và dữ liệu thiếu GPS/sequence.
3. Loại mọi ứng viên train/validation trong bán kính **1 km** của **toàn bộ 210.122 vị trí official OSV test**, kể cả quốc gia ngoài tập 124 nhãn. Sau lấy mẫu, loại train trong bán kính 1 km của validation. Kiểm tra lại hai tập không chung ô hoặc sequence.
4. Kiểm tra byte SHA-256, pixel đã giải mã và ảnh gần trùng bằng pHash/dHash có xác nhận nội dung, đối chiếu với **toàn bộ dữ liệu cũ** và **169.625 ảnh OSV test thuộc các nhãn được hỗ trợ**; kiểm tra trùng nội bộ mẫu mới. Không sử dụng điểm test để lọc/chọn dữ liệu.
5. Tải có chọn lọc các JPEG trong ZIP bằng HTTP Range. Kiểm tra revision, độ dài nguồn, ZIP CRC32 từng ảnh; ghi SHA-256 từng ảnh và xác minh lại mỗi lần đọc để train. **Không tuyên bố đã xác minh SHA-256 toàn bộ ZIP train**, vì không tải toàn bộ archive.

Khoảng cách GPS chỉ được bảo đảm cho phần OSV có metadata; bộ ảnh cũ không có tọa độ đầy đủ nên chưa thể chứng minh độc lập địa điểm giữa OSV và dữ liệu cũ. Kiểm tra gần trùng cũng không chứng minh độc lập với dữ liệu pretraining của StreetCLIP.

## Huấn luyện và chọn mô hình

| Thành phần | Cách chạy |
| --- | --- |
| Đầu vào global | Giữ tỷ lệ ảnh, canvas **672 × 294**, che giao diện và footer địa lý OSV trước khi encoder/crop |
| Encoder | StreetCLIP, chỉ cập nhật LoRA Q/V ở hai block cuối, giữ cấu hình rank/alpha từ checkpoint nguồn |
| Global head | Cosine + cross-entropy với logit adjustment **τ = 0,5**, tần suất tính trên train OSV + replay thực tế |
| Fine-tune | Tối đa **4 epoch**, early stopping **2 epoch** theo Macro-F1 của **OSV spatial validation**; giữ epoch 0 làm đối chứng |
| Learning rate | LoRA **1e-5**, head **1e-4**; cosine decay; micro-batch 8, tích lũy thành batch 64; AMP |
| Rerank | Trích lại global và **4 crop E2** bằng chính encoder vừa được chọn, rồi warm-start và học lại local head |
| Local head | 40 epoch trên embedding, LR **5e-4**, cosine CE + LA 0,5; giữ global head và encoder cố định |
| Chọn rerank | Chọn epoch và λ trong **{0; 0,125; 0,25; 0,5; 0,75; 1; 1,5}** chỉ bằng OSV spatial validation |

Rerank chỉ đổi thứ tự **Top-5 của global**. Do đó Top-5 của global và rerank của cùng một checkpoint phải bằng nhau. Không dùng class weighting hoặc oversampling bổ sung; ảnh được xáo trộn tự nhiên trong tập train đã lấy mẫu giới hạn theo lớp.

Lưu `last.pt` giữa epoch global (100 optimizer step/lần), optimizer/scheduler/AMP scaler và vị trí dữ liệu. Local head lưu mỗi epoch. Cache embedding ghi tiến độ sau khi cả global/crop đã ghi xong; dự đoán test ghi JSONL để tiếp tục phần chưa chạy nếu cần nộp lại job.

## Đánh giá và so sánh

- Chấm **OSV test** trên đúng manifest đã được baseline đóng băng sau lọc trùng/kiểm tra hình học, không thay bằng tập dễ hơn cho mô hình mới.
- Chấm lại **7.504 ảnh test cũ** trên split gom ảnh gần trùng.
- Xuất global và rerank, từng seed và **trung bình ± độ lệch chuẩn qua ba seed**.
- Đủ năm chỉ số: **Top-1, Top-5, Macro-F1, Macro-F1 nhóm 1–19 ảnh và nhóm 20–99 ảnh**. Nhóm lớp giữ theo số ảnh độc lập của bộ cũ, không nhóm lại theo OSV.
- Macro-F1 được tính trên các lớp có ảnh test; xuất số lớp/số ảnh từng nhóm, và per-class F1. Không coi quốc gia thiếu ảnh test là đã được kiểm chứng.
- `comparison_five_metrics.csv` báo chênh lệch so với bản 64,32% trên test cũ, và baseline chưa fine-tune trên **cùng OSV test**.

## Chuỗi Slurm

1. CPU chuẩn bị dữ liệu: 8 CPU, 64 GB RAM, tối đa 12 giờ; không xin GPU. QoS `mig2-35` giới hạn tối đa 64 GB RAM/job.
2. Array ba seed: **một MIG 35 GB tại một thời điểm**, 8 CPU, 48 GB RAM, giới hạn 48 giờ/seed. Tự chờ cả chuẩn bị dữ liệu và đánh giá baseline OSV hoàn tất.
3. CPU tổng hợp sau khi cả ba seed thành công. Nếu một bước thất bại, bước phụ thuộc không chạy để tránh báo kết quả thiếu.

Biên nhận `artifacts/osv_adapt_deployment.json` ghi ID job, đường dẫn log và output thực tế. Xem trạng thái bằng `squeue -j <job_id>`; sau khi job rời hàng đợi dùng `sacct -j <job_id> --format=JobID,State,Elapsed,ExitCode`.

# Kết quả GeoFusion - HPC Job 10312

Đã hoàn tất lúc 17:50:16 ngày 05/11/2026 (UTC+7), Slurm COMPLETED, exit 0:0.
Tổng thời gian: 01:53:15; GPU NVIDIA H200 MIG 2g.35gb; job đã trả tài nguyên.

Fusion dừng ở epoch 14 theo early stopping patience 5. Best epoch: 9.
Test đủ 7.502 ảnh: Top-1 59,00%, Top-3 78,90%,
Top-5 85,59%, Macro-F1 0,2722,
Weighted-F1 0,5827, NLL 1,5956.
Macro-F1 trung bình trên 111 nhãn có ảnh test; mô hình xuất đủ 124 nhãn.

So với EfficientNet-B0 cũ: Top-1 62,70%, Macro-F1 0,3307. Fusion hiện thấp hơn.
Hai run cùng manifest/test nhưng khác cấu hình train, chưa phải ablation được kiểm soát.

## Các file chính

- `GeoFusion_Job10312_HPC_results.zip`: bản xuất trực tiếp từ server, đã kiểm tra SHA-256.
- `HPC/runs/fusion_v1/best.pt`: checkpoint dùng đánh giá/suy luận (epoch 9).
- `HPC/runs/fusion_v1/last.pt`: trạng thái optimizer/scheduler/model cuối (epoch 14).
- `HPC/runs/sign_detector/weights/best.pt`: detector đúng bản đã dùng trích đặc trưng.
- `HPC/runs/fusion_v1/features_provenance.json`: phải để cạnh checkpoint khi suy luận.
- `HPC/runs/fusion_v1/test/metrics.json`: số liệu test gốc.
- `HPC/runs/fusion_v1/test/predictions.csv`: dự đoán từng ảnh test.
- `HPC/runs/fusion_v1/test/per_class.csv`, `confused_pairs.csv`: phân tích theo lớp/cặp nhầm.
- `HPC/runs/fusion_v1/test/confusion_matrix.png`: ma trận nhầm lẫn 124 lớp.
- `HPC/runs/fusion_v1/history.csv`: lịch sử 14 epoch.
- `HPC/runs/fusion_v1/demo/`: ảnh minh họa và dự đoán thực; ví dụ này dự đoán sai ảnh Việt Nam thành Thái Lan.
- `HPC/data/fusion_features_v1/features.npz` và `features.json`: cache đặc trưng hoàn tất.
- `HPC/projects/geoguessr/`: snapshot code, cấu hình và split gốc; không chứa virtualenv hay ảnh gốc.
- `HPC/metadata/environment-freeze.txt`: phiên bản thư viện của môi trường huấn luyện.
- `HPC/metadata/slurm_sacct.txt`: trạng thái hoàn tất do Slurm ghi nhận.
- `HPC/logs/geofusion_10312.out`, `.err`: log đầy đủ.
- `comparison.csv`: so sánh số học với baseline; accuracy chênh lệch theo điểm phần trăm.
- `baseline_reference_metrics.json`, `baseline_reference_source.json`: số liệu baseline và nguồn log.
- `download_verification.json`: kiểm chứng tải xuống.
- Báo cáo PDF: `F:/geoguessr/output/pdf/Ket_qua_GeoFusion_HPC_Job10312.pdf`.

Server giữ nguyên tại `/datastore/binhvp/phucdt/runs/fusion_v1/`.
Bản ZIP server: `/datastore/binhvp/phucdt/exports/GeoFusion_Job10312_HPC_results.zip`.
SHA-256 ZIP: `0d7a4d560b6c836da3f98248def8261e7cd6a0d533a686804680ebfa8a9aefdf`.
Đã kiểm tra 105 file theo manifest trong ZIP.

Ghi chú: log stderr có lỗi dọn thư mục tạm NFS `Errno 16` từ multiprocessing,
nhưng tất cả stage, test và demo hoàn tất, job exit 0:0. Không có thay đổi/retrain trong bước xuất kết quả.
Chạy lại cùng cấu hình sẽ vẫn thấy early stopping đã đạt; không tự tăng epoch để "resume" sau hội tụ.
YOLO chỉ validation trên biển báo Đức; OpenCV dùng heuristic vạch đường; split chưa kiểm chứng độc lập địa lý.

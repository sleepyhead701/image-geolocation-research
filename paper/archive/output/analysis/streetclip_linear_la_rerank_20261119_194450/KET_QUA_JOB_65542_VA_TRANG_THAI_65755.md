# Kết quả job 65542 và trạng thái job 65755

Kiểm tra HPC ngày 19/11/2026: job 65542 COMPLETED (0:0), 00:02:02; job 65755 PENDING do Priority, chưa có output test XAI.

Trung bình ba seed trên cùng 7.504 ảnh test, 124 đầu ra, Macro-F1 trên 111 nhãn có ảnh test. τ=0,25 được chọn bằng validation cho cả global-only và rerank.

| Chỉ số | Đối chứng 23357 | Linear LA + rerank 65542 | Chênh (điểm %) |
|---|---:|---:|---:|
| Top-1 | 87.08% | 87.80% | +0.72 |
| Top-5 | 97.88% | 98.28% | +0.40 |
| Macro-F1 | 64.32% | 63.56% | -0.75 |
| Macro-F1 nhóm 1–19 | 41.21% | 36.35% | -4.86 |
| Macro-F1 nhóm 20–99 | 61.33% | 60.85% | -0.48 |

So với global linear LA cùng τ=0,25: rerank tăng Top-1 0,20 điểm; Macro-F1 1,45 điểm; nhóm 1–19 tăng 3,52 điểm; nhóm 20–99 tăng 1,73 điểm. Top-5 không đổi. Lợi ích này chưa vượt đối chứng cosine LA + rerank về Macro-F1.

So với bản 64,32%: nhóm 1–19 chỉ 36 ảnh test; số dự đoán đúng giảm từ 19/36 ở mọi seed xuống 16/36, 15/36, 16/36. Nhóm 20–99 mất ròng 18/18/17 dự đoán đúng. Nhóm 500+ tăng ròng 72/85/99 ca đúng, giải thích tại sao Top-1 tổng thể cao hơn dù lớp ít ảnh kém hơn.

Macro-F1 (mean ± std): bản cũ 64,32 ± 0,38%; bản mới 63,56 ± 0,41%. F1 nhóm 1–19: 41,21 ± 1,60% xuống 36,35 ± 1,92%.

Nhóm 20–99: precision tăng khoảng 59,57% → 64,30%, recall giảm 65,64% → 59,28%. Nhóm 1–19: recall giảm 43,75% → 34,72%. Đây là đánh đổi precision/recall, không có bằng chứng bản mới cải thiện lớp hiếm so với đối chứng.

Job 65755 chưa chạy nên chưa thể so XAI với random4, extra_e2 hoặc khẳng định XAI cải thiện bất kỳ chỉ số nào. Không đổi cấu hình đã chọn bằng validation dựa trên điểm test. Không nộp, hủy hoặc sửa job trong lần kiểm tra này.

Nguồn: complete.json, test_mean_std.csv, selected_by_validation.json, paired_changes.csv, tail_precision_recall.csv và metric/per_class từng seed tải từ output HPC của job 65542. Hash nguồn và trạng thái Slurm lưu ở download_verification.json; các mean/std đã được tính lại từ metric từng seed.

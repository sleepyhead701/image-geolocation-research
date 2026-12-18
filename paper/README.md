# Hồ sơ viết paper về phân loại quốc gia từ ảnh đường phố

Cập nhật ngày 18/12/2026. Tài liệu này nối kết các số liệu trong báo cáo với mã thí nghiệm, đầu ra theo seed, lần chạy lỗi và các lần phục hồi. Thư mục gốc của repo giữ pipeline tham chiếu. Bản mã nghiên cứu trong [archive](archive) bao gồm cả những hướng đã dừng.

**Mốc dùng để so sánh** là cấu hình B1 do validation chọn trong job 381644. Trên 7.504 ảnh GeoGuessr, Macro-F1 đạt **65,7275 ± 0,2916%**, Top-1 đạt 87,8243% và Top-5 đạt 98,1965%. Đây là trung bình của ba mô hình huấn luyện độc lập với seed 406, 407, 408. Xem [quy tắc chọn mô hình](../results/validation_selection.json), [số đếm từng lớp](../results/class_counts.csv) và [cấu hình đã chốt](archive/artifacts/current_baseline_top10_20261213/BASELINE_DA_CHOT.txt).

## Tra cứu theo phần của bài báo

| Phần | Nguồn nên đọc | Điểm cần kiểm tra |
|---|---|---|
| Tổng quan nghiên cứu | [Tài liệu BibTeX](archive/analysis/literature_2026/references.bib) · [Danh mục](archive/analysis/literature_2026/DANH_MUC_PAPER.md) · [Khảo sát pipeline](archive/outputs/paper_pipeline_survey_20261207) | Kiểm tra phiên bản và trích dẫn từ bài gốc. Một phương pháp có trong khảo sát có thể chưa được chạy. |
| Dữ liệu | [Split tham chiếu](../metadata/split) · [Dữ liệu gốc](archive/DATASET.md) · [Kiểm tra benchmark](archive/analysis/benchmark_fairness_20261123) | 34.997 train, 7.495 validation, 7.504 test. Có 124 đầu ra và 111 lớp có mẫu test. Tách riêng kết quả cũ trên split khác. |
| Phương pháp | [Mô tả](../docs/METHOD.md) · [Huấn luyện](../geofusion/full_train.py) · [Top-10](../geofusion/top10.py) · [Mã các biến thể](archive/geofusion) | Toàn ảnh chọn 10 quốc gia, sau đó cộng điểm local của bốn crop và dense đều theo hệ số của từng seed, trả về 5 nước. |
| Benchmark | [9 dòng kết quả](tables/benchmark.csv) · [Đối chiếu dự đoán](archive/outputs/geoguessr_benchmark_reduced_20261123/Ket_qua_da_kiem_chung.json) · [Phân tích GeoReasoner](archive/analysis/georeasoner_audit_20261126) | Qwen3-VL, LLaVA-NeXT Mistral, StreetCLIP zero-shot và các cách chấm GeoReasoner. Các cách phân tích cùng một đầu ra không phải các lần huấn luyện độc lập. |
| Thí nghiệm đến báo cáo 11/12 | [60 dòng tổng hợp](tables/through_11_dec.csv) · [278 bản ghi kiểm tra từng lượt](tables/audit_per_run.csv) · [Các bảng gốc](archive/analysis/report_after_xai_20261211/all_summary_rows.csv) | 47 dòng GeoGuessr, 9 benchmark và 4 OSV. Bảng benchmark là tập con. Các mô hình đời trước còn có trong bảng tháng 11 và báo cáo riêng. |
| Thí nghiệm sau báo cáo | [51 dòng kết quả](tables/after_report.csv) · [Các lượt CLAHE cần tách](tables/clahe_exclusions.csv) · [Việt Nam và Thái Lan](tables/vn_th.csv) | Có cả đối chứng được dùng lại giữa các job. Không đếm mỗi dòng như một job. |
| Độ ổn định và lỗi | [Kiểm định ghép cặp](archive/analysis/report_after_xai_20261211/new_paired_statistics.json) · [Bootstrap LT-Soups](archive/outputs/lt_soups_paired_statistics_20261207_163334) · [Phân tích crop](archive/outputs/doi_chieu_osv_crop_20261214) | Ba seed dùng lại cùng các ảnh. 22.512 lượt dự đoán không tương đương 22.512 ảnh độc lập. |
| Tái lập | [Tham số](archive/configs) · [Mã Slurm](archive/hpc) · [Biến thể mã theo gói triển khai](tables/source_versions.csv) · [Kiểm thử](archive/tests) | Cấu hình và đường dẫn trong mã lưu trữ phản ánh môi trường từng thời điểm. Chạy pipeline tham chiếu từ gốc repo. |

Các bảng CSV trong `tables/` dùng dấu chấm thập phân. Hậu tố `_pct` là phần trăm, `_sd_pp` là độ lệch chuẩn tính theo điểm phần trăm. Ô trống chỉ dữ liệu chưa có hoặc không áp dụng. Các tệp gốc thường lưu tỷ lệ từ 0 đến 1. Trong bảng kết quả, nối `source` với thư mục `archive/`. Với các tệp chứa nhiều job, `record` cho biết khóa hoặc nhánh tương ứng.

## Kết quả nào nên đưa vào bài?

| Phép kiểm chứng | Kết quả và giới hạn | Nguồn |
|---|---|---|
| Các mốc trước 11/12 | Baseline phát hành 64,3276%. Một LoRA toàn train, EMA và học lại classifier/reranker đạt 65,2876%. Consistency và giám sát dấu hiệu địa lý mới có đối chứng một seed. | [Bảng theo giai đoạn](tables/through_11_dec.csv) |
| Dense trên mô hình toàn train | Dense đều đạt 65,7153%, còn dense theo XAI đạt 65,3025%. F1 nhóm 1–19 giảm từ 43,85 xuống 42,60 khi thêm dense đều. | [369705 và 369707](archive/artifacts/slurm_status_20261212/results_and_logs.json) |
| CLAHE | Lượt 379555 không dùng điểm CLAHE. **Loại 66,0642% của 379557** vì seed 406 dùng head ở epoch 0. Sau sửa lỗi, cả 387106 và 387108 đều chọn trọng số CLAHE bằng 0 trên cả ba seed. | [Chẩn đoán](archive/artifacts/fulltrain_clahe_pair_20261212_122951/combination_interpretation_20261213.json) · [Kết quả chạy lại](archive/artifacts/job_status_checks/status_20261213_122713.json) |
| Mở rộng tập ứng viên và học ranking | K = 10 tăng 0,0122 điểm Macro-F1 so với K = 5. Với bộ chấm điểm hiện tại, chọn K hoàn hảo chỉ có thể sửa thêm 1 trong 22.512 lượt Top-1. Listwise và pairwise chưa vượt mốc tham chiếu. | [381644, 381646, 381648](tables/after_report.csv) · [Kiểm tra độc lập](archive/analysis/adaptive_candidates_results_20261213) |
| Bằng chứng cục bộ E0–E10 | E1–E5 không vượt E0. Trên GeoGuessr, validation chọn E6, test đạt 65,7607%. E10 đạt 65,7658% trên test. Không đổi baseline theo điểm test. Trên tập con OSV, validation chọn E8. | [391711](archive/artifacts/discriminative_local_20261213_154254/complete.json) · [405100 GeoGuessr](archive/artifacts/learned_local_20261214_133200/complete_geo.json) · [405100 OSV](archive/artifacts/learned_local_20261214_133200/complete_osv.json) |
| Chuyển miền OSV | Trên cùng 10.000 ảnh và K = 5, thêm crop tăng 4,8458 điểm Macro-F1 với mô hình học trên OSV và giảm 0,8037 điểm với mô hình chuyển từ GeoGuessr. Tách phép thử này khỏi đánh giá external 167.048 ảnh. | [Phân tích trên cùng tập](archive/outputs/dinh_huong_co_che_20261214/kiem_chung.json) · [Đầu ra theo ảnh](archive/analysis/doi_chieu_co_che_20261214) |
| Việt Nam và Thái Lan | 2 ảnh Việt Nam, 141 ảnh Thái Lan, 3 seed. Thêm crop sửa đúng 3 lượt và làm sai 6 lượt ở Top-10, tương ứng 11 và 8 khi đã có dense, 2 và 0 khi ép chọn giữa hai nước. Mẫu Việt Nam quá nhỏ để suy rộng. | [405558](archive/artifacts/crop_contribution_20261214_141600/complete.json) · [Bỏ một hoặc hai crop](archive/outputs/doi_chieu_osv_crop_20261214/crop_tong_hop.csv) |
| Vì sao crop hữu ích? | Đã đo hình học và kiểm tra tái tạo logit trên một crop validation mỗi bộ dữ liệu. Lượt CPU nhiều cấu hình dừng sau 235 giây. Chưa có kết quả GPU đầy đủ để kết luận nguyên nhân. | [Thiết kế](archive/research/crop_mechanisms_protocol_20261214.txt) · [Kiểm tra CPU](archive/artifacts/crop_mechanism_preflight_20261215_115400/preflight.json) |

Tập test đã được xem nhiều lần khi phát triển giả thuyết. Cần tách phần phân tích thăm dò khỏi kết quả chọn trước bằng validation, đặc biệt với nhóm 1–19 chỉ gồm 36 ảnh test của 24 lớp.

## Nhật ký Slurm và kết quả âm

[Bảng Slurm](tables/slurm.csv) có 111 bản ghi theo JobID, tính cả mảng chưa khởi chạy ở dạng gộp. Đã đối chiếu ngày 18/12/2026 với `sacct -X` theo ID của dự án, loại các dự án khác dùng chung tài khoản. Có 59 bản ghi hoàn tất, 6 lỗi, 1 hết bộ nhớ và 45 bị hủy. Trong 45 lượt hủy có 42 lượt chưa bắt đầu. [Danh sách chưa hoàn tất](tables/noncompleted.csv) giữ thời gian, tên job và exit code. Thời gian theo máy chủ UTC+7.

| Trường hợp | Cách đọc |
|---|---|
| 66091, 67030, 76221, 76768 | Chuẩn bị OSV gặp lỗi bộ nhớ hoặc kết thúc lỗi. Xem 66806, 66808 và 81243, 81245 cho các lần xử lý và đánh giá tiếp theo. |
| 137434 | Chạy GeoReasoner lần đầu lỗi. Đối chiếu 154654 và 162968. |
| 225858 | CLAHE gặp lỗi. Lượt phục hồi 234058 thuộc nhánh crop đời trước. |
| 308696 | LT full-train lỗi sau 6 giờ 29 phút 52 giây. 322256 là lượt phục hồi. |
| 308698 | LT-Soups Random bị hủy ngày 16/12 trước khi khởi chạy. Không có điểm đối chứng Random từ job này. |
| 311672 và 311674 | Hai job cho kế hoạch benchmark đã hủy. Xem [quyết định từng pipeline](archive/outputs/paper_pipeline_survey_20261207/pipeline_decisions.csv) và các lượt chạy thực tế. |

Trạng thái hoàn tất có thể chỉ là cài môi trường hoặc tải mô hình. Một lần chạy thành công về kỹ thuật vẫn có thể bị loại vì sai giao thức. Các ảnh chụp trạng thái cũ chỉ phản ánh thời điểm thu thập. Ưu tiên bảng Slurm khi tra trạng thái cuối.

## Hồ sơ trình bày và phụ lục

- [Slide 35 trang](archive/output/GeoGuessr_StreetCLIP_XAI_20261211/GeoGuessr_StreetCLIP.pdf) · [Nguồn LaTeX có nhúng ảnh](archive/output/GeoGuessr_StreetCLIP_XAI_20261211/GeoGuessr_StreetCLIP.tex). Phần sau báo cáo bắt đầu từ trang 17.
- [Báo cáo sau XAI dạng PDF](archive/output/nckh_bo_sung_sau_XAI_20261211/Bao_cao_NCKH_bo_sung_sau_XAI_20261211.pdf) · [Bản Word](archive/output/nckh_bo_sung_sau_XAI_20261211/Bao_cao_NCKH_bo_sung_sau_XAI_20261211.docx) · [Phụ lục kiểm chứng](archive/output/nckh_bo_sung_sau_XAI_20261211/Bang_chung_doi_chieu).
- [Báo cáo ngày 13/11](archive/output/nckh_tong_hop_20261113/Bao_cao_NCKH_cap_nhat_20261113.docx) · [Đề cương và báo cáo PDF trước đó](archive/output/pdf) · [Bản Overleaf](archive/output/NCKH_UIT_2026_Overleaf) · [Grad-CAM](archive/output/XAI_StreetCLIP_LoRA672_job20182).
- Excel [13/11](archive/outputs/tong_hop_ket_qua_20261113/Tong_hop_tat_ca_ket_qua_20261113.xlsx) · [17/11](archive/outputs/tong_hop_ket_qua_20261117/Tong_hop_tat_ca_ket_qua_20261117.xlsx) · [11/12](archive/outputs/tong_hop_ket_qua_20261211/Tong_hop_ket_qua_GeoGuessr_20261211.xlsx).
- [Danh mục tài liệu](tables/documents.csv) · [Đối chiếu tệp trong các gói báo cáo](tables/report_packages.csv) · [Bảng thống kê checkpoint và cache](tables/weights_inventory.csv). Tải tệp HTML về máy để xem biểu đồ tương tác.

## Kiểm tra độc lập

Chạy từ thư mục gốc với Python 3.11 trở lên. Hai lệnh sau dùng thư viện chuẩn.

~~~bash
python scripts/verify_results.py
python paper/verify.py
~~~

Lệnh đầu tái tính chỉ số tham chiếu từ số đếm theo lớp. Lệnh sau đối chiếu các bảng tổng hợp chính với JSON, kiểm tra một số ràng buộc giữa các job và kiểm tra SHA-256 của 2.298 tệp trong [manifest.csv](manifest.csv). Đây là kiểm tra bằng chứng đã lưu, không huấn luyện lại.

Để kiểm tra cặp checkpoint, cài phụ thuộc theo [hướng dẫn dự án](../README.md) rồi chạy lệnh bên dưới. Thay 406 bằng 407 hoặc 408 ở cả hai vị trí để kiểm tra hai seed còn lại.

~~~bash
python -m geofusion.full_eval verify --seed 406 --run paper/checkpoints/seed_406 --reference
~~~

Sáu tệp [base.pt và uniform.pt](checkpoints) khớp [mã băm của thí nghiệm tham chiếu](../results/full_train_checkpoints.json). Không dùng lẫn seed. Các checkpoint khác, ảnh gốc, mô hình nền của bên thứ ba, môi trường ảo, cache lớn, tệp truy cập máy chủ và lịch sử chat riêng không nằm trong gói này. Các minh chứng trực quan đã dùng trong báo cáo và ảnh phân tích XAI được giữ lại.

Trong manifest, `sha256` ứng với tệp lưu trong repo và `source_sha256` ứng với tệp nguồn trước khi ẩn thông tin kết nối, tên tài khoản máy cá nhân hoặc mã người dùng. Một số đường dẫn lịch sử chỉ có ý nghĩa trên máy gốc. Các tệp phát sinh khi lập hồ sơ không có mã băm nguồn. Trong bảng phiên bản mã, đường dẫn trống cho biết nội dung bên thứ ba chỉ được ghi nhận bằng tên và mã băm. Kho này phục vụ nghiên cứu nội bộ. Rà lại quyền sử dụng hình ảnh, thông tin tác giả và các đường dẫn nội bộ trước khi chia sẻ công khai.

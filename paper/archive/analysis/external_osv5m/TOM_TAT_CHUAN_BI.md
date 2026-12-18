# Chuẩn bị đánh giá độc lập OSV-5M — 19/11/2026

- Dataset chính thức: osv5m/osv5m, test, revision
  cff33609b56b54d8743b7ee7a416eb8433e9a681.
- Đã tải và kiểm SHA256 5 ZIP test + test.csv: 9.543.487.528 byte.
- Metadata: 210.122 ảnh / 219 mã quốc gia-lãnh thổ. Phạm vi closed-set:
  169.625 ảnh / 113 nhãn đã học trước audit; 124 đầu ra vẫn cạnh tranh.
- Job CPU chuẩn bị 66091 đang chạy tại thời điểm kiểm tra 20:47 ngày 19/11,
  đã giải nén archive đầu tiên (40.378 ảnh được chọn). Chưa có complete.json
  của audit, nên chưa xác nhận số ảnh cuối hoặc tuyên bố toàn bộ đã sạch trùng.
- Code GPU đã triển khai và qua 8 kiểm thử trên HPC, xác minh đúng ba
  checkpoint/model cũ đạt 64,32% Macro-F1. Chưa nộp inference GPU.
- Source sẵn sàng đã khóa:
  /datastore/binhvp/DinhThienPhuc/projects/geoguessr_external_osv5m_eval_20261119_204638
- Dataset:
  /datastore/binhvp/DinhThienPhuc/data/external_osv5m_cff33609b56b
- Manifest chuẩn bị:
  /datastore/binhvp/DinhThienPhuc/runs/external_osv5m_prepare_20261119

Audit gồm SHA byte/pixel, pHash+dHash+pixel agreement ba view so với toàn bộ
49.996 ảnh cũ và kiểm lặp trong external. Trước chấm điểm GPU còn retrieval
embedding + SIFT/RANSAC xác nhận hình học, loại keypoint ở vùng UI/footer
giả để tránh khớp chỉ do các hình che giống nhau. Chốt manifest trước metric.
Không thể bảo đảm tuyệt đối mọi crop/biến đổi hoặc kiểm sạch pretraining
StreetCLIP không công bố. Dataset cũ thiếu GPS nên chưa chứng minh geographic
holdout; đây là kiểm tra chuyển miền ảnh trên quốc gia đã học.

Không train hoặc chọn lại τ/λ/seed trên B. Giữ ba seed 406/407/408 và λ cũ.
Che phần chân ảnh 14/224 chiều cao theo giao thức chốt sẵn chống tọa độ
overlay; giữ mask UI cũ trong primary. Xuất đủ năm chỉ số, std, per-class,
coverage và dự đoán, nhóm hiếm xác định bằng tần suất lớp ở dataset cũ.

Lệnh khi muốn nộp GPU evaluation (tự chờ afterok:66091 nếu cần):

```powershell
cd F:\geoguessr
.venv\Scripts\python.exe hpc\deploy_external_osv5m.py --submit-evaluation
```

Đọc EXTERNAL_OSV5M_EVALUATION.md để xem đầy đủ phương pháp và hạn chế.
Biên nhận: artifacts/external_osv5m_evaluation.ready.json.
Chưa có điểm đánh giá external tại thời điểm chuẩn bị.

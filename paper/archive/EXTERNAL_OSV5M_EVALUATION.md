# Đánh giá độc lập LoRA 672 + rerank trên OSV-5M

Chuẩn bị ngày 19/11/2026. Mô hình được khóa: job 23357, StreetCLIP LoRA
672×294 + cosine LA τ=0,5 + rerank Top-5 theo ứng viên. Điểm tham khảo nội
bộ là 64,32% Macro-F1, trung bình checkpoint seed 406/407/408.

## Dataset được chọn và phạm vi

**OpenStreetView-5M (OSV-5M), CVPR 2024**, ảnh street-view từ Mapillary.
[Paper](https://arxiv.org/abs/2404.18873),
[dataset chính thức](https://huggingface.co/datasets/osv5m/osv5m),
[các ZIP test](https://huggingface.co/datasets/osv5m/osv5m/tree/main/images/test).
Chỉ dùng test, không tải 98 ZIP train. Năm ZIP test và test.csv có tổng
khoảng 9,54 GB thập phân. Đã tải về HPC và kiểm SHA256 từng file.

Pin revision `cff33609b56b54d8743b7ee7a416eb8433e9a681`, không dùng `main`
thay đổi theo thời gian. Không thực thi dataset loader lấy từ Internet.
Nhãn lấy từ cột `country` ISO alpha-2 trong metadata chính thức, dùng bảng
map tường minh sang đúng tên/ID của 124 lớp. Không suy nhãn từ model hoặc
gộp các lãnh thổ có nhãn riêng vào nước khác.

Metadata đã xác minh có **210.122 ảnh test / 219 mã quốc gia-lãnh thổ**.
Trong đó **169.625 ảnh / 113 nhãn** nằm trong 124 nhãn đã học, **trước lọc
trùng**. 40.497 ảnh ngoài phạm vi không tham gia phép đánh giá closed-set
này. Vì vậy không gọi kết quả là điểm trên toàn bộ OSV-5M test 219 mã.
Số ảnh/nhãn còn lại sau audit được ghi rõ trong manifest và báo cáo.

Mô hình luôn dự đoán trên **toàn bộ 124 đầu ra**. Không giới hạn dự đoán
vào 113 quốc gia đang có ground truth, vì làm vậy sẽ đổi nhiệm vụ và có
thể nâng điểm giả tạo. Macro-F1 tính trên các nhãn có ảnh đánh giá; báo
thêm nhãn không có ảnh và số mẫu từng lớp.

## Quy trình chống trùng

Job CPU **66091** đã được nộp để giải nén và audit dữ liệu; không yêu cầu
GPU/GRES. Cluster chỉ cho tài khoản sử dụng các QoS MIG nên dùng tên QoS
`mig2-35` cho job CPU, nhưng script không cấp phát GPU.

1. Kiểm raw SHA256 của mọi ảnh với archive/inventory cố định.
2. Lập index của **toàn bộ 49.996 ảnh cũ**, gồm cả train/validation/test.
   Bản sao byte bị loại trước đây vẫn được bao phủ bởi hash của bản giữ lại.
3. Loại trùng byte và pixel RGB đã chuẩn hóa EXIF, phát hiện cả đổi định
   dạng nhưng giữ pixel. Dùng pHash/dHash trên ba view: raw, che UI và vùng
   scene trung tâm; kiểm lại sai khác màu và tương quan pixel. Phép so sánh
   bỏ các pixel UI giả ở view masked để tránh khớp chỉ do cùng giao diện.
4. Phát hiện tương tự trong chính external set để hạn chế lặp ảnh. Các cặp
   nghi ngờ bị loại thận trọng và có log, không gọi tất cả là trùng đã chứng
   minh. Không dùng quốc gia đúng hoặc độ chính xác để quyết định loại ảnh.
5. Trước khi tính điểm GPU, dùng embedding global của seed 406 lấy Top-5
   hàng xóm từ toàn bộ cache cũ, cosine >=0,98. Chỉ loại ở bước này khi
   SIFT/RANSAC xác nhận hình học mạnh: >=40 match, >=30 inlier, tỷ lệ >=0,7,
   coverage >=25% ở cả hai ảnh, median reprojection error <=2 pixel.
6. Khóa manifest cuối và checksum **trước khi tính bất kỳ metric test nào**.

Không bảo đảm mọi biến đổi/crop đều được phát hiện. Dataset cũ thiếu GPS/
panorama nên chưa chứng minh tách biệt hoàn toàn địa điểm. Nguồn ảnh mới
và kiểm trùng giúp đánh giá chuyển miền theo ảnh; không biến nó thành
chứng minh nhận diện địa điểm hoàn toàn chưa từng thấy.

StreetCLIP có tập pretrain không công bố; không thể kiểm trùng toàn bộ
pretraining. Chỉ khẳng định đã audit đối với bộ dữ liệu fine-tune của chúng
ta sau khi các bước hoàn tất. [Model card](https://huggingface.co/geolocal/StreetCLIP).

## Khóa mô hình và xử lý ảnh

Không train/fine-tune trên OSV, không chia thêm train/val cho B, không chọn
lại seed, τ, epoch hoặc λ bằng điểm trên B. Đánh giá cả ba checkpoint cũ;
báo mean/std từng mô hình, không tự đổi sang ensemble hoặc chọn seed tốt nhất.
Giữ λ rerank cũ: seed 406 =0,75; 407 =0,5; 408 =0,5.

Paper OSV lưu ý một số ảnh có tọa độ hiển thị ở chân ảnh và khuyến nghị
xử lý vùng này cho mô hình độ phân giải cao.
[Nguồn](https://arxiv.org/html/2404.18873v1#A1.SS2.SSS2).
Quy tắc được chốt trước điểm test: che dải dưới **14/224 chiều cao ảnh gốc**
bằng màu mean, sau đó áp các mask UI cũ. Đây là redaction chống rò nhãn,
không phải tối ưu preprocessing theo kết quả external. Nó bổ sung redaction
cho dữ liệu mới, nên phải báo rõ khi mô tả giao thức.

Ảnh OSV không có giao diện GeoGuessr; mask UI cũ có thể che cả cảnh thật.
Primary dùng `fixed-ui-plus-footer` để giữ cách xử lý của pipeline đã học
ngoài phần redaction tọa độ. Code có `footer-only` như một giao thức thứ
cấp định trước; không tự chạy rồi chọn điểm cao hơn. Nếu muốn so sánh,
phải báo cả hai và giữ nguyên primary đã đăng ký.

Global giữ tỷ lệ ảnh ở 672×294. Bốn crop E2 dùng đúng 65% mỗi chiều, overlap
30%, canvas 336×336. Che UI/footer một lần ở ảnh gốc, không che lại crop.
LoRA, global head và local head đều frozen; có replay ảnh validation cũ để
kiểm tra tải model đúng trước inference. Top-5 trước/sau rerank phải giống
nhau về tập ứng viên; chỉ thứ tự được thay đổi.

## Chạy trên HPC

Tất cả code/data/log/output nằm trong `/datastore/binhvp/DinhThienPhuc`.

```bash
cd /datastore/binhvp/DinhThienPhuc
squeue -j 66091
tail -F logs/external_osv5m_prepare_20261119_66091.out
```

Chuẩn bị/kiểm thử code từ máy cá nhân, không nộp inference GPU:

```powershell
& .venv/Scripts/python.exe hpc/deploy_external_osv5m.py
```

Khi muốn nộp evaluation MIG 35GB:

```powershell
& .venv/Scripts/python.exe hpc/deploy_external_osv5m.py --submit-evaluation
```

Deployer tự gắn dependency `afterok:66091` nếu chuẩn bị CPU chưa xong, lưu
snapshot/đường dẫn output riêng và tránh nộp trùng cùng timestamp. Script
inference xin một MIG 35GB, 8 CPU, 32GB RAM, tối đa 48 giờ. Đây là giới hạn
Slurm, không phải ước tính thời gian chạy. Dữ liệu lớn hơn bộ test 7.504 ảnh.

Cache overlap có progress/checksum. Inference lưu JSONL theo từng ảnh, có
resume và cắt phần dòng cuối viết dở; chạy lại cùng source/output tiếp tục
ảnh chưa xử lý. Không chạy đồng thời hai job cùng output. Không đổi source,
manifest hay preprocessing giữa chừng; code sẽ từ chối nếu fingerprint đổi.

## File kết quả và diễn giải

- `external_final_manifest.csv` và `external_final_coverage.json`: tập ảnh
  thực sự đánh giá, số ảnh/nhãn và các checksum sau hai giai đoạn audit.
- `overlap_audit/`: feature cache và bằng chứng kiểm trùng hình học.
- `test_mean_std.csv`: global-only đối chứng và **mô hình rerank cần đánh
  giá**, mỗi cấu hình đủ ba seed và năm chỉ số.
- `seed_<seed>/external_rerank/`: metrics, metric từng lớp, confusion matrix,
  dự đoán. Ground-truth ID chỉ đi vào phần metric sau khi có dự đoán.
- `global_vs_rerank_paired.csv`: số ca local rerank sửa đúng/đổi sai theo nhóm.
- `complete.json`: kiểm tra nguyên vẹn checkpoint cũ, không train tham số,
  manifest external khóa trước khi chấm điểm.

Nhóm 1–19 / 20–99 được định nghĩa bằng **tần suất lớp trong dataset cũ**,
không chia nhóm lại bằng số ảnh OSV. Báo số ảnh và nhãn của từng nhóm ở B.
Macro-F1 chỉ có nghĩa cùng tập nhãn được hỗ trợ, nên phải đọc coverage khi
so với 64,32% trên 111 nhãn của test cũ. Điểm chênh giữa hai dataset phản
ánh cả chuyển miền và khác biệt độ khó/phân phối, không phải một cải tiến
thuật toán. Cũng không so trực tiếp với paper OSV train gần 4,9 triệu ảnh
và đánh giá số quốc gia/nhãn khác giao thức closed-set 124 đầu ra này.

## Tài liệu và ghi công

Dataset card ghi CC-BY-SA-4.0. Giữ metadata gốc và creator_username/creator_id
để truy vết/ghi công ảnh, cùng nguồn Mapillary và dataset/paper; không đưa
ZIP ảnh hay checkpoint lên GitHub. Cần giữ thông tin giấy phép gốc của ảnh
khi chia sẻ lại, không suy rằng giấy phép model và dataset là cùng một loại.

Astruc et al. **OpenStreetView-5M: The Many Roads to Global Visual
Geolocation. CVPR 2024.** https://arxiv.org/abs/2404.18873

Haas et al. **Learning Generalized Zero-Shot Learners for Open-Domain Image
Geolocalization. 2023.** https://arxiv.org/abs/2302.00275

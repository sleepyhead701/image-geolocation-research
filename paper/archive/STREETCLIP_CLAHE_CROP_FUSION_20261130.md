# CLAHE và fusion crop: ba thí nghiệm độc lập

Yêu cầu ngày 30/11/2026. Baseline là đúng ba checkpoint Release v1 từ
`geobench_20261121_143145/ours`, mean Macro-F1 64,33%, không dùng lại cache của
job23357 đạt 64,32%. Hash bundle được pin trong code, đối chiếu cả adapter,
global/local head, manifest, feature arrays và dự đoán baseline.

| Job phương pháp | Biến thể chính | Đối chứng trong cùng job |
|---|---|---|
| clahe | CLAHE trên kênh L của bốn crop | Học lại local head trên bốn crop gốc cùng 60 epoch |
| fusion | Gate dùng global feature và từng crop, trọng số chung cho các quốc gia | MLP tạo điểm bổ sung từ global, mean crop và embedding quốc gia; cùng số tham số |
| candidate | Gate dùng global, từng crop và embedding quốc gia ứng viên | MLP dùng global, mean crop và embedding quốc gia; cùng số tham số |

Ba job có output và log riêng, ba seed 406/407/408 tuần tự trong mỗi job. Không
kết hợp CLAHE với fusion trong lần thử này. Để dùng tối đa một MIG cùng lúc,
deployer nộp fusion, candidate và CLAHE theo chuỗi `afterany`, Nice=1000.

CLAHE được cố định trước chạy: Lab L, clipLimit=2, tileGridSize=(8,8), trộn 50%
L gốc và 50% L đã CLAHE. Giữ nguyên a/b trước chuyển về RGB; chuyển màu có thể
có sai số lượng tử/gamut. Che UI đúng một lần trên ảnh gốc, lấy đúng bốn crop E2
65%, xử lý từng crop trước letterbox 336 và khôi phục đúng pixel UI đã che.
Histogram vẫn chứa vùng UI đã thay bằng màu hằng; không chứa UI thật hoặc
padding. Cache mới riêng từng seed, mỗi ảnh được RawImages kiểm SHA từ manifest.

Fusion có local cosine head và các projection hidden=32. Gate dùng softmax theo
bốn crop để gộp local logits. Gate candidate tính trọng số riêng cho từng lớp;
embedding quốc gia là weight vector global classifier đã học trên train và được
đóng băng. Trong train chấm đủ 124 lớp; không đưa nhãn thật vào đầu vào gate.
MLP control dùng cùng các projection và output layer, nhưng nhận crop đã mean
pooling nên không chọn từng vị trí crop; cộng điểm phụ vào log-mean-exp.
Số tham số trainable giữa gate/control được kiểm bằng assertion mỗi seed.

Mọi nhánh: đóng băng global head/encoder, batch512, AdamW LR0,001,
weight_decay0,0001, cosine scheduler tới1e-5, 60 epoch, tau=0,5. Loss:
`CE(global_logits + 0.5*local_score + 0.5*log(prior_train), y)`.
Chọn epoch/lambda bằng validation Macro-F1, Top-1, lambda nhỏ, epoch sớm.
Lưới lambda: 0/0,125/0,25/0,5/0,75/1/1,5. Chốt toàn bộ seed/variant và lựa chọn
variant theo mean validation trước test. Lambda0 giữ nguyên global ranking.

Top-5 luôn lấy từ nhánh global ảnh gốc; chỉ đổi thứ tự. Kết quả từng job bao gồm
baseline replay, hai biến thể, năm metric và sample SD, precision/recall nhóm
hiếm, paired changes, lựa chọn validation, checkpoint và dự đoán từng ảnh.
Đọc baseline cũ và kiểm hash lại sau run, không ghi vào bất kỳ run cũ nào.

CLAHE có resume cache nguyên tử sau mỗi batch; mọi head có resume optimizer,
scheduler, history/epoch và fingerprint source/config. Giới hạn CLAHE 24 giờ,
hai job fusion 8 giờ/job; mỗi job 4 CPU, 16GB RAM host, một MIG H200 35GB.
Giới hạn thời gian không phải thời gian chạy dự đoán.

```powershell
& .venv/Scripts/python.exe hpc/deploy_streetclip_crop_experiments.py
```

Sau khi nộp thành công không theo dõi liên tục nếu chưa được yêu cầu.

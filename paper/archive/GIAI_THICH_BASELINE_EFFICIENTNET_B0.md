**Giải thích baseline CS406: phân loại quốc gia từ ảnh đường phố bằng EfficientNet-B0 pretrained ImageNet**

Tài liệu đối chiếu source trong `F:/geoguessr`, cấu hình `configs/t4x2.json`, manifest `artifacts/baseline124` và log Kaggle mà người dùng đã cung cấp. Các kết quả accuracy ở đây lấy từ log chạy thật trên Kaggle; không lấy từ các run smoke trong workspace. Không thay đổi code hoặc huấn luyện lại mô hình khi viết tài liệu này.

**Vị trí của bản này trong kiến trúc tổng thể đã đề xuất**

Ý tưởng ban đầu trong [đề xuất đồ án](DE_XUAT_DO_AN_CS406.md) gồm ba nhánh: toàn cảnh bằng EfficientNet-B0; phát hiện biển báo bằng YOLO11n rồi crop và mã hóa; đặc trưng vạch đường bằng xử lý ảnh truyền thống. Các vector dự kiến được ghép cùng cờ thông tin hợp lệ rồi đưa qua MLP phân loại quốc gia. Đây là kiến trúc đề xuất; code baseline đã train mới là thí nghiệm **E1: chỉ toàn cảnh**, chưa phải **E5: hệ thống kết hợp ba nhánh**.

Đã đối chiếu `geobaseline/model.py`, trainer, dependencies, ZIP baseline và các notebook EfficientNet hiện có trong workspace: chưa có pipeline chạy YOLO, nhánh Canny/Hough cho vạch đường hoặc module ghép đặc trưng. Các thành phần này không phải tùy chọn đang bị tắt trong config của bản baseline. Chỉ nhãn cấp ảnh có sẵn; dataset chưa cung cấp box biển báo hoặc mask vạch đường. Kết quả Top-1 62,70% bên dưới thuộc E1, không phải kết quả YOLO + vạch đường + fusion.

**1. Phát biểu bài toán và phạm vi đã thực hiện**

Đầu vào là một ảnh đường phố/phong cảnh lấy từ GeoGuessr. Đầu ra là một trong 124 nhãn quốc gia hoặc vùng lãnh thổ có trong dataset. Mỗi ảnh có đúng một nhãn, nên đây là bài toán phân loại ảnh đa lớp có giám sát (supervised multiclass image classification).

Nhãn được lấy từ thư mục chứa ảnh, chẳng hạn `Vietnam/image.jpg` có nhãn Vietnam. Mô hình chỉ nhận tensor pixel khi suy luận; tên thư mục, đường dẫn và nhãn thật không được đưa vào mạng như một đặc trưng đầu vào.

Baseline sử dụng toàn ảnh sau khi che các vùng giao diện trò chơi. Nó chưa có detector, bounding box, OCR hoặc nhánh riêng cho biển báo/vạch đường. Đường sá, cây cối, công trình và chữ viết có thể góp phần tạo ra đặc trưng thị giác, nhưng code hiện tại chưa xác nhận mô hình dựa vào dấu hiệu cụ thể nào cho từng dự đoán. Muốn phát biểu về vùng ảnh quyết định dự đoán cần có phân tích bổ sung; không suy ra điều đó chỉ từ accuracy.

Tên phù hợp để trình bày: “Baseline phân loại quốc gia từ ảnh đường phố sử dụng transfer learning với EfficientNet-B0”. Dataset hiện dùng nhãn quốc gia/vùng lãnh thổ; baseline không trả tọa độ GPS hoặc tỉnh/thành phố.

**2. Sơ đồ toàn bộ hệ thống**

```mermaid
flowchart TD
    A["49.997 ảnh trong 124 thư mục nhãn"] --> B["Giải mã, SHA-256, bỏ bản sao trùng byte"]
    B --> C["49.996 ảnh và manifest cố định"]
    C --> D["Train 34.997 ảnh"]
    C --> E["Validation 7.497 ảnh"]
    C --> F["Test 7.502 ảnh"]
    D --> G["RGB + augmentation nhẹ + mask UI + letterbox + normalize"]
    G --> H["EfficientNet-B0 + classifier 124 nhãn"]
    H --> I["Weighted cross-entropy + AdamW; cập nhật trọng số"]
    E --> J["Cùng tiền xử lý, không augmentation"]
    J --> K["Đo validation Macro-F1 sau mỗi epoch"]
    I --> K
    K --> L["Chọn best.pt; early stopping"]
    F --> M["Cùng tiền xử lý, không augmentation"]
    L --> N["Đánh giá checkpoint tốt nhất trên test"]
    M --> N
    N --> O["Top-1/3/5, Macro-F1, confusion matrix, dự đoán từng ảnh"]
```

Train dùng để cập nhật tham số. Validation dùng để chọn checkpoint và quyết định dừng sớm. Test dùng để báo cáo hiệu năng của checkpoint đã chọn; không được dùng để quyết định dừng hoặc lựa chọn siêu tham số trong quá trình train.

**3. Kiểm tra dữ liệu và chia tập**

`geobaseline/prepare.py` đọc toàn bộ dữ liệu, giải mã ảnh đầy đủ và tính SHA-256 trên byte gốc. Ảnh lỗi được ghi riêng. Hai file có nội dung byte giống nhau được coi là bản sao; giữ một bản trong manifest. Ảnh gốc không bị sửa hoặc xóa.

Kết quả chuẩn bị dữ liệu thực tế:

| Đại lượng | Giá trị |
|---|---:|
| Ảnh ban đầu | 49.997 |
| Ảnh lỗi phát hiện | 0 |
| Bản sao trùng byte bị loại | 1 |
| Ảnh được sử dụng | 49.996 |
| Tổng nhãn đầu ra | 124 |
| Seed | 406 |

124 tên nhãn được sắp theo alphabet rồi gán ID 0–123, lưu trong `labels.json`. Mọi lần train, evaluate và predict đều phải dùng cùng ánh xạ này.

Việc chia tập được thực hiện riêng theo từng lớp. Mã có hỗ trợ nhóm ảnh cùng panorama/địa điểm nếu người dùng cung cấp CSV đã kiểm tra. Bản split thực tế hiện chỉ dùng nhóm theo SHA-256, chưa có nhóm địa điểm được xác minh. Sau loại bản sao, phần lớn mỗi nhóm tương ứng một ảnh riêng.

| Số nhóm của một lớp | Chính sách |
|---|---|
| 1 | Đưa vào train; không có val/test |
| 2 | Một train, một test; không có val |
| Từ 3 trở lên | Xấp xỉ 70% train, 15% val, 15% test; mỗi tập có ít nhất một nhóm |

Không chép một ảnh hiếm sang cả train và test. Các lớp chỉ có 1–2 ảnh không thể đạt tỷ lệ 70/15/15, vì vậy tỷ lệ được ưu tiên sau yêu cầu tách nhóm.

| Tập | Số ảnh | Số nhãn có mẫu |
|---|---:|---:|
| Train | 34.997 | 124 |
| Validation | 7.497 | 106 |
| Test | 7.502 | 111 |

Có 13 lớp chỉ train, 5 lớp train + test, 106 lớp có đủ ba tập. Ví dụ: Antarctica chỉ có một ảnh; Paraguay có hai ảnh; Vietnam có 15 ảnh, chia 11 train / 2 val / 2 test. United States có 12.014 ảnh, chia 8.410 / 1.802 / 1.802.

Mô hình vẫn dự đoán trên đủ 124 ứng viên khi chạy validation/test. Việc val có 106 lớp và test có 111 lớp không làm classifier nhỏ lại. Tuy nhiên, không có dữ liệu độc lập để khẳng định chất lượng trên 13 lớp không có test.

Các file `manifest.csv`, `labels.json`, `class_support.csv` và `summary.json` cố định danh sách ảnh, nhãn, split và thống kê. Fingerprint của các file này được kiểm tra để tránh dùng checkpoint với split/nhãn khác.

Giới hạn: loại trùng byte không loại được mọi ảnh gần trùng, các góc nhìn cùng địa điểm hoặc ảnh đã nén lại. Vì vậy không tuyên bố train/test độc lập về địa lý chỉ dựa vào bước SHA-256.

**4. Tiền xử lý: pixel được đưa vào mạng như thế nào**

Luồng train thực tế trong `geobaseline/data.py` là: đọc ảnh → sửa hướng EXIF → RGB → ColorJitter nhẹ → che UI → letterbox → tensor → chuẩn hóa. Luồng val/test bỏ ColorJitter, các bước còn lại giống train.

Che UI bằng các hình chữ nhật có tọa độ tương đối so với kích thước ảnh. Có hai bộ mask cho ảnh rộng/hẹp; tỷ lệ rộng/cao từ 1,8 trở lên dùng bộ wide. Các vùng được che gồm bảng điểm góc phải, minimap/nút đoán, điều khiển bên trái, vùng mũi tên điều hướng và footer.

Mục đích là hạn chế việc mô hình học thông tin từ giao diện thay vì cảnh đường phố. Đây là mask cố định do người triển khai chọn theo ảnh mẫu, không phải kết quả của một detector. Mask xấp xỉ có thể che mất một phần đường, và chưa bảo đảm loại hết mọi overlay. Không được khẳng định hiệu quả của mask đã được chứng minh nếu chưa có thí nghiệm đối chứng.

Ảnh sau đó được resize giữ tỷ lệ, nội suy bilinear, rồi đặt giữa một canvas rộng 512, cao 256. Phần thiếu được padding. Cách này giữ cả hai mép ảnh thay vì center crop; không kéo giãn riêng chiều ngang và dọc. Màu dùng cho mask và padding xấp xỉ trung bình RGB ImageNet, `(124,116,104)`, nên sau chuẩn hóa có giá trị gần 0.

Train dùng brightness=0,1 và contrast=0,1, tương ứng biến thiên nhẹ quanh hệ số 1. Không có flip ngang/dọc hoặc biến đổi hue/saturation trong cấu hình này. Tránh lật ngang vì có thể đảo bên lái xe và hướng của chữ/biển báo. Đây là lựa chọn thiết kế; chưa có thí nghiệm ablation để đo riêng đóng góp của augmentation.

Pixel được đưa về [0,1], rồi chuẩn hóa từng kênh:

\[
x'_c = (x_c-\mu_c)/\sigma_c.
\]

`mean=(0.485,0.456,0.406)`, `std=(0.229,0.224,0.225)`.

Một ảnh đưa vào mạng có dạng `[3,256,512]`; một batch có dạng `[B,3,256,512]`. Trong báo cáo “512×256” nghĩa là rộng × cao; thứ tự tensor PyTorch là batch × kênh × cao × rộng.

Baseline sử dụng trọng số ImageNet nhưng dùng pipeline hình học riêng cho ảnh GeoGuessr; không dùng nguyên bộ resize + center crop 224×224 mặc định của weights. Adaptive pooling của mạng cho phép nhận kích thước hình chữ nhật này.

**5. Transfer learning và cấu trúc mạng**

EfficientNet là họ CNN được Tan và Le giới thiệu ở ICML 2019, nghiên cứu cân bằng chiều sâu, số kênh và độ phân giải khi mở rộng mô hình. B0 là kiến trúc cơ sở nhỏ trong họ này. Baseline giữ cấu trúc B0 và điều chỉnh đầu vào/đầu ra cho dataset; không tự tìm kiếm hay thiết kế lại backbone. Nguồn: [paper EfficientNet](https://proceedings.mlr.press/v97/tan19a.html).

`geobaseline/model.py` nạp `EfficientNet_B0_Weights.DEFAULT`, tương ứng `IMAGENET1K_V1`, rồi thay lớp cuối:

```python
model = efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT)
model.classifier[1] = nn.Linear(1280, 124)
```

ImageNet pretraining cung cấp bộ trích xuất đặc trưng đã học từ bài toán phân loại 1.000 lớp. Classifier mới được khởi tạo ngẫu nhiên rồi học trên nhãn quốc gia. Ý nghĩa transfer learning là dùng lại trọng số thị giác và điều chỉnh cho tác vụ mới; không phải dùng 1.000 nhãn ImageNet làm 1.000 quốc gia. Nguồn xác nhận weights: [Torchvision EfficientNet-B0](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.efficientnet_b0.html).

Kích thước dưới đây đã kiểm tra bằng một forward CPU với model cùng cấu trúc, không tải weights và không huấn luyện. Chỉ xét một ảnh, bỏ chiều batch trong bảng:

| Thành phần | Số block | Đầu ra C×H×W |
|---|---:|---|
| Input | — | 3×256×512 |
| Conv 3×3, stride 2 + BatchNorm + SiLU | 1 | 32×128×256 |
| MBConv1, kernel 3×3 | 1 | 16×128×256 |
| MBConv6, kernel 3×3 | 2 | 24×64×128 |
| MBConv6, kernel 5×5 | 2 | 40×32×64 |
| MBConv6, kernel 3×3 | 3 | 80×16×32 |
| MBConv6, kernel 5×5 | 3 | 112×16×32 |
| MBConv6, kernel 5×5 | 4 | 192×8×16 |
| MBConv6, kernel 3×3 | 1 | 320×8×16 |
| Conv 1×1 + BatchNorm + SiLU | 1 | 1.280×8×16 |
| Adaptive average pooling | — | 1.280×1×1 |
| Flatten | — | Vector 1.280 chiều |
| Dropout p=0,2 | — | Vector 1.280 chiều |
| Linear 1.280 → 124 | — | 124 logits |

C là số kênh đặc trưng, H/W là kích thước bản đồ đặc trưng. Khi đi sâu, bản đồ giảm kích thước không gian và tăng số kênh. Các kênh là đặc trưng học được, không tương ứng trực tiếp với 124 quốc gia.

MBConv là khối chính của B0. Với MBConv6, một block gồm: convolution 1×1 mở rộng kênh → depthwise convolution 3×3 hoặc 5×5 → squeeze-and-excitation → convolution 1×1 chiếu xuống số kênh đầu ra. BatchNorm và SiLU xuất hiện ở các vị trí theo kiến trúc gốc. MBConv1 không cần bước mở rộng nếu số kênh không thay đổi. Residual connection chỉ dùng khi stride=1 và số kênh vào/ra khớp. Backbone cũng có stochastic depth theo cài đặt Torchvision.

Depthwise convolution xử lý từng kênh riêng, kết hợp các convolution 1×1 để giảm chi phí so với convolution đầy đủ. Squeeze-and-excitation dùng thống kê theo kênh để điều chỉnh mức đóng góp của các kênh. Nó không xuất bounding box hay nhận dạng tên vật thể. SiLU là hàm phi tuyến `x*sigmoid(x)`. Chi tiết kiến trúc có thể đối chiếu [source Torchvision](https://docs.pytorch.org/vision/stable/_modules/torchvision/models/efficientnet.html).

Adaptive average pooling lấy trung bình trên mỗi bản đồ 8×16, tạo vector 1.280 chiều, rồi classifier tính:

\[
z=Wf+b,\quad f\in\mathbb{R}^{1280},\quad z\in\mathbb{R}^{124}.
\]

Trong đó W có kích thước 124×1.280. Tổng số tham số của head mới là `1280*124+124=158844`. Tổng mô hình sau thay head là **4.166.392 tham số**, gồm **4.007.548** ở backbone và **158.844** ở classifier. Con số khoảng 5,29 triệu của B0 nguyên bản bao gồm classifier 1.000 lớp, không phải số tham số của bản 124 nhãn này.

Dropout bỏ ngẫu nhiên một phần activation trong lúc train để regularize; eval/predict thì tắt. Mạng trả logits khi train, không có lớp softmax bắt buộc ở cuối `model.py`. Cross-entropy xử lý log-softmax bên trong. Khi cần hiển thị điểm, evaluation/predict tính softmax:

\[
p_c=\frac{e^{z_c}}{\sum_{j=1}^{124}e^{z_j}},\qquad \hat y=\arg\max_c p_c.
\]

Softmax chỉ chuẩn hóa điểm trong 124 ứng viên. Chưa hiệu chỉnh calibration, nên không diễn giải điểm 0,9 là bảo đảm đúng 90% hoặc là khả năng nhận biết ảnh ngoài dataset.

**6. Huấn luyện hai giai đoạn**

Giai đoạn 1, epoch 1–2: đóng băng `model.features`; chỉ cập nhật classifier mới. Backbone ở eval mode trong giai đoạn này. Mục tiêu là cho head học ánh xạ từ đặc trưng ImageNet sang nhãn quốc gia trước khi điều chỉnh backbone.

Giai đoạn 2, từ epoch 3: mở gradient của backbone, fine-tune cùng classifier. Learning rate ban đầu của backbone là `1e-4`, head là `1e-3`; scheduler giảm chúng theo epoch. Mức thấp hơn cho backbone giúp điều chỉnh thận trọng các trọng số pretrained; head mới có thể học nhanh hơn.

`freeze_batchnorm=true` giữ các running mean/variance của BatchNorm ở chế độ eval khi fine-tune. Các hệ số affine gamma/beta vẫn có thể được optimizer cập nhật vì tham số backbone đã mở gradient; không nên mô tả rằng toàn bộ BatchNorm bị khóa tham số.

**7. Mất cân bằng lớp và hàm loss**

Dữ liệu rất lệch: United States có 12.014 ảnh, trong khi Vietnam có 15 và nhiều lớp chỉ có 1–2 ảnh. Vì vậy chỉ tối ưu accuracy tự nhiên dễ ưu tiên các lớp phổ biến.

Trọng số được tính **chỉ từ số ảnh train**. Gọi n_c là số ảnh train lớp c, n_max là số ảnh train của lớp lớn nhất:

\[
\tilde w_c=\min\left(\sqrt{n_{max}/n_c},10\right),\qquad
w_c=\frac{\tilde w_c}{\sum_j n_j\tilde w_j/\sum_j n_j}.
\]

Lấy căn để giảm mức cực đoan so với nghịch đảo tần suất; chặn tỷ lệ rare/common tối đa 10 để hạn chế việc vài ảnh hiếm chi phối gradient. Bước chuẩn hóa làm trọng số kỳ vọng mỗi ảnh train bằng 1. Với split hiện tại, weight của United States khoảng 0,3001; Vietnam khoảng 3,0014, tức tỷ lệ 10 lần chứ không phải mọi lớp hiếm có weight tuyệt đối bằng 10.

Với batch B ảnh:

\[
L=\frac{1}{B}\sum_{i=1}^B w_{y_i}\big[-\log p(y_i\mid x_i)\big].
\]

Code tính CE từng mẫu, nhân weight rồi lấy mean theo số mẫu. Validation/test dùng NLL không nhân class weight. Do khác mục tiêu và augmentation, không so trực tiếp trị số train weighted loss với validation NLL rồi kết luận overfit chỉ từ độ lớn hai số đó.

Baseline không dùng oversampling hoặc nhân bản ảnh singleton hàng nghìn lần. Class weight giúp điều chỉnh mức đóng góp vào loss, nhưng không tạo thêm địa điểm hoặc sự đa dạng cho lớp hiếm.

**8. Cấu hình tối ưu và vòng lặp một epoch**

| Cấu hình | Giá trị |
|---|---|
| Optimizer | AdamW |
| LR ban đầu backbone / head | 1e-4 / 1e-3 |
| Weight decay | 1e-4 |
| Scheduler gốc | CosineAnnealingLR theo epoch |
| Epoch tối đa ban đầu | 20 |
| Head-only | 2 epoch |
| Batch mỗi GPU | 32 |
| Gradient accumulation | 1 |
| Effective batch với 2 GPU | 64, trừ batch cuối |
| Precision | AMP FP16 cho phép toán phù hợp + GradScaler |
| Gradient clipping | Max norm 1,0 |
| Chọn checkpoint | Validation Macro-F1 supported cao nhất |
| Patience | 5 epoch liên tiếp không cải thiện |

Một epoch duyệt hết train theo sampler. Mỗi batch: forward → logits → weighted CE → backward → unscale gradient nếu AMP → clip gradient → optimizer step nếu gradient hợp lệ. Sau toàn bộ train: eval trên validation → tính metric → cập nhật best/bad_epochs → scheduler.step → lưu last.pt và best.pt nếu có cải thiện.

AdamW dùng weight decay để regularize trọng số. AMP giảm chi phí bộ nhớ/tính toán ở các phép phù hợp, không phải chuyển mọi trạng thái mô hình sang FP16. GradScaler hỗ trợ tránh underflow và có thể bỏ một optimizer step khi overflow; history ghi các step bị bỏ. Gradient clipping hạn chế độ lớn gradient trước khi cập nhật.

Với cấu hình hiện tại, train có 547 batch mỗi GPU trong một epoch. Mỗi rank có thể được sampler đệm tối đa một ảnh ở ranh giới epoch để số bước bằng nhau. Epoch không có nghĩa là một lần cập nhật trọng số; một epoch có hàng trăm optimizer step.

**9. Hai T4 phối hợp như thế nào**

Dùng DistributedDataParallel: một tiến trình và một bản model trên mỗi GPU. Mỗi rank nhận shard train khác nhau, tính loss và gradient, rồi đồng bộ gradient. Với batch 32/GPU và accumulation 1, phần lớn bước cập nhật tương ứng batch toàn cục 64 ảnh. Cả hai bản model cùng học thành một mô hình, không phải hai model độc lập để ensemble.

Hai GPU không gộp VRAM thành một bộ nhớ dùng chung. Khi chuyển từ head-only sang fine-tune, code dựng lại DDP để reducer biết các tham số vừa mở gradient.

Validation/test dùng shard không padding, mỗi ảnh được đánh giá đúng một lần. Các confusion matrix, số dự đoán đúng và tổng loss được cộng giữa các rank. Đánh giá dùng model không bọc DDP forward và đồng bộ buffers trước vòng lặp để tránh các collective bị lệch khi hai shard có số batch khác nhau.

**10. Checkpoint, resume và dừng sớm trong run thật**

`last.pt` lưu trạng thái cuối epoch đã hoàn tất train và validation, dùng để resume. `best.pt` lưu epoch có validation Macro-F1 cao nhất, dùng để đánh giá test. Epoch đang chạy mà chưa hoàn tất validation/lưu checkpoint sẽ chạy lại khi resume.

Checkpoint chứa model, AdamW, scheduler, GradScaler, số epoch, best score, bộ đếm không cải thiện, lịch sử, config, nhãn, fingerprint split và preprocessing version. Khi nối 20 lên tối đa 30 epoch, kiến trúc và pipeline giữ nguyên; scheduler được nối từ LR trong optimizer checkpoint, không quay lại LR đầu. Bộ đếm early stopping cũng được giữ.

Log thật của bạn: best validation Macro-F1 `0.3616857510`, checkpoint tốt nhất ở **epoch 14**. Khi resume sau epoch 17, bộ đếm không cải thiện là 3. Epoch 18 và 19 không vượt best, bộ đếm thành 5, nên dừng sau epoch 19 đã hoàn tất, trước khi bắt đầu epoch 20. Vì vậy mức tối đa 30 không buộc chạy đủ 30. Test sau cùng đánh giá `best.pt` epoch 14, không phải last.pt epoch 19.

**11. Các metric và kết quả test thực tế**

Top-1 là tỷ lệ ảnh có nhãn đứng đầu đúng. Top-3/Top-5 là tỷ lệ ảnh có nhãn thật nằm trong 3/5 ứng viên đầu. Top-5 cao không đồng nghĩa mô hình chọn đúng quốc gia ở vị trí đầu.

Với từng lớp: Precision=TP/(TP+FP), Recall=TP/(TP+FN), F1=2TP/(2TP+FP+FN). Macro-F1 lấy trung bình F1 của các lớp có ground truth trong tập đang đánh giá, để mỗi lớp có trọng số ngang nhau. Weighted-F1 lấy trung bình theo số mẫu từng lớp. Metric trong code là `macro_f1_supported`: 106 lớp ở val, 111 lớp ở test. Cả hai vẫn dự đoán trên 124 đầu ra; không tự loại ứng viên hiếm khi tính Top-k.

| Metric test từ log Kaggle | Giá trị |
|---|---:|
| Số ảnh | 7.502 |
| Nhãn có ground truth | 111/124 |
| Checkpoint | Best, epoch 14 |
| Top-1 | 62,70% |
| Top-3 | 81,23% |
| Top-5 | 87,58% |
| Macro-F1 supported | 0,3307 |
| Weighted-F1 | 0,6235 |
| NLL không trọng số | 1,7131 |
| Luôn đoán nhãn train phổ biến nhất (United States) | 24,02% Top-1 |

Top-1 cao hơn mốc luôn đoán United States khoảng 38,68 điểm phần trăm. Chênh lệch accuracy/weighted-F1 với Macro-F1 cho thấy chất lượng chưa đồng đều giữa các lớp. Phân tích theo quy mô lớp từ chính log:

| Số ảnh duy nhất mỗi lớp trong dataset | Ảnh test của nhóm | Top-1 nhóm | Macro-F1 nhóm |
|---|---:|---:|---:|
| 1–19 | 36 | 13,89% | 0,1528 |
| 20–99 | 267 | 25,47% | 0,2661 |
| 100–499 | 1.041 | 35,54% | 0,3270 |
| Từ 500 | 6.158 | 69,19% | 0,6089 |

Các nhóm này được phân theo số ảnh duy nhất của cả dataset; weight huấn luyện vẫn chỉ tính từ train. Nhóm hiếm có rất ít test nên metric biến động mạnh. F1 lớp trong nhóm vẫn tính từ confusion matrix đầy đủ, bao gồm false positive từ nhóm khác.

Confusion matrix 124×124 dùng hàng là nhãn thật, cột là nhãn dự đoán. Đường chéo là dự đoán đúng. Hàng không có test là chưa có dữ liệu đánh giá, không phải lớp đó có recall 0%. Các file xuất còn có `per_class.csv`, `confused_pairs.csv`, `predictions.csv` để xem từng lớp, cặp nhầm và từng ảnh.

**12. Mỗi file source chịu trách nhiệm gì**

| File | Vai trò |
|---|---|
| `configs/t4x2.json` | Siêu tham số gốc |
| `geobaseline/prepare.py` | Giải mã, hash, nhóm, bỏ bản sao, chia tập, tạo manifest |
| `geobaseline/preprocessing.py` | Mask UI, letterbox, mean/std, preprocessing version |
| `geobaseline/data.py` | Dataset, augmentation, tensor, sampler eval, class weights |
| `geobaseline/model.py` | Nạp EfficientNet-B0, thay head, freeze/unfreeze |
| `geobaseline/train.py` | AdamW, loss, AMP, DDP, scheduler, validation, early stopping, checkpoint |
| `geobaseline/evaluation.py` | Nạp best, đánh giá split, xuất CSV/JSON/confusion matrix |
| `geobaseline/metrics.py` | Top-k, F1, coverage và thống kê theo nhóm |
| `geobaseline/predict.py` | Dự đoán top-k cho ảnh mới |
| `geobaseline/runtime.py` | GPU, distributed process group, seed và cleanup |
| `geobaseline/resume.py` | Khôi phục hoặc nối lịch LR khi kéo dài run |
| `geobaseline/io.py` | Đọc/ghi và kiểm tra prepared metadata |
| `geobaseline/preview.py` | Xem ảnh trước/sau tiền xử lý |
| `notebooks/kaggle_t4x2.ipynb` | Điều phối pipeline trên Kaggle |

Các helper tìm Input và khôi phục checkpoint phục vụ vận hành trên Kaggle; chúng không phải tầng của kiến trúc CNN.

**13. Những điểm cần nói chính xác khi báo cáo**

- Nhóm xây dựng và đánh giá pipeline transfer learning; backbone EfficientNet-B0 là kiến trúc có sẵn, classifier cuối được thay cho 124 nhãn.
- Baseline phân loại toàn ảnh; chưa triển khai object detection biển báo/vạch đường hoặc giải thích riêng từng dấu hiệu.
- Dữ liệu được tách train/val/test và bỏ trùng byte, nhưng độc lập về địa điểm chưa được xác minh.
- Giữ đủ 124 đầu ra, song test chỉ kiểm chứng 111 lớp có mẫu; các lớp chỉ có một ảnh chưa có test độc lập.
- Che UI bằng mask xấp xỉ, chưa có thí nghiệm chứng minh đóng góp riêng của mask.
- Accuracy 62,70% là kết quả trên split hiện tại; Macro-F1 0,3307 cho thấy bài toán lớp hiếm còn khó.
- Model chưa có cơ chế phát hiện quốc gia ngoài tập nhãn, chưa hiệu chỉnh confidence, và không đo sai số kilomet vì không có GPS.
- Seed giúp tái lập quy trình, nhưng `deterministic=false` nên không cam kết hai môi trường tạo kết quả giống từng bit.

**14. Đoạn trình bày miệng khoảng hai phút**

“Nhóm em xây dựng baseline phân loại quốc gia từ ảnh đường phố bằng EfficientNet-B0 pretrained trên ImageNet. Mỗi ảnh có một nhãn quốc gia hoặc vùng lãnh thổ lấy từ thư mục dữ liệu. Bộ dữ liệu ban đầu có 49.997 ảnh và 124 nhãn; sau khi kiểm tra và bỏ một bản sao trùng byte còn 49.996 ảnh. Nhóm cố định split gồm 34.997 ảnh train, 7.497 validation và 7.502 test, có chính sách riêng cho các lớp chỉ có một hoặc hai ảnh.

Trước khi đưa vào mạng, ảnh được chuyển RGB, che các vùng giao diện GeoGuessr bằng mask cố định, resize giữ tỷ lệ và padding về 512×256, rồi chuẩn hóa theo ImageNet. Tập train có thêm thay đổi nhẹ độ sáng và tương phản. Nhóm thay classifier 1.000 lớp của EfficientNet-B0 bằng lớp tuyến tính nhận vector 1.280 chiều và trả 124 logits. Hai epoch đầu chỉ học classifier; từ epoch thứ ba fine-tune backbone cùng head với learning rate thấp hơn cho backbone.

Do dữ liệu mất cân bằng, nhóm dùng cross-entropy có trọng số căn nghịch tần suất từ tập train, giới hạn tỷ lệ trọng số rare/common ở 10. Mô hình được tối ưu bằng AdamW, cosine learning rate, AMP và DDP trên hai T4. Nhóm chọn checkpoint theo validation Macro-F1 và dừng sau năm epoch liên tiếp không cải thiện.

Checkpoint tốt nhất ở epoch 14 đạt Top-1 62,70%, Top-5 87,58% và Macro-F1 0,3307 trên test. Mô hình có 124 đầu ra nhưng test chỉ có mẫu của 111 lớp. Kết quả cho thấy baseline học được thông tin phân biệt quốc gia, trong khi hiệu quả ở lớp hiếm còn hạn chế. Đây là mô hình phân loại toàn ảnh; nhánh object detection chưa nằm trong bản đã triển khai.”

**15. Câu trả lời ngắn cho những câu hỏi thường gặp**

“Vì sao dùng pretrained?” — Dùng lại trọng số thị giác đã học để làm điểm khởi đầu, rồi học nhãn quốc gia trên dataset hiện tại. Hiệu quả so với random initialization muốn khẳng định định lượng cần thí nghiệm đối chứng.

“Nhóm đã sửa gì trong mạng?” — Thay head cuối 1.000 lớp bằng Linear(1280,124), giữ backbone B0; dùng input chữ nhật và pipeline tiền xử lý riêng.

“Model nhận diện biển báo ở đâu?” — Baseline hiện chỉ học nhãn cấp ảnh, không có detector hay box biển báo. Không thể chỉ ra một nhánh phát hiện chưa được cài đặt.

“Sao có 124 nhãn mà chỉ test 111?” — 13 lớp chỉ có một ảnh được giữ ở train, không chép sang test. Mạng vẫn có đủ 124 đầu ra nhưng chất lượng 13 lớp đó chưa được kiểm chứng độc lập.

“Vì sao chọn Macro-F1 thay vì accuracy?” — Dữ liệu lệch lớp; Macro-F1 cho mỗi lớp có mẫu trọng số ngang nhau khi chọn checkpoint, hạn chế việc quyết định chỉ dựa trên lớp phổ biến.

“Tại sao 30 epoch mà dừng trước?” — 30 là giới hạn tối đa sau khi kéo dài run; early stopping vẫn hoạt động. Best được chọn theo val, không theo epoch cuối.

“Nhóm có train từ đầu không?” — Backbone bắt đầu từ ImageNet; head mới khởi tạo, sau đó fine-tune có giám sát trên ảnh quốc gia.

“Có biết mô hình dựa vào cây, đường hay biển báo không?” — Có thể học các đặc trưng đó, nhưng bản hiện tại chưa đo đóng góp của từng dấu hiệu. Chỉ nên nói mô hình học đặc trưng toàn ảnh.

“Vì sao Top-5 cao hơn Top-1 nhiều?” — Nhiều ảnh có nhãn thật trong năm ứng viên đầu nhưng thứ hạng đầu chưa đúng. Top-5 đánh giá một danh sách gợi ý, Top-1 đánh giá quyết định đầu tiên.

“Kết quả này có chứng minh tổng quát hóa theo địa điểm không?” — Chưa; split đã kiểm tra trùng byte, còn ảnh cùng địa điểm/gần trùng cần kiểm tra nhóm riêng.

Các kích thước tensor và số tham số được lưu tại `artifacts/efficientnet_b0_architecture_for_report.json`. Kết quả chạy kiểm tra cấu trúc này không phải kết quả accuracy mới.

# Đề xuất đồ án CS406: phân loại quốc gia từ ảnh đường phố

Ngày phân tích và cập nhật: 19/10/2026. Căn cứ: dữ liệu thực tế trong `compressed_dataset/`, hai ảnh hội thoại người dùng gửi và thông tin nhóm có 4 thành viên, GPU T4 × 2, báo cáo trong tháng 1. Kế hoạch dưới đây tạm hiểu mốc báo cáo là tháng 1/2027. Chưa có đề cương chấm điểm của giảng viên. Theo lựa chọn mới của nhóm, thử toàn bộ 124 nhãn trước; phạm vi hẹp là phương án dự phòng dựa trên dữ liệu và kết quả validation.

## 1. Phương án nên chốt

**Thử nghiệm phân loại toàn bộ 124 nhãn quốc gia/vùng lãnh thổ hiện có, bắt đầu bằng mô hình toàn cảnh.** Sau khi có baseline và phân tích theo lượng dữ liệu, bổ sung biển báo và vạch kẻ đường. Chỉ thu hẹp phạm vi khi có lý do cụ thể từ dữ liệu, validation hoặc thời gian thực hiện; không mặc định giới hạn 10 nước từ đầu.

Tên đề tài đề xuất:

> **Phân loại quốc gia từ ảnh đường phố bằng kết hợp ngữ cảnh toàn cảnh và các dấu hiệu giao thông.**

Tên tiếng Anh:

> Country Classification from Street-View Images Using Global Context and Local Traffic Cues.

Nếu cần thể hiện rõ object detection trong tên: **Phát hiện biển báo và khai thác vạch kẻ đường hỗ trợ phân loại quốc gia từ ảnh đường phố.**

Phạm vi khởi đầu: 124 nhãn, 1 ảnh tĩnh, đầu ra top-1/top-3/top-5. Phạm vi dấu hiệu vẫn được giới hạn: detection lớp tổng quát `traffic_sign` và đặc trưng vạch đường; cọc tiêu là mở rộng có điều kiện. Mở rộng số nhãn quốc gia không đồng nghĩa phải lập danh mục mọi vật thể của từng nước. Cần phân biệt số lớp mà mô hình có thể dự đoán với số lớp có đủ dữ liệu đánh giá độc lập.

Hai ảnh đính kèm thể hiện ý tưởng “biển báo + vạch kẻ đường” và “object detection để country classification”. Chúng được dùng làm bối cảnh ý tưởng của nhóm; chưa phải bằng chứng rằng giảng viên bắt buộc một kiến trúc cụ thể.

Đóng góp phù hợp môn học là thiết kế quy trình, bổ sung nhãn vật thể, kết hợp dấu hiệu và đánh giá có đối chứng. Không cần phát minh kiến trúc mới hoặc tái tạo toàn bộ một hệ thống GeoGuessr chuyên nghiệp.

## 2. Dataset thực tế có gì?

### Kết quả đã kiểm tra

| Hạng mục | Kết quả |
|---|---:|
| Tổng số tệp | 49.997 |
| Loại tệp | Toàn bộ là `.jpg` |
| Thư mục nhãn trực tiếp | 124 |
| Dung lượng | 7.177.028.437 byte, khoảng 6,68 GiB |
| Trung vị số ảnh mỗi lớp | 81 |
| Lớp có dưới 20 ảnh | 37 |
| Lớp có ít nhất 500 ảnh | 23 |
| Tỷ trọng của 10 lớp nhiều ảnh nhất | 62,68% |
| Mỹ | 12.014 ảnh, khoảng 24,03% toàn bộ dữ liệu |
| Việt Nam | 15 ảnh |
| Mẫu đọc và giải mã ảnh | 550 ảnh, lấy tối đa 5 ảnh/thư mục |
| Kích thước trong mẫu | 549 ảnh 1536 × 662; 1 ảnh 1030 × 703 |
| EXIF trong mẫu | Không thấy thẻ EXIF trong 550 ảnh |
| Lỗi giải mã trong mẫu | 0 |
| Kiểm tra SHA-256 toàn bộ | 49.997 tệp đọc được; 49.996 hash khác nhau |
| Ảnh trùng hoàn toàn theo byte | 1 cặp trong Ghana, không có cặp trùng byte khác nhãn |

Cặp trùng: `Ghana/canvas_1629388332.jpg` và `Ghana/canvas_1629501800.jpg`. Chưa xóa hoặc thay đổi ảnh gốc.

Toàn bộ cây dữ liệu hiện chỉ có thư mục nhãn và ảnh JPG; không có CSV, JSON, TXT, YAML hoặc tập train/validation/test riêng. Vì vậy:

- **Có nhãn phân loại ảnh:** tên thư mục cha, ví dụ `Japan` hoặc `Thailand`.
- **Chưa có nhãn detection:** không có bounding box của biển báo, cọc tiêu hay cột điện.
- **Chưa có nhãn segmentation:** không có mặt nạ vạch đường hoặc mặt đường.
- **Không có metadata địa lý đi kèm trong cây thư mục:** chưa có nhãn tỉnh/bang, GPS hay panorama ID. Việc kiểm tra EXIF mới là trên 550 ảnh mẫu, không phải toàn bộ ảnh.
- **Đây chưa phải một tập train hoàn chỉnh đã được chia sẵn.** Nhóm phải tự tạo và cố định các tập dữ liệu.

124 nhãn bao gồm cả quốc gia và vùng lãnh thổ, ví dụ Hong Kong, Guam, Puerto Rico; báo cáo nên gọi đúng là 124 nhãn quốc gia/vùng lãnh thổ.

Cấu trúc và số lượng 49.997 ảnh/124 nhãn khớp bộ GeoGuessr-50k được mô tả trong [nghiên cứu EarthVision 2026](https://openaccess.thecvf.com/content/CVPR2026W/EarthVision/papers/Bharadwaj_Where_Do_Vision-Language_Models_Fail_World_Scale_Analysis_for_Image_CVPRW_2026_paper.pdf). Nguồn có khả năng là [GeoLocation – Geoguessr Images (50K) trên Kaggle](https://www.kaggle.com/datasets/ubitquitin/geolocation-geoguessr-images-50k). Thư mục hiện không có README hoặc thông tin phiên bản để xác thực chắc chắn nguồn tải và phiên bản tương ứng.

### Những gì quan sát được trên ảnh

Đã xem ảnh ghép của nhiều quốc gia và toàn bộ 15 ảnh Việt Nam. Ảnh có cảnh đô thị, đường nông thôn, đất trống, cây cối, góc nhìn lệch khỏi hướng đường; không phải ảnh nào cũng có biển báo hoặc vạch sơn rõ. Một số ảnh Việt Nam là đường hẻm hoặc ảnh chụp từ xe máy.

Đây là **ảnh chụp giao diện GeoGuessr**, còn bảng điểm góc trên phải, minimap góc dưới phải, nút điều khiển bên trái và mũi tên điều hướng trên đường. Một ảnh Ghana trong mẫu có tỷ lệ khung hình khác. Vì thế không nên dùng một bộ tọa độ pixel cứng cho mọi ảnh mà chưa kiểm tra.

Hệ quả: mô hình cần khai thác cảnh toàn ảnh và xử lý trường hợp không có vật thể. Bộ trích vạch đường phải loại giao diện, đặc biệt các mũi tên trắng có thể bị nhầm thành sơn kẻ đường.

**Giới hạn của đợt kiểm tra này:** chưa giải mã toàn bộ 49.997 ảnh; chưa kiểm tra hết nhãn địa lý; chưa dò ảnh gần trùng, cùng địa điểm hoặc cùng panorama. Hash khác nhau không chứng minh hai ảnh thuộc các địa điểm khác nhau. Chưa huấn luyện mô hình nào nên chưa có kết quả accuracy/F1 thực nghiệm.

## 3. Thử toàn bộ 124 nhãn rồi quyết định phạm vi bằng thực nghiệm

### Phân tầng dữ liệu để hiểu đúng kết quả

| Số ảnh gốc mỗi nhãn | Số nhãn | Tổng ảnh | Cách sử dụng kết quả |
|---|---:|---:|---|
| 1–19 | 37 | 225 | Thử nghiệm dữ liệu rất ít; không hứa đánh giá đáng tin từng lớp |
| 20–99 | 31 | 1.781 | Đánh giá thăm dò, công bố số mẫu test và mức biến động |
| 100–499 | 33 | 6.931 | Nhóm có nhiều dữ liệu hơn để đối chiếu mô hình |
| Từ 500 | 23 | 41.060 | Nhóm phù hợp cho phân tích chi tiết và các nhánh cục bộ |
| **Tổng** | **124** | **49.997** | **Giữ đủ nhãn trong thử nghiệm khởi đầu** |

Trong 37 nhãn dưới 20 ảnh, có **13 nhãn chỉ có 1 ảnh** và 5 nhãn có 2 ảnh. Nếu ảnh duy nhất dùng để train thì lớp đó không có ảnh độc lập để test; nếu để test thì mô hình không có ảnh train cho lớp đó. Không được nhân bản/augmentation ảnh để đặt vào cả hai tập. Đây là giới hạn dữ liệu, không phải bằng chứng rằng GPU hoặc mô hình không thể chạy 124 đầu ra.

### Quy trình ra quyết định

1. **Trong 1–2 tuần đầu, chạy baseline 124 đầu ra trên toàn bộ dữ liệu đã làm sạch.** Bắt đầu bằng encoder pretrained đóng băng và đầu phân loại nhỏ để lấy kết quả nhanh; sau đó fine-tune nếu có triển vọng. Chưa đầu tư gán nhãn detection diện rộng trước khi có mốc này.
2. **Báo cáo theo mức dữ liệu.** Xem Macro-F1, top-k và lỗi từng lớp, kèm số ảnh train/validation/test. Chỉ tính metric trên các nhãn có hỗ trợ test thực tế và công bố rõ các nhãn không thể đánh giá. Đầu ra vẫn gồm 124 lớp khi đánh giá các tập con này.
3. **Giữ phạm vi 124 nếu baseline học được và tiến độ cho phép.** Những lớp quá ít ảnh được ghi là phần thăm dò hoặc được bổ sung dữ liệu; không hứa chất lượng đồng đều cho cả 124.
4. **Nếu cần thu hẹp, chọn theo số ảnh/nhóm độc lập và kết quả validation.** Ví dụ các lớp có ít nhất 100 ảnh hiện gồm 56 nhãn; ít nhất 500 ảnh gồm 23 nhãn. Đây là ngưỡng lập kế hoạch, không bảo đảm chất lượng hoặc tính độc lập địa điểm. Có thể thu hẹp tiếp nếu nguồn lực yêu cầu.
5. **Không chọn lớp dựa trên test.** Nếu mở một benchmark ít lớp hơn, lưu danh sách lớp và manifest riêng. Accuracy của bài toán ít lớp tăng không tự chứng minh mô hình tốt hơn; phải phân biệt thay đổi phương pháp với thay đổi độ khó/phân phối bài toán.

Mốc thu hẹp cần lý do rõ: thiếu địa điểm độc lập để đánh giá, lớp ít ảnh có kết quả validation quá bất ổn, công sức bổ sung dữ liệu vượt kế hoạch, hoặc không đủ thời gian hoàn thành detector và đánh giá. Kết quả thấp ở cả các lớp nhiều ảnh trước hết cần kiểm tra preprocessing, nhãn, cách chia tập và cấu hình học; không lập tức loại lớp để làm điểm số đẹp hơn.

**Việt Nam vẫn nằm trong 124 đầu ra khởi đầu.** Tuy nhiên, 15 ảnh chỉ cho vài ảnh test nên kết quả từng lớp thiếu ổn định. Nếu muốn tuyên bố chất lượng tốt cho Việt Nam, cần bổ sung địa điểm và ảnh đánh giá độc lập; augmentation không giải quyết thiếu dữ liệu địa lý.

### Giới hạn loại dấu hiệu

| Nhóm | Dùng thông tin gì? | Phương pháp | Mức ưu tiên |
|---|---|---|---|
| Biển báo giao thông | Hình dạng, màu, bố trí, hình thức bảng và vùng chữ nhìn thấy | Detector `traffic_sign` → crop → encoder ảnh | Cốt lõi |
| Vạch kẻ đường | Màu trắng/vàng, cấu trúc đường nét, độ liên tục và phân bố trong vùng đường | ROI → HSV/Lab, hình thái học, Canny/Hough; nối vector đặc trưng vào classifier | Cốt lõi, đánh giá tính hữu ích |
| Toàn cảnh | Mặt đường, kiến trúc, địa hình, cây cối và bố cục | CNN phân loại ảnh | Luôn có |
| Cọc tiêu ven đường | Kiểu dáng, vùng phản quang và màu | Thêm lớp detection nếu đủ ví dụ | Mở rộng sau pilot |
| OCR, biển số, cột điện, cây đặc trưng | Nhiều bài toán phụ và nhãn mới | Chỉ bổ sung khi phần chính đã hoàn thành | Ngoài phạm vi cốt lõi |

Một loại biển hoặc màu vạch có thể xuất hiện ở nhiều nước. Mục tiêu là học **tổ hợp bằng chứng**. Chỉ đếm “có ô tô, có cây, có biển báo” thường bỏ qua phần hình thức chi tiết cần cho phân loại; nên có thí nghiệm kiểm tra điều này.

## 4. Kiến trúc và cách huấn luyện

```mermaid
flowchart LR
    A[Ảnh đường phố] --> B[Che giao diện, chuẩn hóa ảnh]
    B --> C[Encoder toàn cảnh]
    B --> D[Detector biển báo]
    D --> E[Crop biển báo và encoder]
    B --> F[ROI đường và đặc trưng vạch sơn]
    C --> G[Ghép đặc trưng và MLP]
    E --> G
    F --> G
    G --> H[Top 3 quốc gia và điểm dự đoán]
```

### Bước A — baseline toàn ảnh

Dùng **EfficientNet-B0 pretrained ImageNet**, thay lớp phân loại thành **124 đầu ra**; train phần đầu rồi fine-tune các khối cuối khi cần. Đây là mô hình có triển khai và trọng số chính thức trong [Torchvision](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.efficientnet_b0.html). Nếu nhóm quen ResNet-50 thì có thể chọn ResNet-50 thay thế; chưa cần chạy một danh sách dài backbone.

Giữ tỷ lệ ảnh bằng resize và padding hoặc dùng đầu vào chữ nhật nhất quán; khảo sát kích thước như 512 × 256. Không áp dụng mù quáng center crop 224 × 224 mặc định vì ảnh gốc rất rộng, có thể cắt mất biển ở hai mép. Kích thước và batch size phải được thử trên GPU thực tế.

Baseline này trả lời câu hỏi: với dữ liệu hiện có, chỉ toàn cảnh đã phân loại được đến đâu? Đây cũng là hệ thống tối thiểu dùng được nếu nhánh vật thể không giúp cải thiện.

### Bước B — phát hiện và biểu diễn biển báo

Dùng **YOLO11n** để bắt đầu; nâng lên bản small chỉ khi validation cho thấy cần thiết. [Tài liệu YOLO11](https://docs.ultralytics.com/models/yolo11) có hỗ trợ detection và custom training. Detector đầu ra box của lớp `traffic_sign`, tách biệt với 124 nhãn quốc gia/vùng lãnh thổ.

Không gán ngay các lớp `sign_US`, `sign_Japan` cho những biển có hình thức dùng chung. Không giả định detector COCO mặc định nhận ra mọi loại biển: danh mục [COCO chính thức trong Ultralytics](https://docs.ultralytics.com/datasets/detect/coco) có `stop sign` và `traffic light`, nhưng không có một lớp tổng quát bao phủ mọi biển giao thông và cũng không có lớp vạch đường/cọc tiêu tổng quát.

Vì vậy cần bổ sung bounding box bằng CVAT hoặc Label Studio. Trọng số pretrained là điểm khởi đầu; có thể tham khảo [Mapillary Traffic Sign Dataset](https://arxiv.org/abs/1909.04422) để học detection biển tổng quát rồi thích nghi trên dữ liệu nhóm, nếu việc chuẩn bị dữ liệu ngoài không làm chậm tiến độ.

Mỗi ảnh có thể có 0, 1 hoặc nhiều biển. Crop từ ảnh gốc đã xử lý giao diện, giữ một ít ngữ cảnh xung quanh và mã hóa bằng một CNN. Tổng hợp các crop ở **cấp ảnh**, ví dụ mean pooling có mask, rồi train classifier bằng nhãn quốc gia của ảnh. Không cần ép từng crop biển dùng chung phải tự phân biệt được quốc gia.

### Bước C — nhánh vạch đường

Bản đầu dùng ROI mặt đường gần phía dưới ảnh, loại vùng UI và các vùng không hợp lệ. Trích tỷ lệ vùng màu trắng/vàng, mật độ biên, hướng đoạn thẳng và chỉ số cấu trúc liên tục/đứt đoạn. Dùng OpenCV: chuyển không gian màu, threshold, morphology, Canny và Hough. Các ngưỡng học/chọn trên train và validation.

Đây là nơi thể hiện rõ kiến thức xử lý ảnh truyền thống của CS406. Cần kiểm tra ảnh có bóng đổ, đường đất, vạch mờ hoặc góc nhìn lệch. ROI cố định chỉ là xấp xỉ; nếu không có mặt đường đáng tin thì trả cờ “không có đặc trưng hợp lệ”. Chưa cần huấn luyện thêm một mô hình lane segmentation trong phạm vi chính.

Không gọi kết quả Hough là nhãn vạch đường chuẩn hoặc coi mọi vùng màu vàng là vạch đường. Đánh giá ảnh minh họa và đo tác động lên phân loại cuối.

### Bước D — kết hợp

Bản dễ triển khai:

`g = đặc trưng toàn cảnh`

`s = đặc trưng gộp từ các crop biển báo`

`r = vector đặc trưng vùng đường`

`v = cờ có/không có thông tin hợp lệ ở từng nhánh`

`p(country | image) = softmax(MLP(concat(g, s, r, v)))`

Ban đầu đóng băng các encoder, cache đặc trưng và train MLP nhỏ. Sau đó mới cân nhắc fine-tune khối cuối nếu còn thời gian. Dùng vector rỗng cùng cờ thiếu dữ liệu cho ảnh không có biển; thiết kế fallback dùng mô hình toàn cảnh khi các nhánh cục bộ không có thông tin.

Việc crop giúp giữ chi tiết vật thể nhỏ đã mất khi thu nhỏ toàn ảnh. Tuy nhiên, **fusion là một giả thuyết cần kiểm chứng**, không có bảo đảm rằng thêm detector hoặc đặc trưng thủ công sẽ làm F1 tăng.

### Baseline tham khảo bổ sung

Có thể chạy [StreetCLIP](https://huggingface.co/geolocal/StreetCLIP) zero-shot với danh sách 124 nhãn, hoặc đóng băng encoder và train linear classifier. Với các vùng lãnh thổ, cần ghi lại rõ cách đặt prompt và tên nhãn. Model card cho biết đây là mô hình dành cho ảnh đường phố và hỗ trợ geolocation zero-shot. Nó phù hợp làm mốc tham khảo; không nên thay toàn bộ đồ án bằng việc gọi mô hình có sẵn.

Nếu dùng pretrained model, ghi rõ nguồn và việc không xác minh được sự giao nhau giữa dữ liệu pretraining và dataset hiện tại. Kết quả tham khảo không thay thế kiểm tra trên dữ liệu khác nguồn.

## 5. Chuẩn bị dữ liệu và nhãn

### Pilot trong 1–2 tuần đầu

Khảo sát khoảng **300–350 ảnh**, ưu tiên phủ nhiều nhãn và nhiều loại cảnh; lớp chỉ có 1–2 ảnh dùng số ảnh hiện có. Ghi cờ: có biển rõ, có vạch rõ, có cọc tiêu, cảnh đô thị/nông thôn, UI dạng nào, vật thể quá nhỏ hoặc bị che. Những ảnh dùng để điều chỉnh phương pháp thuộc phần phát triển, không đưa vào test cuối. Đây là khảo sát để chốt công sức, không phải bộ ảnh được chọn chỉ vì mô hình dự đoán đúng.

Theo dõi tỷ lệ ảnh có dấu hiệu ở từng quốc gia, số instance nhìn thấy và kích thước crop. Nếu biển xuất hiện ít thì giữ nhánh toàn cảnh là chính, đưa nhóm “ảnh có biển” vào phân tích riêng. Không bỏ hết ảnh không có biển khỏi benchmark rồi vẫn tuyên bố giải quyết ảnh đường phố nói chung.

Ngân sách gán nhãn dự kiến **1.000–1.500 ảnh** cho detector, điều chỉnh sau pilot. Chọn phủ các kiểu biển, môi trường và nhóm địa lý trong phạm vi cuối; không mặc định một lượng bằng nhau cho mọi nhãn có rất ít ảnh. Có thể hướng đến khoảng 1.000 ảnh train, 200 ảnh validation và 300 ảnh test có nhãn box; các ảnh phải thuộc đúng tập gốc tương ứng. Đây là mục tiêu công việc, không bảo đảm số instance đủ trước khi khảo sát. Nếu chưa đại diện đủ miền dữ liệu, công bố giới hạn đó khi đánh giá detector toàn phạm vi.

Trên tập train có thể tăng tỷ lệ ảnh có biển để detector học được, đồng thời giữ ảnh âm tính. Tập đánh giá nên được lấy đại diện, có cả ảnh không có biển. Với tập kiểm tra chọn riêng toàn ảnh có biển, phải báo cáo rõ đây là một tập con.

### Quy tắc gán nhãn

- Lớp chính `traffic_sign`: biển giao thông và bảng chỉ hướng dành cho giao thông; không tính biển quảng cáo cửa hàng.
- Khoanh đủ biển nhìn thấy theo cùng một quy ước. Quy định riêng biển quay mặt sau, biển bị cắt và quá nhỏ để nhận biết; thống nhất cờ ignore khi cần.
- Có ảnh không chứa vật thể; không coi ảnh chưa được kiểm tra là ảnh âm tính.
- Nếu detector gợi ý box thì người gán nhãn phải sửa và tìm cả biển bị bỏ sót.
- Hai thành viên gán thử cùng một lô nhỏ để thống nhất; kiểm tra chéo tối thiểu khoảng 10–20% số ảnh.
- Tất cả crop, mask và phiên bản tăng cường của một ảnh phải theo cùng split với ảnh gốc.

### Chia tập và chống rò rỉ

1. Tạo manifest có đường dẫn, nhãn ảnh, kích thước, hash và cột `group_id` nếu xác định được nhóm.
2. Loại/gom ảnh trùng byte; tìm gần trùng bằng perceptual hash hoặc embedding và kiểm tra thủ công các cặp nghi ngờ.
3. Nếu có bằng chứng cùng panorama/địa điểm/chuỗi ảnh, đưa cả nhóm vào cùng một split. Similarity chỉ hỗ trợ phát hiện ứng viên, không chứng minh vị trí địa lý.
4. Với lớp đủ ảnh và nhóm độc lập, chia train/validation/test khoảng **70/15/15**, ưu tiên tách nhóm. Không ép tỷ lệ này cho mọi lớp. Nhãn chỉ có 1 ảnh có thể giữ ở train và gắn cờ không có đánh giá test; các nhãn rất ít ảnh cần phân bổ riêng, không bắt buộc xuất hiện ở cả ba tập. Công bố số mẫu từng split cho từng nhãn, cố định seed và lưu manifest.
5. Chỉ tăng cường dữ liệu sau chia tập. Lấy mẫu cân bằng hoặc tính trọng số lớp từ tập train.
6. Cố định test trước chọn mô hình; chọn ngưỡng, kích thước ảnh và trọng số fusion trên validation.

Tên `canvas_...` không được tự diễn giải thành GPS hoặc panorama ID. Không có tọa độ thì chưa thể tuyên bố chia tập độc lập theo khoảng cách địa lý. Ngay cả sau kiểm tra gần trùng, phải nêu giới hạn này trong báo cáo.

### Tiền xử lý và augmentation

- Che minimap, bảng điểm, nút giao diện và mũi tên điều hướng bằng mask nhất quán, không phụ thuộc nhãn quốc gia. Kiểm tra các tỷ lệ khung hình khác nhau.
- Không tự điền thêm nội dung địa lý vào vùng bị che. Thử nghiệm tác động của phần xe/camera ở đáy ảnh nếu mục tiêu là học dấu hiệu môi trường.
- Giữ tỷ lệ ảnh và tránh crop bỏ hết dấu hiệu; có thể làm nhiều độ phân giải toàn cảnh/crop.
- **Không lật ngang mặc định:** có thể đảo chữ, chiều giao thông và cấu trúc dấu hiệu. Không lật dọc.
- Chỉ dùng biến đổi sáng/màu nhẹ; đổi màu quá mạnh làm mất thông tin màu biển và màu vạch.
- Để xử lý lệch lớp, thử **balanced sampler hoặc weighted cross-entropy** trước; không cộng dồn cả hai một cách máy móc.

## 6. Đánh giá để bảo vệ được trước giảng viên

### Các câu hỏi thực nghiệm

1. Toàn cảnh đã đủ chưa, thêm vùng biển báo có giúp không?
2. Hình thức crop có ích hơn chỉ đếm loại vật thể không?
3. Đặc trưng vạch đường có đóng góp thêm sau khi đã có toàn cảnh và biển báo không?
4. Hệ thống hoạt động thế nào khi không có biển hoặc vạch, và ở các cặp quốc gia dễ nhầm?
5. Hiệu quả có giữ được trên ảnh khác nguồn không?

### Bộ thí nghiệm tối thiểu

| Mã | Thành phần | Mục đích |
|---|---|---|
| E0 | Luôn dự đoán lớp nhiều nhất | Mốc lệch lớp |
| E1 | EfficientNet toàn cảnh, 124 đầu ra | Baseline toàn phạm vi |
| E2 | Thống kê số lượng/loại vật thể → classifier nhỏ | Kiểm tra ý tưởng chỉ dùng object count |
| E3 | Toàn cảnh + embedding crop biển | Đo đóng góp của appearance cục bộ |
| E4 | Toàn cảnh + đặc trưng vạch đường | Tách tác động của nhánh xử lý ảnh |
| E5 | Toàn cảnh + crop biển + vạch đường | Hệ thống kết hợp |
| E6, tùy chọn | StreetCLIP zero-shot/linear probe | Mốc tham khảo pretrained chuyên miền |

Các mô hình phải dùng cùng split, tiền xử lý UI và nhãn. Khi so E1/E3/E5, giữ encoder và ngân sách huấn luyện tương đương để tránh quy toàn bộ lợi ích của một backbone lớn hơn cho việc thêm dấu hiệu.

### Chỉ số cần báo cáo

- **Macro-F1 là chỉ số chính**, kèm top-1/top-3/top-5 accuracy, recall/F1 từng nhãn và confusion matrix. Ghi rõ tập nhãn lấy trung bình, số mẫu test từng lớp, số lớp có/không có test và tỷ lệ bao phủ nhãn.
- Báo cáo theo các nhóm số ảnh gốc 1–19, 20–99, 100–499 và từ 500. Không biến lớp không có test thành bằng chứng thành công hoặc thất bại bằng cách tự gán F1. Nếu thư viện tính thêm metric trên danh sách 124 lớp, phải ghi rõ quy ước cho lớp không có hỗ trợ; metric này không thay thế đánh giá độc lập.
- Trong toàn bộ dữ liệu, Mỹ chiếm khoảng **24,03%** trước lọc. Mốc luôn đoán Mỹ trên test phải tính từ phân phối test thực tế; accuracy đơn lẻ không đủ. Các nhóm có nhiều ảnh có thể chi phối accuracy dù nhiều nhãn hiếm không được nhận ra.
- Detector: mAP@0.5:0.95, precision/recall; xem riêng vật thể nhỏ và số ảnh không phát hiện được dấu hiệu.
- Báo cáo tỷ lệ ảnh có crop hợp lệ, kết quả trên nhóm có/không có biển, có/không có vạch và nhóm đô thị/nông thôn nếu có nhãn phụ.
- Đo thời gian mỗi ảnh trên đúng phần cứng sử dụng, gồm tiền xử lý, detection và classification; không chỉ đo riêng MLP.
- Với các phương án cuối, chạy khoảng 3 seed. Nếu đánh giá chênh lệch nhỏ, dùng khoảng tin cậy bằng bootstrap ghép cặp trên cùng ảnh, hoặc theo nhóm khi có `group_id`.

Nên dành thêm một tập **300–500 ảnh khác nguồn** nếu đủ nguồn lực, xác định trước danh sách nhãn mà tập này đại diện. Quy mô này không đủ để đánh giá tin cậy từng lớp trong toàn bộ 124 nhãn. Có thể tham khảo phần dữ liệu phù hợp từ [OSV-5M](https://openaccess.thecvf.com/content/CVPR2024/html/Astruc_OpenStreetView-5M_The_Many_Roads_to_Global_Visual_Geolocation_CVPR_2024_paper.html). Kết quả chuyển miền phải được báo cáo riêng, với số lớp và mẫu tương ứng; không trộn vào test chính để che giấu mức giảm hiệu quả.

### Giải thích dự đoán

Grad-CAM và box detector có thể giúp người xem hiểu mô hình, nhưng một vùng được tô sáng chưa chứng minh đó là nguyên nhân dự đoán. Có thể kiểm tra che vùng biển và so với che vùng ngẫu nhiên cùng diện tích; ghi nhận thay đổi điểm dự đoán và accuracy. Phép che cũng có thể tạo ảnh khác phân phối nên cần diễn giải thận trọng.

Không viết lời giải thích dạng “do biển báo nên chắc chắn là Nhật” chỉ vì có box. Hiển thị rõ phần nào là vật thể được phát hiện, phần nào là điểm của nhánh cục bộ, và phần nào là kết luận kết hợp.

### Tiêu chí hoàn thành

- Có manifest tái lập và test cố định, không lẫn crop/ảnh cùng nhóm giữa các tập đã nhận diện.
- Baseline và hệ thống kết hợp chạy được trên ảnh chưa dùng để train; có số liệu thật cho từng nhánh.
- Có detector được đánh giá bằng nhãn box do người kiểm tra.
- Có thực nghiệm loại bỏ từng thành phần và phân tích lỗi, kể cả khi fusion không vượt baseline.
- Có demo sử dụng đúng checkpoint và preprocessing đã đánh giá.

Chưa đặt một con số “chắc chắn đạt 90%”. Có thể đặt mục tiêu nội bộ vượt baseline về macro-F1, nhưng kết luận phải đi theo số liệu thật. Phát hiện rằng một nhóm dấu hiệu không giúp trong điều kiện dữ liệu hiện tại cũng là kết quả có giá trị nếu thí nghiệm chặt chẽ.

## 7. Demo và giới hạn tuyên bố

Demo tối thiểu bằng Streamlit hoặc Gradio: tải ảnh → hiển thị vùng UI được xử lý → box/crop biển → vùng và đặc trưng vạch đường → top-3/top-5 nhãn → điểm của nhánh toàn cảnh và hệ thống kết hợp. Ghi rõ danh sách lớp của checkpoint đang dùng.

Thử nghiệm khởi đầu là bài toán **closed-set với 124 nhãn quốc gia/vùng lãnh thổ**. Số nhãn có thể dự đoán không đồng nghĩa tất cả đều được đánh giá đáng tin. Một ảnh ngoài danh sách vẫn có thể bị gán vào một nhãn trong danh sách. Nếu sau này thu hẹp, cập nhật rõ phạm vi của checkpoint và benchmark. Có thể thêm thông báo “chưa đủ bằng chứng” khi điểm thấp; ngưỡng chọn trên validation. Không tuyên bố điểm softmax cao tương đương chắc chắn ảnh thuộc phạm vi.

Nếu hiển thị xác suất, có thể hiệu chỉnh trên validation bằng temperature scaling, theo [Guo và cộng sự](https://arxiv.org/abs/1706.04599). Hiệu chỉnh xác suất không tự giải quyết việc nhận biết ảnh từ quốc gia chưa học.

Không dùng khoảng cách kilomet làm metric của bộ dữ liệu hiện tại vì chưa có GPS ground truth. Chưa dự đoán tỉnh/bang hay thành phố: tên thư mục `Japan`, chẳng hạn, không cung cấp nhãn Tokyo/Osaka. Tự clustering ảnh không tạo ra nhãn khu vực hành chính có thể dùng để tuyên bố kết quả.

Nếu sau này muốn cấp khu vực, cần chuyển sang dữ liệu có tọa độ/đơn vị hành chính, định nghĩa rõ các vùng, kiểm tra số địa điểm mỗi vùng và chia tập theo địa điểm. Đây nên là giai đoạn tiếp theo.

## 8. Phân công 4 thành viên và tiến độ đến tháng 1

| Thành viên | Trách nhiệm chính | Phối hợp |
|---|---|---|
| 1 | Inventory, làm sạch, manifest, chia tập và kiểm soát rò rỉ | Kiểm tra chéo annotation |
| 2 | Detector, quy ước box, đánh giá detection, crop pipeline | Cùng gán nhãn |
| 3 | Baseline CNN, huấn luyện, fusion và cấu hình thí nghiệm | Cùng gán nhãn |
| 4 | Nhánh vạch đường, đo metric, demo và tổng hợp kết quả | Cùng gán nhãn, cả nhóm cùng viết báo cáo |

Không để một người gán toàn bộ nhãn hoặc một người đến cuối mới viết báo cáo. Mỗi thành viên có thể gán khoảng 250–375 ảnh nếu chốt 1.000–1.500 ảnh, rồi đổi người kiểm tra.

| Thời gian dự kiến | Kết quả cần có |
|---|---|
| 19/10–01/11/2026 | Khảo sát 300–350 ảnh; xử lý UI; manifest và split theo lượng dữ liệu; baseline 124 đầu ra và phân tích validation; quyết định giữ/mở rộng dữ liệu/thu hẹp |
| 02/11–15/11 | Chốt phạm vi có căn cứ; nhãn detector bản đầu; cải thiện baseline và detector đầu tiên; kiểm tra lỗi |
| 16/11–29/11 | Crop branch, đặc trưng vạch đường, fusion; kết quả validation của từng thành phần |
| 30/11–13/12 | Chốt mô hình và cấu hình; hoàn tất các ablation; đánh giá test theo kế hoạch |
| 14/12–27/12 | Kiểm tra khác nguồn, các seed cuối, phân tích lỗi, demo và bản báo cáo hoàn chỉnh |
| Từ 28/12 đến ngày báo cáo tháng 1/2027 | Dự phòng, sửa trình bày, diễn tập và đóng gói tái lập |

Hai T4 phù hợp cho kế hoạch transfer learning này, nhưng chưa đo thời gian huấn luyện. Có thể dùng một GPU cho classifier và một GPU cho detector hoặc các seed độc lập. [T4 có 16 GB mỗi GPU](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/tesla-t4/t4-tensor-core-datasheet.pdf); hai GPU không tự hợp thành một GPU 32 GB. Bắt đầu với FP16, batch nhỏ và cache embedding; chỉ thiết lập huấn luyện phân tán nếu cần.

Mốc kiểm soát: cuối tuần 2 có baseline toàn bộ nhãn, số lớp đánh giá được và kết quả theo mức dữ liệu; dùng đó để quyết định phạm vi. Cuối tuần 4 cần có detector và thống kê độ phủ dấu hiệu. Nếu detector kém vì thiếu vật thể, giảm taxonomy/thu hẹp nhánh cục bộ và hoàn thiện đánh giá. Nếu nhánh vạch đường không ổn định, giữ nó như một phương pháp được đánh giá có hạn chế. Ưu tiên hoàn thành hệ thống và phân tích trước khi thêm OCR, cột điện hoặc cấp vùng.

## 9. Tài liệu liên quan nên đọc có mục đích

1. [PIGEON, CVPR 2024](https://github.com/LukasHaas/PIGEON): tham khảo cách đặt bài toán geolocation. Repository công bố không cung cấp dữ liệu, tọa độ geocell và model weights; không nên lấy việc tái hiện toàn bộ PIGEON làm yêu cầu hoàn thành.
2. [StreetCLIP và model card](https://huggingface.co/geolocal/StreetCLIP): mốc so sánh zero-shot, không phải một lời hứa về accuracy trên tập nhóm.
3. [OpenStreetView-5M, CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/html/Astruc_OpenStreetView-5M_The_Many_Roads_to_Global_Visual_Geolocation_CVPR_2024_paper.html): tham khảo dữ liệu georeferenced và cách coi trọng tách train/test.
4. [Object-Level Explanations for Image Geolocation Models, 2026, preprint](https://arxiv.org/abs/2605.00912): liên quan trực tiếp đến kiểm tra vai trò vùng ảnh bằng insertion/deletion. Dùng để thiết kế đánh giá giải thích, không sao chép pipeline phức tạp vào scope.
5. [GeoSEAN, 2026, preprint](https://arxiv.org/abs/2607.12284): một hướng gần với phân loại quốc gia và phân tích dấu hiệu. Cần phân biệt detection dùng sau dự đoán để giải thích với detection thực sự cung cấp đặc trưng cho classifier như đề xuất của nhóm. Kết quả của nghiên cứu này không phải mục tiêu accuracy có thể chuyển trực tiếp sang dataset khác.
6. [Mapillary Traffic Sign Dataset](https://arxiv.org/abs/1909.04422): tham khảo định nghĩa bài toán detection biển giao thông ở quy mô nhiều nước.

## 10. Các tệp phân tích kèm theo

- `analysis/country_counts.csv`: số ảnh của đủ 124 nhãn.
- `analysis/dataset_inventory.json`: kiểm kê toàn bộ tệp và thống kê phân phối.
- `analysis/image_sample_audit.json`: thông tin 550 ảnh đã đọc mẫu.
- `analysis/exact_duplicates.json`: kết quả kiểm tra trùng byte.
- `analysis/sha256_manifest.csv`: hash từng tệp, hỗ trợ tái lập kiểm kê.
- `analysis/contact_sheet_1.jpg`, `contact_sheet_2.jpg`, `contact_sheet_3.jpg`: ảnh ghép khảo sát.
- `analysis/vietnam_overview.jpg`: toàn bộ 15 ảnh Việt Nam.
- `analysis/inspect_dataset.py`: script đọc dữ liệu và tạo các tệp trên; không sửa ảnh gốc. Cần Pillow >=10. Môi trường Python mặc định trên máy có Pillow 9.5 phát sinh lỗi native khi vẽ chữ, vì vậy đợt audit đã dùng Python đi kèm workspace với Pillow 12.3.

Phạm vi cập nhật: **thử 124 nhãn trước bằng baseline toàn cảnh; quyết định giữ hoặc thu hẹp dựa trên dữ liệu và validation trong 1–2 tuần đầu; giữ giới hạn nhóm dấu hiệu ở biển báo và vạch đường.** Việc thu hẹp là một phương án dự phòng có tiêu chí; không dùng test để chọn các lớp dễ và không hứa đánh giá đủ 124 lớp khi dữ liệu độc lập chưa đáp ứng.

## 11. Baseline đã triển khai

Mã nguồn ở `geobaseline/`, hướng dẫn chạy trong `README.md`, cấu hình `configs/t4x2.json` và notebook Kaggle `notebooks/kaggle_t4x2.ipynb`. Baseline hiện là EfficientNet-B0 toàn cảnh, 124 đầu ra; chưa tích hợp nhánh detector/vạch đường.

Đã giải mã và hash lại toàn bộ dữ liệu: 49.997 ảnh hợp lệ, bỏ một bản sao trùng byte, còn 49.996 ảnh trong manifest. Chia được 34.997 train / 7.497 val / 7.502 test; số nhãn có ảnh tương ứng 124 / 106 / 111. Lớp có một nhóm chỉ vào train, hai nhóm chia train/test, từ ba nhóm có cả ba tập. Mặc định mới gom trùng byte; có thể bổ sung nhóm địa điểm đã xác minh qua `--groups-csv`.

Đã kiểm tra luồng huấn luyện bằng FP16 trên RTX 4050 một GPU, chuyển từ head sang fine-tune, accumulation, resume, xuất báo cáo và dự đoán một ảnh. Các checkpoint này chỉ là smoke check. Chưa huấn luyện đầy đủ 20 epoch hoặc chạy thực tế hai T4/NCCL; giới hạn backend Windows và các kiểm tra đã thực hiện được ghi rõ trong `artifacts/verification.json`.

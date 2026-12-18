# Hướng cải thiện phân loại 124 quốc gia/vùng lãnh thổ

Ngày đối chiếu: 06/11/2026 (Asia/Bangkok). Đây là kế hoạch nghiên cứu và thí nghiệm,
chưa phải kết quả của mô hình mới. Không nộp thêm job hoặc thay đổi checkpoint trong đợt khảo sát này.

## 1. Mục tiêu cần giải quyết

Kết quả thực tế, cùng 7.502 ảnh test và checkpoint baseline cố định:

| Cấu hình | Top-1 | Macro-F1 |
|---|---:|---:|
| Baseline đánh giá lại HPC | 62,73% | 0,3312 |
| Hai nhánh phụ với hệ số cố định, trung bình 3 seed | 63,65% | 0,3375 |
| Hai nhánh phụ với gate học được, trung bình 3 seed | 64,13% | 0,3293 |

Vì vậy không kết luận rằng mọi cải tiến đều thất bại. Cấu hình có gate cải thiện Top-1 nhưng
chưa cải thiện Macro-F1. Cấu hình hệ số cố định cải thiện nhỏ cả hai.

Đối chiếu theo nhóm số ảnh duy nhất của cả dataset: nhóm 1-19 ảnh/nhãn giảm Macro-F1 từ
0,1528 xuống trung bình 0,1167 ở bản gate. Ba nhóm còn lại tăng nhẹ Macro-F1. Nhóm cực ít ảnh
chỉ có 36 ảnh test cho 24 nhãn; thay đổi vài ảnh hoặc false positive có thể ảnh hưởng mạnh
Macro-F1. Không suy ra kết luận nhân quả hoặc độ chắc chắn thống kê chỉ từ bảng này.

Nguồn số liệu lưu trong `gated_v2_evidence.json`, lấy trực tiếp từ suite
`/datastore/binhvp/phucdt/runs/gated_v2_20261105_221210`.

Mục tiêu chính tiếp theo: Macro-F1 và khả năng nhận biết lớp ít ảnh. Top-1 là mục tiêu phụ
cần theo dõi đồng thời. Giữ nguyên 124 đầu ra và báo rõ coverage của từng split.

## 2. Quyết định về hướng chính

Ưu tiên một encoder có biểu diễn mạnh hơn + classifier học từ dữ liệu lệch lớp;
sau đó xây classifier dựa trên prototype/vùng ảnh để có bằng chứng trực tiếp trong quyết định.
Chưa ưu tiên thêm tiếp các nhánh thủ công vào EfficientNet-B0.

Ba encoder đáng đối chứng:

- **StreetCLIP ViT-L/14-336**: checkpoint chuyên miền street-level geolocation.
- **SigLIP 2 ViT-B/16, đặc biệt NaFlex**: đối chứng vision-language đa ngôn ngữ,
  có biến thể giữ tỷ lệ khung hình.
- **DINOv3 ViT-B/16 LVD-1689M**: đối chứng đặc trưng thị giác và patch tokens;
  dùng DINOv2-B/14 làm phương án triển khai nếu chưa có quyền tải DINOv3.

Trước hết đóng băng encoder, cache global embeddings và train head đơn giản. Chỉ thêm
adapter/LoRA hoặc mở vài block cuối sau khi đo được lợi ích trên validation. Đây là đề xuất
khả thi về hướng triển khai trên MIG 35GB; batch/resolution phải đo VRAM khi chạy thực tế.

StreetCLIP không mặc định tốt nhất: model card công bố bộ pretraining chuyên miền từ 101
quốc gia và không gồm Ấn Độ/Trung Quốc. Không coi checkpoint này đã bao phủ đều 124 nhãn.
Không dùng DINOv3 bản satellite làm mặc định cho ảnh đường phố.

## 3. Các thí nghiệm nên làm theo thứ tự

| Mã | Thí nghiệm | Câu hỏi được giải quyết |
|---|---|---|
| E0 | Giữ baseline và toàn bộ kết quả Fusion v1/v2 | Mốc lịch sử, không ghi đè |
| E1 | Head tuyến tính/cosine trên đặc trưng EfficientNet đã cache; so CE, weighted CE, logit-adjusted loss | Tối ưu classifier có sửa được lỗi lớp ít ảnh mà không đổi ảnh/backbone? |
| E2 | Frozen StreetCLIP, SigLIP 2-B, DINOv3-B với head và protocol tương ứng đã chốt | Mức cải thiện đến từ biểu diễn mạnh hơn? |
| E3 | Encoder tốt nhất + classifier cân bằng; thử adapter nhẹ theo hướng LIFT | Có cải thiện đồng thời các nhóm lớp và tránh fine-tune quá mức? |
| E4 | Một ảnh toàn cảnh so với global + ba crop ngang hoặc đầu vào giữ tỷ lệ | Có đang làm mất chi tiết ở hai bên ảnh? |
| E5a | Global + vùng saliency; đối chứng random crop, SAM-only, saliency-only | Chọn vùng bằng XAI có lợi hơn việc chỉ cho thêm pixel? |
| E5b | Global + patch prototypes dùng trực tiếp trong tính điểm | Có thể vừa phân loại vừa giải thích bằng vùng mẫu thật? |
| E6 | Semantic road pooling hoặc OCR, mỗi lần chỉ thêm một thành phần | Tín hiệu bổ sung nào còn có ích sau encoder mới? |
| E7 | Gallery train + prototype/kNN reranking cân bằng lớp | Truy hồi có sửa các ca nhầm và cho bằng chứng kiểm tra được? |

E5a và E5b là hai nhánh nghiên cứu để so sánh, không bắt buộc ghép cả hai thành một hệ thống phức tạp.
Sau E1-E3 phải có kết quả validation trước khi đầu tư toàn bộ chi phí XAI/segmentation.

### Classifier và dữ liệu lệch lớp

- So sánh từng cơ chế: CE, weighted CE hiện tại, logit adjustment/Balanced Softmax, cosine classifier.
  Không chồng cả weighting, oversampling cực mạnh và prior correction ngay trong một cấu hình.
- Class frequencies chỉ lấy từ train. Không chọn temperature, prior strength hay threshold trên test.
- LIFT (ICML 2024) là cơ sở cho adaptation nhẹ của foundation model; TS-MOF (NeurIPS 2025)
  là đối chứng nâng cao về tách học feature và điều chỉnh classifier theo nhiều chiến lược long-tail.
- Những phương pháp này không trực tiếp bảo đảm tối ưu Macro-F1. Cần đo precision/recall/F1 từng lớp.
- Tránh lặp lại một ảnh singleton hàng trăm lần rồi coi là đã bổ sung đa dạng dữ liệu.

### Hai cách dùng XAI thực chất

**Chọn vùng bằng attribution để trích feature:** từ dự đoán top-k của teacher, tính saliency trên ảnh đã
che UI, lấy vùng có điểm cao, ghép với segmentation proposals và chọn 3-5 crop không trùng lặp quá nhiều.
Encoder mạnh mã hóa các crop; head học phối hợp global/local. Không dùng nhãn thật của val/test để
chọn class target của saliency. Giữ global branch để không làm mất thông tin ngoài vùng saliency.

Attribution của EfficientNet/ViT cần forward ảnh với feature maps/patch tokens, không thể tái tạo CAM
từ riêng vector đã global-pool trong cache. Teacher không cập nhật weights nhưng vẫn cần bật autograd
phù hợp nếu dùng phương pháp gradient. Không chạy Grad-CAM trong inference_mode rồi kỳ vọng có gradient.

**Classifier bằng patch prototypes:** học các cụm vùng thị giác từ train; score quốc gia phụ thuộc vào
mức khớp giữa patch của ảnh và các prototype. Liên kết prototype với những crop train gần nhất để người
dùng xem bằng chứng. Các prototype phải tham gia vào tính điểm thật; ảnh tham khảo tìm sau dự đoán chỉ
là minh họa nếu không ảnh hưởng score.

Điều chỉnh khi chuyển từ nhận dạng chim/xe sang geolocation: không bỏ mặc định mọi background.
Mặt đường, hàng rào, kiến trúc, cây cối và đường chân trời đều có thể mang tín hiệu. Bắt đầu bằng toàn bộ
patch ngoài UI, khống chế số prototype theo độ đa dạng ảnh train, không đặt cùng một số lớn cho singleton
và quốc gia có hàng nghìn ảnh. Không khẳng định một prototype tự động có ý nghĩa ngữ nghĩa trước khi kiểm tra.

### Đánh giá XAI

- Deletion/insertion: tác động khi bỏ/giữ vùng đã chọn.
- Random regions có cùng số lượng và diện tích; thêm SAM-only và saliency-only.
- Đo classification sau khi sử dụng vùng; faithfulness tốt hơn không tự chứng minh accuracy tăng.
- Kiểm tra thủ công vùng có phải tín hiệu địa lý hợp lý, có dính UI hoặc chỉ là một cạnh mờ.
- Attention rollout hoặc gate lớn không tự chứng minh giải thích đúng theo lớp cuối hay quan hệ nhân quả.

### Preprocessing, semantics và OCR

- Giữ tỷ lệ khung hình và kiểm tra ảnh trước/sau processor. Center crop vuông có thể bỏ phần lớn hai bên
  screenshot rộng; letterbox giữ nội dung nhưng làm chi tiết nhỏ hơn. Đối chứng global + crop ngang giúp tách hai hiệu ứng.
- Tinh chỉnh mask UI theo vị trí/thành phần giao diện thật, không mở lại minimap/score panel.
- Nếu giữ road cues, dùng segmentation để giới hạn miền đường, hoặc pool patch features theo vùng road/building/vegetation.
  Semantic mask cũng cần kiểm tra; không coi là ground truth vạch đường.
- OCR chữ nhìn thấy, nhận diện script/ngôn ngữ và độ tin cậy; chỉ dùng làm bằng chứng mềm.
  Cùng một ngôn ngữ có thể xuất hiện ở nhiều nước. Che UI trước OCR; caption/VLM không được nhận tên thư mục chứa nhãn.
- Không kỳ vọng resize/super-resolution khôi phục chắc chắn chữ thật từ crop quá mờ.
  Không dùng horizontal flip một cách mặc định khi khai thác bên lưu thông và hình học vạch đường.

## 4. Bài báo để lấy ý tưởng và giới hạn chuyển giao

| Tài liệu | Trạng thái đã đối chiếu | Dùng cho phần nào |
|---|---|---|
| [StreetCLIP](https://huggingface.co/geolocal/StreetCLIP) | Model card tác giả, paper 2023, checkpoint công khai | Encoder chuyên miền; kiểm tra giới hạn pretraining |
| [DINOv3](https://arxiv.org/abs/2508.10104) | Technical report 2025; [repo chính thức](https://github.com/facebookresearch/dinov3) | Dense/patch features; model weights cần quyền truy cập theo quy trình tác giả |
| [SigLIP 2](https://arxiv.org/abs/2502.14786) | Technical report 2025, checkpoint phát hành | Encoder ngữ nghĩa/đa ngôn ngữ và giữ tỷ lệ ảnh |
| [LIFT](https://proceedings.mlr.press/v235/shi24g.html) | ICML 2024; có code tác giả | Fine-tuning nhẹ cho long-tail |
| [TS-MOF](https://proceedings.neurips.cc/paper_files/paper/2025/hash/080f4f177c727627d0a8648c29d0802d-Abstract-Conference.html) | NeurIPS 2025; đã đọc abstract và phần mở đầu paper | Frozen features + classifier long-tail đa mục tiêu |
| [Non-parametric part prototypes](https://openaccess.thecvf.com/content/CVPR2025/html/Zhu_Interpretable_Image_Classification_via_Non-parametric_Part_Prototype_Learning_CVPR_2025_paper.html) | CVPR 2025; đã đọc phương pháp và supplement; [code](https://github.com/zijizhu/proto-non-param) | Classifier giải thích bằng prototype vùng |
| [Object-level geolocation explanations](https://arxiv.org/html/2605.00912v1) | Preprint 2026; đã đọc phương pháp và đánh giá | Saliency + segmentation; mới đánh giá ba quốc gia |
| [GeoSURGE](https://arxiv.org/html/2510.01448v2) | CVPR 2026; đã đọc phần semantic fusion | Appearance + semantic tokens; phần hierarchy gốc cần GPS |
| [Pinpoint](https://arxiv.org/html/2606.04133v1) | Preprint 2026; đã đọc retrieval/reranking | Frozen SigLIP 2 + retrieve/rerank; bản gốc cần GPS |
| [Country Guesser](https://arxiv.org/html/2406.07227v1) | Bản demo/preprint 2024; đã đọc phương pháp | OCR/ngôn ngữ/caption, không chỉ biển báo |
| [GeoSEAN](https://arxiv.org/html/2607.12284v1) | Preprint 2026; đã đọc dữ liệu/protocol | Frozen CLIP + classifier và XAI; 11 nước ASEAN, không cùng benchmark |
| [Logit adjustment](https://openreview.net/pdf?id=37nvvqkCo5) | ICLR 2021, nền tảng | Hiệu chỉnh prior lớp, có thể train hoặc post-hoc |
| [Balanced Softmax](https://proceedings.neurips.cc/paper_files/paper/2020/hash/2ba61cc3a8f44143e1f2f13b2b729ab3-Abstract.html) | NeurIPS 2020, nền tảng | Đối chứng loss cho long-tail |

Các benchmark tọa độ thường gọi ngưỡng 750 km là country-level; không tương đương accuracy nhãn
quốc gia theo biên giới của đồ án. Không so thẳng các con số này với 62-64% của nhóm.

GeoSURGE, Pinpoint và PIGEON bản nguyên gốc cần giám sát địa lý/GPS cho nhiều thành phần.
Với dataset hiện tại, chỉ tái sử dụng ý tưởng visual representation, semantic fusion hoặc
truy hồi ảnh có nhãn quốc gia. Không gán centroid quốc gia cho mọi ảnh rồi gọi là GPS thật.

## 5. Protocol quyết định và mức đầu tư

1. Chốt Macro-F1 làm metric chính; báo thêm Top-1/3/5, balanced accuracy, F1 từng nhóm lớp và coverage.
2. Giữ split hiện tại khi so baseline. Chọn hyperparameters trên validation; báo ba seed cho phương án cuối.
3. Prototype, gallery, clustering và thống kê normalization chỉ lấy từ train. Kiểm tra near-duplicates/
   ảnh cùng địa điểm giữa split trước khi dùng retrieval để không đo nhầm khả năng ghi nhớ.
4. Đừng diễn giải std giữa seed như toàn bộ độ bất định. Lớp cực ít test vẫn có variance lớn.
5. Nếu hướng đến paper về generalization, bổ sung một holdout độc lập địa điểm/nguồn khi có thể xác nhận;
   hiện chỉ kiểm chứng exact-byte dedup, chưa có chứng nhận độc lập địa lý.
6. Các lớp chỉ có 1-2 ảnh không đủ dữ liệu để kiểm chứng generalization theo quốc gia. Với nhu cầu cải thiện
   mạnh và đáng tin cậy, bổ sung có mục tiêu ảnh train/ảnh đánh giá cho các lớp này từ nguồn có vị trí xác thực.
   Báo riêng thí nghiệm dùng thêm dữ liệu, không nhập chung rồi quy toàn bộ mức tăng cho thuật toán.

Trên MIG 35GB, nên bắt đầu với frozen encoder và head/cosine/prototype nhỏ, cache embedding;
chỉ cache vùng đã chọn hoặc tính patch features theo batch, tránh lưu toàn bộ dense maps cho 50.000 ảnh ngay từ đầu.
Không hạ cấp môi trường fusion cũ để chạy repo prototype; repo tham khảo có yêu cầu phiên bản riêng,
cần port code hoặc dùng environment riêng trong `/datastore/binhvp/phucdt`.

**Ưu tiên triển khai:** E1-E3 để tìm biểu diễn/classifier tốt; E5b để xây đóng góp XAI gắn với quyết định.
E4 là đối chứng đầu vào quan trọng. OCR, semantic fusion và reranking chỉ thêm khi đo được lợi ích còn lại.

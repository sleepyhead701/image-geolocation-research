**Khảo sát Image-based Geolocation và hướng phát triển đồ án CS406**

Ngày chốt nguồn: **20/10/2026**. Đối tượng áp dụng: nhóm 4 người, Kaggle T4 × 2, ảnh GeoGuessr có **124 nhãn quốc gia/vùng lãnh thổ**, dự kiến báo cáo tháng 1/2027 theo thông tin hiện có.

Khuyến nghị của bản khảo sát: giữ bài toán phân loại 124 nhãn; xây dựng nền đặc trưng tốt, sau đó nghiên cứu **kết hợp toàn cảnh với dấu hiệu cục bộ có xét độ tin cậy**. Bổ sung **truy hồi ảnh train để hỗ trợ dự đoán** khi kết quả cho thấy hữu ích. Phần đánh giá cần kiểm tra cả mất cân bằng lớp, giao diện trò chơi và bằng chứng thị giác. Đây là các giả thuyết thực nghiệm được đề xuất cho nhóm, chưa phải kết quả đã huấn luyện hoặc khẳng định tính mới học thuật.

Danh mục đầy đủ nằm trong [DANH_MUC_PAPER.md](/F:/geoguessr/analysis/literature_2026/DANH_MUC_PAPER.md), dữ liệu tra cứu ở [papers.json](/F:/geoguessr/analysis/literature_2026/papers.json), tài liệu tham khảo ở [references.bib](/F:/geoguessr/analysis/literature_2026/references.bib).

**Phạm vi và cách khảo sát cần được hiểu rõ.**

Đã lập 55 mục duy nhất: **45 mục có năm công bố/trạng thái ghi nhận trong 2024–2026**, 10 công trình nền tảng trước 2024; tổng số này bao gồm 2 survey. Tập trung vào định vị ảnh mặt đất trên phạm vi toàn cầu, phân loại quốc gia, biểu diễn thị giác, retrieval, reasoning và đánh giá. Các bản arXiv/conference của cùng công trình được gộp khi xác định được; không đếm tên cũ và tên mới của một manuscript thành hai bài.

Đây là khảo sát rộng có tiêu chí, không phải tuyên bố bao quát mọi paper ở mọi cơ sở dữ liệu. ‘Tất cả’ các nhánh của image geolocation còn bao gồm satellite-to-ground, UAV, video, local pose estimation và các lĩnh vực rất lớn khác. Những nhánh đó không phải tác vụ chính của dataset hiện tại. Chưa thực hiện một systematic review theo PRISMA với log truy vấn/tập loại trừ đầy đủ.

Nguồn tìm kiếm gồm arXiv, CVF Open Access, proceedings NeurIPS/AAAI, ACL Anthology, trang tác giả, repository chính thức và survey để lần theo tài liệu tham khảo. Với bài được đề xuất áp dụng trực tiếp, đã đối chiếu thêm phần phương pháp/đánh giá/giới hạn liên quan khi có full text. Các mục còn lại chủ yếu được sàng lọc bằng abstract và metadata; mức đọc được ghi riêng trong danh mục. Chưa tái lập thực nghiệm của bất kỳ paper nào.

Hai điểm khởi đầu để đọc toàn cảnh là [Worldwide Image Geolocalization in the Foundation Model Era](https://www.preprints.org/manuscript/202608.1749), hiện được xem là preprint, và [Tracing Locations from Pixels](https://github.com/CJ310177/Tracing-Locations-from-Pixels). Với bài thứ hai, thông tin IPM accepted 01/10/2026 là thông báo trên repo tác giả; đợt này đọc đề cương/repo, chưa xác minh full text journal hoặc DOI. Các bảng tổng hợp chỉ được dùng để tìm paper; năm và phiên bản quan trọng được kiểm tra lại ở nguồn sơ cấp.

**Bài toán hiện tại của nhóm thuộc trường hợp nào?**

| Dạng bài toán | Đầu vào/đầu ra | Dataset hiện tại hỗ trợ đến đâu? |
|---|---|---|
| Country classification | Một ảnh → một trong 124 nhãn | Có thể huấn luyện trực tiếp bằng tên thư mục |
| Regional classification trong quốc gia | Một ảnh → tỉnh/bang/thành phố | Chưa có nhãn tương ứng |
| Worldwide GPS geolocation | Một ảnh → tọa độ | Chưa có ground-truth GPS để train/evaluate đúng nghĩa |
| Image retrieval hỗ trợ country prediction | Một ảnh → ảnh train gần nhất → điểm cho từng quốc gia | Làm được bằng nhãn quốc gia, không cần GPS |
| Cross-view geolocation | Ảnh mặt đất → ảnh vệ tinh khớp vị trí | Chưa có gallery vệ tinh ghép cặp |
| Traffic-sign detection hỗ trợ classifier | Ảnh → box biển báo → đặc trưng cục bộ | Cần thêm box hoặc dùng proposal/detector có sẵn và kiểm tra chất lượng |

Một classifier country-only có thể học biểu diễn cảnh tốt nhưng không tự sinh ra giám sát tỉnh/bang hay GPS. Muốn mở rộng độ chi tiết, cần dữ liệu có nhãn tương ứng. Không biến tên quốc gia thành một tọa độ trung tâm rồi gọi đó là GPS thật của ảnh.

**Các kết quả nghiên cứu sát với đề tài nhất.**

| Paper | Điều đáng đọc | Điều có thể mượn cho CS406 |
|---|---|---|
| [G³: Geolocation via Guidebook Grounding, Findings EMNLP 2022](https://aclanthology.org/2022.findings-emnlp.430/) | Phân loại Street View vào 90 quốc gia bằng ảnh và các câu hướng dẫn GeoGuessr | Tạo biểu diễn dấu hiệu có cấu trúc; đây là tiền lệ trực tiếp cho country classification có clue |
| [StreetCLIP, 2023](https://arxiv.org/abs/2302.00275) | Học biểu diễn chuyên miền địa lý và dùng tên/mô tả vị trí để dự đoán | Zero-shot, frozen encoder + Linear và partial fine-tuning làm đối chứng |
| [PIGEON / PIGEOTTO, CVPR 2024](https://arxiv.org/abs/2307.05845) | Phân cấp địa lý, pretraining đa nhiệm và refinement | Mượn nguyên tắc coarse-to-fine và kết hợp classifier/retrieval; tái tạo toàn hệ thống cần nhiều dữ liệu hơn |
| [OpenStreetView-5M, CVPR 2024](https://arxiv.org/abs/2404.18873) | Thiết kế benchmark và khảo sát lựa chọn mô hình | Chia tập nghiêm túc, dùng pretrained encoder, đánh giá ngoài phân phối khi có thêm dữ liệu |
| [GeoRanker, NeurIPS 2025](https://papers.nips.cc/paper_files/paper/2025/hash/19b30d80dbb996efe36fd51a702800b7-Abstract-Conference.html) | Candidate tốt có thể đã nằm trong top-k nhưng chọn/xếp hạng cuối chưa tốt | Thử reranking nhẹ trên đặc trưng; cần thay mục tiêu GPS bằng mục tiêu nhãn quốc gia khi thích nghi |
| [GeoSURGE, CVPR 2026](https://arxiv.org/abs/2510.01448) | Semantic fusion và embedding địa lý phân cấp | Cơ sở cho nhánh RGB + dấu hiệu/ngữ nghĩa; không cần sao chép toàn GPS encoder |
| [HierLoc, ICLR 2026](https://arxiv.org/abs/2601.23064) | Biểu diễn cây thực thể địa lý thay gallery ảnh rất lớn | Mượn nguyên tắc phân cấp; country → continent có thể làm bằng metadata nhãn được kiểm tra |
| [Pinpoint, 2026 preprint](https://arxiv.org/abs/2606.04133) | Retrieval + reranking đa nguồn, không dùng MLLM | Một hướng cải tiến hiệu quả để nghiên cứu bằng gallery ảnh train |
| [Where Do Vision-Language Models Fail?, EarthVision 2026](https://arxiv.org/abs/2604.16248) | Country-level evaluation trên GeoGuessr-50k | Đánh giá theo loại cảnh, chuẩn hóa tên nhãn và so sánh đúng protocol |
| [Object-Level Explanations, 2026 preprint](https://arxiv.org/abs/2605.00912) | Kiểm chứng vùng ảnh bằng deletion/insertion | Cách đánh giá liệu biển báo/vạch đường có thực sự hỗ trợ classifier |
| [GeoRC, ACL 2026](https://arxiv.org/abs/2601.21278) | Reasoning dựa trên dấu hiệu có thể kiểm chứng | Phân biệt dự đoán đúng với lý giải đúng |
| [What Does CLIP Learn?, 08/2026 preprint](https://arxiv.org/abs/2608.21761) | So sánh các mức adaptation và can thiệp vào nội dung ảnh | Thiết kế đối chứng frozen vs partial fine-tuning; đọc kỹ giới hạn chia tập |

G³ Findings EMNLP 2022 và G3 NeurIPS 2024 là **hai công trình khác nhau**. Tương tự, [GeoMetric v3](https://arxiv.org/abs/2606.08918v3), cập nhật 28/09/2026, là phiên bản mới của manuscript trước đó mang tên TransGeoCLIP; danh mục chỉ đếm một mục. Việc phân biệt phiên bản tránh dùng tên cũ, số liệu hoặc mô tả phương pháp đã thay đổi.

**Có paper dùng đúng bộ dữ liệu mà nhóm đang có.**

[Where Do Vision-Language Models Fail?](https://arxiv.org/html/2604.16248v1) mô tả GeoGuessr-50k gồm **49.997 ảnh và 124 nhãn**, phù hợp với số lượng/cấu trúc đã kiểm tra trong thư mục nhóm. Chưa có metadata nguồn tải để chứng minh tệp ảnh ở máy là đúng cùng phiên bản của tác giả.

Trong bảng đánh giá zero-shot của paper, Qwen3-VL-4B đạt **74,79% Top-1** ở chế độ sinh không bị giới hạn danh sách, và **74,69%** ở chế độ cung cấp nhãn ứng viên. Các số đo này được đánh giá trên bộ ảnh của paper, khác với supervised holdout của nhóm. Chúng là mốc tham khảo về protocol, không phải mục tiêu accuracy có thể đối chiếu trực tiếp hoặc bảo đảm đạt được.

Nhóm nên học cách phân tích ảnh đô thị/nông thôn, loại cảnh và lỗi; các nhãn cảnh do model sinh cần được kiểm tra thủ công trên một mẫu độc lập. Con số tăng khi fine-tune một tập ít quốc gia hơn cũng không chứng minh cải thiện cùng mức trên đủ 124 nhãn.

**Sự phát triển của lĩnh vực gợi ra những hướng nào?**

| Nhánh | Công trình đại diện trong corpus | Ý nghĩa đối với nhóm |
|---|---|---|
| Phân loại/phân cấp | PlaNet, CPlaNet, GeoDecoder, PIGEON, GeoToken, HierLoc | Học cùng lúc nhiều mức địa lý; giữ nhãn đầy đủ và tránh lỗi lan truyền khi hard routing |
| Đặc trưng và contrastive/retrieval | StreetCLIP, GeoCLIP, GT-Loc, GeoSURGE, Pinpoint, GeoMetric | Dữ liệu pretraining, cấu trúc đặc trưng và gallery đều quan trọng |
| Phân bố xác suất | PLONK, LocDiff | Một ảnh có thể phù hợp nhiều nơi; biểu diễn bất định cần được coi trọng |
| Reasoning bằng VLM | GeoReasoner, GaGA, GRE Suite, GLOBE, Geo-R, GeoAgent, Geo-ADAPT | Suy luận theo dấu hiệu là hướng mạnh nhưng cần dữ liệu và kiểm chứng bằng chứng |
| Retrieval/RAG/kết hợp | Img2Loc, G3 2024, GeoRanker, NAVIG, DualGeo, GeoRouter | Có thể kết hợp nhiều nguồn thông tin thay vì chỉ tăng kích thước backbone |
| Agent dùng công cụ | GeoVista, Thinking with Map, LocationAgent, SpotAgent, GeoSearch | Tăng khả năng tìm và xác minh bằng chứng; kéo theo chi phí công cụ và protocol khác |
| Benchmark/khả năng giải thích | OSV5M, GeoRC, GeoBrowse, EarthVision 2026, Object-Level Explanations | Một đồ án tốt có thể đóng góp đáng kể ở cách đánh giá và phân tích lỗi |

Các nhánh không hoàn toàn loại trừ nhau. Một hệ thống có thể dùng contrastive encoder, phân loại thô, retrieval rồi reasoning. Vì vậy không nên đọc bảng như một cuộc thi trong đó mỗi paper chỉ thuộc một ‘họ mô hình’ duy nhất. Ý nghĩa của phân nhóm ở đây là xác định phần nào nên mượn và phần nào cần thêm dữ liệu/tài nguyên.

**Hướng cải tiến 1: xác định chất lượng đặc trưng trước khi thêm nhánh phức tạp.**

Đề xuất ba hệ thống đầu tiên: EfficientNet-B0 fine-tune, ConvNeXt-Tiny fine-tune, StreetCLIP frozen + Linear. Đối với StreetCLIP, có thể thêm zero-shot làm mốc và partial fine-tuning nếu frozen readout còn hạn chế. Giữ cùng tập ảnh, nhãn và che giao diện; tiền xử lý kích thước/chuẩn hóa phải phù hợp từng checkpoint.

Nếu mở rộng thêm encoder, [SigLIP 2 Base](https://huggingface.co/google/siglip2-base-patch16-224) frozen + Linear là một lựa chọn đáng kiểm tra: phần giới hạn của Pinpoint ghi nhận backbone SigLIP 2 được đóng băng. Đây là gợi ý thử nghiệm, chưa chứng minh SigLIP 2 thắng StreetCLIP trên dataset này.

Thí nghiệm này trả lời hai câu hỏi riêng: ‘pipeline hiện tại hoạt động đến đâu?’ và ‘pretraining/encoder phù hợp hơn có giúp không?’. So sánh các checkpoint khác dữ liệu pretraining là so sánh hệ thống; chưa tách được tác động thuần túy của kiến trúc.

Paper [What Does CLIP Learn?](https://arxiv.org/abs/2608.21761) báo cáo lợi ích của adaptation trên 8 vùng Los Angeles, nhưng full text nêu cùng/gần tọa độ có mặt ở train và test. Mượn phép đối chứng và can thiệp ảnh của bài; không dùng kết quả đó làm bằng chứng về tổng quát địa lý tách biệt của classifier 124 nước.

Với các pretrained model có dữ liệu huấn luyện không công khai, ghi rõ chưa xác minh được overlap với ảnh của nhóm. Có thể tăng độ tin cậy bằng một tập ảnh ngoài nguồn được kiểm tra độc lập, khi thời gian và quyền truy cập dữ liệu cho phép.

**Hướng cải tiến 2: kết hợp toàn cảnh và dấu hiệu cục bộ có xét chất lượng — hướng chính được khuyến nghị.**

Giả thuyết của nhóm: thu nhỏ toàn ảnh làm mất chi tiết dấu hiệu nhỏ; crop từ ảnh gốc có thể giữ thông tin đó. Tuy nhiên, nhiều ảnh không có biển báo/vạch đường hoặc các nhánh đưa ra tín hiệu kém tin cậy. Vì vậy một bộ kết hợp biết thông tin có mặt và chất lượng của từng nhánh có thể tốt hơn ghép mọi đặc trưng như nhau.

```mermaid
flowchart LR
    A[Ảnh gốc đã che UI] --> G[Encoder toàn cảnh]
    A --> D[Phát hiện biển báo hoặc chọn vùng]
    D --> C[Crop từ ảnh gốc và encoder]
    A --> R[ROI đường và đặc trưng vạch sơn]
    D --> Q[Thông tin hiện diện và chất lượng]
    R --> Q
    G --> F[Kết hợp có trọng số theo ảnh]
    C --> F
    R --> F
    Q --> F
    F --> P[124 điểm dự đoán]
```

Biểu diễn có thể là `g` cho toàn cảnh, `s` cho các crop gộp theo ảnh, `r` cho đặc trưng đường và `q` cho trạng thái nhánh. Mạng nhỏ học `a = softmax(Gate(g, q))`; các đặc trưng được chiếu về cùng chiều rồi tổng hợp bằng trọng số `a`. Nhánh không có dữ liệu hợp lệ được mask trước khi chuẩn hóa trọng số. Luôn giữ được đường đi dự đoán từ toàn cảnh.

`q` có thể chứa số crop hợp lệ, kích thước crop, độ nét, tỷ lệ phần giao diện bị che, và cờ có ROI đường. Confidence detector chỉ là một tín hiệu cần hiệu chuẩn/đánh giá, không phải xác suất biển báo cung cấp bằng chứng địa lý đúng.

Ý tưởng semantic fusion được tham khảo từ [GeoSURGE](https://arxiv.org/abs/2510.01448) và [DualGeo](https://arxiv.org/abs/2604.25533); xử lý tín hiệu không đồng đều theo ảnh được gợi mở bởi [GeoRouter](https://arxiv.org/abs/2603.24376). Gate nhỏ cho các nhánh toàn cảnh/biển/vạch là **thiết kế thích nghi được đề xuất cho nhóm**, không phải tái lập nguyên các paper này.

Có hai lựa chọn triển khai. Bản ít nhãn bổ sung dùng crop theo lưới hoặc vùng được chọn từ attribution. Bản theo ý tưởng ban đầu của nhóm dùng detector `traffic_sign`, cần gán/kiểm tra bounding box. Chỉ có nhãn quốc gia vẫn có thể giám sát đầu ra cấp ảnh; không ép mỗi biển báo phải mang một nhãn ‘biển của nước X’. Biển giống nhau có thể xuất hiện ở nhiều nước.

Đối chứng cần có toàn cảnh; toàn cảnh + crop; toàn cảnh + đường; toàn cảnh + crop + đường bằng concat; và cùng các nhánh đó với gate. Để kiểm tra lợi ích đến từ cách chọn vật thể, thêm crop lưới hoặc crop ngẫu nhiên có kích thước/số lượng tương đương trên một thí nghiệm kiểm soát. Đây là phần giúp phân biệt ‘nhìn thêm pixel’ với ‘chọn dấu hiệu tốt hơn’.

**Hướng cải tiến 3: classifier có hỗ trợ truy hồi — ưu tiên thứ hai, chi phí tương đối thấp khi đã cache đặc trưng.**

Lưu embedding của **ảnh train** cùng nhãn quốc gia. Với ảnh query, tìm top-k ảnh tương tự và tổng hợp điểm theo nhãn. Có thể thử:

`p_final(c|x) = alpha * p_classifier(c|x) + (1-alpha) * p_retrieval(c|x)`.

`alpha`, `k`, temperature và cách điều chỉnh thiên lệch lớp được chọn trên validation. Dùng phân bố điểm đã chuẩn hóa phù hợp trước khi kết hợp; không cộng trực tiếp hai loại logit có thang đo khác nhau.

Đây là biến thể country-level được gợi mở bởi [GeoRanker](https://arxiv.org/abs/2505.13731), [Pinpoint](https://arxiv.org/abs/2606.04133) và [Search within Cell](https://arxiv.org/abs/2105.07645). Nó tận dụng nhãn hiện có, không cần tạo GPS giả. Nếu train có nhiều ảnh một nước, thử gallery cân bằng hoặc hiệu chỉnh prior dựa trên train; số lượng láng giềng theo nước không tự là bằng chứng công bằng.

Ví dụ, 34.997 embedding train, mỗi vector 768 chiều float32, chiếm khoảng 107,5 MB thập phân chỉ cho ma trận đặc trưng. Đây là ước lượng lưu trữ, chưa gồm model, index, nhãn và các dữ liệu khác. Chiều 768 chỉ là ví dụ cấu hình, cần lấy đúng chiều encoder thực tế.

Khi xây index validation/test, chỉ dùng ảnh train và cố định gallery. Không đưa ảnh query, ảnh val/test hoặc bản augmentation/gần trùng của chúng vào gallery. Đối với một mẫu train dùng để học reranker, cần leave-one-out và loại cùng nhóm; không cho mẫu tự truy hồi chính nó. Nếu retrieval đang dựa vào cùng panorama ở hai tập, kết quả có thể phản ánh nhớ địa điểm thay vì nhận dấu hiệu quốc gia.

Nếu làm thêm reranker, bắt đầu bằng MLP nhỏ trên embedding query/candidate và độ tương tự. Chỉ mở rộng khi đo được candidate recall đủ tốt: khi đúng quốc gia không nằm trong top-k, reranker đơn thuần không thể chọn lại nó. Phiên bản trộn classifier vẫn có thể giữ các nhãn ngoài top-k.

**Hướng cải tiến 4: biểu diễn dấu hiệu bằng văn bản hoặc khái niệm.**

Từ [Guidebook Grounding](https://aclanthology.org/2022.findings-emnlp.430/) và [Concept-Aware Alignment](https://arxiv.org/abs/2509.01910), có thể xây một ngân hàng dấu hiệu chung: màu/cấu trúc vạch, chữ viết, kiểu biển, mật độ xây dựng, thực vật và mặt đường. Ảnh được biểu diễn qua điểm tương thích với các mô tả đó, rồi classifier học liên hệ với quốc gia.

Bản khả thi là sử dụng embedding text của một model ảnh–văn bản đã có, chọn vocabulary trên train/validation và dùng một mẫu gán nhãn thủ công để đo dấu hiệu có thực sự được nhận ra. Các mô tả mang tính quốc gia phải có nguồn, ngoại lệ và mức tin cậy; không biến mẹo người chơi thành luật tuyệt đối. Nếu dùng LLM để soạn mô tả, đầu ra cần được kiểm tra, không dùng như ground truth.

Hướng này hợp với phần giải thích kết quả, nhưng vocabulary dài và nhiều prompt có thể trở thành một hệ thống cần tinh chỉnh riêng. Nên chọn nó như một mở rộng có kiểm soát, tránh làm đồng thời mọi nhánh nâng cấp.

**Hướng cải tiến 5: phân cấp địa lý và loss phù hợp dữ liệu ít.**

Một phiên bản nhẹ từ tinh thần [GeoToken](https://arxiv.org/abs/2511.01082) và [HierLoc](https://arxiv.org/abs/2601.23064) là huấn luyện thêm đầu dự đoán nhóm địa lý/continent, song song đầu 124 nhãn. Mapping quốc gia/vùng lãnh thổ phải được ghi rõ và kiểm tra. Đầu country vẫn dự đoán đủ 124 nhãn; không loại cứng cả nhóm chỉ vì bước coarse đoán sai.

Với dữ liệu hiện tại, thử loss đa nhiệm `L_country + lambda * L_coarse`, so với cùng backbone chỉ có `L_country`. Nếu không tăng Macro-F1, có thể giữ nó làm phân tích âm có giá trị. Không có nhãn GPS nên chưa thể tái lập loss theo Haversine của các paper gốc.

Nếu thử contrastive learning, có thể dùng nhãn quốc gia để xây thí nghiệm supervised contrastive, nhưng đó chỉ là một thích nghi. Hai cảnh trong cùng quốc gia lớn có thể rất khác nhau; hai cảnh ở biên giới khác nhãn có thể giống nhau. [Semivariogram hard negatives](https://arxiv.org/abs/2509.21573) dùng quan hệ không gian thật; không thể thay bằng khoảng cách giữa tên nhãn hoặc ảnh rồi gọi là cùng thuật toán. Chỉ thử hard-negative mining trên train, tránh dùng lỗi từ test để điều chỉnh.

Baseline đã có weighted loss cho mất cân bằng. Một phép so sánh loss mới cần giữ encoder/split cố định và báo cáo theo số ảnh từng lớp. Augmentation hay oversampling một ảnh duy nhất không tạo thêm địa điểm độc lập và không giải quyết được việc lớp đó không có test.

**Hướng cải tiến 6: dự đoán biết độ tin cậy và giải thích có kiểm chứng.**

[Selective Prediction](https://arxiv.org/abs/2111.11952) cho thấy cần xét khả năng ảnh có đủ thông tin để định vị. Với classifier hiện tại, có thể hiệu chuẩn điểm trên validation, khảo sát entropy/margin và vẽ risk–coverage: khi chỉ nhận dự đoán đủ chắc, giữ được bao nhiêu ảnh và sai bao nhiêu. Luôn công bố coverage; accuracy trên phần ảnh được chấp nhận không thay thế accuracy trên toàn tập.

Hiệu chuẩn có thể cải thiện độ phù hợp của xác suất mà không làm tăng Top-1. Một ngưỡng confidence cũng chưa chứng minh khả năng phát hiện ảnh ngoài 124 nhãn; kiểm tra open-set cần tập ngoài nhãn và protocol riêng.

Về bằng chứng, [Object-Level Explanations](https://arxiv.org/abs/2605.00912) đề xuất deletion/insertion trên các phần tử giống vật thể. Bài mới thử ba quốc gia, nên nó chủ yếu cung cấp cách thiết kế phép kiểm tra. Nhóm có thể che crop biển/vạch đã chọn, so với vùng ngẫu nhiên có diện tích/vị trí tương ứng, rồi đo thay đổi logit lớp đúng và tỷ lệ dự đoán đúng. Cần kiểm tra nhiều kiểu che vì phép che có thể tạo ảnh khác phân phối.

[GeoRC](https://arxiv.org/abs/2601.21278) nhấn mạnh khoảng cách giữa đoán đúng vị trí và nêu đúng bằng chứng. Demo nên hiển thị crop thực có trong ảnh và kết quả đo được; không dùng một đoạn mô tả trôi chảy làm bằng chứng rằng classifier đã dựa vào vật thể đó. Tô Grad-CAM chỉ là bước khởi đầu.

**Một số hướng hấp dẫn nhưng cần điều kiện bổ sung.**

| Hướng | Paper liên quan | Khi nào nên thực hiện? |
|---|---|---|
| Sinh GPS bằng diffusion/flow matching | [PLONK](https://github.com/nicolas-dufour/plonk), [LocDiff](https://arxiv.org/abs/2503.18142) | Có nhãn GPS và ngân sách cho tác vụ tọa độ; checkpoint có sẵn có thể dùng làm mốc riêng |
| SFT/RL cho VLM reasoning | [Geo-R](https://arxiv.org/abs/2601.00388), [GLOBE](https://arxiv.org/abs/2506.14674), [GeoAgent](https://arxiv.org/abs/2602.12617) | Có giám sát reasoning/vị trí và đo được chi phí huấn luyện; chỉ nên là phạm vi riêng |
| Agent tìm kiếm web/bản đồ | [GeoSearch](https://arxiv.org/abs/2604.25390), [Thinking with Map](https://arxiv.org/abs/2601.05432) | Muốn nghiên cứu hệ thống dùng công cụ và chấp nhận protocol online, chi phí/độ tái lập khác |
| Dự đoán thời điểm chụp cùng vị trí | [GT-Loc](https://arxiv.org/abs/2507.10473) | Có timestamp hoặc dữ liệu ngoài phù hợp |
| OCR hoặc nhận dạng chữ viết | [Country Guesser](https://arxiv.org/abs/2406.07227), Guidebook Grounding | Có đủ ảnh chữ rõ và kiểm tra OCR; phù hợp nhánh phụ theo chất lượng ảnh |
| Distillation teacher → model nhỏ | Pretrained encoder chuyên miền làm teacher | Có teacher đủ tốt trên train/val; cần kiểm tra thiên lệch lớp ít ảnh, không lấy teacher làm nhãn chuẩn |

Với T4 × 2, nên ưu tiên encoder nhỏ/vừa, AMP FP16, cache đặc trưng và huấn luyện đầu ra nhẹ trước. DDP sao chép mô hình trên mỗi GPU; hai card không tự biến thành một khối VRAM dùng chung. Cần đo batch và throughput cho từng kiến trúc. Không có kết quả đo trong bản khảo sát để cam kết thời gian train.

**Code và checkpoint phải được kiểm tra trước khi chọn paper làm nền.**

| Công trình | Tình trạng ghi nhận từ tài liệu tác giả | Hệ quả |
|---|---|---|
| [StreetCLIP](https://huggingface.co/geolocal/StreetCLIP) | Có checkpoint và ví dụ tải model | Phù hợp thử encoder/zero-shot |
| [OSV5M](https://github.com/gastruc/osv5m) | Có code và liên kết model baseline | Nguồn tham khảo tốt cho benchmark |
| [GeoCLIP](https://github.com/VicenteVivan/geo-clip) | Có hướng dẫn inference pretrained | Có thể nghiên cứu cách dùng encoder/GPS gallery |
| [PLONK](https://github.com/nicolas-dufour/plonk) | Có checkpoint nhiều dataset | Có thể khảo sát inference khi muốn đối chiếu GPS; train lại vẫn cần GPS |
| [PIGEON](https://github.com/LukasHaas/PIGEON) | README ghi không phát hành weights, geocell và dữ liệu cần thiết | Không chọn làm yêu cầu tái lập nguyên hệ thống |
| [GeoReasoner](https://github.com/lingli1996/GeoReasoner), [GLOBE](https://github.com/lingli1996/globe) | README liên kết adapter/model và dữ liệu | Cần kiểm tra kích thước, pipeline và yêu cầu trước dùng |
| [GeoRanker](https://github.com/Applied-Machine-Learning-Lab/GeoRanker) | README có checkpoint LoRA và retrieval index | Có tài nguyên; chi phí cả hệ thống cần được tính |
| [GeoToken](https://github.com/NNargesNN/GeoToken) | README còn các phần Will be updated | Chưa xác nhận tái lập trọn pipeline |
| [Pinpoint](https://arxiv.org/html/2606.04133v1) | Full text nêu không công khai trained weights | Học thiết kế retrieval/reranking; không hứa tải model hoàn chỉnh |
| GeoSURGE, HierLoc và các mục chưa audit repo | Đã kiểm tra paper; chưa xác minh bộ code/checkpoint dùng ngay | Cần một bước kiểm tra tài nguyên trước khi chọn tái lập |

Những kiểm tra trên xác nhận tài liệu và link được tác giả cung cấp, không xác nhận đã tải mọi checkpoint hoặc thực thi mã. Danh mục đầy đủ ghi riêng các trường hợp chưa xác minh.

**Thiết kế thực nghiệm phù hợp đồ án.**

Trước hết giữ nguyên manifest hiện có: 49.996 ảnh sau loại trùng byte, train 34.997, validation 7.497, test 7.502; đầu ra luôn có 124 nhãn. Val có ảnh của 106 nhãn, test có 111 nhãn. Các con số này lấy từ [verification.json](/F:/geoguessr/artifacts/verification.json); chúng không xác nhận các địa điểm giữa hai tập đã độc lập.

Nếu làm kiểm tra gần trùng và tạo group mới, lưu thành phiên bản manifest mới và chạy lại các model cần so sánh trên phiên bản đó. Không so số đo từ hai split rồi quy thay đổi cho phương pháp. Metadata hiện có chưa cho phép khẳng định geographic separation như OSV5M. Có thể rà ứng viên gần trùng bằng embedding/pHash và xác minh thủ công; feature similarity một mình chưa chứng minh cùng địa điểm.

| Thí nghiệm | Thay đổi được đo | Câu hỏi |
|---|---|---|
| B0 | EfficientNet-B0 hiện tại | Mốc supervised của nhóm là bao nhiêu? |
| B1 | ConvNeXt-Tiny, cùng protocol dữ liệu | Một CNN khác có giúp không? |
| B2 | StreetCLIP frozen + Linear | Pretraining chuyên miền có hữu ích không? |
| B3, nếu cần | StreetCLIP partial adaptation so với frozen | Cần điều chỉnh encoder đến mức nào? |
| A0 | Encoder được chọn, chỉ toàn cảnh | Mốc cố định cho thí nghiệm thêm dấu hiệu |
| A1 | A0 + crop biển/vùng chọn | Chi tiết cục bộ có cải thiện không? |
| A2 | A0 + đặc trưng đường | Xử lý ảnh truyền thống có thêm giá trị không? |
| A3 | A0 + crop + đường, concat/MLP | Kết hợp thông thường đạt đến đâu? |
| A4 | Cùng các nhánh A3, thêm gate có mask | Biết chất lượng/thiếu nhánh có giúp không? |
| C0, đối chứng chọn vùng | Crop lưới/ngẫu nhiên được kiểm soát | Detector chọn dấu hiệu có tốt hơn việc tăng số crop không? |
| R0, mở rộng | Hệ thống đã chọn + train-only retrieval | Truy hồi hỗ trợ được lớp nào và tốn bao nhiêu? |

Không bắt buộc chạy mọi cấu hình nếu ngân sách hạn chế. Bộ so sánh backbone dùng để chọn nền trên validation; phần ablation nhánh dấu hiệu cần giữ cố định nền đó. Ưu tiên B0/B1/B2 rồi A0–A4; B3, C0 và R0 được chọn theo câu hỏi còn chưa rõ. Nếu tuyên bố detector chọn dấu hiệu tốt hơn, C0 trở thành đối chứng cần thiết.

Chọn siêu tham số và cấu hình bằng validation; khóa các hệ thống cuối trước khi đánh giá test. Báo cáo Macro-F1 trên tập nhãn có support, Top-1/3/5, từng lớp và các nhóm theo số ảnh train. Các nhóm lượng ảnh được xác định từ train, không từ lượng ảnh test. Có thể thêm bảng mô tả số ảnh gốc nhưng ghi rõ khác biệt. Với lớp chỉ có vài mẫu test, công bố support và độ bất định; bootstrap theo nhóm độc lập khi có group phù hợp, tránh diễn giải khoảng tin cậy nhỏ từ ảnh tương quan.

Đo thêm thời gian inference toàn pipeline, peak VRAM và chi phí lưu gallery. Với calibration, báo cáo NLL/ECE và risk–coverage; không gộp score này vào một accuracy duy nhất. Với detector, dùng một tập box độc lập để đánh giá detection; nếu có pseudo-label thì phải tách khỏi nhãn kiểm chứng thủ công.

Thiết kế tập đánh giá ngoài nguồn là một phần mở rộng có giá trị: lấy một subset OSV5M hoặc nguồn ảnh hợp lệ khác, ánh xạ quốc gia/vùng lãnh thổ cẩn thận, giữ riêng và ghi rõ danh sách nhãn giao nhau. Kết quả subset ít nhãn phải được trình bày như benchmark khác. Pretraining overlap chưa được xác minh nên không gọi đây là tập chưa từng được model nhìn thấy nếu thiếu chứng cứ.

**Các bẫy khi đọc và so sánh paper.**

1. Acc@750 km thường được đặt tên gần nghĩa ‘country scale’, nhưng không phải đúng quốc gia theo biên giới. Cùng quốc gia có thể cách nhau hàng nghìn km; khác quốc gia có thể cách vài km.
2. Country Top-1 trên đủ dataset khác supervised Top-1 trên holdout; zero-shot và fine-tuned là hai điều kiện cần ghi rõ.
3. ‘Zero-shot’ có thể chỉ việc không train trên benchmark đích; mô hình vẫn có pretraining rất lớn hoặc dùng gallery bên ngoài.
4. Paper có ảnh street-view không đồng nghĩa cùng phân phối với ảnh chụp giao diện GeoGuessr. Phải kiểm tra UI, độ phân giải và cách crop.
5. Một model lớn hơn hoặc có bảng SOTA chưa chắc phù hợp nhất với dữ liệu nhóm. So dữ liệu, split, gallery, nguồn ngoài và điều kiện inference trước số đo.
6. Semantic segmentation dùng checkpoint pretrained không bắt buộc nhóm tự gán mask để chạy inference; tuy nhiên muốn đo chất lượng segmentation trên miền này cần nhãn kiểm chứng phù hợp.
7. Không chuyển các nhãn suy luận/scene do VLM tạo thành ground truth mà không kiểm tra. Một lời giải thích sai có thể nghe hợp lý.
8. Không loại các lớp khó hoặc chọn cấu hình từ test rồi báo là cải tiến cùng bài toán. Khi thu hẹp nhãn, tạo benchmark riêng.

**Phân công thực tế và sản phẩm cần có.**

| Thành viên | Trọng tâm | Sản phẩm có thể kiểm tra |
|---|---|---|
| 1 | Dữ liệu, near-duplicate/group audit, nhãn bổ sung | Manifest có phiên bản, quy trình nhãn và subset kiểm chứng |
| 2 | Baseline và encoder/adaptation | Checkpoint, config, đường học và bảng validation |
| 3 | Crop biển, ROI đường, đặc trưng xử lý ảnh | Detector/feature extractor, ví dụ lỗi và kết quả nhánh |
| 4 | Fusion/retrieval, ablation và demo | Bảng đối chứng, pipeline inference và phân tích bằng chứng |

Mỗi người cùng tham gia kiểm tra nhãn; phân công không thay thế kiểm tra chéo. Một vòng thử phải có câu hỏi, cấu hình cố định, log, kết quả và kết luận cả khi không tăng điểm. Nhóm nên dành thời gian cuối để hoàn thiện đánh giá, báo cáo và demo thay vì tiếp tục thêm nhiều model.

Tên đề tài có thể dùng: **Phân loại quốc gia từ ảnh đường phố bằng kết hợp ngữ cảnh toàn cảnh và dấu hiệu giao thông có xét độ tin cậy**. Nếu retrieval trở thành đóng góp chính, điều chỉnh tên thành **Phân loại quốc gia từ ảnh đường phố bằng kết hợp dấu hiệu thị giác và truy hồi ảnh tham chiếu**.

Phần đóng góp nên được viết cụ thể: thiết kế phương pháp kết hợp cho nhánh có/không có dấu hiệu; đánh giá trên dữ liệu mất cân bằng; đối chứng vai trò crop/vạch; kiểm tra ảnh giao diện và mức bằng chứng. Chưa có cơ sở tuyên bố là phương pháp đầu tiên hoặc SOTA toàn cầu. Một kết quả không tăng Macro-F1 nhưng chỉ ra dấu hiệu nào có ích, ở điều kiện nào và vì sao thất bại vẫn là kết quả thực nghiệm có giá trị cho đồ án.

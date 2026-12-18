**Danh mục paper Image-based Geolocation — kiểm tra đến 20/10/2026**

Có 55 mục duy nhất; 45 mục có năm công bố/trạng thái ghi nhận trong 2024–2026. Bao gồm 2 survey và các bài nền tảng trước 2024. Phiên bản arXiv và conference được gộp khi xác định cùng công trình.

Đây là danh mục phục vụ đề tài ảnh đường phố → 124 quốc gia/vùng lãnh thổ. Mức phù hợp là đánh giá của người khảo sát cho CS406, không phải thứ hạng accuracy. ‘Dùng ngay’ nghĩa là có thể áp dụng ý tưởng với nhãn hiện có, không đồng nghĩa tải nguyên mô hình là chạy được.

Năm trong bảng là năm venue khi đã đối chiếu; BibTeX arXiv dùng năm nộp đầu tiên và ghi venue trong note. ‘Chưa xác minh’ không có nghĩa là tài nguyên không tồn tại. Không có paper nào được tái huấn luyện trong đợt khảo sát này.

**Nhóm Phân loại/phân cấp.**

| ID | Paper và nguồn sơ cấp | Năm / trạng thái | Ý tưởng chính trong nguồn | Điều kiện của phương pháp gốc | Áp dụng cho nhóm |
|---|---|---|---|---|---|
| P01 | [PlaNet: PlaNet - Photo Geolocation with Convolutional Neural Networks](https://arxiv.org/abs/1602.05314) | ECCV 2016 | Biến định vị toàn cầu thành phân loại các ô địa lý thích nghi với mật độ dữ liệu. | Ảnh có GPS để tạo geocell. | Nền tảng |
| P02 | [CPlaNet: CPlaNet: Enhancing Image Geolocalization by Combinatorial Partitioning of Maps](https://arxiv.org/abs/1808.02130) | ECCV 2018 | Kết hợp nhiều cách chia bản đồ để đạt độ phân giải cao mà mỗi bộ phân loại vẫn có đủ mẫu. | GPS và nhiều phân hoạch bản đồ. | Nền tảng |
| P04 | [G³ Guidebook Grounding (2022): G3: Geolocation via Guidebook Grounding](https://aclanthology.org/2022.findings-emnlp.430/) | Findings of EMNLP 2022 | Kết hợp biểu diễn ảnh với các câu hướng dẫn GeoGuessr; tác vụ phân loại 90 quốc gia. | Nhãn quốc gia và guidebook; attention vào clue được giám sát yếu theo quốc gia. | Dùng ngay |
| P05 | [Interpretable Semantic Photo Geolocation: Interpretable Semantic Photo Geolocation](https://arxiv.org/abs/2104.14995) | WACV 2022 | Dùng phân hoạch có ý nghĩa địa lý và phân tích vai trò của các khái niệm thị giác. | GPS, phân hoạch, tín hiệu ngữ nghĩa. | Điều chỉnh |
| P08 | [GeoDecoder / GWS15k: Where We Are and What We're Looking At: Query Based Worldwide Image Geo-localization Using Hierarchies and Scenes](https://arxiv.org/abs/2303.04249) | CVPR 2023 | Dùng query riêng theo mức địa lý và cảnh; giới thiệu benchmark ảnh đường phố GWS15k. | GPS và phân cấp địa lý/cảnh. | Điều chỉnh |
| P12 | [Country Guesser: Which Country Is This? Automatic Country Ranking of Street View Photos](https://arxiv.org/abs/2406.07227) | arXiv; bài demonstration | Xếp hạng quốc gia từ ảnh Street View bằng tín hiệu thị giác và thông tin văn bản. | Nhãn quốc gia; nhánh văn bản cần trích xuất/tri thức liên quan. | Dùng ngay |
| P13 | [PIGEON / PIGEOTTO: PIGEON: Predicting Image Geolocations](https://arxiv.org/abs/2307.05845) | CVPR 2024 | Kết hợp semantic geocell, pretraining đa nhiệm, loss theo khoảng cách và refinement bằng retrieval. | GPS, geocell và dữ liệu quy mô lớn. | Tham khảo |
| P21 | [GeoToken: GeoToken: Hierarchical Geolocalization of Images via Next Token Prediction](https://arxiv.org/abs/2511.01082) | ICDM 2025 | Dự đoán chuỗi token S2 từ thô đến tinh; thử nhiều đường đi và chiến lược chọn ứng viên. | GPS để tạo token S2 và dữ liệu huấn luyện tương ứng. | Điều chỉnh |
| P42 | [HierLoc: HierLoc: Hyperbolic Entity Embeddings for Hierarchical Visual Geolocation](https://arxiv.org/abs/2601.23064) | ICLR 2026 | Căn chỉnh ảnh với cây thực thể địa lý trong không gian hyperbolic thay vì gallery ảnh rất lớn. | GPS, thực thể quốc gia/vùng/thành phố và cây phân cấp. | Điều chỉnh |

**Nhóm Đặc trưng/truy hồi.**

| ID | Paper và nguồn sơ cấp | Năm / trạng thái | Ý tưởng chính trong nguồn | Điều kiện của phương pháp gốc | Áp dụng cho nhóm |
|---|---|---|---|---|---|
| P03 | [Search within Cell / EfficientNet + contrastive: Leveraging EfficientNet and Contrastive Learning for Accurate Global-scale Location Estimation](https://arxiv.org/abs/2105.07645) | ICMR 2021 | Kết hợp phân loại geocell bằng EfficientNet với truy hồi ảnh và tổng hợp vị trí. | GPS, geocell, gallery ảnh. | Điều chỉnh |
| P06 | [TransLocator: Where in the World is this Image? Transformer-based Geo-localization in the Wild](https://arxiv.org/abs/2204.13861) | ECCV 2022 | Transformer hai nhánh kết hợp RGB với bản đồ semantic segmentation và học thêm loại cảnh. | GPS, semantic map và giám sát loại cảnh. | Điều chỉnh |
| P09 | [GeoCLIP: GeoCLIP: Clip-Inspired Alignment between Locations and Images for Effective Worldwide Geo-localization](https://arxiv.org/abs/2309.16020) | NeurIPS 2023 | Căn chỉnh ảnh với biểu diễn tọa độ GPS trong cùng không gian đặc trưng. | Cặp ảnh–GPS khi huấn luyện bản gốc. | Điều chỉnh |
| P10 | [StreetCLIP: Learning Generalized Zero-Shot Learners for Open-Domain Image Geolocalization](https://arxiv.org/abs/2302.00275) | arXiv; có checkpoint chuyên miền | Pretraining chuyên miền địa lý bằng caption tổng hợp; hỗ trợ phân loại vị trí qua mô tả văn bản. | Pretraining gốc cần vị trí; dùng checkpoint không cần GPS của nhóm. | Dùng ngay |
| P30 | [Concept-Aware Image–GPS Alignment: Towards Interpretable Geo-localization: a Concept-Aware Global Image-GPS Alignment Framework](https://arxiv.org/abs/2509.01910) | arXiv; chưa xác minh venue | Chiếu ảnh và vị trí vào ngân hàng khái niệm địa lý để tăng khả năng diễn giải. | Ảnh–GPS, ngân hàng khái niệm và loss căn chỉnh. | Điều chỉnh |
| P31 | [GT-Loc: GT-Loc: Unifying When and Where in Images Through a Joint Embedding Space](https://arxiv.org/abs/2507.10473) | ICCV 2025 | Học không gian chung cho ảnh, vị trí và thời điểm chụp, có mô hình hóa tính tuần hoàn thời gian. | GPS và thời gian chụp trong dữ liệu huấn luyện. | Tham khảo |
| P32 | [Semivariogram hard negatives: Enhancing Contrastive Learning for Geolocalization by Discovering Hard Negatives on Semivariograms](https://arxiv.org/abs/2509.21573) | SIGSPATIAL 2025 | Dùng quan hệ giữa khoảng cách thị giác và địa lý để xử lý hard negative và false negative. | Cặp ảnh–GPS và mô hình tương quan không gian. | Điều chỉnh |
| P53 | [GeoMetric (tên cũ TransGeoCLIP): GeoMetric: Injecting Metric Geographic Structure into Worldwide Image Geo-Localization](https://arxiv.org/abs/2606.08918) | arXiv v3, 28/09/2026 | Đưa quan hệ khoảng cách giữa vị trí vào encoder GPS; căn chỉnh ảnh–văn bản–vị trí và RAG. | GPS theo quan hệ, mô tả địa lý và ứng viên truy hồi. | Điều chỉnh |
| P54 | [GeoSURGE: GeoSURGE: Geo-localization using Semantic Fusion with Hierarchy of Geographic Embeddings](https://arxiv.org/abs/2510.01448) | CVPR 2026; preprint 2025 | Học embedding địa lý phân cấp, kết hợp appearance và semantic segmentation qua latent cross-attention. | GPS, phân cấp geocell và semantic map. | Điều chỉnh |
| P55 | [Pinpoint: Pinpoint: Grounded Worldwide Image Geolocation via Cross-Source Retrieval and Reranking](https://arxiv.org/abs/2606.04133) | arXiv; chưa xác minh venue | Truy hồi rồi rerank ứng viên bằng bằng chứng từ ảnh internet và street-view, không dùng MLLM. | Ảnh–GPS, gallery đa nguồn và reranker. | Điều chỉnh |

**Nhóm Độ tin cậy.**

| ID | Paper và nguồn sơ cấp | Năm / trạng thái | Ý tưởng chính trong nguồn | Điều kiện của phương pháp gốc | Áp dụng cho nhóm |
|---|---|---|---|---|---|
| P07 | [Selective Prediction: Leveraging Selective Prediction for Reliable Image Geolocation](https://arxiv.org/abs/2111.11952) | MMM 2022 | Đánh giá ảnh có đủ thông tin định vị và cho phép từ chối dự đoán không đáng tin. | Đầu ra mô hình định vị; nhãn kiểm chứng để chọn ngưỡng. | Dùng ngay |

**Nhóm Dữ liệu/đánh giá.**

| ID | Paper và nguồn sơ cấp | Năm / trạng thái | Ý tưởng chính trong nguồn | Điều kiện của phương pháp gốc | Áp dụng cho nhóm |
|---|---|---|---|---|---|
| P11 | [OpenStreetView-5M: OpenStreetView-5M: The Many Roads to Global Visual Geolocation](https://arxiv.org/abs/2404.18873) | CVPR 2024 | Benchmark toàn cầu kiểm tra backbone, mục tiêu dự đoán, fine-tuning và chia tập có khoảng cách địa lý. | Dataset có GPS, nhãn hành chính và metadata chuỗi ảnh. | Dùng ngay |
| P37 | [GeoBrowse: GeoBrowse: A Geolocation Benchmark for Agentic Tool Use with Expert-Annotated Reasoning Traces](https://arxiv.org/abs/2604.04017) | arXiv; chưa xác minh venue | Benchmark suy luận với dấu hiệu ảnh yếu và kiểm chứng nhiều bước qua công cụ. | Reasoning có kiểm chứng và công cụ ảnh/web. | Tham khảo |
| P38 | [GeoRC: GeoRC: A Benchmark for Geolocation Reasoning Chains](https://arxiv.org/abs/2601.21278) | ACL 2026 | Benchmark reasoning từ người chơi GeoGuessr trình độ cao; kiểm tra dấu hiệu được nêu có thực trong ảnh. | Ảnh và lý giải chuyên gia có kiểm chứng. | Dùng ngay |
| P39 | [Object-Level Explanations: Object-Level Explanations for Image Geolocation Models: a GeoGuessr use-case](https://arxiv.org/abs/2605.00912) | arXiv; chưa xác minh venue | Tách vùng attribution thành phần tử giống vật thể rồi đánh giá deletion/insertion so với vùng ngẫu nhiên. | Classifier đã huấn luyện, attribution và segmentation. | Dùng ngay |
| P40 | [What Does CLIP Learn?: What Does CLIP Learn for Regional Geolocalization? Probing Visual Cues and Scene Configuration After Adaptation](https://arxiv.org/abs/2608.21761) | arXiv; manuscript under review | So sánh frozen readout, partial update, LoRA và full fine-tuning; kiểm tra cấu trúc cảnh bằng can thiệp ảnh. | Ảnh có nhãn vùng; metadata không gian để kiểm tra chia tập. | Dùng ngay |
| P41 | [Where Do VLMs Fail?: Where Do Vision-Language Models Fail? World Scale Analysis for Image Geolocalization](https://arxiv.org/abs/2604.16248) | CVPR Workshops / EarthVision 2026 | Đánh giá VLM dự đoán quốc gia trên GeoGuessr-50k, CityGuessr và OSV5M; phân tích loại cảnh và lỗi. | Nhãn quốc gia; thêm tín hiệu cảnh để phân tích nhóm. | Dùng ngay |

**Nhóm RAG/kết hợp.**

| ID | Paper và nguồn sơ cấp | Năm / trạng thái | Ý tưởng chính trong nguồn | Điều kiện của phương pháp gốc | Áp dụng cho nhóm |
|---|---|---|---|---|---|
| P14 | [G3 (2024): G3: An Effective and Adaptive Framework for Worldwide Geolocalization Using Large Multi-Modality Models](https://arxiv.org/abs/2405.14702) | NeurIPS 2024 | Căn chỉnh ảnh–văn bản–GPS, đa dạng hóa ứng viên và kiểm chứng vị trí trong pipeline RAG. | Ảnh, GPS, mô tả địa lý, gallery và LMM. | Điều chỉnh |
| P15 | [Img2Loc: Img2Loc: Revisiting Image Geolocalization using Multi-modality Foundation Models and Image-based Retrieval-Augmented Generation](https://arxiv.org/abs/2403.19584) | SIGIR 2024 | Dùng ảnh tham chiếu truy hồi được để hỗ trợ mô hình đa phương thức suy ra vị trí. | Gallery có tọa độ và LMM. | Điều chỉnh |
| P22 | [Attribute-predictor ensemble: Enhancing Worldwide Image Geolocation by Ensembling Satellite-Based Ground-Level Attribute Predictors](https://arxiv.org/abs/2407.13862) | WACV Workshops / GeoCV 2025 | Kết hợp mô hình định vị với dự đoán thuộc tính mặt đất từ dữ liệu vệ tinh; đánh giá Recall vs Area. | GPS, nguồn land-cover/dân số và predictor bổ sung. | Tham khảo |
| P23 | [GeoRanker: GeoRanker: Distance-Aware Ranking for Worldwide Image Geolocalization](https://arxiv.org/abs/2505.13731) | NeurIPS 2025 | Học xếp hạng ứng viên bằng tương tác query–candidate và mục tiêu có xét khoảng cách. | Ứng viên có GPS, ảnh tham chiếu và LVLM. | Điều chỉnh |
| P24 | [NAVIG: NAVIG: Natural Language-guided Analysis with Vision Language Models for Image Geo-localization](https://arxiv.org/abs/2502.14638) | arXiv; chưa xác minh venue | Khai thác reasoning của người chơi cùng thông tin toàn cảnh và chi tiết trong ảnh. | Dữ liệu dấu hiệu/suy luận; mô hình ngôn ngữ–thị giác. | Điều chỉnh |
| P25 | [Street-level MLLM + RAG: Street-Level Geolocalization Using Multimodal Large Language Models and Retrieval-Augmented Generation](https://arxiv.org/abs/2509.01341) | arXiv; chưa xác minh venue | Dùng SigLIP tạo cơ sở dữ liệu, đưa ví dụ tương tự và khác biệt vào prompt. | Gallery có vị trí và MLLM. | Điều chỉnh |
| P43 | [DualGeo: DualGeo: A Dual-View Framework for Worldwide Image Geo-localization](https://arxiv.org/abs/2604.25533) | ICME 2026 | Kết hợp RGB với segmentation, căn chỉnh GPS rồi lọc/xếp hạng ứng viên trước khi dùng LMM. | GPS, semantic map, gallery và LMM. | Điều chỉnh |
| P44 | [GEOMR: GEOMR: Integrating Image Geographic Features and Human Reasoning Knowledge for Image Geolocalization](https://doi.org/10.1016/j.knosys.2026.115391) | Knowledge-Based Systems 2026, 115391 | Kết hợp đặc trưng địa lý thị giác với tri thức reasoning của con người trong hệ thống định vị. | Dữ liệu địa lý và thành phần reasoning; cần kiểm tra tài nguyên trước tái lập. | Tham khảo |
| P45 | [GeoRouter: GeoRouter: Dynamic Paradigm Routing for Worldwide Image Geolocalization](https://arxiv.org/abs/2603.24376) | arXiv; chưa xác minh venue | Học chọn giữa truy hồi và sinh dự đoán theo nội dung từng ảnh. | Dự đoán của nhiều hệ thống, GPS và LVLM routing. | Điều chỉnh |

**Nhóm VLM/suy luận.**

| ID | Paper và nguồn sơ cấp | Năm / trạng thái | Ý tưởng chính trong nguồn | Điều kiện của phương pháp gốc | Áp dụng cho nhóm |
|---|---|---|---|---|---|
| P16 | [GaGA: Towards Interactive Global Geolocation Assistant](https://arxiv.org/abs/2412.08907) | arXiv; chưa xác minh venue | Xây dựng dữ liệu và trợ lý đa phương thức cho tác vụ định vị có tương tác. | Dữ liệu đa phương thức/vị trí và huấn luyện LMM. | Tham khảo |
| P17 | [GeoReasoner: GeoReasoner: Geo-localization with Reasoning in Street Views using a Large Vision-Language Model](https://arxiv.org/abs/2406.18572) | ICML 2024 | Kết hợp tri thức người chơi, lọc ảnh có thể định vị và fine-tune suy luận/vị trí theo giai đoạn. | Dữ liệu suy luận, vị trí và LVLM. | Điều chỉnh |
| P26 | [GLOBE: Recognition through Reasoning: Reinforcing Image Geo-localization with Large Vision-Language Models](https://arxiv.org/abs/2506.14674) | NeurIPS 2025 | Dùng dữ liệu reasoning từ ảnh đa dạng, cùng reward cho khả năng định vị và suy luận dấu hiệu. | Ảnh–GPS, trajectory suy luận và GRPO. | Tham khảo |
| P27 | [GRE Suite: GRE Suite: Geo-localization Inference via Fine-Tuned Vision-Language Models and Enhanced Reasoning Chains](https://arxiv.org/abs/2505.18700) | NeurIPS 2025 | Cung cấp dữ liệu, mô hình và benchmark cho suy luận địa lý nhiều mức chi tiết. | Dữ liệu reasoning và huấn luyện VLM theo giai đoạn. | Tham khảo |
| P28 | [GeoLocSFT: GeoLocSFT: Efficient Visual Geolocation via Supervised Fine-Tuning of Multimodal Foundation Models](https://arxiv.org/abs/2506.01277) | arXiv; chưa xác minh venue | Khảo sát supervised fine-tuning có chọn lọc dữ liệu cho định vị ảnh và benchmark vùng thưa dân. | Tập ảnh–GPS được chọn lọc và mô hình đa phương thức. | Tham khảo |
| P29 | [Image-Based Geolocation / Mission: Impossible: Image-Based Geolocation Using Large Vision-Language Models](https://arxiv.org/abs/2408.09474) | PoPETs 2025; preprint 2024 | Nghiên cứu khả năng định vị của LVLM và các bước phân tích dấu hiệu kiểu người chơi. | Dữ liệu đánh giá địa lý; LVLM và quy trình suy luận. | Tham khảo |
| P48 | [GAEA: GAEA: A Geolocation Aware Conversational Assistant](https://arxiv.org/abs/2503.16423) | WACV 2026; preprint 2025 | Xây dựng trợ lý hỏi đáp địa lý và dataset từ ảnh cùng thuộc tính OpenStreetMap. | Ảnh, GPS/OSM, cặp hỏi đáp và huấn luyện LMM. | Tham khảo |
| P49 | [Geo-ADAPT: Locatability-Guided Adaptive Reasoning for Image Geo-Localization with Vision-Language Models](https://arxiv.org/abs/2603.13628) | arXiv; chưa xác minh venue | Điều chỉnh độ sâu suy luận dựa trên mức ảnh có thể định vị; dùng curriculum GRPO. | Dữ liệu reasoning có phân tầng độ khó và RL. | Tham khảo |
| P50 | [Geo-R: Vision-Language Reasoning for Geolocalization: A Reinforcement Learning Approach](https://arxiv.org/abs/2601.00388) | AAAI 2026 | Tạo Chain of Region từ GPS, rồi dùng reinforcement learning với reward gắn khoảng cách. | GPS, nhãn địa lý phân cấp và tài nguyên huấn luyện VLM/RL. | Tham khảo |
| P51 | [GeoAgent: GeoAgent: Learning to Geolocate Everywhere with Reinforced Geographic Characteristics](https://arxiv.org/abs/2602.12617) | CVPR 2026 | GeoSeek cung cấp reasoning từ chuyên gia; reward xét tương đồng địa lý và tính nhất quán. | Reasoning chuyên gia, vị trí và RL. | Tham khảo |
| P52 | [GeoBayes: GeoBayes: Probabilistic Image Geo-Localization Inference via Sequential Bayesian Updating](https://ojs.aaai.org/index.php/AAAI/article/view/37855) | AAAI 2026 | Duy trì nhiều giả thuyết vị trí và cập nhật bằng chứng theo vòng hypothesize–verify–update. | MLLM, bằng chứng theo dấu hiệu và quy trình Bayesian; không cần train mới theo paper. | Điều chỉnh |

**Nhóm Agent/công cụ.**

| ID | Paper và nguồn sơ cấp | Năm / trạng thái | Ý tưởng chính trong nguồn | Điều kiện của phương pháp gốc | Áp dụng cho nhóm |
|---|---|---|---|---|---|
| P18 | [GeoVista: GeoVista: Web-Augmented Agentic Visual Reasoning for Geolocalization](https://arxiv.org/abs/2511.15705) | arXiv; chưa xác minh venue | Cho agent phóng to ảnh và tìm kiếm web trong vòng suy luận; có SFT và RL. | Trajectory sử dụng công cụ, truy cập web và huấn luyện agent. | Tham khảo |
| P33 | [GeoSearch: GeoSearch: Augmenting Worldwide Geolocalization with Web-Scale Reverse Image Search and Image Matching](https://arxiv.org/abs/2604.25390) | SIGIR 2026 | Kết hợp reverse image search trên web với RAG; lọc bằng matching và confidence gating. | Web search, ảnh đối chiếu, nội dung trang và mô hình suy luận. | Tham khảo |
| P34 | [LocationAgent: LocationAgent: A Hierarchical Agent for Image Geolocation via Decoupling Strategy and Evidence from Parametric Knowledge](https://arxiv.org/abs/2601.19155) | arXiv; chưa xác minh venue | Tách reasoning, thực thi và ghi nhớ; dùng công cụ kiểm chứng bằng chứng địa lý. | Công cụ bên ngoài và quy trình agent nhiều bước. | Tham khảo |
| P35 | [SpotAgent: SpotAgent: Grounding Visual Geo-localization in Large Vision-Language Models through Agentic Reasoning](https://arxiv.org/abs/2602.09463) | arXiv; chưa xác minh venue | Suy luận và kiểm chứng dấu hiệu bằng công cụ; post-training nhiều giai đoạn. | Trajectory công cụ, dữ liệu địa lý, SFT và RL. | Tham khảo |
| P36 | [Thinking with Map: Thinking with Map: Reinforced Parallel Map-Augmented Agent for Geolocalization](https://arxiv.org/abs/2601.05432) | arXiv; chưa xác minh venue | Agent thao tác bản đồ, được tối ưu bằng RL và mở rộng số đường suy luận lúc chạy. | Công cụ bản đồ, trajectory và RL. | Tham khảo |

**Nhóm Phân bố xác suất.**

| ID | Paper và nguồn sơ cấp | Năm / trạng thái | Ý tưởng chính trong nguồn | Điều kiện của phương pháp gốc | Áp dụng cho nhóm |
|---|---|---|---|---|---|
| P19 | [LocDiff: LocDiff: Identifying Locations on Earth by Diffusing in the Hilbert Space](https://arxiv.org/abs/2503.18142) | arXiv; chưa xác minh venue từ nguồn sơ cấp | Diffusion trong biểu diễn vị trí đa tỉ lệ bằng spherical harmonics, sau đó giải mã phân bố vị trí. | Ảnh–GPS và mô hình sinh trong không gian vị trí. | Tham khảo |
| P20 | [PLONK: Around the World in 80 Timesteps: A Generative Approach to Global Visual Geolocation](https://arxiv.org/abs/2412.06781) | CVPR 2025; preprint 2024 | Dùng diffusion và Riemannian flow matching trên bề mặt Trái Đất để biểu diễn nhiều vị trí khả dĩ. | Ảnh–GPS; huấn luyện mô hình sinh tọa độ. | Tham khảo |

**Nhóm Survey.**

| ID | Paper và nguồn sơ cấp | Năm / trạng thái | Ý tưởng chính trong nguồn | Điều kiện của phương pháp gốc | Áp dụng cho nhóm |
|---|---|---|---|---|---|
| P46 | [Tracing Locations from Pixels: Tracing Locations from Pixels: A Survey of Worldwide Image Geo-localization](https://github.com/CJ310177/Tracing-Locations-from-Pixels) | Tác giả thông báo IPM accepted 01/10/2026; chưa xác minh bản journal/DOI | Đề cương tác giả tổ chức các phương pháp theo bốn nhóm cùng dữ liệu và đánh giá. | Đã đọc repo/đề cương tác giả; không coi là đã đọc full text journal. | Đọc tổng quan |
| P47 | [Worldwide Image Geolocalization in the Foundation Model Era: Worldwide Image Geolocalization in the Foundation Model Era: A Survey](https://www.preprints.org/manuscript/202608.1749) | Preprints.org v1; chưa coi là bài đã phản biện | Tổng hợp phân loại, retrieval, probabilistic, RAG, reasoning, agent và phương pháp kết hợp. | Dùng làm bản đồ tài liệu; venue và phiên bản từng paper được đối chiếu lại. | Đọc tổng quan |

**Tình trạng tài nguyên và mức đã đọc.**

Các link checkpoint dưới đây được ghi nhận từ tài liệu/repo tác giả; không phải xác nhận đã tải, đã chạy hoặc tái lập được số đo. Với các model LMM, repo có thể chỉ chứa adapter hoặc một phần pipeline.

| ID / mô hình | Mức đã đọc | Code / checkpoint | Ghi chú |
|---|---|---|---|
| P01 / PlaNet | Đã đọc abstract và metadata nguồn sơ cấp | Chưa xác minh repo/checkpoint trong đợt này |  |
| P02 / CPlaNet | Đã đọc abstract và metadata nguồn sơ cấp | Chưa xác minh repo/checkpoint trong đợt này |  |
| P03 / Search within Cell / EfficientNet + contrastive | Đã đọc abstract và metadata nguồn sơ cấp | Chưa xác minh repo/checkpoint trong đợt này |  |
| P04 / G³ Guidebook Grounding (2022) | Nguồn sơ cấp: abstract hoặc thông tin/đề cương tác giả | [Nguồn tài nguyên](https://github.com/g-luo/geolocation_via_guidebook_grounding). Chưa xác minh repo/checkpoint trong đợt này | Khác G3 NeurIPS 2024. README code/data đã đọc; chưa tái lập kết quả. |
| P05 / Interpretable Semantic Photo Geolocation | Đã đọc abstract và metadata nguồn sơ cấp | Chưa xác minh repo/checkpoint trong đợt này |  |
| P06 / TransLocator | Đã đọc abstract và metadata nguồn sơ cấp | Chưa xác minh repo/checkpoint trong đợt này |  |
| P07 / Selective Prediction | Đã đọc abstract và metadata nguồn sơ cấp | Chưa xác minh repo/checkpoint trong đợt này |  |
| P08 / GeoDecoder / GWS15k | Đã đọc abstract và metadata nguồn sơ cấp | Chưa xác minh repo/checkpoint trong đợt này |  |
| P09 / GeoCLIP | Đã đọc abstract và metadata nguồn sơ cấp | [Nguồn tài nguyên](https://github.com/VicenteVivan/geo-clip). Repo có hướng dẫn cài và suy luận pretrained; chưa chạy lại. |  |
| P10 / StreetCLIP | Đã đọc abstract và metadata nguồn sơ cấp | [Nguồn tài nguyên](https://huggingface.co/geolocal/StreetCLIP). Model card và ví dụ tải checkpoint công khai đã kiểm tra. |  |
| P11 / OpenStreetView-5M | Đã đọc abstract, phần phương pháp/đánh giá/giới hạn liên quan trong full text | [Nguồn tài nguyên](https://github.com/gastruc/osv5m). README có liên kết checkpoint osv5m/baseline. |  |
| P12 / Country Guesser | Đã đọc abstract và metadata nguồn sơ cấp | Chưa xác minh repo/checkpoint trong đợt này |  |
| P13 / PIGEON / PIGEOTTO | Đã đọc abstract và metadata nguồn sơ cấp | [Nguồn tài nguyên](https://github.com/LukasHaas/PIGEON). Có repo; bản phát hành không có trọng số, geocell và dữ liệu cần thiết. |  |
| P14 / G3 (2024) | Đã đọc abstract và metadata nguồn sơ cấp | [Nguồn tài nguyên](https://github.com/Applied-Machine-Learning-Lab/G3). README liên kết checkpoint và retrieval index. |  |
| P15 / Img2Loc | Đã đọc abstract và metadata nguồn sơ cấp | Chưa xác minh repo/checkpoint trong đợt này |  |
| P16 / GaGA | Đã đọc abstract và metadata nguồn sơ cấp | Chưa xác minh repo/checkpoint trong đợt này |  |
| P17 / GeoReasoner | Đã đọc abstract và metadata nguồn sơ cấp | [Nguồn tài nguyên](https://github.com/lingli1996/GeoReasoner). README liên kết trọng số LoRA và model nền. |  |
| P18 / GeoVista | Đã đọc abstract và metadata nguồn sơ cấp | Chưa xác minh repo/checkpoint trong đợt này |  |
| P19 / LocDiff | Đã đọc abstract và metadata nguồn sơ cấp | Chưa xác minh repo/checkpoint trong đợt này |  |
| P20 / PLONK | Đã đọc abstract và metadata nguồn sơ cấp | [Nguồn tài nguyên](https://github.com/nicolas-dufour/plonk). README cung cấp checkpoint cho OSV5M, YFCC và iNat. |  |
| P21 / GeoToken | Đã đọc abstract và metadata nguồn sơ cấp | [Nguồn tài nguyên](https://github.com/NNargesNN/GeoToken). Repo còn các mục Will be updated; chưa xác minh đủ pipeline/checkpoint. |  |
| P22 / Attribute-predictor ensemble | Đã đọc abstract và metadata nguồn sơ cấp | Chưa xác minh repo/checkpoint trong đợt này |  |
| P23 / GeoRanker | Đã đọc abstract và metadata nguồn sơ cấp | [Nguồn tài nguyên](https://github.com/Applied-Machine-Learning-Lab/GeoRanker). README ghi checkpoint LoRA, dataset và retrieval index. |  |
| P24 / NAVIG | Đã đọc abstract và metadata nguồn sơ cấp | Chưa xác minh repo/checkpoint trong đợt này |  |
| P25 / Street-level MLLM + RAG | Đã đọc abstract và metadata nguồn sơ cấp | Chưa xác minh repo/checkpoint trong đợt này |  |
| P26 / GLOBE | Đã đọc abstract và metadata nguồn sơ cấp | [Nguồn tài nguyên](https://github.com/lingli1996/globe). README liên kết model 7B/8B và dữ liệu. |  |
| P27 / GRE Suite | Đã đọc abstract và metadata nguồn sơ cấp | [Nguồn tài nguyên](https://github.com/Thorin215/GRE). README có link model/dataset nhưng còn checklist Coming Soon; cần kiểm tra file trước khi dùng. |  |
| P28 / GeoLocSFT | Đã đọc abstract và metadata nguồn sơ cấp | Chưa xác minh repo/checkpoint trong đợt này |  |
| P29 / Image-Based Geolocation / Mission: Impossible | Đã đọc abstract và metadata nguồn sơ cấp | Chưa xác minh repo/checkpoint trong đợt này | Preprint và bài PoPETs cùng tác giả/chủ đề được gộp, không đếm thành hai paper. |
| P30 / Concept-Aware Image–GPS Alignment | Đã đọc abstract và metadata nguồn sơ cấp | Chưa xác minh repo/checkpoint trong đợt này |  |
| P31 / GT-Loc | Đã đọc abstract và metadata nguồn sơ cấp | [Nguồn tài nguyên](https://github.com/dshatwell23/gtloc). README có lệnh tải pretrained model. |  |
| P32 / Semivariogram hard negatives | Đã đọc abstract và metadata nguồn sơ cấp | Chưa xác minh repo/checkpoint trong đợt này |  |
| P33 / GeoSearch | Đã đọc abstract và metadata nguồn sơ cấp | Chưa xác minh repo/checkpoint trong đợt này |  |
| P34 / LocationAgent | Đã đọc abstract và metadata nguồn sơ cấp | Chưa xác minh repo/checkpoint trong đợt này |  |
| P35 / SpotAgent | Đã đọc abstract và metadata nguồn sơ cấp | Chưa xác minh repo/checkpoint trong đợt này |  |
| P36 / Thinking with Map | Đã đọc abstract và metadata nguồn sơ cấp | Chưa xác minh repo/checkpoint trong đợt này |  |
| P37 / GeoBrowse | Đã đọc abstract và metadata nguồn sơ cấp | Chưa xác minh repo/checkpoint trong đợt này |  |
| P38 / GeoRC | Đã đọc abstract và metadata nguồn sơ cấp | Chưa xác minh repo/checkpoint trong đợt này |  |
| P39 / Object-Level Explanations | Đã đọc abstract, phần phương pháp/đánh giá/giới hạn liên quan trong full text | Chưa xác minh repo/checkpoint trong đợt này | Thực nghiệm ba quốc gia; chưa chứng minh tăng accuracy cho 124 nhãn. |
| P40 / What Does CLIP Learn? | Đã đọc abstract, phần phương pháp/đánh giá/giới hạn liên quan trong full text | Chưa xác minh repo/checkpoint trong đợt này | 8 vùng Los Angeles; split chứa cùng tọa độ/gần tọa độ. Không chứng minh tổng quát sang địa điểm tách biệt. |
| P41 / Where Do VLMs Fail? | Đã đọc abstract, phần phương pháp/đánh giá/giới hạn liên quan trong full text | [Nguồn tài nguyên](https://github.com/Fahim17/EarthVision26_55). Paper liên kết repo; chưa audit/chạy mã nguồn. |  |
| P42 / HierLoc | Đã đọc abstract và metadata nguồn sơ cấp | Chưa xác minh repo/checkpoint trong đợt này |  |
| P43 / DualGeo | Đã đọc abstract và metadata nguồn sơ cấp | [Nguồn tài nguyên](https://github.com/CJ310177/DualGeo). Có repo tác giả; chưa xác minh checkpoint dùng ngay. |  |
| P44 / GEOMR | Nguồn sơ cấp: abstract hoặc thông tin/đề cương tác giả | Chưa xác minh repo/checkpoint trong đợt này |  |
| P45 / GeoRouter | Đã đọc abstract và metadata nguồn sơ cấp | Chưa xác minh repo/checkpoint trong đợt này |  |
| P46 / Tracing Locations from Pixels | Nguồn sơ cấp: abstract hoặc thông tin/đề cương tác giả | Chưa xác minh repo/checkpoint trong đợt này |  |
| P47 / Worldwide Image Geolocalization in the Foundation Model Era | Nguồn sơ cấp: abstract hoặc thông tin/đề cương tác giả | [Nguồn tài nguyên](https://github.com/Jia-py/Awesome-Worldwide-Image-Geolocalization). Chưa xác minh repo/checkpoint trong đợt này |  |
| P48 / GAEA | Đã đọc abstract và metadata nguồn sơ cấp | [Nguồn tài nguyên](https://github.com/UCF-CRCV/GAEA). README thông báo phát hành model/dataset và liên kết Hugging Face. |  |
| P49 / Geo-ADAPT | Đã đọc abstract và metadata nguồn sơ cấp | Chưa xác minh repo/checkpoint trong đợt này |  |
| P50 / Geo-R | Đã đọc abstract và metadata nguồn sơ cấp | [Nguồn tài nguyên](https://github.com/aialt/geo-r). README liên kết dữ liệu và checkpoint; chưa xác minh từng giai đoạn. |  |
| P51 / GeoAgent | Đã đọc abstract và metadata nguồn sơ cấp | Chưa xác minh repo/checkpoint trong đợt này |  |
| P52 / GeoBayes | Nguồn sơ cấp: abstract hoặc thông tin/đề cương tác giả | Chưa xác minh repo/checkpoint trong đợt này |  |
| P53 / GeoMetric (tên cũ TransGeoCLIP) | Đã đọc abstract và metadata nguồn sơ cấp | Chưa xác minh repo/checkpoint trong đợt này | Cùng arXiv ID với TransGeoCLIP v1; chỉ tính một công trình, dùng tên/abstract v3 trước cutoff. |
| P54 / GeoSURGE | Đã đọc abstract và metadata nguồn sơ cấp | Chưa xác minh repo/checkpoint trong đợt này |  |
| P55 / Pinpoint | Đã đọc abstract, phần phương pháp/đánh giá/giới hạn liên quan trong full text | Full text nêu phát hành code để phân tích học thuật và không phát hành trained weights; chưa xác minh URL repo. |  |

**Quy tắc sử dụng danh mục.**

Đọc nguồn sơ cấp trước khi trích số liệu. Kết quả @1/25/200/750/2500 km không tương đương accuracy theo biên giới quốc gia. Không gộp bảng số đo giữa các dataset, split, gallery và điều kiện inference khác nhau. Với preprint, tiếp tục ghi trạng thái chưa phản biện nếu chưa xác minh venue.

Các nhóm cross-view satellite/ground, UAV, video, pose localization và geospatial foundation models cho ảnh vệ tinh nằm ngoài corpus chính. Chúng có liên quan về phương pháp nhưng khác dữ liệu đầu vào và điều kiện triển khai của dataset hiện tại.

"""Build a source-linked literature registry, reading matrix and BibTeX file."""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parents[1]
DATE = "2026-10-20"

# id | short name | publication year | verified status/venue | category | source finding | requirements of original method | applicability
ROWS = """
1602.05314|PlaNet|2016|ECCV 2016|Phân loại/phân cấp|Biến định vị toàn cầu thành phân loại các ô địa lý thích nghi với mật độ dữ liệu.|Ảnh có GPS để tạo geocell.|Nền tảng
1808.02130|CPlaNet|2018|ECCV 2018|Phân loại/phân cấp|Kết hợp nhiều cách chia bản đồ để đạt độ phân giải cao mà mỗi bộ phân loại vẫn có đủ mẫu.|GPS và nhiều phân hoạch bản đồ.|Nền tảng
2105.07645|Search within Cell / EfficientNet + contrastive|2021|ICMR 2021|Đặc trưng/truy hồi|Kết hợp phân loại geocell bằng EfficientNet với truy hồi ảnh và tổng hợp vị trí.|GPS, geocell, gallery ảnh.|Điều chỉnh
2104.14995|Interpretable Semantic Photo Geolocation|2022|WACV 2022|Phân loại/phân cấp|Dùng phân hoạch có ý nghĩa địa lý và phân tích vai trò của các khái niệm thị giác.|GPS, phân hoạch, tín hiệu ngữ nghĩa.|Điều chỉnh
2111.11952|Selective Prediction|2022|MMM 2022|Độ tin cậy|Đánh giá ảnh có đủ thông tin định vị và cho phép từ chối dự đoán không đáng tin.|Đầu ra mô hình định vị; nhãn kiểm chứng để chọn ngưỡng.|Dùng ngay
2204.13861|TransLocator|2022|ECCV 2022|Đặc trưng/truy hồi|Transformer hai nhánh kết hợp RGB với bản đồ semantic segmentation và học thêm loại cảnh.|GPS, semantic map và giám sát loại cảnh.|Điều chỉnh
2303.04249|GeoDecoder / GWS15k|2023|CVPR 2023|Phân loại/phân cấp|Dùng query riêng theo mức địa lý và cảnh; giới thiệu benchmark ảnh đường phố GWS15k.|GPS và phân cấp địa lý/cảnh.|Điều chỉnh
2302.00275|StreetCLIP|2023|arXiv; có checkpoint chuyên miền|Đặc trưng/truy hồi|Pretraining chuyên miền địa lý bằng caption tổng hợp; hỗ trợ phân loại vị trí qua mô tả văn bản.|Pretraining gốc cần vị trí; dùng checkpoint không cần GPS của nhóm.|Dùng ngay
2309.16020|GeoCLIP|2023|NeurIPS 2023|Đặc trưng/truy hồi|Căn chỉnh ảnh với biểu diễn tọa độ GPS trong cùng không gian đặc trưng.|Cặp ảnh–GPS khi huấn luyện bản gốc.|Điều chỉnh
2307.05845|PIGEON / PIGEOTTO|2024|CVPR 2024|Phân loại/phân cấp|Kết hợp semantic geocell, pretraining đa nhiệm, loss theo khoảng cách và refinement bằng retrieval.|GPS, geocell và dữ liệu quy mô lớn.|Tham khảo
2404.18873|OpenStreetView-5M|2024|CVPR 2024|Dữ liệu/đánh giá|Benchmark toàn cầu kiểm tra backbone, mục tiêu dự đoán, fine-tuning và chia tập có khoảng cách địa lý.|Dataset có GPS, nhãn hành chính và metadata chuỗi ảnh.|Dùng ngay
2406.18572|GeoReasoner|2024|ICML 2024|VLM/suy luận|Kết hợp tri thức người chơi, lọc ảnh có thể định vị và fine-tune suy luận/vị trí theo giai đoạn.|Dữ liệu suy luận, vị trí và LVLM.|Điều chỉnh
2403.19584|Img2Loc|2024|SIGIR 2024|RAG/kết hợp|Dùng ảnh tham chiếu truy hồi được để hỗ trợ mô hình đa phương thức suy ra vị trí.|Gallery có tọa độ và LMM.|Điều chỉnh
2405.14702|G3 (2024)|2024|NeurIPS 2024|RAG/kết hợp|Căn chỉnh ảnh–văn bản–GPS, đa dạng hóa ứng viên và kiểm chứng vị trí trong pipeline RAG.|Ảnh, GPS, mô tả địa lý, gallery và LMM.|Điều chỉnh
2406.07227|Country Guesser|2024|arXiv; bài demonstration|Phân loại/phân cấp|Xếp hạng quốc gia từ ảnh Street View bằng tín hiệu thị giác và thông tin văn bản.|Nhãn quốc gia; nhánh văn bản cần trích xuất/tri thức liên quan.|Dùng ngay
2412.08907|GaGA|2024|arXiv; chưa xác minh venue|VLM/suy luận|Xây dựng dữ liệu và trợ lý đa phương thức cho tác vụ định vị có tương tác.|Dữ liệu đa phương thức/vị trí và huấn luyện LMM.|Tham khảo
2408.09474|Image-Based Geolocation / Mission: Impossible|2025|PoPETs 2025; preprint 2024|VLM/suy luận|Nghiên cứu khả năng định vị của LVLM và các bước phân tích dấu hiệu kiểu người chơi.|Dữ liệu đánh giá địa lý; LVLM và quy trình suy luận.|Tham khảo
2412.06781|PLONK|2025|CVPR 2025; preprint 2024|Phân bố xác suất|Dùng diffusion và Riemannian flow matching trên bề mặt Trái Đất để biểu diễn nhiều vị trí khả dĩ.|Ảnh–GPS; huấn luyện mô hình sinh tọa độ.|Tham khảo
2505.13731|GeoRanker|2025|NeurIPS 2025|RAG/kết hợp|Học xếp hạng ứng viên bằng tương tác query–candidate và mục tiêu có xét khoảng cách.|Ứng viên có GPS, ảnh tham chiếu và LVLM.|Điều chỉnh
2505.18700|GRE Suite|2025|NeurIPS 2025|VLM/suy luận|Cung cấp dữ liệu, mô hình và benchmark cho suy luận địa lý nhiều mức chi tiết.|Dữ liệu reasoning và huấn luyện VLM theo giai đoạn.|Tham khảo
2506.14674|GLOBE|2025|NeurIPS 2025|VLM/suy luận|Dùng dữ liệu reasoning từ ảnh đa dạng, cùng reward cho khả năng định vị và suy luận dấu hiệu.|Ảnh–GPS, trajectory suy luận và GRPO.|Tham khảo
2507.10473|GT-Loc|2025|ICCV 2025|Đặc trưng/truy hồi|Học không gian chung cho ảnh, vị trí và thời điểm chụp, có mô hình hóa tính tuần hoàn thời gian.|GPS và thời gian chụp trong dữ liệu huấn luyện.|Tham khảo
2511.01082|GeoToken|2025|ICDM 2025|Phân loại/phân cấp|Dự đoán chuỗi token S2 từ thô đến tinh; thử nhiều đường đi và chiến lược chọn ứng viên.|GPS để tạo token S2 và dữ liệu huấn luyện tương ứng.|Điều chỉnh
2509.01910|Concept-Aware Image–GPS Alignment|2025|arXiv; chưa xác minh venue|Đặc trưng/truy hồi|Chiếu ảnh và vị trí vào ngân hàng khái niệm địa lý để tăng khả năng diễn giải.|Ảnh–GPS, ngân hàng khái niệm và loss căn chỉnh.|Điều chỉnh
2506.01277|GeoLocSFT|2025|arXiv; chưa xác minh venue|VLM/suy luận|Khảo sát supervised fine-tuning có chọn lọc dữ liệu cho định vị ảnh và benchmark vùng thưa dân.|Tập ảnh–GPS được chọn lọc và mô hình đa phương thức.|Tham khảo
2509.01341|Street-level MLLM + RAG|2025|arXiv; chưa xác minh venue|RAG/kết hợp|Dùng SigLIP tạo cơ sở dữ liệu, đưa ví dụ tương tự và khác biệt vào prompt.|Gallery có vị trí và MLLM.|Điều chỉnh
2502.14638|NAVIG|2025|arXiv; chưa xác minh venue|RAG/kết hợp|Khai thác reasoning của người chơi cùng thông tin toàn cảnh và chi tiết trong ảnh.|Dữ liệu dấu hiệu/suy luận; mô hình ngôn ngữ–thị giác.|Điều chỉnh
2511.15705|GeoVista|2025|arXiv; chưa xác minh venue|Agent/công cụ|Cho agent phóng to ảnh và tìm kiếm web trong vòng suy luận; có SFT và RL.|Trajectory sử dụng công cụ, truy cập web và huấn luyện agent.|Tham khảo
2503.18142|LocDiff|2025|arXiv; chưa xác minh venue từ nguồn sơ cấp|Phân bố xác suất|Diffusion trong biểu diễn vị trí đa tỉ lệ bằng spherical harmonics, sau đó giải mã phân bố vị trí.|Ảnh–GPS và mô hình sinh trong không gian vị trí.|Tham khảo
2407.13862|Attribute-predictor ensemble|2025|WACV Workshops / GeoCV 2025|RAG/kết hợp|Kết hợp mô hình định vị với dự đoán thuộc tính mặt đất từ dữ liệu vệ tinh; đánh giá Recall vs Area.|GPS, nguồn land-cover/dân số và predictor bổ sung.|Tham khảo
2509.21573|Semivariogram hard negatives|2025|SIGSPATIAL 2025|Đặc trưng/truy hồi|Dùng quan hệ giữa khoảng cách thị giác và địa lý để xử lý hard negative và false negative.|Cặp ảnh–GPS và mô hình tương quan không gian.|Điều chỉnh
2503.16423|GAEA|2026|WACV 2026; preprint 2025|VLM/suy luận|Xây dựng trợ lý hỏi đáp địa lý và dataset từ ảnh cùng thuộc tính OpenStreetMap.|Ảnh, GPS/OSM, cặp hỏi đáp và huấn luyện LMM.|Tham khảo
2601.00388|Geo-R|2026|AAAI 2026|VLM/suy luận|Tạo Chain of Region từ GPS, rồi dùng reinforcement learning với reward gắn khoảng cách.|GPS, nhãn địa lý phân cấp và tài nguyên huấn luyện VLM/RL.|Tham khảo
2601.05432|Thinking with Map|2026|arXiv; chưa xác minh venue|Agent/công cụ|Agent thao tác bản đồ, được tối ưu bằng RL và mở rộng số đường suy luận lúc chạy.|Công cụ bản đồ, trajectory và RL.|Tham khảo
2601.19155|LocationAgent|2026|arXiv; chưa xác minh venue|Agent/công cụ|Tách reasoning, thực thi và ghi nhớ; dùng công cụ kiểm chứng bằng chứng địa lý.|Công cụ bên ngoài và quy trình agent nhiều bước.|Tham khảo
2601.23064|HierLoc|2026|ICLR 2026|Phân loại/phân cấp|Căn chỉnh ảnh với cây thực thể địa lý trong không gian hyperbolic thay vì gallery ảnh rất lớn.|GPS, thực thể quốc gia/vùng/thành phố và cây phân cấp.|Điều chỉnh
2602.09463|SpotAgent|2026|arXiv; chưa xác minh venue|Agent/công cụ|Suy luận và kiểm chứng dấu hiệu bằng công cụ; post-training nhiều giai đoạn.|Trajectory công cụ, dữ liệu địa lý, SFT và RL.|Tham khảo
2602.12617|GeoAgent|2026|CVPR 2026|VLM/suy luận|GeoSeek cung cấp reasoning từ chuyên gia; reward xét tương đồng địa lý và tính nhất quán.|Reasoning chuyên gia, vị trí và RL.|Tham khảo
2603.13628|Geo-ADAPT|2026|arXiv; chưa xác minh venue|VLM/suy luận|Điều chỉnh độ sâu suy luận dựa trên mức ảnh có thể định vị; dùng curriculum GRPO.|Dữ liệu reasoning có phân tầng độ khó và RL.|Tham khảo
2603.24376|GeoRouter|2026|arXiv; chưa xác minh venue|RAG/kết hợp|Học chọn giữa truy hồi và sinh dự đoán theo nội dung từng ảnh.|Dự đoán của nhiều hệ thống, GPS và LVLM routing.|Điều chỉnh
2604.25390|GeoSearch|2026|SIGIR 2026|Agent/công cụ|Kết hợp reverse image search trên web với RAG; lọc bằng matching và confidence gating.|Web search, ảnh đối chiếu, nội dung trang và mô hình suy luận.|Tham khảo
2604.25533|DualGeo|2026|ICME 2026|RAG/kết hợp|Kết hợp RGB với segmentation, căn chỉnh GPS rồi lọc/xếp hạng ứng viên trước khi dùng LMM.|GPS, semantic map, gallery và LMM.|Điều chỉnh
2604.16248|Where Do VLMs Fail?|2026|CVPR Workshops / EarthVision 2026|Dữ liệu/đánh giá|Đánh giá VLM dự đoán quốc gia trên GeoGuessr-50k, CityGuessr và OSV5M; phân tích loại cảnh và lỗi.|Nhãn quốc gia; thêm tín hiệu cảnh để phân tích nhóm.|Dùng ngay
2604.04017|GeoBrowse|2026|arXiv; chưa xác minh venue|Dữ liệu/đánh giá|Benchmark suy luận với dấu hiệu ảnh yếu và kiểm chứng nhiều bước qua công cụ.|Reasoning có kiểm chứng và công cụ ảnh/web.|Tham khảo
2605.00912|Object-Level Explanations|2026|arXiv; chưa xác minh venue|Dữ liệu/đánh giá|Tách vùng attribution thành phần tử giống vật thể rồi đánh giá deletion/insertion so với vùng ngẫu nhiên.|Classifier đã huấn luyện, attribution và segmentation.|Dùng ngay
2606.04133|Pinpoint|2026|arXiv; chưa xác minh venue|Đặc trưng/truy hồi|Truy hồi rồi rerank ứng viên bằng bằng chứng từ ảnh internet và street-view, không dùng MLLM.|Ảnh–GPS, gallery đa nguồn và reranker.|Điều chỉnh
2608.21761|What Does CLIP Learn?|2026|arXiv; manuscript under review|Dữ liệu/đánh giá|So sánh frozen readout, partial update, LoRA và full fine-tuning; kiểm tra cấu trúc cảnh bằng can thiệp ảnh.|Ảnh có nhãn vùng; metadata không gian để kiểm tra chia tập.|Dùng ngay
2510.01448|GeoSURGE|2026|CVPR 2026; preprint 2025|Đặc trưng/truy hồi|Học embedding địa lý phân cấp, kết hợp appearance và semantic segmentation qua latent cross-attention.|GPS, phân cấp geocell và semantic map.|Điều chỉnh
2601.21278|GeoRC|2026|ACL 2026|Dữ liệu/đánh giá|Benchmark reasoning từ người chơi GeoGuessr trình độ cao; kiểm tra dấu hiệu được nêu có thực trong ảnh.|Ảnh và lý giải chuyên gia có kiểm chứng.|Dùng ngay
2606.08918|GeoMetric (tên cũ TransGeoCLIP)|2026|arXiv v3, 28/09/2026|Đặc trưng/truy hồi|Đưa quan hệ khoảng cách giữa vị trí vào encoder GPS; căn chỉnh ảnh–văn bản–vị trí và RAG.|GPS theo quan hệ, mô tả địa lý và ứng viên truy hồi.|Điều chỉnh
""".strip()

REPOS = {
    "PIGEON / PIGEOTTO": ("PIGEON", "Có repo; bản phát hành không có trọng số, geocell và dữ liệu cần thiết."),
    "OpenStreetView-5M": ("OSV5M", "README có liên kết checkpoint osv5m/baseline."),
    "GeoCLIP": ("GeoCLIP", "Repo có hướng dẫn cài và suy luận pretrained; chưa chạy lại."),
    "PLONK": ("PLONK", "README cung cấp checkpoint cho OSV5M, YFCC và iNat."),
    "GeoReasoner": ("GeoReasoner", "README liên kết trọng số LoRA và model nền."),
    "GeoRanker": ("GeoRanker", "README ghi checkpoint LoRA, dataset và retrieval index."),
    "G3 (2024)": ("G3_2024", "README liên kết checkpoint và retrieval index."),
    "GRE Suite": ("GRE", "README có link model/dataset nhưng còn checklist Coming Soon; cần kiểm tra file trước khi dùng."),
    "GLOBE": ("GLOBE", "README liên kết model 7B/8B và dữ liệu."),
    "GT-Loc": ("GT_Loc", "README có lệnh tải pretrained model."),
    "GeoToken": ("GeoToken", "Repo còn các mục Will be updated; chưa xác minh đủ pipeline/checkpoint."),
    "GAEA": ("GAEA", "README thông báo phát hành model/dataset và liên kết Hugging Face."),
    "Geo-R": ("Geo_R", "README liên kết dữ liệu và checkpoint; chưa xác minh từng giai đoạn."),
    "DualGeo": ("DualGeo", "Có repo tác giả; chưa xác minh checkpoint dùng ngay."),
}

FULLTEXT = {"2605.00912", "2608.21761", "2604.16248", "2404.18873", "2606.04133"}


def manual(key, name, title, year, venue, category, finding, labels, fit, url, authors=None, code_url="", extra=""):
    return dict(key=key, short_name=name, title=title, publication_year=year, status_venue=venue,
                category=category, finding=finding, requirements=labels, applicability=fit,
                primary_url=url, authors=authors or [], arxiv_id="", first_submission="",
                review_depth="Nguồn sơ cấp: abstract hoặc thông tin/đề cương tác giả",
                code_url=code_url, code_status="Chưa xác minh repo/checkpoint trong đợt này", notes=extra,
                checked_on=DATE)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    records = []
    availability = {r["name"]: r for r in json.loads((ROOT / "repos/availability.json").read_text(encoding="utf-8"))}
    for line in ROWS.splitlines():
        aid, name, year, venue, category, finding, labels, fit = line.split("|")
        meta = json.loads((ROOT / "metadata" / f"{aid}.json").read_text(encoding="utf-8"))
        record = manual("arxiv" + aid.replace(".", ""), name, meta["title"], int(year), venue,
                        category, finding, labels, fit, meta["url"], meta["authors"])
        record.update(arxiv_id=aid, first_submission=meta["first_submission"], submission_history=meta["history"])
        record["review_depth"] = "Đã đọc abstract và metadata nguồn sơ cấp"
        if aid in FULLTEXT:
            record["review_depth"] = "Đã đọc abstract, phần phương pháp/đánh giá/giới hạn liên quan trong full text"
        if name in REPOS:
            repo_key, weight_note = REPOS[name]
            record.update(code_url=availability[repo_key]["url"], code_status=weight_note)
        if aid == "2302.00275":
            record.update(code_url="https://huggingface.co/geolocal/StreetCLIP",
                          code_status="Model card và ví dụ tải checkpoint công khai đã kiểm tra.")
        if aid == "2604.16248":
            record.update(code_url="https://github.com/Fahim17/EarthVision26_55",
                          code_status="Paper liên kết repo; chưa audit/chạy mã nguồn.")
        if aid == "2606.04133":
            record["code_status"] = "Full text nêu phát hành code để phân tích học thuật và không phát hành trained weights; chưa xác minh URL repo."
        if aid == "2608.21761":
            record["notes"] = "8 vùng Los Angeles; split chứa cùng tọa độ/gần tọa độ. Không chứng minh tổng quát sang địa điểm tách biệt."
        if aid == "2605.00912":
            record["notes"] = "Thực nghiệm ba quốc gia; chưa chứng minh tăng accuracy cho 124 nhãn."
        if aid == "2606.08918":
            record["notes"] = "Cùng arXiv ID với TransGeoCLIP v1; chỉ tính một công trình, dùng tên/abstract v3 trước cutoff."
        if aid == "2408.09474":
            record["related_publication_url"] = "https://petsymposium.org/popets/2025/popets-2025-0137.php"
            record["notes"] = "Preprint và bài PoPETs cùng tác giả/chủ đề được gộp, không đếm thành hai paper."
        records.append(record)

    records.extend([
        manual("luo2022guidebook", "G³ Guidebook Grounding (2022)", "G3: Geolocation via Guidebook Grounding", 2022,
               "Findings of EMNLP 2022", "Phân loại/phân cấp",
               "Kết hợp biểu diễn ảnh với các câu hướng dẫn GeoGuessr; tác vụ phân loại 90 quốc gia.",
               "Nhãn quốc gia và guidebook; attention vào clue được giám sát yếu theo quốc gia.", "Dùng ngay",
               "https://aclanthology.org/2022.findings-emnlp.430/",
               ["Luo, Grace", "Biamby, Giscard", "Darrell, Trevor", "Fried, Daniel", "Rohrbach, Anna"],
               "https://github.com/g-luo/geolocation_via_guidebook_grounding",
               "Khác G3 NeurIPS 2024. README code/data đã đọc; chưa tái lập kết quả."),
        manual("shi2026geobayes", "GeoBayes", "GeoBayes: Probabilistic Image Geo-Localization Inference via Sequential Bayesian Updating", 2026,
               "AAAI 2026", "VLM/suy luận",
               "Duy trì nhiều giả thuyết vị trí và cập nhật bằng chứng theo vòng hypothesize–verify–update.",
               "MLLM, bằng chứng theo dấu hiệu và quy trình Bayesian; không cần train mới theo paper.", "Điều chỉnh",
               "https://ojs.aaai.org/index.php/AAAI/article/view/37855",
               ["Shi, Weimin", "Li, Xiang", "Li, Kaige", "Fang, Junhao", "Zhou, Qiang", "Geng, Qichuan", "Zhou, Zhong"]),
        manual("fang2026geomr", "GEOMR", "GEOMR: Integrating Image Geographic Features and Human Reasoning Knowledge for Image Geolocalization", 2026,
               "Knowledge-Based Systems 2026, 115391", "RAG/kết hợp",
               "Kết hợp đặc trưng địa lý thị giác với tri thức reasoning của con người trong hệ thống định vị.",
               "Dữ liệu địa lý và thành phần reasoning; cần kiểm tra tài nguyên trước tái lập.", "Tham khảo",
               "https://doi.org/10.1016/j.knosys.2026.115391", ["Fang, J.", "Qian, S.", "Liu, S."]),
        manual("surveyfoundation2026", "Worldwide Image Geolocalization in the Foundation Model Era", "Worldwide Image Geolocalization in the Foundation Model Era: A Survey", 2026,
               "Preprints.org v1; chưa coi là bài đã phản biện", "Survey",
               "Tổng hợp phân loại, retrieval, probabilistic, RAG, reasoning, agent và phương pháp kết hợp.",
               "Dùng làm bản đồ tài liệu; venue và phiên bản từng paper được đối chiếu lại.", "Đọc tổng quan",
               "https://www.preprints.org/manuscript/202608.1749", code_url="https://github.com/Jia-py/Awesome-Worldwide-Image-Geolocalization"),
        manual("cui2026tracing", "Tracing Locations from Pixels", "Tracing Locations from Pixels: A Survey of Worldwide Image Geo-localization", 2026,
               "Tác giả thông báo IPM accepted 01/10/2026; chưa xác minh bản journal/DOI", "Survey",
               "Đề cương tác giả tổ chức các phương pháp theo bốn nhóm cùng dữ liệu và đánh giá.",
               "Đã đọc repo/đề cương tác giả; không coi là đã đọc full text journal.", "Đọc tổng quan",
               "https://github.com/CJ310177/Tracing-Locations-from-Pixels",
               ["Cui, Junchao", "Luo, Xiangyang", "Shi, Wenqi", "Ma, Xuanzi", "Wu, Nan", "Li, Hangyu"]),
    ])
    records.sort(key=lambda r: (r["publication_year"], r["category"], r["short_name"]))
    for i, record in enumerate(records, 1):
        record["id"] = f"P{i:02}"
    payload = dict(checked_on=DATE, scope="Worldwide single-image ground-level geolocation, with country-classification relevance",
                   total=len(records), recent_2024_2026=sum(r["publication_year"] >= 2024 for r in records),
                   coverage="Broad scoped review, not a claim of exhaustive coverage of all indexes or subfields",
                   papers=records)
    (ROOT / "papers.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    out = ["**Danh mục paper Image-based Geolocation — kiểm tra đến 20/10/2026**", "",
           f"Có {len(records)} mục duy nhất; {payload['recent_2024_2026']} mục có năm công bố/trạng thái ghi nhận trong 2024–2026. Bao gồm 2 survey và các bài nền tảng trước 2024. Phiên bản arXiv và conference được gộp khi xác định cùng công trình.", "",
           "Đây là danh mục phục vụ đề tài ảnh đường phố → 124 quốc gia/vùng lãnh thổ. Mức phù hợp là đánh giá của người khảo sát cho CS406, không phải thứ hạng accuracy. ‘Dùng ngay’ nghĩa là có thể áp dụng ý tưởng với nhãn hiện có, không đồng nghĩa tải nguyên mô hình là chạy được.", "",
           "Năm trong bảng là năm venue khi đã đối chiếu; BibTeX arXiv dùng năm nộp đầu tiên và ghi venue trong note. ‘Chưa xác minh’ không có nghĩa là tài nguyên không tồn tại. Không có paper nào được tái huấn luyện trong đợt khảo sát này.", ""]
    categories = list(dict.fromkeys(r["category"] for r in records))
    for category in categories:
        out.extend([f"**Nhóm {category}.**", "", "| ID | Paper và nguồn sơ cấp | Năm / trạng thái | Ý tưởng chính trong nguồn | Điều kiện của phương pháp gốc | Áp dụng cho nhóm |", "|---|---|---|---|---|---|"])
        for r in [r for r in records if r["category"] == category]:
            out.append(f"| {r['id']} | [{r['short_name']}: {r['title']}]({r['primary_url']}) | {r['status_venue']} | {r['finding']} | {r['requirements']} | {r['applicability']} |")
        out.append("")
    out.extend(["**Tình trạng tài nguyên và mức đã đọc.**", "",
                "Các link checkpoint dưới đây được ghi nhận từ tài liệu/repo tác giả; không phải xác nhận đã tải, đã chạy hoặc tái lập được số đo. Với các model LMM, repo có thể chỉ chứa adapter hoặc một phần pipeline.", "",
                "| ID / mô hình | Mức đã đọc | Code / checkpoint | Ghi chú |", "|---|---|---|---|"])
    for r in records:
        link = f"[Nguồn tài nguyên]({r['code_url']}). " if r["code_url"] else ""
        out.append(f"| {r['id']} / {r['short_name']} | {r['review_depth']} | {link}{r['code_status']} | {r['notes']} |")
    out.extend(["", "**Quy tắc sử dụng danh mục.**", "",
                "Đọc nguồn sơ cấp trước khi trích số liệu. Kết quả @1/25/200/750/2500 km không tương đương accuracy theo biên giới quốc gia. Không gộp bảng số đo giữa các dataset, split, gallery và điều kiện inference khác nhau. Với preprint, tiếp tục ghi trạng thái chưa phản biện nếu chưa xác minh venue.", "",
                "Các nhóm cross-view satellite/ground, UAV, video, pose localization và geospatial foundation models cho ảnh vệ tinh nằm ngoài corpus chính. Chúng có liên quan về phương pháp nhưng khác dữ liệu đầu vào và điều kiện triển khai của dataset hiện tại."])
    (ROOT / "DANH_MUC_PAPER.md").write_text("\n".join(out) + "\n", encoding="utf-8")

    bib = ["% Sources checked on 2026-10-20. arXiv entries cite the manuscript, not fabricated proceedings metadata.",
           "% See papers.json for verified venue notes and differences between first submission and conference year.", ""]
    for r in records:
        year = r["first_submission"][:4] if r["first_submission"] else str(r["publication_year"])
        fields = dict(title="{" + r["title"] + "}", year=year, url=r["primary_url"],
                      note=r["status_venue"] + "; source checked 2026-10-20")
        if r["authors"]:
            fields["author"] = " and ".join(r["authors"])
        if r["arxiv_id"]:
            fields.update(eprint=r["arxiv_id"], archivePrefix="arXiv")
        bib.append("@misc{" + r["key"] + ",\n" + ",\n".join("  " + k + " = {" + v + "}" for k, v in fields.items()) + "\n}\n")
    (ROOT / "references.bib").write_text("\n".join(bib), encoding="utf-8")
    print(json.dumps({"papers": len(records), "years": Counter(r["publication_year"] for r in records),
                      "categories": Counter(r["category"] for r in records), "recent": payload["recent_2024_2026"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()

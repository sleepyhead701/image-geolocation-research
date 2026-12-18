"""Evidence-linked Vietnamese survey and the concrete submitted HPC campaign."""
from __future__ import annotations

import csv
from datetime import datetime, timezone
from html import escape
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/paper_pipeline_survey_20261207"
SOURCES = ROOT / "analysis/paper_sources_20261207"


def paper(key, name, date, url, idea, status, reason, task_keys=(), repo=None):
    return dict(key=key, name=name, version_or_date=date, primary_url=url,
                idea=idea, status=status, decision=reason, task_keys=list(task_keys), repository_key=repo)


def catalogue():
    return [
        paper("earthvision", "Where Do Vision-Language Models Fail?", "EarthVision 2026",
            "https://arxiv.org/abs/2604.16248",
            "So sánh 9 VLM dự đoán Top-5 quốc gia; có unconstrained và label-constrained, phân tích lỗi địa lý.",
            "3 hoàn tất; 6 bổ sung",
            "Qwen4, Qwen8, LLaVA-Mistral đủ 7.504 test. Qwen2 có 414 dòng, sao chép để resume trong output mới. Bổ sung Vicuna, LLaMA3 và InternVL 1B/4B/8B. Giữ protocol masked test đã dùng để so sánh; không gọi đây là toàn bộ 49.997 ảnh raw và mọi phân tích GER/biome của paper.",
            ["qwen2_resume", "llava_vicuna", "llava_llama3", "internvl1", "internvl4", "internvl8"], "earthvision"),
        paper("hologeo", "HoloGeo", "16/07/2026",
            "https://arxiv.org/abs/2607.15255", "Suy luận nhiều vùng để giảm thiên lệch vào landmark; SFT rồi GRPO.",
            "Đã xếp chạy", "Checkpoint merged 7B công khai. Gọi trực tiếp infer_geo_info của mã tác giả, prompt geo, greedy, 3.000 token, FP16/SDPA. Đổi riêng phần chấm GPS thành nhãn quốc gia, giữ Top-5 N/A.", ["hologeo_native"], "hologeo"),
        paper("geoagent", "GeoAgent — Reinforced Geographic Characteristics", "13/02/2026",
            "https://arxiv.org/abs/2602.12617", "GeoSeek, geo-similarity reward và consistency reward cho suy luận địa lý.",
            "Đã xếp chạy", "Checkpoint ghost233lism/GeoAgent công khai. Giữ system/user prompt và greedy 2.048 token; khai báo Transformers thay Swift PtEngine. Chỉ đọc quốc gia từ trường FinalAnswer; không suy từ phần giải thích.", ["geoagent_native"], "geoagent"),
        paper("gaea", "GAEA: A Geolocation Aware Conversational Assistant", "v3 03/09/2025; WACV 2026",
            "https://arxiv.org/abs/2503.16423", "Huấn luyện hội thoại địa lý trên ảnh và thông tin OSM; adapter Qwen2.5-VL.",
            "Đã xếp chạy", "Chưa có full-test trước đó. Dùng recipe location_inference.py, 20 token, prompt city/country, kiểm đầy đủ tensor adapter. SDPA thay FlashAttention2 được khai báo; không ghép recipe model card 128 token vào recipe GitHub.", ["gaea_native"], "gaea"),
        paper("globe", "Recognition through Reasoning — GLOBE", "NeurIPS 2025; v2 24/10/2025",
            "https://arxiv.org/abs/2506.14674", "GRPO cho localizability và suy luận visual cues; checkpoint Qwen2.5-VL.",
            "Đã xếp chạy", "Chưa có kết quả đầy đủ. Giữ README hiện tại đã pin: prompt CoT, temperature 0,6, 512 token, vLLM 0.8.5. Môi trường vLLM riêng; khác recipe eval cũ với penalty. Top-5 N/A cho native.", ["globe_native"], "globe"),
        paper("georeasoner", "GeoReasoner", "ICML 2024, đối chứng chuyên miền",
            "https://github.com/lingli1996/GeoReasoner", "Qwen-VL với reasoning/location adapters.",
            "Đã hoàn tất; bỏ qua chạy lại", "Đã kiểm lại đủ 7.504 dự đoán ở native và likelihood124 ngày 07/12. Native 60,37% Top-1 / 27,42% Macro-F1; ranking 60,83% / 32,76%, Top-5 86,77%. Bản stacked-named là reconstruction chưa được tác giả xác nhận. Likelihood124 là mở rộng riêng, không phải native Top-5.", (), None),
        paper("geoclip", "GeoCLIP", "NeurIPS 2023, đối chứng nền tảng",
            "https://arxiv.org/abs/2309.16020", "Căn chỉnh embedding ảnh và GPS; truy hồi trên gallery tọa độ.",
            "Đã xếp chạy", "Chưa có full-test. Dùng source/weights đã pin; gộp điểm gallery theo polygon quốc gia để chấm country-label. Đây là adapter metric, không phải accuracy theo kilomet trong paper.", ["geoclip"], "geoclip"),
        paper("plonk", "PLONK / Riemannian Flow Matching", "CVPR 2025",
            "https://arxiv.org/abs/2412.06781", "Sinh phân bố vị trí GPS bằng flow trên mặt cầu.",
            "Đã xếp chạy", "Chưa có full-test. Dùng checkpoint OSV-5M; 64 mẫu GPS, 80 bước, seed theo ảnh, country mass từ polygon. Đầu vào không có GPS thật nên chỉ chấm country-label.", ["plonk"], "plonk"),
        paper("streetclip", "StreetCLIP", "2023, backbone và zero shot",
            "https://arxiv.org/abs/2302.00275", "CLIP chuyên miền geolocation; phân biệt text zero shot và classifier được giám sát.",
            "Supervised đã chạy; bổ sung zero shot", "Bản LoRA/LA/rerank đã có ba seed. Country-text zero shot chưa có full-test; bổ sung riêng, không dùng mốc supervised để gọi là zero shot.", ["streetclip_zeroshot"], None),
        paper("siglip2", "SigLIP 2", "2025",
            "https://arxiv.org/abs/2502.14786", "Representation ảnh–text; NaFlex hỗ trợ hình học đầu vào linh hoạt.",
            "Đã chạy split cũ; bổ sung đối chứng split mới", "Frozen encoder và long-tail heads có kết quả trên test cũ 7.502 ảnh. Xếp thêm hai head × ba seed trên split mới, chọn head bằng validation trước test.", ["siglip2_matched_probe"], None),
        paper("dinov2", "DINOv2", "2023, đối chứng gần chủ đề",
            "https://arxiv.org/abs/2304.07193", "Đặc trưng vision self-supervised để kiểm tra ảnh hưởng của backbone.",
            "Đã chạy split cũ; bổ sung đối chứng split mới", "Giống SigLIP2: bổ sung matched probe trên 7.504 test. Không đổi tên thành DINOv3, không gọi frozen probe là tái huấn luyện toàn paper.", ["dinov2_matched_probe"], None),
        paper("ltsoups", "LT-Soups", "NeurIPS 2025; v2",
            "https://arxiv.org/abs/2511.10683", "Subsampled model soups cho long-tail; liên quan trực tiếp tới nhãn quốc gia mất cân bằng.",
            "Đã chạy; đối chứng đang tiếp tục", "Main adaptation, classifier control và reranker control đã có artifact. Job 308696 full-train đang chạy, 308698 random đang chờ. Chiến dịch mới chờ sau 308698; không nộp lại LT-Soups.", (), None),
        paper("navig", "NAVIG", "2025",
            "https://arxiv.org/abs/2502.14638", "Reasoning → GroundingDINO → guidebook retrieval → mô tả crop → bản đồ/OCR → hợp nhất.",
            "Chưa thể chạy toàn pipeline", "Adapter public có thật. Nhưng utils.py đặt URL bản đồ thành XXXX={query}&format=json; llm.py import configuration.Config trong khi file không có trong tree. Cần endpoint/config đúng và môi trường GroundingDINO/Swift. Không gọi chạy riêng adapter là chạy đủ NAVIG.", (), "navig"),
        paper("dualgeo", "DualGeo", "ICME 2026; 28/04/2026",
            "https://arxiv.org/abs/2604.25533", "Semantic segmentation + GPS contrastive learning + retrieval + geographic clustering + LMM.",
            "Thiếu tài nguyên để tái lập đầy đủ", "Mã công khai hướng dẫn train/build index trước; chưa xác minh được trained checkpoint/gallery sẵn dùng. Train đúng phương pháp cần GPS, segmentation và MP16-Pro; dữ liệu GeoGuessr hiện chỉ có country labels. LMM stage còn yêu cầu API key.", (), "dualgeo"),
        paper("georanker", "GeoRanker", "NeurIPS 2025",
            "https://arxiv.org/abs/2505.13731", "Distance-aware reranking của ứng viên truy hồi/sinh.",
            "Cần gallery và candidate pipeline", "Có adapter, nhưng chỉ mục ứng viên công khai dành cho IM2GPS/YFCC không dùng trực tiếp cho 7.504 ảnh này. Full pipeline cần MP16-Pro + G3 retrieval và ứng viên LVLM mới. Bốn crop rerank của dự án không được tính là đã chạy GeoRanker.", (), "georanker"),
        paper("geosurge", "GeoSURGE", "CVPR 2026; v2 27/03/2026",
            "https://arxiv.org/abs/2510.01448v2", "Semantic fusion qua cross-attention và hierarchy geographic embeddings.",
            "Chưa xác minh được checkpoint chính thức", "Đã đọc phương pháp/ablation nguồn sơ cấp. Chưa có bộ code/weights/geocell được xác minh để chạy đúng. Tự thay geocell bằng 124 nhãn sẽ là phương pháp thích nghi mới.", (), None),
        paper("geometric", "GeoMetric (tên cũ TransGeoCLIP)", "v4 19/11/2026",
            "https://arxiv.org/abs/2606.08918v4", "ScaleFusion, GeoAnchorAttention, trimodal alignment, rồi contrastive-candidate inference.",
            "Chưa xác minh được bộ inference đầy đủ", "Đã cập nhật từ tên/thiết kế TransGeoCLIP cũ sang bản v4. Cần encoders đã học, GPS/text reference database và candidate stage; chưa xác minh checkpoint/gallery chính thức trong nguồn được kiểm tra.", (), None),
        paper("pinpoint", "Pinpoint", "v2 24/11/2026",
            "https://arxiv.org/abs/2606.04133v2", "Cross-source Flickr/street-view retrieval và attention reranker với support tokens.",
            "Tác giả không phát hành trained weights", "Bản v2 nói rõ không công khai trained weights. Huấn luyện lại nguyên pipeline còn cần MP16-Pro/OSV-5M có GPS và gallery hai nguồn. Không thể thay bằng checkpoint khác rồi giữ tên Pinpoint.", (), None),
        paper("georouter", "GeoRouter", "25/03/2026",
            "https://arxiv.org/abs/2603.24376", "Router chọn retrieval hoặc generation bằng distance-aware supervision.",
            "Thiếu pipeline đầu vào và router weights đã xác minh", "Cần dự đoán độc lập của retrieval/generation, GPS để tạo preference và router checkpoint. Chưa xác minh bộ chạy public hoàn chỉnh; thiếu GPS của GeoGuessr để train đúng distance objective.", (), None),
        paper("reverse", "REVERSE", "26/05/2026",
            "https://arxiv.org/abs/2605.26861", "Agent học zoom, tìm kiếm ảnh/text và kiểm chứng evidence bằng process rewards.",
            "Thiếu released model và dịch vụ công cụ", "Code và dữ liệu có public, nhưng chưa tìm thấy model của tác giả Jack11211 trong API model listing. Live search yêu cầu Oxylabs/Tavily/COS hoặc cache phù hợp ảnh mới; chưa có trong môi trường. Không dùng Qwen base thay checkpoint REVERSE.", (), "reverse"),
        paper("spotagent", "SpotAgent", "2026",
            "https://arxiv.org/abs/2602.09463", "Agentic reasoning với tìm kiếm và công cụ xác minh địa lý.",
            "Thiếu checkpoint/cấu hình dịch vụ", "Repo là inference stack; model path và MCP/search keys cần người vận hành cung cấp. Các biến gồm TAVILY_API_KEY, YOU_API_KEY, GOOGLE_MAPS_API_KEY. Không gửi dataset sang dịch vụ có phí khi chưa có cấu hình.", (), "spotagent"),
        paper("wanderbench", "Learning to Wander / GeoAoT", "11/03/2026",
            "https://arxiv.org/abs/2603.10463", "Suy luận kết hợp di chuyển/đổi hướng qua đồ thị panorama.",
            "Dữ liệu đầu vào không tương thích", "Ảnh screenshot đơn của dự án không có panorama graph hoặc các góc nhìn/địa điểm liền kề. Chạy direct-prediction baseline không thay thế được toàn pipeline navigation GeoAoT.", (), "wanderbench"),
        paper("geo_r", "Geo-R", "AAAI 2026",
            "https://github.com/aialt/geo-r", "SFT và GRPO cho suy luận địa lý và tọa độ.",
            "Chưa có final RL checkpoint đã xác minh", "Kho The-Shy/Geo-R có ZIP Rand500k SFT và dữ liệu; chưa xác minh checkpoint sau RL tương ứng paper. Không đổi tên bản SFT thành mô hình cuối. Training đúng reward tọa độ còn cần GPS.", (), "geo_r"),
        paper("gre", "GRE Suite", "2025–2026, kiểm tra release 07/12",
            "https://github.com/Thorin215/GRE", "Cold start và hai giai đoạn RL trên reasoning chains.",
            "Kho checkpoint rỗng", "README dẫn tới Anonymous0515/GRE. API xác nhận revision b4e8a339… chỉ có .gitattributes, không có trọng số; không thể chạy mô hình paper hiện tại.", (), "gre"),
        paper("scaling", "Scaling Image Geo-Localization to Continent Level / UniGeoCLIP", "2025–2026",
            "https://github.com/google-research/scaling-geoloc", "Dual/multimodal encoders với aerial, DSM, text và location.",
            "Thiếu modality/reference data", "Official code dùng ArrayRecord/TFDS theo vị trí, aerial tiles, S2 assignments; UniGeoCLIP thêm DSM/text/location. Bộ screenshot country-label chưa có các trường này; fake-data smoke test không phải kết quả trên dataset của bạn.", (), "scaling_geoloc"),
        paper("georc", "GeoRC", "ACL 2026; v2 20/04/2026",
            "https://arxiv.org/abs/2601.21278", "Benchmark reasoning chains chuyên gia, phân biệt đoán đúng và giải thích đúng.",
            "Benchmark liên quan; không phải checkpoint mới", "Dữ liệu của bạn chưa có expert chains tương ứng từng ảnh. Không tự tạo nhãn lý luận rồi gọi là ground truth của GeoRC.", (), None),
        paper("geozero", "GeoZero", "v3 13/03/2026",
            "https://arxiv.org/abs/2511.22645", "A²GRPO cho geospatial reasoning từ remote-sensing scenes.",
            "Ngoài phạm vi ảnh đường phố hiện tại", "Liên quan về RL nhưng tác vụ/ảnh remote sensing khác street-view country classification. Không xếp chạy chỉ do tên có Geo.", (), None),
    ]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    receipt = json.loads((ROOT / "artifacts/paper_campaign_20261207_deployment.json").read_text())
    config = json.loads((OUT / "campaign.json").read_text())
    audit = json.loads((OUT / "completed_pipeline_audit.json").read_text())
    sources = json.loads((SOURCES / "source_inventory.json").read_text(encoding="utf-8"))
    repos = {x["key"]: x for x in sources["repositories"]}
    entries = catalogue()
    policy_path = ROOT / "hpc/resource_policy.json"
    policy = json.loads(policy_path.read_text(encoding="utf-8")) if policy_path.exists() else None
    disabled = bool(policy and policy.get("current_paper_campaign", {}).get("status") == "cancelled_before_start")
    short_path = ROOT / "artifacts/streetclip_zeroshot_short_20261207_deployment.json"
    short = json.loads(short_path.read_text(encoding="utf-8")) if short_path.exists() else None
    recent_path = ROOT / "artifacts/recent_papers_short_20261207_deployment.json"
    recent = json.loads(recent_path.read_text(encoding="utf-8")) if recent_path.exists() else None
    recent_keys = set(recent['pipelines']) if recent else set()
    blocked_path = ROOT / 'artifacts/recent_papers_short_20261207_preparation.json'
    blocked = json.loads(blocked_path.read_text(encoding='utf-8')) if blocked_path.exists() else None
    for entry in entries:
        if disabled and entry["task_keys"]:
            entry["status"] = "Đã chuẩn bị; chưa chạy — hủy chuỗi tự động theo yêu cầu tài nguyên"
        if disabled and entry["key"] == "ltsoups":
            entry["decision"] = "Main/control đã có artifact. Job 308696 đang chạy được giới hạn 20 giờ, tắt requeue. Job 308698 được hold, không tự nối tiếp; chỉ chạy tiếp theo yêu cầu mới của người dùng."
        if disabled and entry["key"] == "earthvision":
            entry["decision"] = "Qwen4, Qwen8 và LLaVA-Mistral đã đủ test, không chạy lại. Các model còn thiếu chưa xếp chạy. Qwen2B đo khoảng 16,85 giây/ảnh, full test vượt 20 giờ nên loại khỏi đợt ngắn. 414 dòng cũ thuộc recipe pixel-budget cũ; không ghép vào run đã sửa recipe."
        if short and entry["key"] == "streetclip":
            entry["status"] = "Supervised đã xong; zero shot chờ job " + short["job_id"]
            entry["decision"] = "Một job riêng: chuẩn bị tokenizer, đo 64 ảnh validation rồi chấm 7.504 test nếu dự báo an toàn trong ngân sách 18 giờ; trần 20 giờ, một MIG 35GB. Không training, dependency, requeue hoặc job kế tiếp tự động."
        if recent and entry['key'] in recent_keys:
            entry['status'] = 'Job ngắn chung ' + recent['job_id'] + '; full test có điều kiện thời gian'
            entry['decision'] += ' Cập nhật: đã chuẩn bị CPU và đưa vào một job được yêu cầu riêng, tổng ngân sách 18 giờ, trần 20 giờ. Đo 64 validation; chỉ chấm đủ 7.504 test nếu 2 lần p95 thời gian/ảnh cộng 30 phút còn nằm trong ngân sách. Không tự nối job hoặc requeue.'
        if recent and entry['key'] == 'gaea' and 'gaea' not in recent_keys:
            entry['status'] = 'Hoãn: tải model nền thất bại vì disk quota'
            entry['decision'] = 'Đã chuẩn bị môi trường nhưng tải Qwen2.5-VL-7B bị Disk quota exceeded. Không đưa GAEA vào job mới; đã dọn đúng 5 tệp tải dở của lần thử này, trả lại 4,36 GB. Không tự tải lại hoặc dùng model khác thay thế.'
        if blocked and not recent and entry['key'] == 'plonk':
            entry['status'] = 'Đã chuẩn bị CPU; chưa nộp job vì disk quota'
            entry['decision'] = 'Checkpoint PLONK_OSV_5M đã tải và strict-load thành công; bộ lấy mẫu 64 GPS / 80 bước qua kiểm tra CPU với embedding giả. Chưa đo GPU hoặc chạy full test. HPC từ chối ghi source vì Disk quota exceeded nên dừng trước sbatch; đã lưu cấu hình local, không tự thử lại.'
        if blocked and not recent and entry['key'] == 'gaea':
            entry['status'] = 'Hoãn: tải model nền thất bại vì disk quota'
            entry['decision'] = 'Không tải được model nền Qwen2.5-VL-7B; chưa có job mới cho GAEA. Đã dọn đúng các tệp tải dở của lần thử này, giữ checkpoint và kết quả cũ.'
        if entry["repository_key"] in repos:
            r = repos[entry["repository_key"]]
            entry["repository"] = {k: r[k] for k in ("repo", "revision", "url") if k in r}
            entry["pinned_sources"] = r.get("files", {})
    data = {"checked_at_utc": datetime.now(timezone.utc).isoformat(), "paper_groups": len(entries),
            "scope": "Worldwide ground-view image geolocation, 2025–2026 plus direct foundational controls; not an exhaustive claim",
            "papers": entries, "campaign": receipt, "completed_audit": audit,
            "current_resource_policy": policy,
            "current_single_short_run": short,
            "current_recent_papers_run": recent,
            "recent_papers_preparation_blocked": blocked,
            "campaign_current_status": "cancelled_before_start" if disabled else "submitted",
            "protocol": {"train": 34997, "validation": 7495, "test": 7504,
                         "outputs": 124, "test_supported_labels": 111,
                         "ui_mask": True, "native_top5": "N/A unless original pipeline supplies a ranking",
                         "training_from_scratch_for_every_paper": False,
                         "original_raw_49997_paper_track_reproduced": False}}
    (OUT / "survey_and_execution.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    fields = ("key", "name", "version_or_date", "status", "idea", "decision", "primary_url")
    with (OUT / "pipeline_decisions.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({k: r[k] for k in fields} for r in entries)
    def table(headers, rows):
        return '<div class="scroll"><table><thead><tr>' + ''.join('<th>'+escape(x)+'</th>' for x in headers) + '</tr></thead><tbody>' + ''.join('<tr>'+''.join('<td>'+str(c)+'</td>' for c in row)+'</tr>' for row in rows) + '</tbody></table></div>'
    metrics = []
    for key, m in audit["vlms"].items():
        metrics.append([escape(key), '7.504', *(f'{m[k]*100:.2f}%' for k in ('top1_accuracy','top5_accuracy','macro_f1_supported')), 'Đã xác minh hash, ảnh, thứ tự test'])
    for key, value in audit["native_and_likelihood"].items():
        m = value["metrics"]
        metrics.append(['GeoReasoner '+escape(key), '7.504', f'{m["top1_accuracy"]*100:.2f}%', 'N/A' if m['top5_accuracy'] is None else f'{m["top5_accuracy"]*100:.2f}%', f'{m["macro_f1_supported"]*100:.2f}%', 'Đã tính lại từ dự đoán'])
    taskrows = []
    for i, task in enumerate(config['tasks']):
        state = 'Chưa chạy; chuỗi job đã hủy theo yêu cầu tài nguyên' if disabled else 'Chờ dependency; chưa có điểm mới'
        protocol = task['protocol']
        if disabled and task['key'] == 'qwen2_resume':
            state = 'Loại khỏi đợt ngắn: vượt 20 giờ'
            protocol = 'Kế hoạch resume cũ đã hủy; 414 dòng cũ không tương thích recipe pixel-budget đã sửa'
        if short and task['key'] == 'streetclip_zeroshot':
            state = 'PENDING; job riêng ' + short['job_id'] + '; sớm nhất ' + short['not_before_server_local'] + ' UTC+7'
        if recent and task['key'].removesuffix('_native') in recent_keys:
            state = 'PENDING; job chung ' + recent['job_id'] + '; chỉ full test khi đạt kiểm tra thời gian; sớm nhất ' + recent['not_before_server_local'] + ' UTC+7'
        if blocked and not recent and task['key'] in ('plonk', 'gaea_native'):
            state = 'Chưa nộp job mới: HPC báo Disk quota exceeded'
        taskrows.append([str(i+1), escape(task['key']), escape(protocol), escape(state)])
    rows = []
    for r in entries:
        repo = r.get('repository', {})
        source = '<a href="'+escape(r['primary_url'], quote=True)+'">Paper / nguồn chính thức</a>'
        if repo.get('revision'):
            source += '<br><a href="https://github.com/'+escape(repo['repo'])+'/tree/'+repo['revision']+'">Code '+repo['revision'][:12]+'</a>'
        rows.append([escape(r['name']), escape(r['version_or_date']), escape(r['idea']), '<strong>'+escape(r['status'])+'</strong><br>'+escape(r['decision']), source])
    html = '''<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Khảo sát và triển khai pipeline định vị ảnh</title><style>
body{font:16px/1.6 Arial,sans-serif;color:#18202a;background:#fff;margin:0}main{max-width:1240px;margin:48px auto;padding:0 24px}h1{font-size:32px;line-height:1.2}h2{margin-top:40px;font-size:24px}p{max-width:1050px}a{color:#154b92}.meta{color:#52616b}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px;margin:16px 0 28px}th,td{border:1px solid #d3dae0;text-align:left;padding:12px;vertical-align:top}th{background:#edf2f6}tr:nth-child(even){background:#fafbfc}code{font-size:13px;overflow-wrap:anywhere}@media print{main{margin:0;padding:0}table{font-size:10px}th,td{padding:6px}h2{break-after:avoid}tr{break-inside:avoid}}</style><main>
<h1>Khảo sát và triển khai pipeline định vị ảnh</h1><p class="meta">Cập nhật ngày 07/12/2026 · GeoGuessr 124 nhãn · kiểm tra nguồn sơ cấp và artifact HPC</p>
<p><strong>Đã đối chiếu các pipeline cũ và nộp chiến dịch bổ sung 15 pipeline/chế độ.</strong> Job chuẩn bị <strong>311672</strong> chờ sau LT-Soups random <strong>308698</strong>; job đánh giá <strong>311674</strong> chờ sau bước chuẩn bị. Tối đa một MIG H200 35GB được dùng cho chiến dịch này. Hai job mới đang <strong>PENDING/Dependency</strong>; chưa có kết quả mới để công bố.</p>
<p>Phạm vi khảo sát là các công trình 2025–2026 về ảnh mặt đất định vị toàn cầu và các đối chứng nền tảng liên quan trực tiếp. Có '''+str(len(entries))+''' nhóm công trình trong bảng. Đây là khảo sát có phạm vi, không phải khẳng định đã bao phủ mọi bài từng xuất bản. Những phương pháp chưa có trọng số, gallery, modality hoặc dịch vụ cần thiết được ghi rõ; không thay bằng một thành phần rút gọn rồi gọi là tái lập đầy đủ.</p>
<h2>Protocol được khóa trước khi chạy</h2>
<p>Dùng split visual-grouped <strong>34.997 train / 7.495 validation / 7.504 test</strong>, 124 đầu ra, 111 nhãn có test. Manifest SHA-256 <code>ec450201953174f9139410aae6b0f78cc332329b88dfdd51632f738b6d30ff68</code>. Các nhánh học head dùng train, chọn checkpoint bằng validation. Không chọn cấu hình dựa trên test.</p>
<p>VLM/checkpoint chuyên miền được đánh giá bằng suy luận; không train lại mọi mô hình từ đầu. Ảnh test được che UI theo protocol so sánh hiện tại. Vì vậy đây là benchmark trên dữ liệu của dự án, <strong>không đồng nhất với track raw toàn bộ 49.997 ảnh và tất cả phân tích phụ của EarthVision</strong>. Không có GPS thật nên country-label accuracy không được gọi là accuracy trong bán kính 750km. Native một câu trả lời có Top-5 N/A; likelihood124 của GeoReasoner là track mở rộng riêng.</p>
<h2>Những pipeline đã hoàn tất và được giữ lại</h2>'''+table(['Pipeline','Ảnh test','Top-1','Top-5','Macro-F1','Bằng chứng'],metrics)+'''
<p>GeoReasoner stacked-named vẫn là reconstruction chưa được tác giả xác nhận. Pipeline StreetCLIP LoRA/LA/rerank ba seed đã có kết quả trước đó và không bị train lại trong chiến dịch này. Các thí nghiệm LT-Soups/CLAHE đã có artifact riêng; hai job LT-Soups đang chạy/chờ được giữ nguyên.</p>
<h2>Danh sách 15 tác vụ được nộp</h2>'''+table(['#','Pipeline/chế độ','Quy trình và giới hạn','Trạng thái khi nộp'],taskrows)+'''
<p>Qwen2B dùng bản sao 414 dự đoán đã commit và đúng recipe/source cũ để resume trong output mới. Các model khác có validation preflight trước full test khi backend hỗ trợ. Mỗi tác vụ có log riêng, kiểm tra checkpoint/data, journal và completion marker. Một lỗi preparation được báo riêng và không chặn các pipeline độc lập; không tạo trạng thái “tất cả hoàn tất” khi còn lỗi.</p>
<h2>Khảo sát và quyết định cho từng công trình</h2>'''+table(['Công trình','Phiên bản / thời điểm','Ý tưởng liên quan','Quyết định và phần còn thiếu','Nguồn'],rows)+'''
<h2>Kiểm chứng và vị trí kết quả</h2><p><strong>33 kiểm thử qua trên máy local; 33 kiểm thử qua trong source snapshot trên HPC.</strong> Đã xác minh Slurm nhận đúng dependency, ưu tiên Nice=1000, bước CPU không xin GPU, bước đánh giá xin đúng một MIG 2g.35gb, 4 CPU, 48GB RAM host và 71 giờ mỗi allocation. Controller có journal-resume và tự requeue job của chính nó khi gần giới hạn.</p>
<p>Snapshot: <code>'''+escape(receipt['source'])+'''</code><br>Output: <code>'''+escape(receipt['output'])+'''</code><br>Receipt local: <code>artifacts/paper_campaign_20261207_deployment.json</code><br>Audit hoàn tất: <code>outputs/paper_pipeline_survey_20261207/completed_pipeline_audit.json</code><br>Quyết định có cấu trúc: <code>pipeline_decisions.csv</code> và <code>survey_and_execution.json</code>.</p>
<p>Để đọc trạng thái mới khi cần: <code>python analysis/check_paper_campaign_20261207.py</code>. Script chỉ đọc campaign đã nộp; không nộp lại job, không sửa queue và không tự theo dõi liên tục.</p></main></html>'''
    if disabled:
        current = (
            '<p><strong>Cập nhật theo yêu cầu tài nguyên ngày 07/12/2026: đã hủy 311672 và 311674 khi chưa chạy.</strong> '
            'Kế hoạch 15 pipeline được giữ để lựa chọn từng lần, hiện không còn chuỗi khảo sát tự chạy. '
            'Chỉ chọn pipeline có thời gian dự kiến đáng tin cậy trong khoảng 18–20 giờ, trần 20 giờ; '
            'một job của dự án tại một thời điểm. Không tự nối tiếp, requeue hoặc chia pipeline dài thành chuỗi. '
            'Job LT-Soups 308696 đang chạy có trần 20 giờ, tắt requeue; 308698 ở JobHeldUser. '
            'Job kế tiếp chờ người dùng yêu cầu.</p>'
        )
        html = re.sub(r'<p><strong>Đã đối chiếu.*?</p>', lambda match: current, html, count=1, flags=re.S)
        html = html.replace('Danh sách 15 tác vụ được nộp', 'Kế hoạch 15 tác vụ được giữ lại — hiện chưa xếp chạy')
        html = html.replace(
            'Controller có journal-resume và tự requeue job của chính nó khi gần giới hạn.',
            'Thiết kế tự requeue trước đây đã bị ngừng theo yêu cầu mới; không tự khởi động lại campaign này.'
        )
        html = html.replace(
            'Để đọc trạng thái mới khi cần:',
            'Biên nhận thay đổi tài nguyên: <code>artifacts/hpc_resource_policy_20261207.json</code>. Để đọc trạng thái khi cần:'
        )
        html = re.sub(r'<p>Qwen2B dùng bản sao.*?</p>',
                      '<p>Kế hoạch resume Qwen2B đã hủy. Log cũ đo khoảng 16,85 giây/ảnh; phần còn lại vượt 33 giờ. Không dùng 414 dòng thuộc recipe cũ để nối vào recipe pixel-budget đã sửa.</p>',
                      html, count=1, flags=re.S)
        html = re.sub(r'<p><strong>33 kiểm thử.*?</p>',
                      '<p>Chuỗi 71 giờ cũ đã hủy trước khi chạy; snapshot và biên nhận được giữ làm lịch sử. Quy tắc hiện tại giới hạn mỗi job 20 giờ, một MIG 35GB, không tự requeue hoặc nối job.</p>',
                      html, count=1, flags=re.S)
    if short:
        note = ('<p><strong>Job ngắn được yêu cầu riêng đã nộp: ' + escape(short['job_id']) +
                ' — StreetCLIP country-text zero shot.</strong> Hiện PENDING, được phép bắt đầu sớm nhất ' +
                escape(short['not_before_server_local']) + ' (UTC+7), sau ít nhất 4 giờ nghỉ tính từ hạn kết thúc LT-Soups. '
                'Một MIG 35GB, 4 CPU, 16GB RAM host; ngân sách thực thi 18 giờ, walltime tối đa 20 giờ. '
                'Đo 64 ảnh validation và chỉ chấm full test nếu dự báo 8× tốc độ đo + 30 phút nằm trong ngân sách. '
                'Xong hoặc lỗi thì dừng, không tự nối tiếp. 18 kiểm thử qua local và 18 qua HPC. '
                'Biên nhận: <code>artifacts/streetclip_zeroshot_short_20261207_deployment.json</code>. '
                'Output: <code>' + escape(short['output']) + '</code>. Chưa có điểm mới.</p>')
        html = html.replace('<h2>Protocol được khóa trước khi chạy</h2>', note + '<h2>Protocol được khóa trước khi chạy</h2>')
        html = html.replace('Job kế tiếp chờ người dùng yêu cầu.', 'Các job tiếp theo chờ người dùng yêu cầu; yêu cầu mới nhất đã cho phép nộp một job ngắn riêng bên dưới.')
        html = html.replace('Kế hoạch 15 tác vụ được giữ lại — hiện chưa xếp chạy', 'Kế hoạch 15 tác vụ cũ — một baseline được chọn cho job ngắn riêng')
    if recent:
        names = {'plonk': 'PLONK (CVPR 2025)', 'gaea': 'GAEA (WACV 2026)'}
        selected_names = ', '.join(names[k] for k in recent['pipelines'])
        note = ('<p><strong>Job bài báo gần đây được yêu cầu bổ sung: ' + escape(recent['job_id']) +
                ' — ' + escape(selected_names) + '.</strong> Chuẩn bị CPU đã hoàn tất; '
                'chuẩn bị CPU không chiếm GPU. Mỗi pipeline được đo trên 64 ảnh validation trước, gồm 32 ảnh lớn nhất; '
                'chỉ chấm full test khi dự báo bảo thủ còn trong tổng ngân sách 18 giờ. Walltime 20 giờ, một MIG 35GB, '
                'không dependency/requeue hoặc job tự nối tiếp. Sớm nhất ' + escape(recent['not_before_server_local']) +
                ' UTC+7; kiểm tra lại khoảng nghỉ 4 giờ ngay lúc bắt đầu, dừng nếu job trước bị trễ lịch. '
                'GAEA hoãn do tải model nền vượt disk quota. GeoAgent, HoloGeo và GLOBE tiếp tục hoãn do chưa có căn cứ đủ chắc cho runtime full test dưới 20 giờ. '
                'Biên nhận: <code>artifacts/recent_papers_short_20261207_deployment.json</code>. '
                'Output: <code>' + escape(recent['output']) + '</code>. Chưa có điểm mới.</p>')
        html = html.replace('<h2>Protocol được khóa trước khi chạy</h2>', note + '<h2>Protocol được khóa trước khi chạy</h2>')
        html = html.replace('Kế hoạch 15 tác vụ cũ — một baseline được chọn cho job ngắn riêng', 'Kế hoạch 15 tác vụ cũ — các pipeline được chọn cho job có khoảng nghỉ')
    if blocked and not recent:
        note = ('<p><strong>Yêu cầu bổ sung bài báo gần đây: chưa nộp được job mới vì Disk quota exceeded.</strong> '
                'PLONK (CVPR 2025) đã tải checkpoint, strict-load và qua kiểm tra CPU bộ lấy mẫu 64 GPS / 80 bước; '
                'GAEA bị chặn khi tải model nền 7B. HPC tiếp tục từ chối ghi source nên dừng trước sbatch. '
                'Đã dọn các source triển khai thử chưa nộp và tệp GAEA tải dở; archive còn ở máy local. '
                'Giữ nguyên job StreetCLIP 311897 và LT-Soups. Không tự tải lại, nộp lại hoặc xóa dữ liệu/model/kết quả cũ. '
                'Biên nhận chuẩn bị: <code>artifacts/recent_papers_short_20261207_preparation.json</code>. '
                'Chưa có kết quả GPU hoặc full-test mới.</p>')
        html = html.replace('<h2>Protocol được khóa trước khi chạy</h2>', note + '<h2>Protocol được khóa trước khi chạy</h2>')
    (OUT / 'report.html').write_text(html, encoding='utf-8')
    queued_count = (int(bool(short)) + len(recent_keys)) if disabled else len(config['tasks'])
    print(json.dumps({'paper_groups':len(entries),'queued_tasks':queued_count,'report':str(OUT/'report.html')},ensure_ascii=False))


if __name__ == '__main__':
    main()

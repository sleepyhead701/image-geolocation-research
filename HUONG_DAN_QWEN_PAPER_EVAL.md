# Qwen3-VL-4B: đánh giá theo protocol GeoGuessr-50k của EarthVision 2026

Dùng **`notebooks/kaggle_qwen3vl_paper_eval.ipynb`** trên Kaggle T4 × 2. Notebook đã nhúng toàn bộ source cần thiết; chỉ cần gắn dataset ảnh. Đây là suy luận zero-shot bằng Qwen, không train lại EfficientNet.

## Phạm vi tái lập

Nguồn: [Where Do Vision-Language Models Fail?](https://arxiv.org/html/2604.16248v1), mục 3.1–3.3 và 4. Repo [Fahim17/EarthVision26_55](https://github.com/Fahim17/EarthVision26_55), kiểm tra tại commit `a9c3dbfd822eb929dcf94c6d4d97fb6aeab371de`, chỉ có README, trang giới thiệu và hình; chưa có script inference hoặc prompt nguyên văn. Paper cũng chưa ghi đủ revision, precision, giới hạn token/pixel và môi trường chạy.

Code này triển khai các phần protocol đã mô tả và lưu những lựa chọn bổ sung để kiểm tra. Không khẳng định tái lập chính xác con số 74,79% của paper; không đặt kết quả kỳ vọng đó vào chương trình. Báo cáo luôn có `exact_reproduction=false`.

Model mặc định: [Qwen/Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct), pin revision `ebb281ec70b05090aa6165b016eac8ec08e71b17`. Dùng Transformers 4.57.6, Accelerate 1.12.0, FP16 và SDPA; không quantize. Model card hướng dẫn dùng Qwen3VLForConditionalGeneration và AutoProcessor; code đặt greedy riêng thay vì dùng sampling mặc định trong generation_config của model.

## Chạy trên Kaggle

1. Import notebook mới. Gắn Input ảnh có `compressed_dataset` với 124 thư mục nhãn. Các Input checkpoint/code cũ có thể vẫn được gắn, nhưng notebook không dùng chúng.
2. Chọn GPU T4 × 2 và bật Internet để tải dependencies và model. Lần đầu cần tải khoảng 8 GB trọng số; không có API trả phí.
3. Giữ `PROFILE='paper_all_raw'`, `PROMPT_MODE='unconstrained'`, `SAMPLE_LIMIT=None`, rồi Save Version → Save & Run All.
4. Code tự tìm dataset, kiểm tra 49.997 ảnh/124 nhãn, hash nội dung ảnh rồi tải snapshot model. Không xóa ảnh trùng của bộ gốc trong profile này.
5. Hai GPU chạy hai model replica, mỗi GPU batch 1, chia chỉ số ảnh chẵn/lẻ. Không huấn luyện, không cần NCCL/DDP collectives và không gửi ảnh đến dịch vụ bên ngoài.
6. Sau khi kết thúc hoặc đạt ngân sách thời gian, tải `/kaggle/working/qwen_paper_results.zip` từ Output.

Giữ `DATA_ROOT=None` để tự tìm. Nếu có nhiều dataset ảnh, đặt đường dẫn đúng được in trong log. Với dataset đã dùng trong phiên trước: `/kaggle/input/datasets/phcthin701/datasett-cs406/compressed_dataset`.

`MAX_PIXELS=None` giữ cấu hình image processor của snapshot. Các ảnh gốc được đưa vào processor của Qwen, không qua mask/letterbox/ImageNet normalization của EfficientNet. Mô hình vẫn có bước resize/normalize nội bộ theo processor chính thức.

Notebook đã sửa thời gian có `TIME_BUDGET_SECONDS=32400` (tối đa 9 giờ cho worker) và `SESSION_BUDGET_SECONDS=39600` (11 giờ tính từ đầu Cell 1, trước cài thư viện, hash ảnh và tải snapshot). Trước khi gọi worker, notebook lấy giá trị nhỏ hơn giữa 9 giờ và thời gian còn lại đến mốc 11 giờ. Vì vậy, nếu chuẩn bị mất khoảng 2 giờ 33 phút như log Kaggle của bạn, worker chỉ nhận khoảng 8 giờ 27 phút; chừa gần một giờ trước giới hạn 12 giờ để tổng hợp và lưu Output. Nếu đã hết ngân sách, notebook bỏ qua suy luận và chuyển sang xuất progress. Đây là giới hạn mềm, không bảo đảm chống được lỗi hệ thống hoặc một tác vụ bị treo.

Log thực tế của bạn cho thấy Qwen 4B đã chạy trên hai T4; hai GPU gộp xử lý khoảng 1.800 ảnh/giờ trong đoạn log đã gửi. Tốc độ có thể đổi theo ảnh, và phải resume nhiều phiên để đủ 49.997 ảnh. Workspace chưa đo peak VRAM. Nếu OOM, giữ progress và chọn cấu hình mới có giới hạn pixel rõ ràng; code không âm thầm giảm độ phân giải hoặc quantize để làm thay đổi phép đo.

## Hai profile và hai kiểu prompt

| Thiết lập | Dữ liệu | Ảnh đưa vào Qwen | Mục đích |
|---|---|---|---|
| `paper_all_raw` | Toàn bộ 49.997 ảnh/124 nhãn | Giữ UI; processor gốc | Đối chiếu phạm vi Table 3 của paper |
| `baseline_test_masked` | Test từ prepared manifest cũ, dự kiến 7.502 ảnh | Mask + letterbox như baseline, rồi processor Qwen | So với EfficientNet trên cùng tập test và thông tin ảnh |

Profile thứ hai cần gắn split cũ chứa manifest.csv/labels.json/summary.json/class_support.csv hoặc ZIP baseline124_splits.zip. Notebook tự tìm split; `BASELINE_GEOMETRY={width:512,height:256,mask_ui:true}` khớp run trong log của bạn. Nếu baseline thực dùng hình học khác, điền đúng cấu hình gốc. Code kiểm tra hash từng ảnh theo manifest. Chuẩn hóa số học vẫn theo từng model; không dùng mean/std ImageNet làm input tensor cho Qwen.

`PROMPT_MODE='unconstrained'` không đưa danh sách quốc gia cho model. `constrained` thêm toàn bộ 124 nhãn, sắp theo thứ tự folder, vào prompt; paper chưa công bố thứ tự ứng viên nên đây là lựa chọn được ghi lại. Mỗi chế độ lưu ở run riêng. `vlm_run.json` lưu prompt nguyên văn của chúng ta, revision, geometry, source hashes, fingerprint ảnh và các phần tác giả chưa công bố.

Không đánh giá EfficientNet đã train trên toàn bộ tập ảnh rồi dùng accuracy đó so với Qwen zero-shot; khi ấy ảnh train không phải holdout.

## Đọc kết quả

Chỉ so điểm toàn tập khi `complete=true`, `samples=expected_samples`, `sample_limited=false` và không có lỗi ảnh. Nếu chưa đủ ảnh, metrics vẫn được xuất để theo dõi nhưng là kết quả partial. `matches_published_task_scope=true` chỉ nói đúng phạm vi dữ liệu/pixel của tác vụ, không chứng nhận tái lập nguyên môi trường paper.

- `metrics.json`: Top-1/3/5, Macro-F1, số ảnh, độ phủ nhãn, số JSON lỗi, tên quốc gia không hợp lệ và lỗi đọc ảnh. Top-3/Macro-F1 là phần bổ sung của chúng ta.
- `predictions.rank0.jsonl`, `predictions.rank1.jsonl`: raw output và progress bền vững sau mỗi ảnh; dùng để resume.
- `predictions.csv`, `per_class.csv`: bảng kết quả để phân tích.
- `vlm_run.json`, `images.json`, `runtime.rank*.json`: cấu hình, fingerprint và môi trường thực tế từng phiên.

Parser yêu cầu JSON có `predictions` là đúng năm chuỗi, không sửa JSON/Markdown, không đổi USA thành United States hoặc ghép alias. Sau đó lọc tên không thuộc labels bằng khớp chính xác không phân biệt hoa/thường, trim khoảng trắng. Top-k được tính sau bước lọc như mục 3.2. Tên trùng giữ vị trí; mọi lỗi vẫn nằm trong mẫu số. Đây là các quyết định triển khai được công bố rõ vì chưa có parser gốc để đối chiếu.

## Resume khi chưa đủ thời gian

Lưu Output hoặc ZIP kết quả, thêm lại làm Input cho notebook ở phiên mới. ZIP có thể đã được Kaggle giải nén; notebook nhận thư mục chứa trực tiếp `vlm_run.json`. Nếu ZIP còn nguyên, điền `RESUME_SOURCE` là đường dẫn ZIP. Nếu thư mục được tìm duy nhất và config khớp, notebook tự khôi phục. Không đổi profile, prompt, model revision, batch size, giới hạn pixel/token hoặc sample limit khi resume; code từ chối trộn kết quả khác protocol.

Những ảnh đã có dự đoán được bỏ qua. Chỉ dòng JSONL cuối bị ghi dở mới được loại bỏ và chạy lại; dòng hoàn chỉnh hỏng hoặc chỉ số trùng sẽ báo lỗi. Code kiểm tra mapping nhãn, hash ảnh và run_id của từng prediction. Nếu worker lỗi phần cứng, Cell 6 vẫn tạo ZIP progress rồi báo lỗi để tránh mất kết quả đã chạy.

### Nếu phiên cũ bị ngắt ở 12 giờ và chưa có ZIP

Log phiên cũ dừng ở 43.209 giây, sau ít nhất 17.180 ảnh được ghi trong log. Ảnh Output bạn cung cấp xác nhận thư mục `qwen_country_eval/paper_all_raw_unconstrained/` vẫn có `vlm_run.json`, `images.json`, hai file `predictions.rank*.jsonl` và các file runtime. Dùng chính thư mục đó để resume; không cần `metrics.json` hoặc ZIP. Số ảnh nạp lại chính xác sẽ do notebook đếm các dòng hợp lệ, có thể khác số ảnh ở dòng log cuối.

1. Giữ lại Output của phiên cũ. Có thể dùng Add Input để gắn Output notebook đó vào notebook mới, hoặc tải toàn bộ Output và upload làm dataset riêng.
2. Import `notebooks/kaggle_qwen3vl_paper_eval_safe_resume.ipynb`, bật T4 x2 và Internet. Gắn dataset ảnh gốc và Output cũ. Bản này đặt `REQUIRE_RESUME=True`, báo lỗi trước khi tải model nếu thiếu metadata hoặc không có prediction hợp lệ; tránh chạy nhầm từ đầu.
3. Giữ nguyên profile/prompt/model/preprocessing. Để `RESUME_SOURCE=None` nếu chỉ có một progress khớp config. Nếu cần chọn thủ công, dùng đường dẫn **thư mục chứa trực tiếp `vlm_run.json`**, không chọn thư mục cha `qwen_country_eval` hoặc file `request.json`.
4. Chọn Save & Run All. Trước khi tải model, log sẽ in `Đã có dự đoán: ... / 49997`. Nếu số này là 0 trong khi bạn đã gắn progress cũ, dừng và kiểm tra Input trước khi để worker chạy.
5. Phiên mới sẽ xuất `qwen_paper_results.zip` khi dừng đúng ngân sách. Dùng progress mới nhất cho phiên kế tiếp.

Bản sửa chỉ thay cách cấp ngân sách thời gian trong notebook. Nội dung source suy luận/parser/preprocessing nhúng bên trong được giữ nguyên, nên không tự làm mất tính tương thích của progress cũ. Xem kiểm tra hồi quy tại `tests/test_qwen_notebook_budget.py`.

## Kiểm tra nhanh và giới hạn

Muốn thử luồng trước, đặt `SAMPLE_LIMIT=10`; notebook dùng thư mục smoke riêng. Kết quả 10 ảnh không phải benchmark. Sau đó đặt lại None để chạy toàn bộ; không nhập progress smoke vào run toàn tập.

Các kiểm tra thực sự đã thực hiện được ghi trong `artifacts/qwen_paper_eval_verification.json` sau khi hoàn tất kiểm tra. Không diễn giải test parser/resume hoặc model ngẫu nhiên nhỏ là đã chạy model 4B trên toàn dataset/T4 × 2.

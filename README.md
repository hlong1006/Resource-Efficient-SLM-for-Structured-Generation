# StructGen-SLM — JSON, Text-to-SQL và Tool Calling

**Dùng output Save Version của notebook train làm Input:** notebook `06_kaggle_evaluation.ipynb` đã hỗ trợ lấy adapter trực tiếp từ `StructGen-SLM/checkpoints/kaggle_experiment/final` trong output train, hoặc giải nén riêng `adapter/` từ `structgen_experiment_adapter.zip`. Add Input bản output train đã lưu file và gói `dist/structgen_evaluation_data.zip` (code/benchmark/SQLite, không kèm adapter). Ở cell chọn adapter, đặt `TRAIN_OUTPUT` theo đường dẫn input thật hoặc đặt `ADAPTER_DIR` tới thư mục final; để None sẽ tự tìm khi chỉ có một ứng viên. Cell chạy benchmark dùng biến ADAPTER đã chọn, không gán lại thành `adapter`.

Output train cũ không có runner evaluation mới hoặc đầy đủ BIRD/JSONSchemaBench/BFCL và Spider validation gốc; vì vậy không đủ thay thế gói benchmark. Không lấy tập `data/kaggle_experiment/test.jsonl` 300 mẫu làm Spider validation đầy đủ. Gói evaluation cũ vẫn dùng được với notebook mới. Tạo lại gói không kèm adapter bằng `python -m scripts.build_evaluation_bundle --without-adapter`.

**Đánh giá adapter đã train trên Kaggle:** dùng `notebooks/06_kaggle_evaluation.ipynb` với gói `dist/structgen_evaluation.zip`. Gói đã chứa adapter experiment từ output của bạn, 1.034 mẫu Spider validation gốc, BIRD dev, JSONSchemaBench và BFCL single-call subset. Không cần train lại hoặc chạy notebook 00.

Upload gói evaluation thành Kaggle Dataset riêng, Add Input vào notebook 06, bật GPU/Internet và chạy các cell theo thứ tự. Mặc định `BENCHMARKS=['spider']`, `VARIANTS=['baseline','finetuned']`, `LIMIT=0`: chạy đầy đủ Spider trước và sau fine-tune. Sau đó đổi BENCHMARKS thành `['bfcl']`, `['jsonschema']`, `['bird']` cho các phiên tiếp theo. Để kiểm tra nhanh, dùng `LIMIT=10`, `RUN_TAG='smoke10'`; khi chạy đầy đủ đổi về `LIMIT=0`, `RUN_TAG='plain'`.

Runner `src.evaluation.suite` lưu từng prediction và summary; chạy lại cùng cài đặt sẽ tiếp tục từ câu chưa hoàn thành. Để tiếp tục qua các phiên Kaggle, phải lưu output bằng Save Version hoặc xuất ZIP tiến độ, gắn lại làm Input và đặt `PREVIOUS_RESULTS` theo hướng dẫn trong notebook. Manifest ngăn trộn kết quả giữa các config/dataset/adapter khác nhau. Muốn thay đổi giới hạn token hay bật constraint/repair, dùng thư mục output/tag mới.

Kết quả cuối được xuất thành `/kaggle/working/structgen_evaluation_results.zip`. Chỉ báo cáo điểm đầy đủ khi summary có `finished=true`; đọc mẫu số `n`, `generation_errors` và `execution_exclusions`. Hai SQL đáp án Spider vượt giới hạn 10.000 dòng vẫn giữ trong tập 1.034 input nhưng execution bị loại khỏi mẫu số. BFCL ở đây là subset single-call; SQL là execution accuracy cục bộ, không phải điểm leaderboard/test-suite chính thức. JSONSchemaBench dùng chỉ dẫn sinh JSON thỏa schema, không dùng chỉ dẫn trích xuất dữ kiện; schema quá dài/không hỗ trợ có lỗi được thống kê.

Gói evaluation đã được kiểm tra dữ liệu và cú pháp notebook trên CPU; chưa chạy generation GPU trong phiên chuẩn bị. Tạo lại gói bằng `python -m scripts.build_evaluation_bundle` nếu sửa mã nguồn; script đọc adapter tại `results/StructGen-SLM/checkpoints/kaggle_experiment/final`.

Dự án fine-tune **Qwen/Qwen2.5-3B-Instruct bằng QLoRA NF4 4-bit** cho ba tác vụ: JSON Generation, Text-to-SQL và Tool Calling.

Mã dùng trực tiếp `datasets/` đã tải của bạn, không cần chuyển vào một thư mục dự án khác. `download.svg` là sơ đồ tham khảo luồng dữ liệu. Không có checkpoint Qwen đã fine-tune đi kèm.

Trạng thái chuẩn bị ngày 26/11/2026: đã tải StructureBench, BIRD dev và Spider SQLite; dữ liệu sau lọc có **86.039 train / 10.998 validation / 19.024 test**. Đã chạy 21 unit/integration tests và smoke test LoRA hai bước trên model Qwen nhỏ ngẫu nhiên. Có 11 mẫu Spider bị loại do SQL đáp án lỗi hoặc vượt giới hạn thực thi; lý do ở `results/spider_gold_rejections.json`. Chưa chạy huấn luyện hoặc benchmark Qwen2.5-3B trên GPU.

## 1. Cài đặt

Nên dùng môi trường Python 3.11 hoặc 3.12 riêng. Môi trường được kiểm tra trên máy này có Python 3.14 và PyTorch CPU; **chưa thể huấn luyện QLoRA 4-bit trên môi trường đó**. Kiểm thử dữ liệu vẫn chạy trên CPU.

```powershell
conda create -n structgen python=3.11 -y
conda activate structgen
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Nếu `cuda.is_available()` là `False`, cài bản PyTorch CUDA phù hợp driver theo [hướng dẫn PyTorch](https://pytorch.org/get-started/locally/). Có thể chuyển cả dự án sang máy Linux/WSL2 hoặc notebook có NVIDIA GPU. Dung lượng VRAM cần thực tế phụ thuộc chiều dài chuỗi, batch và GPU; giảm `max_length`, `batch_size`, LoRA rank khi hết VRAM. Không có cam kết cấu hình VRAM chưa đo.

Chỉ chuẩn bị dữ liệu trên CPU:

```powershell
python -m pip install -r requirements-data.txt
```

Để dùng ngay các thư viện đã cài riêng trong phiên làm việc này với Python hiện tại:

```powershell
$env:PYTHONPATH = '.vendor'
python -m pytest -q tests
```

`.vendor` chỉ phục vụ kiểm thử cục bộ; khi dùng môi trường mới hãy cài requirements và bỏ biến `PYTHONPATH` này. Các khoảng phiên bản trong requirements là cấu hình đích; toàn bộ môi trường đó chưa được kiểm chứng trên GPU.

## 2. Dataset và tải tiếp

```powershell
python Load_data.py
python -m scripts.audit_data
```

Lệnh mặc định tải phần bổ sung còn thiếu: StructureBench, BIRD **dev** và archive Spider có database SQLite. BIRD train không dùng vì bạn chỉ yêu cầu BIRD cho đánh giá. File tải dở có thể tiếp tục; báo lỗi được lưu trong `results/download_status.json` và lệnh trả exit code khác 0. Archive có sẵn sẽ được tái sử dụng; nếu hỏng, đổi tên file hỏng trước khi tải lại.

Tải/bổ sung một nguồn Hugging Face cụ thể:

```powershell
python Load_data.py --only liquid hermes spider gretel jsonschema bfcl
python Load_data.py --only structurebench bird spider-assets
```

| Nguồn | Thư mục | Cách dùng |
|---|---|---|
| LiquidAI structured-extraction | `datasets/structured-extraction` | Đọc document/schema/extraction; giữ test và test_unseen |
| Hermes JSON / Function Calling / Glaive | `datasets/hermes-function-calling-v1` | JSON mode và lần gọi tool đầu tiên trong hội thoại |
| Gretel synthetic_text_to_sql | `datasets/synthetic_text_to_sql` | Câu hỏi + context + SQL; chỉ giữ query đọc dữ liệu |
| Spider Hugging Face | `datasets/spider` | Train và validation gốc |
| Spider archive chính thức | `datasets/spider-assets/spider_data` | Schema lấy từ `database/`; validation gốc được dùng như test cục bộ |
| JSONSchemaBench | `datasets/benchmark/JSONSchemaBench` | Schema compliance, không phải độ chính xác trích xuất |
| BFCL v3 | `datasets/benchmark/Berkeley-Function-Calling-Leaderboard` | Tập con single-call và nhiều công cụ ứng viên |
| BIRD dev | `datasets/benchmark/bird` | Execution accuracy với SQLite và evidence |
| StructureBench | `datasets/benchmark/StructureBench/StructureBench-main` | Framework đánh giá bên ngoài; tải mã nguồn, chưa chạy toàn bộ task |

Nguồn chính thức: [LiquidAI](https://huggingface.co/datasets/LiquidAI/structured-extraction), [Hermes](https://huggingface.co/datasets/NousResearch/hermes-function-calling-v1), [Gretel](https://huggingface.co/datasets/gretelai/synthetic_text_to_sql), [Spider](https://yale-lily.github.io/spider), [JSONSchemaBench](https://huggingface.co/datasets/epfl-dlab/JSONSchemaBench), [BFCL](https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard), [BIRD](https://bird-bench.github.io/), [StructureBench](https://github.com/Str-Ben/StructureBench). Giữ nguyên license và attribution của từng nguồn khi chia sẻ dữ liệu/model.

## 3. Chuẩn bị dữ liệu

Chạy nhanh để kiểm tra:

```powershell
python -m src.data.dataset_builder --limit-per-file 100 --output data/smoke
```

Chạy toàn bộ:

```powershell
python -m src.data.dataset_builder
python -m scripts.prepare_benchmarks
```

Kết quả:

- `data/processed/train.jsonl`, `validation.jsonl`, `test.jsonl`, `report.json`.
- `data/benchmark/jsonschema.jsonl`, `bird.jsonl`, `bfcl_single.jsonl`.
- Mỗi dòng gồm `id`, `task`, `prompt`, `target`, `source` và `schema`/`tools`/`db_path` khi phù hợp.
- Dữ liệu gốc không bị sửa. Dòng lỗi schema, tool nhiều lần gọi, hội thoại không phù hợp và SQL ghi dữ liệu bị loại, có số lượng trong báo cáo.

Tách nhóm bằng hash ổn định và seed: Hermes JSON theo schema, Hermes tool theo danh sách tool, Spider theo database, Gretel theo context, Liquid theo ID tài liệu và split gốc. Test gốc được ưu tiên giữ trước khi loại trùng prompt. Các nhóm không có test gốc được chia khoảng 80/10/10; tỷ lệ theo số dòng có thể lệch. Không lấy JSONSchemaBench/BFCL/BIRD vào train. Synthetic là các template đơn giản, chia theo mẫu; kết quả trên synthetic chỉ để kiểm tra pipeline, không chứng minh tổng quát hóa.

Gretel chứa nhiều dialect và cả các lệnh chỉnh sửa dữ liệu. Adapter hiện parse query theo PostgreSQL; kết quả parse không chứng minh query thực thi đúng. Không dựng SQLite bằng cách chạy các INSERT/DDL tùy ý từ Gretel; execution accuracy chỉ tính khi có database thật.

Đường dẫn database trong dữ liệu được ghi tương đối với thư mục gốc dự án. Luôn chạy lệnh từ thư mục chứa README. Khi chuyển máy, chuyển cả `datasets` hoặc chạy lại bước chuẩn hóa.

## 4. Huấn luyện

```powershell
# Chạy thử trên GPU trước
python -m src.training.trainer --config configs/qwen_3b_qlora.yaml --max-steps 5

# Huấn luyện đầy đủ
python -m src.training.trainer --config configs/qwen_3b_qlora.yaml

# Tiếp tục checkpoint, thay số bước bằng thư mục thực tế
python -m src.training.trainer --config configs/qwen_3b_qlora.yaml --resume checkpoints/qwen_3b_qlora/checkpoint-200

```

Lần đầu sẽ tải model/tokenizer từ Hugging Face. Không tự tải trọng số nhiều GB trong bước chuẩn bị dữ liệu. Cấu hình mặc định dùng batch=1, gradient accumulation=16, sequence length=2048, r=16, alpha=32, LR=2e-4, 2 epoch, gradient checkpointing. Pipeline hiện nhắm tới một GPU.

Trainer dùng Qwen chat template và mask loss phần system/user bằng `-100`; token padding cũng bị mask. Mẫu quá dài bị loại hoàn toàn để không cắt dở JSON/SQL. Xem `tokenization_report.json` để biết số mẫu thực sự được dùng, `run_config.yaml` để tái lập cấu hình và `metrics.jsonl` để theo dõi loss. Adapter cuối ở `checkpoints/qwen_3b_qlora/final`.

Đọc thiết kế chính thức: [Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct), [PEFT quantization](https://huggingface.co/docs/peft/developer_guides/quantization). Chưa thực hiện tuning siêu tham số hay xác nhận chất lượng sau fine-tune.

## 5. Suy luận

```powershell
# Baseline, không adapter
python -m app.demo --input examples/json.json

# Sau khi fine-tune
python -m app.demo --input examples/json.json --adapter checkpoints/qwen_3b_qlora/final --constrained
python -m app.demo --input examples/tool.json --adapter checkpoints/qwen_3b_qlora/final --constrained
python -m app.demo --input examples/sql.json --adapter checkpoints/qwen_3b_qlora/final --repair-attempts 1
```

CLI trả envelope JSON gồm `output` (chuỗi do mô hình sinh), `validation`, lịch sử `attempts`, latency và tokens/s. Mô hình được yêu cầu chỉ sinh JSON/SQL, không thêm giải thích. JSON và tool có constrained decoding bằng [LM Format Enforcer](https://github.com/noamgat/lm-format-enforcer). Không có grammar-constrained SQL; SQL dùng parse/validation và self-repair tùy chọn.

Validator luôn chạy sau generation. Constrained decoding không bảo đảm đúng ngữ nghĩa, không hỗ trợ mọi JSON Schema phức tạp và output vẫn có thể hết token. Không tự cắt code fence hoặc sửa số liệu để làm đẹp điểm. Prompt quá dài báo lỗi thay vì cắt schema.

Hợp đồng thiếu thông tin:

- JSON: bỏ trường optional chưa biết, dùng null nếu schema cho phép. Thiếu trường required không nullable: trả `{"action":"clarify","missing_fields":["age"]}`; đây là nhánh hỏi lại, **không được tính là tuân thủ schema dữ liệu ban đầu**.
- Tool: `tool_call` với tên/arguments hợp lệ, `clarify` khi thiếu tham số, `no_tool` khi không công cụ nào phù hợp.
- Validator kiểm tra cấu trúc/kiểu dữ liệu, không chứng minh mọi thông tin có căn cứ. Cần tập kiểm thử semantic riêng cho hallucination.

## 6. Đánh giá trước/sau fine-tune

```powershell
python -m src.evaluation.benchmark --output results/baseline --limit 100
python -m src.evaluation.benchmark --adapter checkpoints/qwen_3b_qlora/final --output results/finetuned --limit 100
python -m src.evaluation.benchmark --adapter checkpoints/qwen_3b_qlora/final --constrained --repair-attempts 1 --output results/finetuned_constrained --limit 100

python -m src.evaluation.benchmark --data data/benchmark/jsonschema.jsonl --output results/jsonschema --limit 100
python -m src.evaluation.benchmark --data data/benchmark/bird.jsonl --output results/bird --limit 100
python -m src.evaluation.benchmark --data data/benchmark/bfcl_single.jsonl --output results/bfcl --limit 100
```

`--limit` là số mẫu **mỗi task**; dùng `--limit 0` để chạy hết. Để so sánh công bằng, giữ cùng tập dữ liệu, config, giới hạn token, constraint và repair. `summary.json` lưu cài đặt, mean và mẫu số `n`; `predictions.jsonl` lưu từng output, lỗi và lịch sử sửa.

| Task | Metric |
|---|---|
| JSON | Parse hợp lệ, schema compliance, exact match khi có target |
| SQL | Parse hợp lệ, execution accuracy khi có SQLite và gold chạy được |
| Tool | Schema hợp lệ, đúng action, đúng tool, arguments exact match |
| BFCL subset | `bfcl_single_allowed_match`: chấp nhận các giá trị thay thế trong đáp án |
| Tài nguyên | RSS, peak CUDA memory, latency và tokens/s từng mẫu |

SQL chạy chỉ đọc, chặn ghi/ATTACH/extension, có timeout và giới hạn 10.000 dòng. So sánh giữ số lần lặp của dòng, xét thứ tự nếu gold có ORDER BY. Thiếu database hoặc gold lỗi có execution metric `null`, không tự tính thành pass/fail; query dự đoán lỗi trên gold hợp lệ tính fail. Đây là execution accuracy cục bộ, **không phải Spider test-suite accuracy chính thức**. So sánh giá trị là chính xác, chưa có tolerance float hay hoán vị cột.

BFCL adapter chỉ hỗ trợ subset đơn lượt, một lần gọi, chuẩn hóa các kiểu Python về JSON Schema. Không phải điểm leaderboard BFCL chính thức, chưa hỗ trợ parallel/multi-turn hoặc chạy mã tool. JSONSchemaBench chỉ có schema, không có ground-truth extraction nên exact match là `null`. Schema dùng `$ref` ngoài bị báo lỗi, không tự truy cập mạng.

StructureBench là framework gồm nhiều tác vụ ngoài ba tác vụ này. Mã nguồn đã tải vào `datasets/benchmark/StructureBench/StructureBench-main`; xem README của nguồn đó để chạy evaluator gốc trong môi trường riêng. Dự án này chưa tuyên bố tái lập toàn bộ StructureBench.

Chấm predictions có sẵn mà không tải model:

```powershell
python -m src.evaluation.benchmark --predictions my_predictions.jsonl --output results/offline
```

Mỗi dòng prediction cần `{"id":"<id từ data>","output":"<chuỗi output>"}`. Dòng thiếu dự đoán được chấm với output rỗng và ghi `missing_prediction`.

## 7. API và Docker

```powershell
$env:STRUCTGEN_CONFIG = 'configs/qwen_3b_qlora.yaml'
$env:STRUCTGEN_ADAPTER = 'checkpoints/qwen_3b_qlora/final'
python -m uvicorn app.api:app --host 127.0.0.1 --port 8000
```

Mở `http://127.0.0.1:8000/docs`. `/health` kiểm tra dịch vụ; model chỉ tải khi có request generation đầu tiên. Bỏ `STRUCTGEN_ADAPTER` để dùng baseline.

```json
{
  "task": "json",
  "text": "An is 21 years old.",
  "schema_definition": {
    "type": "object",
    "properties": {"age": {"type": "integer"}},
    "required": ["age"],
    "additionalProperties": false
  },
  "constrained": true
}
```

SQL dùng `database_schema` (chuỗi DDL); tool dùng `tools` (danh sách schema). API không thực thi công cụ và không nhận đường dẫn database từ client. Endpoint SQL chỉ kiểm tra cú pháp khi không có database. API hiện dành cho localhost/thử nghiệm, chưa có authentication hoặc rate limiting.

```powershell
docker build -t structgen .
docker run --rm --gpus all -p 127.0.0.1:8000:8000 -v "${PWD}/checkpoints:/workspace/checkpoints" -e STRUCTGEN_ADAPTER=checkpoints/qwen_3b_qlora/final structgen
```

Docker cần NVIDIA Container Toolkit và adapter đã huấn luyện. Docker build/run chưa được kiểm thử tại máy CPU này.

## 8. Kiểm thử và notebook

```powershell
python -m pytest -q tests
python -m scripts.smoke_training
```

`smoke_training` khởi tạo **Qwen rất nhỏ ngẫu nhiên**, chạy hai bước LoRA trên CPU để kiểm tra gradient/save adapter. Không tải model, không phải huấn luyện Qwen2.5-3B và không dùng làm kết quả nghiên cứu. Kết quả nằm ở `results/tiny_smoke/report.json`.

`results/metric_fixture` là kiểm thử bộ chấm bằng cách đưa đáp án vào làm prediction, không phải điểm mô hình. `python -m scripts.verify_processed` kiểm tra trùng ID/nhóm giữa split và thực thi SQL đáp án Spider; xem `results/processed_audit.json`.

Dữ liệu gốc có SQL nhiều hơn JSON/tool. Trước thí nghiệm chính thức, cân nhắc giảm mẫu SQL hoặc dùng sampler cân bằng task; pipeline hiện giữ phân bố sau lọc, chưa tối ưu tỷ lệ trộn.

Bốn notebook từng giai đoạn trong `notebooks/` gọi cùng các module CLI, tránh nhân đôi logic. Ngoài ra, `00_kaggle_qwen3b.ipynb` gom toàn bộ các bước để chạy trên Kaggle. Giữ nguyên số thứ tự các notebook còn lại để không làm thay đổi đường dẫn đang dùng. Chúng chưa chạy huấn luyện/evaluation model trên Kaggle trong phiên này.

## 9. Chạy trên Kaggle và mức độ sẵn sàng của dữ liệu

### Cách khuyến nghị: chỉ chạy `00_kaggle_qwen3b.ipynb`

Đã có notebook `notebooks/00_kaggle_qwen3b.ipynb` và gói `dist/structgen_kaggle.zip`. Upload ZIP thành một Kaggle Dataset riêng, tạo Notebook và import file `.ipynb`, sau đó Add Input dataset vừa upload. Bật GPU và Internet, chạy lần lượt các cell. Notebook hỗ trợ cả ZIP và thư mục đã được Kaggle giải nén; nếu có nhiều input dự án, đặt `INPUT_ZIP` hoặc `INPUT_DIR` ở cell đầu.

Notebook có đầy đủ mã cho tám bước:

1. Tìm ZIP trong `/kaggle/input`, giải nén vào `/kaggle/working/StructGen-SLM`.
2. Cài dependency, kiểm tra GPU, chạy tests.
3. Chọn `MODE` và tạo dữ liệu/config của lần chạy.
4. Baseline tùy chọn bằng `RUN_BASELINE=True`.
5. Train và lưu adapter.
6. Thử ba ví dụ JSON/SQL/tool.
7. Đánh giá sau fine-tune tùy chọn bằng `RUN_EVALUATION=True`.
8. Nén adapter và báo cáo thành ZIP trong `/kaggle/working` để tải về.

Mặc định `MODE='smoke'`: 30 mẫu/task train, 10 mẫu/task validation, 5 bước train. Sau khi chạy thành công, đổi thành `MODE='experiment'` rồi chạy lại từ cell 3: tối đa 3.000 mẫu/task train, 200 mẫu/task validation, 1 epoch. Chế độ `full` dùng toàn bộ dữ liệu, 2 epoch; chưa cân bằng task và có thể cần nhiều phiên Kaggle. Mỗi chế độ dùng thư mục checkpoint riêng.

Gói ZIP chứa code, cấu hình, ví dụ, tests, notebook, dữ liệu processed và các SQLite Spider được tham chiếu. Không chứa trọng số Qwen, checkpoint, `.vendor` hay archive dataset gốc. Cell 3 tự chuyển đường dẫn Windows sang Linux. Để tái tạo ZIP sau khi sửa code/dữ liệu, chạy trên máy local:

```powershell
python -m scripts.build_kaggle_bundle
```

Không cần chạy `01_data_preparation.ipynb` vì dữ liệu đã xử lý, cũng không cần chạy đồng thời các notebook 02/04/05: notebook 00 đã gọi cùng các module tương ứng. Các hướng dẫn thủ công bên dưới là cách thay thế nếu không dùng notebook 00.

Dữ liệu hiện tại **đủ để bắt đầu baseline và fine-tune thử nghiệm**, chưa phải bằng chứng model sẽ đạt chất lượng mong muốn. Bạn không cần tải thêm dataset trước lần chạy đầu, cũng không cần chuẩn hóa lại nếu dùng các file trong `data/processed` đã tạo.

| Task trong train | Số mẫu | Tỷ lệ xấp xỉ |
|---|---:|---:|
| JSON | 6.813 | 7,9% |
| SQL | 76.126 | 88,5% |
| Tool Calling | 3.100 | 3,6% |

Đã chuẩn hóa prompt/target, kiểm tra schema và kiểu tham số, lọc SQL ghi dữ liệu, loại trùng prompt, tách nhóm train/validation/test và kiểm tra thực thi gold Spider. Các kiểm tra này không chứng minh mọi nhãn đúng ngữ nghĩa; Gretel mới được kiểm tra cú pháp, chưa thực thi trên database thật.

Trước thí nghiệm chính nên xử lý thêm:

1. **Cân bằng task:** SQL đang chiếm gần 89%. Thử giảm SQL hoặc sampling theo task trên train; giữ nguyên validation/test để so sánh. Chưa tự thay đổi phân bố dữ liệu hiện tại.
2. **Kiểm tra độ dài bằng tokenizer Qwen:** trainer loại mẫu vượt `max_length=2048`; xem `tokenization_report.json`. Chưa có thống kê token thực tế cho Qwen 3B, không nên cắt dở target JSON/SQL để ép vừa.
3. **Kiểm tra chất lượng theo mục tiêu:** nếu ưu tiên tiếng Việt hoặc hỏi lại khi thiếu dữ kiện, cần rà soát/bổ sung mẫu đa dạng cho các trường hợp này. Synthetic hiện là template đơn giản; tool adapter hiện tập trung vào một lần gọi, chưa bao phủ multi-turn/parallel.

Đưa mã nguồn cùng `data/processed/` lên một Kaggle Dataset riêng và gắn vào Notebook. Để train chỉ cần `src/`, `configs/`, `requirements.txt` và `data/processed/`; không cần upload `.vendor`, `.venv`, archive ZIP hay toàn bộ benchmark. Chỉ thêm SQLite khi đánh giá execution accuracy.

Trong Notebook, chọn GPU và bật Internet nếu cần cài dependency/tải model. Làm việc và lưu checkpoint dưới `/kaggle/working`; lưu phiên bản Notebook kèm output để giữ checkpoint cho lần chạy tiếp theo. Xem [Kaggle Notebooks documentation](https://www.kaggle.com/docs/notebooks) về cấu hình phiên và lưu output.

Ví dụ cell chuẩn bị (thay `SOURCE` bằng thư mục input thực tế chứa `src`, `configs`, `data`):

```python
from pathlib import Path
import os, shutil, subprocess, sys

SOURCE = Path('/kaggle/input/your-dataset/StructGen-SLM')
WORK = Path('/kaggle/working/StructGen-SLM')
assert (SOURCE / 'src').is_dir(), 'Sửa SOURCE theo đường dẫn Input thực tế'
WORK.mkdir(parents=True, exist_ok=True)
for folder in ['src', 'configs', 'data/processed']:
    shutil.copytree(SOURCE / folder, WORK / folder, dirs_exist_ok=True)
shutil.copy2(SOURCE / 'requirements.txt', WORK / 'requirements.txt')
os.chdir(WORK)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-r', 'requirements.txt'], check=True)
```

Nếu pip thay đổi các thư viện đã import, restart kernel rồi chạy lại cell chọn thư mục và kiểm tra CUDA. Dự án hiện dùng một GPU; đặt `CUDA_VISIBLE_DEVICES=0` trước khi import torch hoặc khởi động tiến trình training, kể cả khi Kaggle cấp nhiều GPU.

```python
import os, subprocess, sys
os.chdir('/kaggle/working/StructGen-SLM')
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
subprocess.run([sys.executable, '-c', 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'], check=True)
subprocess.run([sys.executable, '-m', 'src.training.trainer',
                '--config', 'configs/qwen_3b_qlora.yaml', '--max-steps', '5'], check=True)
```

`--max-steps 5` giới hạn bước train nhưng trainer vẫn tokenize dữ liệu và chạy validation cuối; không phải kiểm thử chỉ tốn thời gian của năm bước. Bỏ hai tham số `--max-steps`, `5` để train đầy đủ. Chưa đo thời gian/VRAM hay chạy thử thực tế trên Kaggle.

Đường dẫn `db_path` trong JSONL hiện được tạo trên Windows. Chúng không dùng trong training; khi đánh giá SQL trên Kaggle, cần chuyển dấu `\\` thành `/` và gắn đúng thư mục SQLite, hoặc chuẩn hóa lại dữ liệu trên Kaggle với cùng seed/split. Không dùng test/benchmark để chọn mẫu train.

Cấu trúc mã chính theo yêu cầu: `src/data`, `src/models`, `src/training`, `src/inference`, `src/validators`, `src/evaluation`, `configs`, `app`, `tests`. Các script tiện ích nằm trong `scripts`; ví dụ ba tác vụ ở `examples`.

# StructGen-SLM

Fine-tune **Qwen2.5-3B-Instruct bằng QLoRA NF4 4-bit** cho JSON Generation, Text-to-SQL và Tool Calling. Repository chứa source, hai notebook Kaggle, demo và báo cáo. Dataset, adapter và predictions lưu riêng.

## Kết quả đã có

| Benchmark | Chỉ số | Baseline | Fine-tuned |
|---|---|---:|---:|
| Spider validation | Execution accuracy | 45,93% | 64,05% |
| JSONSchemaBench test | Schema compliance | 60,06% | 63,24% |
| BFCL single-call subset | Allowed-answer match | 2,98% | 65,81% |

Xem [phạm vi kết quả](reports/README.md) và [báo cáo rà soát luồng chạy](reports/project_audit.md). Đây là số liệu Kaggle đã lưu, không phải lần chạy lại sau rà soát code. Chưa có kết quả BIRD hay đối chứng tài nguyên với model lớn hơn.

## Cài đặt

Chạy từ gốc repository với Python 3.11 hoặc 3.12:

```bash
python -m venv .venv
# PowerShell: .venv/Scripts/Activate.ps1
# Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
```

Training/inference 4-bit của pipeline cần NVIDIA/CUDA. Radeon 5500M không chạy được cấu hình CUDA này. CPU chạy được xử lý dữ liệu, kiểm thử và xem giao diện. Inference CPU cần config riêng `load_in_4bit: false`, đủ RAM và sẽ chậm. Requirements chưa phải lockfile tái tạo chính xác môi trường Kaggle cũ.

## Dữ liệu và huấn luyện

```bash
python -m scripts.download_data --only liquid hermes spider gretel jsonschema bfcl
python -m scripts.download_data --only spider-assets bird structurebench
python -m src.data.dataset_builder
python -m scripts.prepare_benchmarks
python -m scripts.build_kaggle_bundle
```

Download lưu trạng thái ở `results/download_status.json`. Builder kiểm tra nhãn, loại trùng, chia nhóm schema/tool/database và giữ holdout ngoài train. Nếu không có nguồn dữ liệu sẽ báo lỗi; `--synthetic-only` chỉ dành cho smoke test chủ động. Không huấn luyện bằng benchmark test.

Upload `dist/structgen_kaggle.zip` thành Kaggle Dataset, import [train.ipynb](notebooks/train.ipynb), Add Input, bật GPU và Internet. Input hỗ trợ ZIP hoặc thư mục đã giải nén.

- `MODE='smoke'`: 30 mẫu/task, 5 bước để kiểm tra pipeline.
- `MODE='experiment'`: tối đa 3.000 mẫu/task, 1 epoch, tương ứng thí nghiệm đã báo cáo.
- `MODE='full'`: toàn bộ dữ liệu, 2 epoch, chưa cân bằng task.

Thí nghiệm đã lưu dùng 8.959 mẫu train, 597 validation sau lọc độ dài, 560 bước. Trainer chỉ tính loss assistant, bỏ mẫu quá dài thay vì cắt target. Adapter xuất ở `checkpoints/kaggle_<MODE>/final`; ZIP export chứa thư mục `adapter/`.

```bash
python -m src.training.trainer --config configs/qwen_3b_qlora.yaml
python -m src.training.trainer --config configs/qwen_3b_qlora.yaml --resume checkpoints/qwen_3b_qlora/checkpoint-200
```

Resume training cần checkpoint đầy đủ, không phải adapter đơn lẻ. Config CLI mặc định 2 epoch trên toàn bộ dữ liệu, khác MODE experiment.

## Đánh giá Kaggle và resume

```bash
python -m scripts.build_evaluation_bundle --without-adapter --train-data data/processed/train.jsonl
```

Cần dữ liệu đã chuẩn bị và Spider SQLite; `--train-data` kiểm tra database Spider không trùng train. Upload gói evaluation, import [06_kaggle_evaluation.ipynb](notebooks/06_kaggle_evaluation.ipynb), Add Input output training. Đặt `ADAPTER_DIR` đến thư mục chứa `adapter_config.json` và `adapter_model.safetensors`.

```python
BENCHMARKS = ['spider']  # hoặc ['bfcl'], ['jsonschema'], ['bird']
VARIANTS = ['baseline', 'finetuned']
LIMIT = 0
RUN_TAG = 'plain'
```

Prediction được flush từng câu. Lưu và gắn output phiên trước làm Input. Nếu upload chỉ thư mục finetuned, trong cell khôi phục đặt:

```python
PREVIOUS_RESULTS = '/kaggle/input/<ten-dataset>/finetuned'
RESTORE_SUBDIR = 'plain/jsonschema/finetuned'
```

Nếu upload toàn bộ `evaluation_results`, trỏ `PREVIOUS_RESULTS` vào nó và đặt `RESTORE_SUBDIR = ''`. Không cần giải nén Input đã là thư mục. Khôi phục giữ tiến độ dài hơn khi hai bản cùng prefix; khác manifest hoặc prediction sẽ báo lỗi. Runner kiểm tra hash data/config/adapter và ID trước khi tiếp tục. Thay đổi LIMIT, token hoặc constraints thì dùng RUN_TAG mới. Chỉ hoàn thành khi `summary.json` có `finished: true`.

```bash
python -m src.evaluation.suite --data data/evaluation/spider.jsonl --config configs/evaluation.yaml --output results/spider/baseline
python -m src.evaluation.suite --data data/evaluation/spider.jsonl --config configs/evaluation.yaml --adapter structgen_experiment_adapter/adapter --output results/spider/finetuned
```

## Demo bằng adapter đã train

**Model fine-tune = model gốc + adapter**, không bắt buộc merge. Loader nhận local PEFT export khớp `model_name`, dùng tokenizer lưu cùng adapter nếu có.

PowerShell trên máy CUDA hoặc với config CPU phù hợp:

```powershell
$env:STRUCTGEN_CONFIG = 'configs/qwen_3b_qlora.yaml'
$env:STRUCTGEN_ADAPTER = 'structgen_experiment_adapter/adapter'
python -m uvicorn app.api:app --host 127.0.0.1 --port 8000
```

Mở http://127.0.0.1:8000/; API reference ở `/docs`. Đường dẫn tương đối của hai biến tính từ gốc repository. Đổi biến cần khởi động lại server. Demo bắt buộc dùng adapter; không đặt biến thì dùng `structgen_experiment_adapter/adapter`. Biến rỗng, adapter thiếu/sai hoặc model không tải được sẽ làm server khởi động thất bại. `/health` phải có `ready: true`, `adapter_loaded: true`, `mode: finetuned`. API tải model + adapter ngay lúc khởi động, không fallback sang baseline. Baseline chỉ dành cho các lệnh đánh giá so sánh riêng.

**Xem đáp án mẫu** không gọi generation, nhưng server vẫn phải nạp model trước khi phục vụ UI. **Sinh kết quả** gọi `/generate` bằng model đã gắn adapter. API không thực thi tool; SQL không có database chỉ kiểm tra cú pháp. Đây là demo localhost, chưa có authentication/rate limiting.

```bash
python -m app.demo --input examples/json.json --adapter structgen_experiment_adapter/adapter
python -m app.demo --input examples/tool.json --adapter structgen_experiment_adapter/adapter --constrained
python -m app.demo --input examples/sql.json --adapter structgen_experiment_adapter/adapter --repair-attempts 1
```

Constraints hỗ trợ JSON/tool, không có SQL grammar. Không bảo đảm mọi JSON Schema hoặc nội dung đúng. External references không tải qua mạng. Local references trong schema lồng nhau cần kiểm chứng riêng khi dùng constraints. `clarify` không được tính là tuân thủ schema dữ liệu ban đầu.

## Docker và kiểm thử

Docker là tùy chọn. Ví dụ Linux có NVIDIA Container Toolkit, mount adapter riêng:

```bash
docker build -t structgen-slm .
docker run --rm --gpus all -p 8000:8000 -v "$PWD/structgen_experiment_adapter/adapter:/adapter:ro" -e STRUCTGEN_ADAPTER=/adapter structgen-slm
```

Chưa xác minh Docker build/run và Qwen3B inference GPU trong lần rà soát local.

```bash
python -m pip install -r requirements-test.txt
python -m pytest -q tests
node --test tests/frontend.test.cjs
# Cần dependencies đầy đủ; tiny random Qwen, không tải model 3B:
python -m scripts.smoke_training
```

## Cấu trúc và GitHub

`src/data` xử lý dữ liệu; `src/models` nạp model/LoRA; `src/training` huấn luyện; `src/inference` generation/repair; `src/validators` kiểm tra output; `src/evaluation` metrics/resume; `app` CLI/API/UI; `scripts` download/đóng gói/tổng hợp.

Giữ source, configs, notebooks sạch output và báo cáo nhỏ. Không commit dataset, adapter, cache, archive, credentials hoặc raw predictions. Ignore không xóa artifact trong lịch sử commit cũ. Model/dataset/framework có license riêng; repository chưa chọn license cho mã nguồn.

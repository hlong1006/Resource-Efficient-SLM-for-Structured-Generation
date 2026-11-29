# StructGen-SLM

## Giao diện web demo

Giao diện nằm trong `app/static/`, dùng chung FastAPI và Dockerfile hiện tại. Không cần Node.js để chạy frontend.

```powershell
python -m uvicorn app.api:app --host 127.0.0.1 --port 8000
```

Mở **http://127.0.0.1:8000/**. Có ba tab JSON Generation, Text-to-SQL và Tool Calling; ví dụ điền sẵn; editor schema/tool; constrained JSON; self-repair; kết quả validation; latency/tokens mỗi giây; sao chép và tải output.

- **Xem đáp án mẫu**: hiển thị đáp án có sẵn, không gọi model và không tạo số đo giả. Dùng được trên CPU.
- **Sinh kết quả**: gọi `/generate` thật. Model được tải ở request đầu tiên; cấu hình 4-bit hiện tại cần GPU NVIDIA/CUDA.
- API online không đồng nghĩa model đã tải. SQL/tool không được thực thi trong UI. Schema hợp lệ không bảo đảm nội dung đúng.

Để dùng adapter fine-tuned, đặt đường dẫn `final` thực tế trước khi khởi động server:

```powershell
$env:STRUCTGEN_CONFIG = 'configs/qwen_3b_qlora.yaml'
$env:STRUCTGEN_ADAPTER = 'checkpoints/qwen_3b_qlora/final'
python -m uvicorn app.api:app --host 127.0.0.1 --port 8000
```

Không đặt adapter sẽ dùng model gốc. Docker tự đóng gói frontend qua `COPY app app`. API reference vẫn ở `/docs`. UI đã kiểm thử HTTP và JavaScript events; chưa kiểm thử trực quan bằng trình duyệt hoặc generation GPU qua UI trên máy hiện tại.

```bash
python -m pytest -q tests
node --test tests/frontend.test.cjs
```

Fine-tune **Qwen2.5-3B-Instruct b?ng QLoRA NF4 4-bit** cho ba t?c v?: JSON Generation, Text-to-SQL v? Tool Calling.

D? ?n ?? ???c hu?n luy?n v? ??nh gi? tr?n Kaggle. Repository cung c?p m? ngu?n, notebook, v? d? v? b?o c?o t?ng h?p; d? li?u l?n, tr?ng s? model, adapter v? predictions th? kh?ng n?m trong Git.

## K?t qu?

So s?nh model g?c v?i c?ng m?t adapter, greedy decoding, t?i ?a 4.096 input token v? 512 output token, kh?ng constrained decoding ho?c self-repair:

| Benchmark | Ch? s? | Baseline | Fine-tuned |
|---|---|---:|---:|
| Spider validation | SQL ??ng c? ph?p | 90,81% | **100,00%** |
| Spider validation | Execution accuracy | 45,93% | **64,05%** |
| JSONSchemaBench test | JSON parse h?p l? | 82,70% | **84,83%** |
| JSONSchemaBench test | Schema compliance | 60,06% | **63,24%** |
| BFCL single-call subset | Tool schema h?p l? | 4,97% | **91,94%** |
| BFCL single-call subset | Ch?n ??ng tool | 5,55% | **88,80%** |
| BFCL single-call subset | Arguments exact match | 35,39% | **49,84%** |
| BFCL single-call subset | Allowed-answer match | 2,98% | **65,81%** |

- Spider: 1.034 c?u; execution ch?m 1.032 c?u v? hai gold query v??t gi?i h?n 10.000 d?ng.
- JSONSchemaBench: 2.867 schema; 208 m?u v??t context ? c? hai model, v?n n?m trong m?u s? v? t?nh kh?ng ??t.
- BFCL: 1.910 m?u; hai m?u v??t context ? c? hai model, v?n n?m trong m?u s?.
- K?t qu? l? b? ch?m **c?c b?**, kh?ng ph?i Spider test-suite ho?c BFCL leaderboard ch?nh th?c. JSONSchemaBench kh?ng ?o ?? ch?nh x?c tr?ch xu?t.
- Baseline ???c ch?m theo h?p ??ng JSON `action/tool/arguments` c?a d? ?n. ?i?m th?p kh?ng ??ng ngh?a model g?c kh?ng c? n?ng l?c g?i tool theo ??nh d?ng kh?c.

Xem [b?o c?o k?t qu?](reports/README.md) v? [s? li?u, manifest, ngu?n k?t qu?](reports/evaluation_summary.json). Ch?a c? k?t qu? BIRD trong b?n t?ng h?p n?y.

## C?u tr?c

```text
configs/          Qwen 3B QLoRA v? inference/evaluation
src/data/         Chu?n h?a, sinh synthetic, chia nh?m v? l?c d? li?u
src/models/       Model loader v? LoRA
src/training/     Assistant-only loss v? training callbacks
src/inference/    Generation, constraints, self-repair
src/validators/   JSON Schema, SQL ch? ??c, tool arguments
src/evaluation/   Metrics, benchmark, streaming resume
notebooks/        train.ipynb v? 06_kaggle_evaluation.ipynb
scripts/          Download, ki?m tra, ??ng g?i Kaggle, t?ng h?p k?t qu?
examples/         Ba input m?u
app/              CLI demo v? FastAPI
reports/          B?o c?o nh? c? th? l?u trong Git
tests/           Ki?m th? CPU (kh?ng t?i model)
```

C?c l?nh d??i ??y ch?y t? th? m?c g?c repository. Python 3.11/3.12 ???c khuy?n ngh?. Training/evaluation 4-bit c?a pipeline n?y y?u c?u GPU NVIDIA v?i PyTorch CUDA; ki?m th? v? x? l? d? li?u c? th? ch?y tr?n CPU.

## C?i ??t v? ki?m th?

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# PowerShell: .venv/Scripts/Activate.ps1
python -m pip install -r requirements.txt
python -m pytest -q tests
```

C?i PyTorch CUDA ph? h?p driver theo [h??ng d?n ch?nh th?c](https://pytorch.org/get-started/locally/). Ch? ch?y tests CPU, kh?ng t?i model:

```bash
python -m pip install -r requirements-test.txt
python -m pytest -q tests
```

GitHub Actions ch?y b? tests CPU. C?c kho?ng phi?n b?n trong requirements kh?ng ph?i lockfile t?i t?o ch?nh x?c m?i tr??ng Kaggle ?? d?ng. Docker ch?a ???c ki?m ch?ng tr?n GPU trong phi?n d?n repository.

## D? li?u

```bash
python -m scripts.download_data --only liquid hermes spider gretel jsonschema bfcl
python -m scripts.download_data --only spider-assets bird structurebench
python -m src.data.dataset_builder
python -m scripts.prepare_benchmarks
```

Download c? b?o tr?ng th?i trong `results/download_status.json`; Google Drive/Hugging Face c? th? gi?i h?n quy?n truy c?p ho?c t?c ??. Kh?ng c?n t?i l?i n?u ?? c? file h?p l?.

Ngu?n: [LiquidAI](https://huggingface.co/datasets/LiquidAI/structured-extraction), [Hermes/Glaive](https://huggingface.co/datasets/NousResearch/hermes-function-calling-v1), [Gretel](https://huggingface.co/datasets/gretelai/synthetic_text_to_sql), [Spider](https://yale-lily.github.io/spider), [JSONSchemaBench](https://huggingface.co/datasets/epfl-dlab/JSONSchemaBench), [BFCL](https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard), [BIRD](https://bird-bench.github.io/), [StructureBench](https://github.com/Str-Ben/StructureBench).

Pipeline t?o `data/processed/{train,validation,test}.jsonl`, lo?i tr?ng prompt v? chia theo nh?m. Nh?m: schema cho Hermes JSON, danh s?ch tool cho Hermes tool, database cho Spider, context cho Gretel, ID t?i li?u cho Liquid. Gi? c?c holdout g?c ngo?i train. Synthetic chia theo m?u, ch? l? template ??n gi?n.

B?n d? li?u ?? d?ng c? 86.039 train / 10.998 validation / 19.024 test tr??c tokenization. SQL chi?m g?n 89% train g?c. Th? nghi?m Kaggle `experiment` l?y 3.000 m?u/task; th?c t? train 8.959 m?u v? validation 597 m?u sau l?c ?? d?i, 1 epoch, 560 b??c. CLI config g?c v?n m?c ??nh 2 epoch tr?n to?n b? d? li?u; mu?n t?i l?p th? nghi?m, d?ng MODE `experiment` trong notebook v?i seed 42.

Kh?ng d?ng d? li?u test ?? b? sung train r?i b?o l?i nh? ??nh gi? ??c l?p. Gretel m?i ???c ki?m tra c? ph?p; Spider gold c? ki?m tra SQLite. C?c ki?m tra c?u tr?c kh?ng ??m b?o nh?n ??ng ng? ngh?a.

## Hu?n luy?n tr?n Kaggle

```bash
python -m scripts.build_kaggle_bundle
```

Upload `dist/structgen_kaggle.zip` th?nh Kaggle Dataset, import [train.ipynb](notebooks/train.ipynb), Add Input, ch?n GPU v? Internet. Notebook h? tr? ZIP ho?c Input ?? gi?i n?n.

- `MODE='smoke'`: 30 m?u/task, train n?m b??c ?? ki?m tra pipeline.
- `MODE='experiment'`: t?i ?a 3.000 m?u/task, 1 epoch; t??ng ?ng th? nghi?m b?o c?o.
- `MODE='full'`: to?n b? d? li?u, 2 epoch; ch?a c?n b?ng task, c? th? c?n nhi?u phi?n.

Trainer mask loss ph?n system/user v? padding; lo?i m?u qu? d?i thay v? c?t d? target. Xem `tokenization_report.json`, `run_config.yaml` v? `metrics.jsonl`. Notebook l?u adapter t?i `checkpoints/kaggle_<MODE>/final`.

Ch?y tr?n m?y c? GPU:

```bash
python -m src.training.trainer --config configs/qwen_3b_qlora.yaml
# Resume b?ng th? m?c checkpoint-N ??y ??, kh?ng ph?i final ch? c? adapter:
python -m src.training.trainer --config configs/qwen_3b_qlora.yaml --resume checkpoints/qwen_3b_qlora/checkpoint-200
```

Model g?c t?i t? [Qwen/Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct). Kh?ng c? adapter download c?ng khai ???c ch? ??nh trong repo; c?n t? train ho?c g?n output Kaggle c?a b?n.

## ??nh gi? v? ti?p t?c qua nhi?u phi?n

Sau khi chu?n b? d? li?u, t?o g?i code/benchmark/SQLite kh?ng c? adapter:

```bash
python -m scripts.build_evaluation_bundle --without-adapter --train-data data/processed/train.jsonl
```

`--train-data` d?ng ki?m tra database Spider kh?ng tr?ng v?i d? li?u train; n?u c? d? li?u experiment ?? ch?n, truy?n file train c?a th? nghi?m ??. Mu?n g?i k?m adapter, b? `--without-adapter` v? truy?n `--adapter <thu-muc-final>`.

Import [06_kaggle_evaluation.ipynb](notebooks/06_kaggle_evaluation.ipynb), Add Input g?i evaluation v? output notebook train. Ch?n `ADAPTER_DIR` t?i th? m?c `final` ho?c ?? notebook t? t?m. D?ng l?n l??t:

```python
BENCHMARKS = ['spider']  # ho?c ['bfcl'], ['jsonschema'], ['bird']
VARIANTS = ['baseline', 'finetuned']
LIMIT = 0
RUN_TAG = 'plain'
```

M?i prediction ???c l?u ngay v?o `evaluation_results/<tag>/<benchmark>/<variant>`. Khi ??i phi?n, l?u output r?i g?n l?i l?m Input v? copy th? m?c ti?n ?? v?o c?ng v? tr? trong working. C?n gi? `predictions.jsonl`, `manifest.json`, `summary.json`. Runner t? b? qua prefix ?? ho?n th?nh v? ki?m tra hash c?u h?nh/d? li?u/adapter. Kh?ng ghi ?? ti?n ?? m?i b?ng b?n c?. N?u thay ??i gi?i h?n token ho?c constraint, d?ng output/tag kh?c.

L?nh CLI t??ng ???ng:

```bash
python -m src.evaluation.suite --data data/evaluation/spider.jsonl --config configs/evaluation.yaml --output results/spider/baseline
python -m src.evaluation.suite --data data/evaluation/spider.jsonl --config configs/evaluation.yaml --adapter checkpoints/qwen_3b_qlora/final --output results/spider/finetuned
```

Ch? coi l? ho?n t?t khi `finished=true`. Kh?ng g?p ?i?m t? c?c b?n ch?y d?/tr?ng. `scripts/summarize_evaluations.py` nh?n `--sources <mapping.json>` v? `--skip-historical` ?? t?ng h?p output m?i; xem mapping m?u trong `configs/evaluation_sources.example.json`. Predictions th? c?a th? nghi?m c? kh?ng ???c ph?n ph?i trong Git.

## Suy lu?n v? API

```bash
python -m app.demo --input examples/json.json --adapter checkpoints/qwen_3b_qlora/final --constrained
python -m app.demo --input examples/tool.json --adapter checkpoints/qwen_3b_qlora/final --constrained
python -m app.demo --input examples/sql.json --adapter checkpoints/qwen_3b_qlora/final --repair-attempts 1
python -m uvicorn app.api:app --host 127.0.0.1 --port 8000
```

API d?ng bi?n m?i tr??ng `STRUCTGEN_CONFIG` v? `STRUCTGEN_ADAPTER`; kh?ng ??t adapter th? d?ng model g?c. M? `/docs` ?? xem request schema. API l? demo localhost, ch?a c? authentication/rate limiting v? kh?ng th?c thi tool. SQL t? API ch? ki?m tra c? ph?p khi kh?ng c? database.

JSON/tool c? constrained decoding v? self-repair t?y ch?n. SQL kh?ng c? grammar-constrained decoder. Thi?u tr??ng required c? th? tr? `clarify`; nh?nh n?y kh?ng ???c t?nh l? tu?n th? schema d? li?u ban ??u. Constrained decoding kh?ng b?o ??m ??ng n?i dung.

## Gi?i h?n v? ph?m vi c?ng b?

- Execution checker ch? ??c SQLite, gi?i h?n th?i gian v? 10.000 d?ng; gi? s? l?n l?p v? th? t? khi gold c? ORDER BY. Ch?a c? tolerance float ho?c ho?n v? c?t.
- BFCL ch? h? tr? subset single-call, kh?ng ph?i multi-turn/parallel ho?c b? ch?m AST ch?nh th?c.
- Schema v?i external references c? th? kh?ng resolve ???c; prompt qu? d?i ???c ghi l?i thay v? ?m th?m c?t.
- Ch?a ch?ng minh hi?u qu? t?i nguy?n b?ng so s?nh c? ki?m so?t v?i m? h?nh l?n h?n; t?n project kh?ng thay th? k?t qu? ?o VRAM/latency.
- D? li?u, model g?c v? c?c framework b?n ngo?i c? license ri?ng; xem ngu?n tr??c khi ph?n ph?i. Repository ch?a ch? ??nh license ri?ng cho m? ngu?n.

## ??a l?n GitHub

`.gitignore` ch? lo?i c?c th? m?c d? li?u ? g?c, v?n gi? `src/data/`. Kh?ng commit model, adapter, cache, archive, credentials ho?c predictions th?. `reports/evaluation_summary.json` l? b?o c?o nh? ?? t?ng h?p, c? th? commit. C?c artifact ?? t?n t?i trong commit c? v?n n?m trong l?ch s? Git; ignore ch? ?p d?ng cho c?c l?n th?m file ti?p theo.
